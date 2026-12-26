"""Sub-agent Orchestration: serial & parallel dispatch, context isolation, least-privilege tools, and failure fallback.

Key architectural guarantees:
1. Context Isolation: Each sub-agent starts with a clean messages[] list and its own ContextManager.
   Intermediate grep/read logs never pollute the parent agent's context window.
2. Least-Privilege Tooling:
   - `explorer`: strictly READ_ONLY tools (cannot edit files or execute shell commands).
   - `verifier`: READ_ONLY tools + `run_shell` (can run tests/linters, cannot mutate source files).
   - Recursion guard: sub-agents never receive `spawn_subagent*` tools.
3. Failure Fallback & Output Verification: Every sub-agent runs with bounded steps and timeout;
   exceptions or empty outputs are caught and returned as structured JSON reports.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from typing import Any, Callable

from mini_agent.context import ContextManager
from mini_agent.llm import LLMClient
from mini_agent.loop import AgentLoop
from mini_agent.sandbox import PermissionLevel
from mini_agent.tools import ToolRegistry, ToolSpec

SUBAGENT_PROMPTS: dict[str, str] = {
    "explorer": (
        "You are a focused read-only Codebase Explorer sub-agent. "
        "Inspect files efficiently using glob_files, grep_search, and read_file. "
        "Return a concise, factual summary citing exact file paths and line numbers. "
        "Do NOT speculate about files you have not read."
    ),
    "verifier": (
        "You are an independent Verification sub-agent. "
        "Run tests or diagnostic commands and inspect code to verify hypotheses or fixes. "
        "Return a structured report with: command run, exit code, failing/passing tests, and root-cause evidence."
    ),
}


@dataclass
class SubAgentOutcome:
    role: str
    task: str
    status: str  # ok | empty_output | timeout | error
    summary: str
    steps: int = 0
    tool_calls: int = 0
    terminated_reason: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "task": self.task,
            "status": self.status,
            "steps": self.steps,
            "tool_calls": self.tool_calls,
            "terminated_reason": self.terminated_reason,
            "summary": self.summary,
            "error": self.error,
        }


class SubAgentOrchestrator:
    """Dispatches isolated child AgentLoops serially or in parallel and merges verified summaries."""

    def __init__(
        self,
        llm_factory: Callable[[], LLMClient],
        parent_tools: ToolRegistry,
        max_steps: int = 8,
        timeout_sec: int = 45,
        max_workers: int = 3,
    ) -> None:
        self.llm_factory = llm_factory
        self.parent_tools = parent_tools
        self.max_steps = max_steps
        self.timeout_sec = timeout_sec
        self.max_workers = max_workers
        self.history: list[SubAgentOutcome] = []

    def _build_sub_registry(self, role: str) -> ToolRegistry:
        """Build a least-privilege tool registry without recursive sub-agent spawning."""
        sub_registry = self.parent_tools.read_only_subset()
        if role == "verifier":
            shell_spec = self.parent_tools.get("run_shell")
            if shell_spec is not None:
                sub_registry.register(shell_spec)
        return sub_registry

    def run_one(self, task: str, role: str = "explorer") -> SubAgentOutcome:
        normalized_role = role if role in SUBAGENT_PROMPTS else "explorer"
        sub_registry = self._build_sub_registry(normalized_role)
        sub_context = ContextManager(
            max_context_tokens=12000,
            keep_recent_messages=4,
            tool_output_max_chars=4000,
            enabled=True,
        )
        sub_loop = AgentLoop(
            llm=self.llm_factory(),
            tools=sub_registry,
            context_manager=sub_context,
            system_prompt=SUBAGENT_PROMPTS[normalized_role],
            max_steps=self.max_steps,
            doom_loop_threshold=3,
        )

        def _execute() -> SubAgentOutcome:
            result = sub_loop.run(task)
            summary = result.final_answer.strip()
            if not summary:
                # Fallback: synthesize compact trace digest so parent is never left empty-handed
                digest = "; ".join(ev.summary for ev in result.trace[-4:])
                return SubAgentOutcome(
                    role=normalized_role,
                    task=task,
                    status="empty_output",
                    summary=f"Sub-agent stopped ({result.terminated_reason}) without final text. Recent trace: {digest}",
                    steps=result.steps,
                    tool_calls=result.tool_calls_count,
                    terminated_reason=result.terminated_reason,
                )
            return SubAgentOutcome(
                role=normalized_role,
                task=task,
                status="ok",
                summary=summary[:2500],
                steps=result.steps,
                tool_calls=result.tool_calls_count,
                terminated_reason=result.terminated_reason,
            )

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_execute)
            try:
                outcome = future.result(timeout=self.timeout_sec)
            except FuturesTimeoutError:
                outcome = SubAgentOutcome(
                    role=normalized_role,
                    task=task,
                    status="timeout",
                    summary="Sub-agent timed out before completing; parent should handle or narrow scope.",
                    error=f"Timed out after {self.timeout_sec}s",
                )
            except Exception as exc:
                outcome = SubAgentOutcome(
                    role=normalized_role,
                    task=task,
                    status="error",
                    summary="Sub-agent encountered an error; parent should fall back to direct tool inspection.",
                    error=f"{type(exc).__name__}: {exc}",
                )

        self.history.append(outcome)
        return outcome

    def run_parallel(self, tasks: list[dict[str, str]]) -> list[SubAgentOutcome]:
        """Execute multiple independent sub-agent tasks concurrently and collect verified outcomes."""
        if not tasks:
            return []
        capped = tasks[: self.max_workers]
        outcomes: list[SubAgentOutcome] = []
        with ThreadPoolExecutor(max_workers=min(len(capped), self.max_workers)) as pool:
            futures = [
                pool.submit(self.run_one, str(item.get("task", "")), str(item.get("role", "explorer")))
                for item in capped
            ]
            for idx, fut in enumerate(futures):
                item = capped[idx]
                try:
                    outcomes.append(fut.result(timeout=self.timeout_sec + 5))
                except Exception as exc:
                    outcomes.append(
                        SubAgentOutcome(
                            role=str(item.get("role", "explorer")),
                            task=str(item.get("task", "")),
                            status="error",
                            summary="Parallel sub-agent failed; fallback required.",
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    )
        return outcomes

    def register_tools(self, registry: ToolRegistry) -> None:
        """Register `spawn_subagent` and `spawn_subagents_parallel` into the parent ToolRegistry."""

        def spawn_subagent(task: str, role: str = "explorer") -> str:
            outcome = self.run_one(task=task, role=role)
            return json.dumps(outcome.to_dict(), ensure_ascii=False, indent=2)

        def spawn_subagents_parallel(tasks: list[dict[str, str]]) -> str:
            outcomes = self.run_parallel(tasks)
            return json.dumps([o.to_dict() for o in outcomes], ensure_ascii=False, indent=2)

        registry.register(
            ToolSpec(
                name="spawn_subagent",
                description=(
                    "Delegate a focused subtask to an isolated sub-agent with its own context window. "
                    "Use role='explorer' for read-only codebase research or role='verifier' to run tests."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "task": {"type": "string", "description": "Clear, self-contained instruction for the sub-agent."},
                        "role": {"type": "string", "enum": ["explorer", "verifier"], "default": "explorer"},
                    },
                    "required": ["task"],
                },
                handler=spawn_subagent,
                permission=PermissionLevel.READ_ONLY,
                source="subagent",
            )
        )

        registry.register(
            ToolSpec(
                name="spawn_subagents_parallel",
                description=(
                    "Run up to 3 independent sub-agents in parallel (e.g. inspect two modules and run tests concurrently) "
                    "and return their structured summaries."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "tasks": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "task": {"type": "string"},
                                    "role": {"type": "string", "enum": ["explorer", "verifier"], "default": "explorer"},
                                },
                                "required": ["task"],
                            },
                            "maxItems": 3,
                        }
                    },
                    "required": ["tasks"],
                },
                handler=spawn_subagents_parallel,
                permission=PermissionLevel.READ_ONLY,
                source="subagent",
            )
        )
