"""Core ReAct / Plan-and-Act Agent Loop with Doom-Loop Detection and Trajectory Logging."""

from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from mini_agent.context import ContextManager, estimate_messages_tokens
from mini_agent.llm import LLMClient, UsageStats
from mini_agent.tools import ToolRegistry


@dataclass
class TraceEvent:
    step: int
    kind: str  # thought | tool_call | tool_result | warning | compaction | final
    summary: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentRunResult:
    final_answer: str
    steps: int
    tool_calls_count: int
    skills_loaded: list[str]
    subagents_spawned: int
    doom_loop_triggers: int
    compactions: int
    tokens_saved: int
    usage: UsageStats
    elapsed_sec: float
    terminated_reason: str  # completed | max_steps | doom_loop_abort
    trace: list[TraceEvent] = field(default_factory=list)


EventCallback = Callable[[TraceEvent], None]


class AgentLoop:
    """Executes the Think -> Act -> Observe -> Reflect loop with safety and budget guards."""

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry,
        context_manager: ContextManager,
        system_prompt: str,
        max_steps: int = 20,
        doom_loop_threshold: int = 3,
        on_event: EventCallback | None = None,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.context = context_manager
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.doom_loop_threshold = doom_loop_threshold
        self.on_event = on_event

    def _emit(self, trace: list[TraceEvent], event: TraceEvent) -> None:
        trace.append(event)
        if self.on_event is not None:
            self.on_event(event)

    @staticmethod
    def _call_signature(name: str, arguments: dict[str, Any]) -> str:
        payload = json.dumps({"name": name, "args": arguments}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def _llm_summarize(self, transcript: str) -> str:
        summary_messages = [
            {
                "role": "system",
                "content": (
                    "Summarize the earlier coding agent trajectory concisely with 4 bullet sections: "
                    "Goal, Files Inspected/Edited, Verified Findings, Next Steps."
                ),
            },
            {"role": "user", "content": transcript},
        ]
        resp = self.llm.chat(summary_messages, tools=None)
        return resp.content

    def run(self, task: str, history: list[dict[str, Any]] | None = None) -> AgentRunResult:
        start_time = time.perf_counter()
        messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": task})

        trace: list[TraceEvent] = []
        recent_sigs: deque[str] = deque(maxlen=max(6, self.doom_loop_threshold * 2))
        skills_loaded: list[str] = []
        subagents_spawned = 0
        tool_calls_count = 0
        doom_loop_triggers = 0
        consecutive_doom_warnings = 0

        start_prompt_tokens = self.llm.usage.prompt_tokens
        start_completion_tokens = self.llm.usage.completion_tokens
        start_calls = self.llm.usage.calls

        final_answer = ""
        terminated_reason = "max_steps"
        step = 0

        for step in range(1, self.max_steps + 1):
            before_compactions = self.context.stats.micro_compactions + self.context.stats.summary_compactions
            before_tokens = estimate_messages_tokens(messages)
            messages = self.context.compact_if_needed(messages, summarizer=self._llm_summarize)
            after_compactions = self.context.stats.micro_compactions + self.context.stats.summary_compactions
            if after_compactions > before_compactions:
                after_tokens = estimate_messages_tokens(messages)
                self._emit(
                    trace,
                    TraceEvent(
                        step=step,
                        kind="compaction",
                        summary=f"Compacted context: ~{before_tokens} -> ~{after_tokens} tokens",
                        detail={"before_tokens": before_tokens, "after_tokens": after_tokens},
                    ),
                )

            response = self.llm.chat(messages, tools=self.tools.openai_schemas())

            if response.content:
                self._emit(
                    trace,
                    TraceEvent(
                        step=step,
                        kind="thought",
                        summary=response.content[:180],
                        detail={"content": response.content},
                    ),
                )

            if not response.tool_calls:
                final_answer = response.content.strip()
                terminated_reason = "completed"
                self._emit(trace, TraceEvent(step=step, kind="final", summary=final_answer[:200]))
                break

            # Append assistant message with tool_calls in standard OpenAI schema
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": response.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.raw_arguments or json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    for tc in response.tool_calls
                ],
            }
            messages.append(assistant_msg)

            doom_detected_this_step = False
            for tc in response.tool_calls:
                tool_calls_count += 1
                sig = self._call_signature(tc.name, tc.arguments)
                recent_sigs.append(sig)
                if recent_sigs.count(sig) >= self.doom_loop_threshold:
                    doom_detected_this_step = True

                if tc.name == "load_skill":
                    skill_name = str(tc.arguments.get("name", ""))
                    if skill_name and skill_name not in skills_loaded:
                        skills_loaded.append(skill_name)
                elif tc.name in ("spawn_subagent", "spawn_subagents_parallel"):
                    if tc.name == "spawn_subagents_parallel":
                        subagents_spawned += len(tc.arguments.get("tasks", []))
                    else:
                        subagents_spawned += 1

                self._emit(
                    trace,
                    TraceEvent(
                        step=step,
                        kind="tool_call",
                        summary=f"{tc.name}({json.dumps(tc.arguments, ensure_ascii=False)[:140]})",
                        detail={"name": tc.name, "arguments": tc.arguments},
                    ),
                )

                raw_output = self.tools.execute(tc.name, tc.arguments)
                safe_output = self.context.truncate_tool_output(raw_output)

                self._emit(
                    trace,
                    TraceEvent(
                        step=step,
                        kind="tool_result",
                        summary=f"{tc.name} -> {len(safe_output)} chars",
                        detail={"name": tc.name, "output_preview": safe_output[:240]},
                    ),
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": safe_output,
                    }
                )

            if doom_detected_this_step:
                doom_loop_triggers += 1
                consecutive_doom_warnings += 1
                warning = (
                    "SYSTEM WARNING (Doom-Loop Guard): You have repeated the exact same tool call "
                    f"{self.doom_loop_threshold}+ times. Stop repeating this call, analyze the error/output, "
                    "and try a fundamentally different hypothesis or inspect another file."
                )
                self._emit(trace, TraceEvent(step=step, kind="warning", summary=warning))
                if consecutive_doom_warnings >= 2:
                    terminated_reason = "doom_loop_abort"
                    final_answer = "Stopped early by Doom-Loop Guard after repeated identical tool calls."
                    break
                messages.append({"role": "user", "content": warning})
            else:
                consecutive_doom_warnings = 0

        run_usage = UsageStats(
            prompt_tokens=self.llm.usage.prompt_tokens - start_prompt_tokens,
            completion_tokens=self.llm.usage.completion_tokens - start_completion_tokens,
            total_tokens=(self.llm.usage.prompt_tokens - start_prompt_tokens)
            + (self.llm.usage.completion_tokens - start_completion_tokens),
            calls=self.llm.usage.calls - start_calls,
        )
        return AgentRunResult(
            final_answer=final_answer,
            steps=step,
            tool_calls_count=tool_calls_count,
            skills_loaded=skills_loaded,
            subagents_spawned=subagents_spawned,
            doom_loop_triggers=doom_loop_triggers,
            compactions=self.context.stats.micro_compactions + self.context.stats.summary_compactions,
            tokens_saved=self.context.stats.estimated_tokens_saved,
            usage=run_usage,
            elapsed_sec=round(time.perf_counter() - start_time, 3),
            terminated_reason=terminated_reason,
            trace=trace,
        )
