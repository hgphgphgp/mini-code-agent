"""Top-level CodingAgentHarness assembler wiring Loop, Sandbox, Context, Skills, Sub-agents, and MCP."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

from mini_agent.config import AgentConfig
from mini_agent.context import ContextManager
from mini_agent.llm import LLMClient, OpenAICompatibleClient
from mini_agent.loop import AgentLoop, AgentRunResult, EventCallback
from mini_agent.mcp_bridge import MCPStdioClient
from mini_agent.sandbox import PermissionLevel, SandboxGuard
from mini_agent.skills import SkillRegistry
from mini_agent.subagent import SubAgentOrchestrator
from mini_agent.tools import ToolRegistry, register_builtin_tools

BASE_SYSTEM_PROMPT = """You are Mini-Code-Agent, a disciplined software engineering agent operating inside a sandboxed workspace.

## Core Execution Strategy (Plan -> Act -> Observe -> Verify)
1. Inspect before editing: locate relevant files with `glob_files` / `grep_search` and read them with `read_file`.
2. Make minimal, surgical changes using `edit_file` (or `write_file` for new files).
3. Always verify your changes by running tests or reproduction commands via `run_shell` before claiming completion.
4. Keep reasoning concise and evidence-driven; cite exact file paths and test outputs in your final summary.
"""

SUBAGENT_GUIDANCE = """
## Sub-agent Delegation
For multi-file investigation or independent verification, you may delegate read-only research to `spawn_subagent(role="explorer")`
or concurrent tasks to `spawn_subagents_parallel` so noisy search logs stay isolated from your main context window.
"""


class CodingAgentHarness:
    """Lifecycle manager that initializes all subsystems and executes tasks cleanly."""

    def __init__(
        self,
        config: AgentConfig,
        llm_factory: Callable[[], LLMClient] | None = None,
        on_event: EventCallback | None = None,
    ) -> None:
        self.config = config
        self.on_event = on_event

        self.llm_factory: Callable[[], LLMClient] = llm_factory or (
            lambda: OpenAICompatibleClient(
                api_key=config.api_key,
                base_url=config.base_url,
                model=config.model,
                temperature=config.temperature,
            )
        )
        self.llm = self.llm_factory()

        self.sandbox = SandboxGuard(
            workspace_dir=config.workspace_dir,
            auto_approve_safe=config.auto_approve_safe,
            non_interactive=config.non_interactive,
        )
        self.context = ContextManager(
            max_context_tokens=config.max_context_tokens,
            trigger_ratio=config.compact_trigger_ratio,
            keep_recent_messages=config.compact_keep_recent,
            tool_output_max_chars=config.tool_output_max_chars,
            enabled=config.enable_compaction,
        )
        self.tools = ToolRegistry(self.sandbox)
        register_builtin_tools(self.tools, shell_timeout_sec=config.shell_timeout_sec)

        self.skills = SkillRegistry(config.skills_dir if config.enable_skills else None)
        if config.enable_skills and self.skills.names():
            self.skills.register_tool(self.tools)

        self.mcp_client: MCPStdioClient | None = None
        self.mcp_tools_registered: list[str] = []
        if config.enable_mcp:
            self._attach_default_mcp()

        self.subagents: SubAgentOrchestrator | None = None
        if config.enable_subagents:
            self.subagents = SubAgentOrchestrator(
                llm_factory=self.llm_factory,
                parent_tools=self.tools,
            )
            self.subagents.register_tools(self.tools)

        self.system_prompt = self._build_system_prompt()
        self.loop = AgentLoop(
            llm=self.llm,
            tools=self.tools,
            context_manager=self.context,
            system_prompt=self.system_prompt,
            max_steps=config.max_steps,
            doom_loop_threshold=config.doom_loop_threshold,
            on_event=on_event,
        )

    def _attach_default_mcp(self) -> None:
        server_script = Path(__file__).resolve().parents[2] / "mcp_servers" / "git_inspector_server.py"
        cmd = self.config.mcp_server_command or [
            sys.executable,
            str(server_script),
            "--workspace",
            str(self.config.workspace_dir),
        ]
        if not self.config.mcp_server_command and not server_script.is_file():
            return
        client = MCPStdioClient(server_name="git", command=cmd, cwd=self.config.workspace_dir)
        client.start()
        self.mcp_client = client
        self.mcp_tools_registered = client.register_into(self.tools, permission=PermissionLevel.READ_ONLY)

    def _build_system_prompt(self) -> str:
        sections = [BASE_SYSTEM_PROMPT.strip()]
        if self.config.enable_skills and self.skills.names():
            sections.append(self.skills.render_metadata_prompt())
        if self.config.enable_subagents:
            sections.append(SUBAGENT_GUIDANCE.strip())
        if self.mcp_tools_registered:
            sections.append(
                "## Connected MCP Tools\n"
                + ", ".join(f"`{name}`" for name in self.mcp_tools_registered)
            )
        return "\n\n".join(sections)

    def run(self, task: str) -> AgentRunResult:
        return self.loop.run(task)

    def close(self) -> None:
        if self.mcp_client is not None:
            self.mcp_client.close()
            self.mcp_client = None

    def __enter__(self) -> CodingAgentHarness:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
