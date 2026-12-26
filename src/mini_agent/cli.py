"""Interactive and single-shot CLI for Mini-Code-Agent."""

from __future__ import annotations

import argparse
from pathlib import Path

from colorama import Fore, Style, init as colorama_init

from mini_agent.config import AgentConfig
from mini_agent.harness import CodingAgentHarness
from mini_agent.llm import LLMResponse, ScriptedMockClient, ToolCall
from mini_agent.loop import TraceEvent


def _print_event(event: TraceEvent) -> None:
    colors = {
        "thought": Fore.CYAN,
        "tool_call": Fore.YELLOW,
        "tool_result": Fore.GREEN,
        "compaction": Fore.MAGENTA,
        "warning": Fore.RED,
        "final": Fore.WHITE,
    }
    color = colors.get(event.kind, Fore.WHITE)
    print(f"{color}[step {event.step:02d} | {event.kind:11s}]{Style.RESET_ALL} {event.summary}")


def _build_mock_demo_client() -> ScriptedMockClient:
    """Offline mock trajectory demonstrating Skill loading, MCP call, file read, and completion."""
    return ScriptedMockClient(
        [
            LLMResponse(
                content="Let me inspect repository statistics via MCP and load the code-review skill.",
                tool_calls=[
                    ToolCall(id="c1", name="load_skill", arguments={"name": "code-review"}),
                    ToolCall(id="c2", name="mcp_git_repo_stats", arguments={}),
                ],
                prompt_tokens=320,
                completion_tokens=45,
            ),
            LLMResponse(
                content="Let me list the workspace files.",
                tool_calls=[ToolCall(id="c3", name="glob_files", arguments={"pattern": "*.py"})],
                prompt_tokens=620,
                completion_tokens=25,
            ),
            LLMResponse(
                content=(
                    "Offline demo completed!\n"
                    "- Loaded progressive skill `code-review` on demand\n"
                    "- Queried live local MCP stdio server (`mcp_git_repo_stats`)\n"
                    "- Listed workspace Python files inside the sandbox\n"
                    "Set OPENAI_API_KEY in .env to run with a real LLM."
                ),
                prompt_tokens=780,
                completion_tokens=60,
            ),
        ]
    )


def main() -> None:
    colorama_init(autoreset=True)
    parser = argparse.ArgumentParser(description="Mini-Code-Agent: Lightweight Coding Agent Harness")
    parser.add_argument("--workspace", default=".", help="Target workspace directory.")
    parser.add_argument("--task", default="", help="Single-shot task prompt. Omit for interactive REPL.")
    parser.add_argument("--model", default="", help="Override OPENAI_MODEL.")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--no-skills", action="store_true")
    parser.add_argument("--no-subagents", action="store_true")
    parser.add_argument("--no-compaction", action="store_true")
    parser.add_argument("--no-mcp", action="store_true")
    parser.add_argument("--mock", action="store_true", help="Run an offline scripted demo without calling a live API.")
    args = parser.parse_args()

    config = AgentConfig(
        workspace_dir=Path(args.workspace),
        max_steps=args.max_steps,
        enable_skills=not args.no_skills,
        enable_subagents=not args.no_subagents,
        enable_compaction=not args.no_compaction,
        enable_mcp=not args.no_mcp,
    )
    if args.model:
        config.model = args.model

    llm_factory = _build_mock_demo_client if args.mock else None

    with CodingAgentHarness(config=config, llm_factory=llm_factory, on_event=_print_event) as harness:
        print(
            f"{Fore.CYAN}Mini-Code-Agent ready{Style.RESET_ALL} | "
            f"workspace={config.workspace_dir} | model={'mock' if args.mock else config.model} | "
            f"tools={len(harness.tools.names())} | skills={harness.skills.names()} | mcp={harness.mcp_tools_registered}"
        )

        if args.task or args.mock:
            prompt = args.task or "Inspect this repository and summarize its structure."
            result = harness.run(prompt)
            print(f"\n{Fore.GREEN}=== Final Answer ({result.terminated_reason}) ==={Style.RESET_ALL}\n{result.final_answer}")
            print(
                f"\n[Metrics] steps={result.steps} | tool_calls={result.tool_calls_count} | "
                f"skills={result.skills_loaded} | subagents={result.subagents_spawned} | "
                f"tokens={result.usage.total_tokens} | elapsed={result.elapsed_sec}s"
            )
            return

        print("Type a coding task (or 'exit' to quit):")
        while True:
            try:
                user_input = input(f"\n{Fore.YELLOW}you> {Style.RESET_ALL}").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_input or user_input.lower() in ("exit", "quit"):
                break
            result = harness.run(user_input)
            print(f"\n{Fore.GREEN}agent> {Style.RESET_ALL}{result.final_answer}")
            print(
                f"{Style.DIM}[steps={result.steps} tools={result.tool_calls_count} "
                f"tokens={result.usage.total_tokens} elapsed={result.elapsed_sec}s]{Style.RESET_ALL}"
            )


if __name__ == "__main__":
    main()
