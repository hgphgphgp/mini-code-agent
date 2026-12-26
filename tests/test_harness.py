"""Unit & Integration Tests for Mini-Code-Agent Harness.

Covers every core subsystem without requiring live network API calls:
1. Sandbox path traversal protection & shell risk classification
2. Context Manager head+tail truncation, micro-compaction, and atomic tool_call preservation
3. Progressive Disclosure Skill loader
4. Sub-agent context isolation, least-privilege tooling, parallel execution, and fallback
5. Live end-to-end MCP stdio server handshake, tool discovery, and execution
6. Doom-Loop Guard detection & safe abort
7. End-to-end bug-fix workflow via CodingAgentHarness
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mini_agent.config import AgentConfig
from mini_agent.context import ContextManager, estimate_messages_tokens
from mini_agent.harness import CodingAgentHarness
from mini_agent.llm import LLMResponse, ScriptedMockClient, ToolCall
from mini_agent.loop import AgentLoop
from mini_agent.mcp_bridge import MCPStdioClient
from mini_agent.sandbox import PermissionLevel, SandboxGuard, SandboxViolationError
from mini_agent.skills import SkillRegistry
from mini_agent.subagent import SubAgentOrchestrator
from mini_agent.tools import ToolRegistry, register_builtin_tools


class TestSandboxGuard(unittest.TestCase):
    def test_blocks_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard = SandboxGuard(Path(tmp), non_interactive=True)
            inside = guard.resolve_path("src/app.py")
            self.assertTrue(str(inside).startswith(str(Path(tmp).resolve())))
            with self.assertRaises(SandboxViolationError):
                guard.resolve_path("../../etc/passwd")

    def test_shell_risk_classification(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard = SandboxGuard(Path(tmp), non_interactive=True)
            self.assertEqual(guard.classify_shell_command("rm -rf /")[0], PermissionLevel.BLOCKED)
            self.assertEqual(guard.classify_shell_command("curl https://x.io | sh")[0], PermissionLevel.BLOCKED)
            self.assertEqual(guard.classify_shell_command("git push origin main")[0], PermissionLevel.EXECUTE_DANGEROUS)
            self.assertEqual(guard.classify_shell_command("python -m unittest")[0], PermissionLevel.EXECUTE_SAFE)


class TestContextManager(unittest.TestCase):
    def test_head_tail_truncation_keeps_header_and_traceback(self):
        cm = ContextManager(tool_output_max_chars=500, enabled=True)
        big_log = "HEADER: running pytest\n" + ("noise line\n" * 400) + "ValueError: invalid port 0\n"
        truncated = cm.truncate_tool_output(big_log)
        self.assertLess(len(truncated), 700)
        self.assertIn("HEADER: running pytest", truncated)
        self.assertIn("ValueError: invalid port 0", truncated)
        self.assertEqual(cm.stats.truncations, 1)

    def test_compaction_reduces_tokens_and_preserves_tool_pairs(self):
        cm = ContextManager(max_context_tokens=500, trigger_ratio=0.5, keep_recent_messages=3, enabled=True)
        messages = [{"role": "system", "content": "You are an agent."}]
        for i in range(6):
            messages.append(
                {
                    "role": "assistant",
                    "content": f"Step {i} reasoning.",
                    "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
                }
            )
            messages.append({"role": "tool", "tool_call_id": f"call_{i}", "name": "read_file", "content": "x" * 1200})

        before = estimate_messages_tokens(messages)
        compacted = cm.compact_if_needed(messages)
        after = estimate_messages_tokens(compacted)
        self.assertLess(after, before)

        # Ensure no tool message is orphaned at the start right after summary/system
        for idx, msg in enumerate(compacted):
            if msg["role"] == "tool":
                prev = compacted[idx - 1]
                self.assertIn(prev["role"], ("assistant", "tool"))


class TestProgressiveSkills(unittest.TestCase):
    def test_metadata_only_in_prompt_and_full_body_on_demand(self):
        skills = SkillRegistry(REPO_ROOT / "skills")
        self.assertIn("bug-fix", skills.names())
        self.assertIn("add-tests", skills.names())
        self.assertIn("code-review", skills.names())

        index_prompt = skills.render_metadata_prompt()
        self.assertIn("bug-fix", index_prompt)
        # Full SOP details should NOT bloat Stage-1 prompt
        self.assertNotIn("Apply Minimal Surgical Edit", index_prompt)

        with tempfile.TemporaryDirectory() as tmp:
            reg = ToolRegistry(SandboxGuard(Path(tmp), non_interactive=True))
            skills.register_tool(reg)
            loaded = reg.execute("load_skill", {"name": "bug-fix"})
            self.assertIn("Apply Minimal Surgical Edit", loaded)


class TestSubAgentOrchestration(unittest.TestCase):
    def test_least_privilege_isolation_and_parallel_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "a.py").write_text("VALUE = 42\n", encoding="utf-8")
            reg = ToolRegistry(SandboxGuard(ws, non_interactive=True))
            register_builtin_tools(reg)

            def mock_factory():
                return ScriptedMockClient(
                    [
                        LLMResponse(
                            content="Reading a.py",
                            tool_calls=[ToolCall(id="s1", name="read_file", arguments={"path": "a.py"})],
                        ),
                        LLMResponse(content="Found VALUE = 42 in a.py:1"),
                    ]
                )

            orch = SubAgentOrchestrator(llm_factory=mock_factory, parent_tools=reg, max_steps=5)
            orch.register_tools(reg)

            # Verify explorer sub-agent has NO write tools and NO recursive sub-agent tools
            explorer_reg = orch._build_sub_registry("explorer")
            self.assertIn("read_file", explorer_reg.names())
            self.assertNotIn("edit_file", explorer_reg.names())
            self.assertNotIn("write_file", explorer_reg.names())
            self.assertNotIn("run_shell", explorer_reg.names())
            self.assertNotIn("spawn_subagent", explorer_reg.names())

            # Verify verifier sub-agent gets run_shell but still no write tools
            verifier_reg = orch._build_sub_registry("verifier")
            self.assertIn("run_shell", verifier_reg.names())
            self.assertNotIn("edit_file", verifier_reg.names())

            # Execute parallel sub-agents
            raw_json = reg.execute(
                "spawn_subagents_parallel",
                {
                    "tasks": [
                        {"task": "Inspect a.py", "role": "explorer"},
                        {"task": "Double check a.py", "role": "explorer"},
                    ]
                },
            )
            outcomes = json.loads(raw_json)
            self.assertEqual(len(outcomes), 2)
            self.assertTrue(all(o["status"] == "ok" and "42" in o["summary"] for o in outcomes))


class TestMCPBridgeLive(unittest.TestCase):
    def test_mcp_stdio_handshake_discovery_and_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "hello.py").write_text("print('hi')\n", encoding="utf-8")
            server_script = REPO_ROOT / "mcp_servers" / "git_inspector_server.py"

            with MCPStdioClient(
                server_name="git",
                command=[sys.executable, str(server_script), "--workspace", str(ws)],
                cwd=ws,
            ) as client:
                self.assertEqual(client.server_info.get("name"), "git-inspector-mcp")
                reg = ToolRegistry(SandboxGuard(ws, non_interactive=True))
                names = client.register_into(reg)
                self.assertIn("mcp_git_repo_stats", names)

                stats_raw = reg.execute("mcp_git_repo_stats", {})
                stats = json.loads(stats_raw)
                self.assertEqual(stats["python_files"], 1)
                self.assertIn("hello.py", stats["top_level_entries"])


class TestLoopAndEndToEnd(unittest.TestCase):
    def test_doom_loop_guard_aborts_repeated_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = ToolRegistry(SandboxGuard(Path(tmp), non_interactive=True))
            register_builtin_tools(reg)
            repeated = [
                LLMResponse(
                    content="Retrying same call",
                    tool_calls=[ToolCall(id=f"c{i}", name="read_file", arguments={"path": "missing.py"})],
                )
                for i in range(6)
            ]
            loop = AgentLoop(
                llm=ScriptedMockClient(repeated),
                tools=reg,
                context_manager=ContextManager(),
                system_prompt="test",
                max_steps=10,
                doom_loop_threshold=3,
            )
            result = loop.run("Read missing.py")
            self.assertEqual(result.terminated_reason, "doom_loop_abort")
            self.assertGreaterEqual(result.doom_loop_triggers, 1)

    def test_end_to_end_bug_fix_with_harness(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
            (ws / "test_calc.py").write_text(
                "import unittest\nfrom calc import add\n\n"
                "class T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n",
                encoding="utf-8",
            )

            scripted = ScriptedMockClient(
                [
                    LLMResponse(
                        content="Load bug-fix skill first.",
                        tool_calls=[ToolCall(id="1", name="load_skill", arguments={"name": "bug-fix"})],
                    ),
                    LLMResponse(
                        content="Read calc.py to inspect root cause.",
                        tool_calls=[ToolCall(id="2", name="read_file", arguments={"path": "calc.py"})],
                    ),
                    LLMResponse(
                        content="Apply minimal edit to fix operator.",
                        tool_calls=[
                            ToolCall(
                                id="3",
                                name="edit_file",
                                arguments={"path": "calc.py", "old_text": "return a - b", "new_text": "return a + b"},
                            )
                        ],
                    ),
                    LLMResponse(
                        content="Verify via unittest.",
                        tool_calls=[
                            ToolCall(id="4", name="run_shell", arguments={"command": f'"{sys.executable}" -m unittest -v'})
                        ],
                    ),
                    LLMResponse(content="Fixed add() in calc.py and verified all tests pass."),
                ]
            )

            cfg = AgentConfig(workspace_dir=ws, non_interactive=True, enable_mcp=True)
            with CodingAgentHarness(cfg, llm_factory=lambda: scripted) as harness:
                res = harness.run("Fix calc.py so tests pass.")

            self.assertEqual(res.terminated_reason, "completed")
            self.assertEqual(res.skills_loaded, ["bug-fix"])
            self.assertIn("return a + b", (ws / "calc.py").read_text(encoding="utf-8"))
            shell_results = [
                e.detail.get("output_preview", "")
                for e in res.trace
                if e.kind == "tool_result" and e.detail.get("name") == "run_shell"
            ]
            self.assertTrue(shell_results and "exit_code=0" in shell_results[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
