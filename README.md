# Mini-Code-Agent (`mini-code-agent`)

A clean, from-scratch (~1,000 LOC Python) **Coding Agent Harness** inspired by the core architecture of **Claude Code** and **OpenAI Codex CLI** — built without heavy black-box frameworks so every mechanism is transparent, testable, and measurable.

## Architecture Overview

```mermaid
flowchart TD
    User["User Task / Eval Harness"] --> Loop["Agent Loop (ReAct + Doom-Loop Guard)"]
    Loop <--> Context["Context Manager (Head/Tail Truncation + Micro & Summary Compaction)"]
    Loop <--> LLM["OpenAI-Compatible LLM Client (OpenAI / DeepSeek / Qwen)"]
    Loop --> Registry["Unified Tool Registry"]

    Registry --> Sandbox["Sandbox Guard (Workspace Path Jail + Risk Classifier + HITL)"]
    Sandbox --> Builtin["Built-in Tools (read / edit / write / glob / grep / shell)"]
    Registry --> Skills["Progressive Disclosure Skills (SKILL.md Metadata -> load_skill)"]
    Registry --> MCP["MCP JSON-RPC 2.0 stdio Client -> git_inspector_server.py"]
    Registry --> SubOrch["Sub-Agent Orchestrator (Parallel / Serial + Context Isolation)"]

    SubOrch --> Explorer["Explorer Sub-Agent (Read-Only Tools, Clean Context)"]
    SubOrch --> Verifier["Verifier Sub-Agent (Read + Test Runner, Clean Context)"]
```

## Core Harness Capabilities

1. **Agent Loop & Doom-Loop Guard (`src/mini_agent/loop.py`)**
   - Implements a structured Plan -> Act -> Observe -> Verify execution loop with full step telemetry.
   - Hashes `(tool_name, normalized_args)` over a sliding window; injects a reflection warning on repeated identical tool calls and safely aborts persistent loops.
2. **3-Layer Context & Memory Management (`src/mini_agent/context.py`)**
   - **Layer 1 (Head+Tail Truncation)**: Keeps 60% head + 40% tail on huge tool outputs so both command headers and bottom Python tracebacks survive.
   - **Layer 2 (Micro-Compaction)**: Replaces stale historical tool outputs with compact stubs while preserving `assistant.tool_calls` <-> `tool.tool_call_id` atomic pairing.
   - **Layer 3 (Summary Compaction)**: Compresses older turns into a structured `<conversation_summary>` block once estimated tokens pass 75% of budget.
3. **Permission Model & Workspace Sandbox (`src/mini_agent/sandbox.py`)**
   - Strict workspace path jail blocking `../` traversal and symlink escape.
   - Dynamic shell risk classifier (`BLOCKED` / `EXECUTE_DANGEROUS` / `EXECUTE_SAFE`) with pluggable Human-in-the-Loop approval callback and full audit log.
4. **Progressive Disclosure Skill System (`src/mini_agent/skills.py`, `skills/*/SKILL.md`)**
   - Stage 1 injects only lightweight YAML frontmatter (`name`, `description`, `triggers`) into the System Prompt to avoid prompt bloat.
   - Stage 2 loads the full SOP via `load_skill(name)` on demand (`bug-fix`, `add-tests`, `code-review`).
5. **Sub-Agent Orchestration (`src/mini_agent/subagent.py`)**
   - Supports both single (`spawn_subagent`) and concurrent (`spawn_subagents_parallel` via `ThreadPoolExecutor`) delegation.
   - **Context Isolation**: Each child runs an independent `AgentLoop` so noisy search logs never pollute the parent context.
   - **Least-Privilege Roles & Fallback**: `explorer` (read-only), `verifier` (read + shell), no recursive spawning, bounded steps/timeout, structured JSON fallback on errors.
6. **Native MCP JSON-RPC 2.0 stdio Bridge (`src/mini_agent/mcp_bridge.py`, `mcp_servers/git_inspector_server.py`)**
   - Speaks standard Model Context Protocol over stdio (`initialize` -> `notifications/initialized` -> `tools/list` -> `tools/call`) and dynamically mounts discovered MCP tools into `ToolRegistry`.
7. **Automated Eval & Ablation Suite (`eval/tasks.py`, `eval/runner.py`)**
   - 10 self-contained Python coding, unit-test authoring, and security code-review benchmarks with objective `unittest` / rubric graders.
   - Built-in ablation profiles (`baseline` vs. `skills_compact` vs. `full_harness`) tracking **Pass@1**, **Skill Trigger Accuracy**, **Avg Steps**, **Avg Tokens**, and **Latency**.

## Quickstart

### 1. Run Offline Unit & Integration Tests (Zero API Cost)
```bash
python tests/test_harness.py
python eval/runner.py --dry-run
```

### 2. Run Offline Demo (Live MCP + Progressive Skill + Sandbox)
```bash
# PowerShell:
$env:PYTHONPATH="src"; python -m mini_agent.cli --mock --workspace .

# Linux / macOS:
PYTHONPATH=src python -m mini_agent.cli --mock --workspace .
```

### 3. Configure Live LLM API & Run Tasks
Copy `.env.example` to `.env` and fill in any OpenAI-compatible credentials (OpenAI / DeepSeek / Qwen):
```bash
cp .env.example .env
# Edit .env with your OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL
```

Run an interactive session or single-shot task:
```bash
# PowerShell:
$env:PYTHONPATH="src"; python -m mini_agent.cli --workspace /path/to/repo --task "Fix failing unit tests"
```

### 4. Run Automated Ablation Benchmark
```bash
# Run full_harness on all 10 tasks:
python eval/runner.py --profile full_harness

# Run 3-way ablation study (baseline vs skills_compact vs full_harness):
python eval/runner.py --ablation
```

## Benchmark Results (Template — Fill With Your Real Run Output)

| Profile | Pass@1 | Skill Trigger Acc | Avg Steps | Avg Tokens | Avg Latency |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `baseline` | _Run `eval/runner.py --ablation`_ | N/A | - | - | - |
| `skills_compact` | _Run `eval/runner.py --ablation`_ | - | - | - | - |
| `full_harness` | _Run `eval/runner.py --ablation`_ | - | - | - | - |

## Project Structure

```text
mini-code-agent/
├── src/mini_agent/
│   ├── config.py        # Configuration, budgets, ablation flags
│   ├── sandbox.py       # Path jail, shell risk classifier, HITL approval & audit log
│   ├── context.py       # Head/tail truncation, micro-compaction, summary compaction
│   ├── llm.py           # OpenAI-compatible client + ScriptedMockClient
│   ├── tools.py         # ToolRegistry + built-in file/search/edit/shell tools
│   ├── skills.py        # Progressive Disclosure SKILL.md registry
│   ├── subagent.py      # Serial/parallel Sub-agent orchestrator with isolation
│   ├── mcp_bridge.py    # Pure-Python MCP JSON-RPC 2.0 stdio client
│   ├── loop.py          # Core ReAct Agent Loop + Doom-Loop Guard
│   ├── harness.py       # Top-level harness assembler
│   └── cli.py           # CLI entry point (--mock and live modes)
├── mcp_servers/
│   └── git_inspector_server.py  # Standalone MCP stdio server
├── skills/
│   ├── bug-fix/SKILL.md
│   ├── add-tests/SKILL.md
│   └── code-review/SKILL.md
├── eval/
│   ├── tasks.py         # 10 benchmark tasks with hidden graders / rubrics
│   └── runner.py        # Automated eval & 3-way ablation runner
└── tests/
    └── test_harness.py  # Unit & integration tests (including live MCP stdio test)
```
