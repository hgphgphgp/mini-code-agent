"""Automated Eval & Ablation Runner for Mini-Code-Agent.

Supports running the 10-task benchmark suite across ablation profiles:
- `baseline`: pure Agent Loop without Skills, Sub-agents, Compaction, or MCP
- `skills_compact`: Agent Loop + Progressive Skills + Context Compaction
- `full_harness`: Full architecture (+ Sub-agent Orchestration + MCP)

Usage:
    # Verify all benchmark tasks & grading harness offline (zero API calls):
    python eval/runner.py --dry-run

    # Run a single profile against your configured LLM:
    python eval/runner.py --profile full_harness

    # Run full ablation comparison (baseline vs skills_compact vs full_harness):
    python eval/runner.py --ablation --limit 5
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from tabulate import tabulate

# Allow running directly via `python eval/runner.py` without editable install
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.tasks import EVAL_TASKS, EvalTask
from mini_agent.config import AgentConfig
from mini_agent.harness import CodingAgentHarness

PROFILES: dict[str, dict[str, bool]] = {
    "baseline": {
        "enable_skills": False,
        "enable_subagents": False,
        "enable_compaction": False,
        "enable_mcp": False,
    },
    "skills_compact": {
        "enable_skills": True,
        "enable_subagents": False,
        "enable_compaction": True,
        "enable_mcp": False,
    },
    "full_harness": {
        "enable_skills": True,
        "enable_subagents": True,
        "enable_compaction": True,
        "enable_mcp": True,
    },
}


@dataclass
class TaskEvalResult:
    task_id: str
    profile: str
    passed: bool
    expected_skill: str
    skills_loaded: list[str]
    skill_hit: bool
    steps: int
    tool_calls: int
    subagents_spawned: int
    compactions: int
    total_tokens: int
    elapsed_sec: float
    terminated_reason: str
    grading_output: str


def _materialize(workspace: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        target = workspace / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def _grade_workspace(workspace: Path, task: EvalTask, final_answer: str) -> tuple[bool, str]:
    if task.required_answer_groups:
        lowered = final_answer.lower()
        missing = [
            grp[0]
            for grp in task.required_answer_groups
            if not any(kw.lower() in lowered for kw in grp)
        ]
        if missing:
            return False, f"Missing expected review findings: {missing}"
        return True, "All required review findings detected."

    if task.grading_files:
        _materialize(workspace, task.grading_files)

    cmd = task.grading_command.replace("python ", f'"{sys.executable}" ', 1)
    proc = subprocess.run(cmd, shell=True, cwd=str(workspace), capture_output=True, text=True, timeout=30)
    output = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode == 0, output[-800:]


def run_dry_check(tasks: list[EvalTask]) -> int:
    """Validate task definitions: bug-fix tasks must fail initially; review tasks must have rubrics."""
    rows = []
    ok = True
    for task in tasks:
        with tempfile.TemporaryDirectory(prefix=f"eval_dry_{task.id}_") as tmp:
            ws = Path(tmp)
            _materialize(ws, task.workspace_files)
            if task.category == "bug-fix":
                passed, _ = _grade_workspace(ws, task, "")
                valid = not passed  # Buggy starter code MUST fail before agent runs
                status = "READY (fails as expected)" if valid else "INVALID (already passes!)"
            elif task.category == "add-tests":
                valid = len(task.grading_files) > 0
                status = "READY (meta-grader ready)" if valid else "INVALID"
            else:
                valid = len(task.required_answer_groups) >= 2
                status = f"READY ({len(task.required_answer_groups)} rubric checks)" if valid else "INVALID"
            ok = ok and valid
            rows.append([task.id, task.category, task.expected_skill, status])

    print(tabulate(rows, headers=["Task ID", "Category", "Expected Skill", "Dry-Run Status"], tablefmt="github"))
    return 0 if ok else 1


def evaluate_profile(profile: str, tasks: list[EvalTask], model: str = "", max_steps: int = 18) -> list[TaskEvalResult]:
    flags = PROFILES[profile]
    results: list[TaskEvalResult] = []
    for idx, task in enumerate(tasks, start=1):
        print(f"[{profile}] ({idx}/{len(tasks)}) Running {task.id} ...", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"eval_{profile}_{task.id}_") as tmp:
            ws = Path(tmp)
            _materialize(ws, task.workspace_files)
            cfg = AgentConfig(
                workspace_dir=ws,
                max_steps=max_steps,
                non_interactive=True,
                auto_approve_safe=True,
                **flags,
            )
            if model:
                cfg.model = model

            with CodingAgentHarness(cfg) as harness:
                run_res = harness.run(task.prompt)

            passed, grading_out = _grade_workspace(ws, task, run_res.final_answer)
            skill_hit = task.expected_skill in run_res.skills_loaded
            res = TaskEvalResult(
                task_id=task.id,
                profile=profile,
                passed=passed,
                expected_skill=task.expected_skill,
                skills_loaded=run_res.skills_loaded,
                skill_hit=skill_hit,
                steps=run_res.steps,
                tool_calls=run_res.tool_calls_count,
                subagents_spawned=run_res.subagents_spawned,
                compactions=run_res.compactions,
                total_tokens=run_res.usage.total_tokens,
                elapsed_sec=run_res.elapsed_sec,
                terminated_reason=run_res.terminated_reason,
                grading_output=grading_out,
            )
            results.append(res)
            print(
                f"    -> {'PASS' if passed else 'FAIL'} | steps={res.steps} | "
                f"tokens={res.total_tokens} | skills={res.skills_loaded} | {res.elapsed_sec}s"
            )
    return results


def render_summary_table(grouped: dict[str, list[TaskEvalResult]]) -> str:
    rows = []
    for profile, items in grouped.items():
        n = len(items) or 1
        pass_rate = sum(1 for r in items if r.passed) / n * 100
        skill_acc = sum(1 for r in items if r.skill_hit) / n * 100
        avg_steps = sum(r.steps for r in items) / n
        avg_tokens = sum(r.total_tokens for r in items) / n
        avg_time = sum(r.elapsed_sec for r in items) / n
        rows.append(
            [
                profile,
                f"{sum(1 for r in items if r.passed)}/{len(items)} ({pass_rate:.1f}%)",
                f"{skill_acc:.1f}%" if PROFILES[profile]["enable_skills"] else "N/A",
                f"{avg_steps:.1f}",
                f"{avg_tokens:.0f}",
                f"{avg_time:.1f}s",
            ]
        )
    return tabulate(
        rows,
        headers=["Profile", "Pass@1", "Skill Trigger Acc", "Avg Steps", "Avg Tokens", "Avg Latency"],
        tablefmt="github",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated Eval & Ablation Runner for Mini-Code-Agent.")
    parser.add_argument("--dry-run", action="store_true", help="Verify benchmark tasks offline without calling an LLM.")
    parser.add_argument("--profile", choices=list(PROFILES.keys()), default="full_harness")
    parser.add_argument("--ablation", action="store_true", help="Run all 3 profiles and output a comparison table.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of tasks (0 = all 10 tasks).")
    parser.add_argument("--model", default="", help="Override OPENAI_MODEL.")
    parser.add_argument("--max-steps", type=int, default=18)
    args = parser.parse_args()

    tasks = EVAL_TASKS[: args.limit] if args.limit > 0 else EVAL_TASKS
    if args.dry_run:
        sys.exit(run_dry_check(tasks))

    target_profiles = list(PROFILES.keys()) if args.ablation else [args.profile]
    grouped: dict[str, list[TaskEvalResult]] = {}
    for prof in target_profiles:
        grouped[prof] = evaluate_profile(prof, tasks, model=args.model, max_steps=args.max_steps)

    summary_md = render_summary_table(grouped)
    print("\n=== Benchmark Summary ===\n")
    print(summary_md)

    out_dir = REPO_ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_file = out_dir / f"eval_{'ablation' if args.ablation else args.profile}_{ts}.json"
    out_file.write_text(
        json.dumps(
            {
                "timestamp": ts,
                "summary_markdown": summary_md,
                "results": {k: [asdict(item) for item in v] for k, v in grouped.items()},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved detailed results to {out_file}")


if __name__ == "__main__":
    main()
