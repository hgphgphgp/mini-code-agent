"""Standalone Model Context Protocol (MCP) stdio server for Git & Repository inspection.

Speaks standard MCP JSON-RPC 2.0 over stdin/stdout:
- initialize
- notifications/initialized
- tools/list
- tools/call (git_status, git_diff, repo_stats)

Usage:
    python mcp_servers/git_inspector_server.py --workspace /path/to/repo
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

IGNORED_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache"}


TOOLS_METADATA: list[dict[str, Any]] = [
    {
        "name": "git_status",
        "description": "Return short git status for the workspace repository.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "git_diff",
        "description": "Return unstaged git diff (optionally scoped to a relative file path).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Optional relative file path."},
            },
        },
    },
    {
        "name": "repo_stats",
        "description": "Count Python files, total lines of code, and list top-level workspace entries.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _run_git(workspace: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(workspace),
        capture_output=True,
        text=True,
        timeout=10,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        return f"git exited with {proc.returncode}: {err}"
    return proc.stdout.strip() or "(clean / no diff)"


def _repo_stats(workspace: Path) -> str:
    py_files = 0
    total_lines = 0
    top_entries = sorted(p.name for p in workspace.iterdir() if p.name not in IGNORED_DIRS)
    for dirpath, dirnames, filenames in os.walk(workspace):
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS]
        for fname in filenames:
            if fname.endswith(".py"):
                py_files += 1
                try:
                    total_lines += len((Path(dirpath) / fname).read_text(encoding="utf-8", errors="ignore").splitlines())
                except OSError:
                    pass
    return json.dumps(
        {
            "workspace": str(workspace),
            "python_files": py_files,
            "python_lines": total_lines,
            "top_level_entries": top_entries[:30],
        },
        ensure_ascii=False,
        indent=2,
    )


def handle_tool_call(workspace: Path, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
    if name == "git_status":
        return _run_git(workspace, ["status", "--short"]), False
    if name == "git_diff":
        rel_path = arguments.get("path")
        args = ["diff", "--", str(rel_path)] if rel_path else ["diff"]
        return _run_git(workspace, args), False
    if name == "repo_stats":
        return _repo_stats(workspace), False
    return f"Unknown tool: {name}", True


def serve_stdio(workspace: Path) -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue

        method = req.get("method", "")
        req_id = req.get("id")
        params = req.get("params") or {}

        # Notifications have no id and expect no reply
        if req_id is None:
            continue

        if method == "initialize":
            result = {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "git-inspector-mcp", "version": "0.1.0"},
            }
            resp = {"jsonrpc": "2.0", "id": req_id, "result": result}
        elif method == "tools/list":
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_METADATA}}
        elif method == "tools/call":
            tool_name = str(params.get("name", ""))
            tool_args = params.get("arguments") or {}
            text, is_error = handle_tool_call(workspace, tool_name, tool_args)
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": text}],
                    "isError": is_error,
                },
            }
        else:
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }

        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="MCP stdio server for Git & Repo inspection.")
    parser.add_argument("--workspace", default=".", help="Workspace directory to inspect.")
    args = parser.parse_args()
    serve_stdio(Path(args.workspace).resolve())


if __name__ == "__main__":
    main()
