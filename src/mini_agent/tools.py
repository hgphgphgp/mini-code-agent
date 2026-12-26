"""Tool Registry and built-in coding tools (file I/O, search, diff edit, sandboxed shell)."""

from __future__ import annotations

import difflib
import fnmatch
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from mini_agent.sandbox import PermissionLevel, SandboxGuard, SandboxViolationError

IGNORED_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache", ".mypy_cache"}


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., str]
    permission: PermissionLevel = PermissionLevel.READ_ONLY
    source: str = "builtin"  # builtin | skill | subagent | mcp

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Central registry converting Python handlers and external MCP tools into OpenAI tool schemas."""

    def __init__(self, sandbox: SandboxGuard) -> None:
        self.sandbox = sandbox
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def openai_schemas(self, allowed_names: set[str] | None = None) -> list[dict[str, Any]]:
        specs = [
            spec
            for name, spec in self._tools.items()
            if allowed_names is None or name in allowed_names
        ]
        return [s.to_openai_schema() for s in specs]

    def read_only_subset(self) -> ToolRegistry:
        """Create a least-privilege registry view containing only READ_ONLY tools (for sub-agents)."""
        sub = ToolRegistry(self.sandbox)
        for spec in self._tools.values():
            if spec.permission == PermissionLevel.READ_ONLY and spec.source != "subagent":
                sub.register(spec)
        return sub

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        spec = self._tools.get(name)
        if spec is None:
            return f"Error: unknown tool '{name}'. Available tools: {', '.join(self._tools)}"
        if "_parse_error" in arguments:
            return f"Error: malformed JSON arguments for tool '{name}': {arguments['_parse_error']}"

        # Determine effective permission level (run_shell classifies dynamically per command)
        level = spec.permission
        summary = f"{name}({arguments})"
        if name == "run_shell":
            cmd = str(arguments.get("command", ""))
            level, reason = self.sandbox.classify_shell_command(cmd)
            summary = f"{cmd} [{reason}]"

        allowed, reason = self.sandbox.authorize(name, level, summary)
        if not allowed:
            return f"Permission denied for '{name}': {reason}"

        try:
            return str(spec.handler(**arguments))
        except SandboxViolationError as exc:
            return f"Sandbox violation: {exc}"
        except TypeError as exc:
            return f"Invalid arguments for '{name}': {exc}"
        except Exception as exc:
            return f"Tool '{name}' failed with {type(exc).__name__}: {exc}"


def register_builtin_tools(registry: ToolRegistry, shell_timeout_sec: int = 20) -> None:
    """Register the core file, search, edit, and shell tools."""
    sandbox = registry.sandbox

    def read_file(path: str, start_line: int = 1, end_line: int = 200) -> str:
        target = sandbox.resolve_path(path)
        if not target.is_file():
            return f"Error: file not found: {path}"
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        start = max(1, int(start_line))
        end = min(total, max(start, int(end_line)))
        numbered = [f"{i:4d} | {lines[i - 1]}" for i in range(start, end + 1)]
        header = f"File: {path} (lines {start}-{end} of {total})"
        return header + "\n" + "\n".join(numbered)

    def write_file(path: str, content: str) -> str:
        target = sandbox.resolve_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars ({len(content.splitlines())} lines) to {path}."

    def edit_file(path: str, old_text: str, new_text: str) -> str:
        target = sandbox.resolve_path(path)
        if not target.is_file():
            return f"Error: file not found: {path}"
        original = target.read_text(encoding="utf-8")
        count = original.count(old_text)
        if count == 0:
            return (
                f"Error: old_text not found in {path}. "
                "Re-read the file with read_file and match exact indentation and lines."
            )
        if count > 1:
            return (
                f"Error: old_text matched {count} times in {path}. "
                "Include more surrounding lines so the match is unique."
            )
        updated = original.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        diff = "".join(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
                n=2,
            )
        )
        return f"Edited {path} successfully.\n{diff}"

    def glob_files(pattern: str = "**/*") -> str:
        matches: list[str] = []
        root = sandbox.workspace_dir
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
            for fname in sorted(filenames):
                full = Path(dirpath) / fname
                rel = full.relative_to(root).as_posix()
                if fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(fname, pattern):
                    matches.append(rel)
                if len(matches) >= 200:
                    break
            if len(matches) >= 200:
                break
        if not matches:
            return f"No files matched pattern '{pattern}'."
        return "\n".join(matches)

    def grep_search(pattern: str, path: str = ".", file_glob: str = "*") -> str:
        base = sandbox.resolve_path(path)
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return f"Error: invalid regex '{pattern}': {exc}"

        hits: list[str] = []
        files: list[Path] = []
        if base.is_file():
            files = [base]
        else:
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
                for fname in sorted(filenames):
                    if fnmatch.fnmatch(fname, file_glob):
                        files.append(Path(dirpath) / fname)

        for fpath in files:
            try:
                text = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = fpath.relative_to(sandbox.workspace_dir).as_posix()
            for lineno, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    hits.append(f"{rel}:{lineno}: {line.strip()[:200]}")
                    if len(hits) >= 80:
                        hits.append("... [capped at 80 matches]")
                        return "\n".join(hits)
        return "\n".join(hits) if hits else f"No matches for /{pattern}/ in '{path}'."

    def run_shell(command: str) -> str:
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=str(sandbox.workspace_dir),
                capture_output=True,
                text=True,
                timeout=shell_timeout_sec,
            )
            combined = ""
            if proc.stdout:
                combined += proc.stdout
            if proc.stderr:
                combined += ("\n[stderr]\n" if combined else "[stderr]\n") + proc.stderr
            combined = combined.strip() or "(no output)"
            return f"exit_code={proc.returncode}\n{combined}"
        except subprocess.TimeoutExpired:
            return f"Error: command timed out after {shell_timeout_sec}s: {command}"

    registry.register(
        ToolSpec(
            name="read_file",
            description="Read a line range of a file inside the workspace with line numbers.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the file."},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 200},
                },
                "required": ["path"],
            },
            handler=read_file,
            permission=PermissionLevel.READ_ONLY,
        )
    )
    registry.register(
        ToolSpec(
            name="edit_file",
            description="Replace a unique exact substring in an existing file and return a unified diff.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the file."},
                    "old_text": {"type": "string", "description": "Exact existing text to replace."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_text", "new_text"],
            },
            handler=edit_file,
            permission=PermissionLevel.WRITE,
        )
    )
    registry.register(
        ToolSpec(
            name="write_file",
            description="Create a new file or overwrite an existing file inside the workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the file."},
                    "content": {"type": "string", "description": "Full content to write."},
                },
                "required": ["path", "content"],
            },
            handler=write_file,
            permission=PermissionLevel.WRITE,
        )
    )
    registry.register(
        ToolSpec(
            name="glob_files",
            description="List files in the workspace matching a glob pattern (e.g. '*.py', 'src/**/*.py').",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "default": "**/*"},
                },
            },
            handler=glob_files,
            permission=PermissionLevel.READ_ONLY,
        )
    )
    registry.register(
        ToolSpec(
            name="grep_search",
            description="Search workspace files using a Python regular expression.",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to search."},
                    "path": {"type": "string", "default": "."},
                    "file_glob": {"type": "string", "default": "*"},
                },
                "required": ["pattern"],
            },
            handler=grep_search,
            permission=PermissionLevel.READ_ONLY,
        )
    )
    registry.register(
        ToolSpec(
            name="run_shell",
            description="Run a shell command inside the workspace (e.g. pytest, python -m unittest, git diff).",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                },
                "required": ["command"],
            },
            handler=run_shell,
            permission=PermissionLevel.EXECUTE_SAFE,
        )
    )
