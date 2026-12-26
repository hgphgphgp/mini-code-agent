"""Permission model and workspace sandbox guard.

Inspired by Claude Code / Codex CLI security boundaries:
1. Workspace path jail: prevents directory traversal (e.g. ../../etc/passwd) and symlink escape.
2. Command risk classification: hard-blocks destructive shell commands, prompts for risky ones,
   and auto-approves safe read/test commands when configured.
3. Audit trail: records every permission decision for observability and debugging.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable


class PermissionLevel(str, Enum):
    READ_ONLY = "read_only"
    WRITE = "write"
    EXECUTE_SAFE = "execute_safe"
    EXECUTE_DANGEROUS = "execute_dangerous"
    BLOCKED = "blocked"


# Patterns that are unconditionally blocked in the sandbox
HARD_BLOCK_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f?\s+(/|~|\.\.|C:\\)", re.IGNORECASE), "recursive delete outside workspace"),
    (re.compile(r"\b(del|erase)\s+/[sqf]+", re.IGNORECASE), "forced bulk delete"),
    (re.compile(r"\b(mkfs|format|shutdown|reboot|halt|poweroff)\b", re.IGNORECASE), "system-level destructive command"),
    (re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;", re.IGNORECASE), "fork bomb detected"),
    (re.compile(r"\b(curl|wget)\b.*\|\s*(sh|bash|powershell|pwsh)\b", re.IGNORECASE), "remote code execution pipe"),
    (re.compile(r"\bdd\s+if=", re.IGNORECASE), "raw disk write"),
]

# Patterns that require explicit human approval
DANGEROUS_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(rm|rmdir|unlink|remove-item)\b", re.IGNORECASE), "file deletion"),
    (re.compile(r"\bgit\s+(push|reset\s+--hard|clean\s+-f|checkout\s+--\s+\.)", re.IGNORECASE), "destructive or remote git operation"),
    (re.compile(r"\b(pip|uv|npm|pnpm|apt|brew|choco)\s+(install|uninstall|remove)\b", re.IGNORECASE), "package modification"),
    (re.compile(r"\b(chmod|chown|sudo|su|runas|icacls)\b", re.IGNORECASE), "privilege or permission change"),
    (re.compile(r"\b(curl|wget|invoke-webrequest|ssh|scp)\b", re.IGNORECASE), "network access"),
]

# Read-only / local test commands safe for auto-approval
SAFE_PREFIXES: tuple[str, ...] = (
    "python ",
    "python3 ",
    "pytest",
    "unittest",
    "git status",
    "git diff",
    "git log",
    "git show",
    "ls",
    "dir",
    "pwd",
    "echo ",
    "cat ",
    "head ",
    "tail ",
    "find ",
    "rg ",
    "grep ",
    "findstr ",
    "type ",
)


@dataclass
class AuditEvent:
    timestamp: float
    tool_name: str
    level: str
    summary: str
    allowed: bool
    reason: str


ApprovalCallback = Callable[[str, PermissionLevel, str], bool]


class SandboxViolationError(PermissionError):
    """Raised when an action attempts to break out of the sandbox."""


@dataclass
class SandboxGuard:
    """Enforces workspace isolation and tiered tool permissions."""

    workspace_dir: Path
    auto_approve_safe: bool = True
    non_interactive: bool = False
    approval_fn: ApprovalCallback | None = None
    audit_log: list[AuditEvent] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.workspace_dir = Path(self.workspace_dir).resolve()

    def resolve_path(self, user_path: str) -> Path:
        """Resolve a path and guarantee it stays within workspace_dir."""
        raw = Path(user_path)
        candidate = (raw if raw.is_absolute() else self.workspace_dir / raw).resolve()
        try:
            candidate.relative_to(self.workspace_dir)
        except ValueError as exc:
            self._record("path_guard", PermissionLevel.BLOCKED, user_path, False, "path escapes workspace")
            raise SandboxViolationError(
                f"Access denied: '{user_path}' resolves outside workspace '{self.workspace_dir}'."
            ) from exc
        return candidate

    def classify_shell_command(self, command: str) -> tuple[PermissionLevel, str]:
        """Classify a shell command into BLOCKED, EXECUTE_DANGEROUS, or EXECUTE_SAFE."""
        stripped = command.strip()
        if not stripped:
            return PermissionLevel.BLOCKED, "empty command"

        for pattern, reason in HARD_BLOCK_PATTERNS:
            if pattern.search(stripped):
                return PermissionLevel.BLOCKED, f"Hard-blocked: {reason}"

        for pattern, reason in DANGEROUS_PATTERNS:
            if pattern.search(stripped):
                return PermissionLevel.EXECUTE_DANGEROUS, f"Requires approval: {reason}"

        lowered = stripped.lower()
        first_token = stripped.split()[0].strip('"\'').lower()
        exe_name = Path(first_token).name
        if exe_name in ("python", "python3", "python.exe", "python3.exe", "pytest", "pytest.exe"):
            return PermissionLevel.EXECUTE_SAFE, "safe local python/test command"
        if any(lowered == prefix.strip() or lowered.startswith(prefix) for prefix in SAFE_PREFIXES):
            return PermissionLevel.EXECUTE_SAFE, "safe local/test command"

        return PermissionLevel.EXECUTE_DANGEROUS, "unclassified shell command"

    def authorize(self, tool_name: str, level: PermissionLevel, summary: str) -> tuple[bool, str]:
        """Decide whether a tool invocation is permitted."""
        if level == PermissionLevel.BLOCKED:
            self._record(tool_name, level, summary, False, "blocked by sandbox policy")
            return False, f"Blocked by sandbox policy: {summary}"

        if level in (PermissionLevel.READ_ONLY, PermissionLevel.WRITE, PermissionLevel.EXECUTE_SAFE):
            if self.auto_approve_safe or level == PermissionLevel.READ_ONLY:
                self._record(tool_name, level, summary, True, "auto-approved")
                return True, "approved"

        # Dangerous or unapproved action: check callback / HITL
        if self.approval_fn is not None:
            approved = bool(self.approval_fn(tool_name, level, summary))
            reason = "approved by callback" if approved else "denied by callback"
            self._record(tool_name, level, summary, approved, reason)
            return approved, reason

        if self.non_interactive:
            self._record(tool_name, level, summary, False, "denied in non-interactive mode")
            return False, f"Action '{tool_name}' ({level.value}) denied in non-interactive mode."

        try:
            answer = input(f"\n[Sandbox Approval] Allow {tool_name} ({level.value}): {summary}? [y/N]: ").strip().lower()
        except EOFError:
            answer = "n"
        approved = answer in ("y", "yes")
        reason = "approved by user" if approved else "denied by user"
        self._record(tool_name, level, summary, approved, reason)
        return approved, reason

    def _record(self, tool_name: str, level: PermissionLevel, summary: str, allowed: bool, reason: str) -> None:
        self.audit_log.append(
            AuditEvent(
                timestamp=time.time(),
                tool_name=tool_name,
                level=level.value,
                summary=summary[:200],
                allowed=allowed,
                reason=reason,
            )
        )
