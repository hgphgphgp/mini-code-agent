"""Configuration and lightweight .env loader for mini-code-agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def load_dotenv(env_path: Path | None = None) -> None:
    """Load key=value pairs from a .env file without requiring python-dotenv."""
    candidates = [env_path] if env_path else [Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"]
    for path in candidates:
        if path and path.is_file():
            for raw_line in path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
            break


@dataclass
class AgentConfig:
    """Runtime configuration for the Coding Agent Harness."""

    workspace_dir: Path = field(default_factory=Path.cwd)
    skills_dir: Path | None = None
    mcp_server_command: list[str] | None = None

    # Model settings (any OpenAI-compatible endpoint)
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    temperature: float = 0.0

    # Agent loop & context budgets
    max_steps: int = 20
    max_context_tokens: int = 24000
    compact_trigger_ratio: float = 0.75
    compact_keep_recent: int = 6
    tool_output_max_chars: int = 6000
    doom_loop_threshold: int = 3
    shell_timeout_sec: int = 20

    # Ablation switches (used by Eval Harness to measure each mechanism's impact)
    enable_skills: bool = True
    enable_subagents: bool = True
    enable_compaction: bool = True
    enable_mcp: bool = True

    # Safety & interaction
    auto_approve_safe: bool = True
    non_interactive: bool = False

    def __post_init__(self) -> None:
        load_dotenv()
        self.workspace_dir = Path(self.workspace_dir).resolve()
        if self.skills_dir is None:
            default_skills = Path(__file__).resolve().parents[2] / "skills"
            if default_skills.is_dir():
                self.skills_dir = default_skills
        else:
            self.skills_dir = Path(self.skills_dir).resolve()

        if not self.api_key:
            self.api_key = os.getenv("OPENAI_API_KEY", "")
        if os.getenv("OPENAI_BASE_URL"):
            self.base_url = os.getenv("OPENAI_BASE_URL", self.base_url)
        if os.getenv("OPENAI_MODEL"):
            self.model = os.getenv("OPENAI_MODEL", self.model)
