"""Progressive Disclosure Skill System (inspired by Claude Code / Codex Skills).

Design principle:
- Stage 1 (Always-in-Prompt): Inject only compact metadata (name + description + triggers)
  from each skills/<name>/SKILL.md YAML frontmatter into the System Prompt.
- Stage 2 (On-Demand Load): The agent calls `load_skill(name)` only when a task matches,
  preventing System Prompt bloat and reducing irrelevant instruction interference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from mini_agent.sandbox import PermissionLevel
from mini_agent.tools import ToolRegistry, ToolSpec


@dataclass
class Skill:
    name: str
    description: str
    body: str
    path: Path
    triggers: list[str] = field(default_factory=list)


def parse_skill_markdown(path: Path) -> Skill:
    """Parse a SKILL.md file containing YAML frontmatter delimited by `---`."""
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---"):
        raise ValueError(f"Skill file '{path}' must start with YAML frontmatter '---'.")
    parts = raw.split("---", 2)
    if len(parts) < 3:
        raise ValueError(f"Skill file '{path}' has malformed YAML frontmatter.")

    meta: dict[str, Any] = yaml.safe_load(parts[1]) or {}
    name = str(meta.get("name", path.parent.name)).strip()
    description = str(meta.get("description", "")).strip()
    triggers = [str(t) for t in meta.get("triggers", [])] if isinstance(meta.get("triggers"), list) else []
    body = parts[2].strip()
    if not name or not description:
        raise ValueError(f"Skill '{path}' must define both 'name' and 'description' in frontmatter.")
    return Skill(name=name, description=description, body=body, path=path, triggers=triggers)


class SkillRegistry:
    """Loads, indexes, and serves SKILL.md modules with progressive disclosure."""

    def __init__(self, skills_dir: Path | None = None) -> None:
        self._skills: dict[str, Skill] = {}
        if skills_dir and Path(skills_dir).is_dir():
            self.load_directory(Path(skills_dir))

    def load_directory(self, skills_dir: Path) -> None:
        for skill_file in sorted(skills_dir.glob("*/SKILL.md")):
            skill = parse_skill_markdown(skill_file)
            self._skills[skill.name] = skill

    def names(self) -> list[str]:
        return list(self._skills.keys())

    def get(self, name: str) -> Skill | None:
        return self._skills.get(name)

    def render_metadata_prompt(self) -> str:
        """Render the compact Stage-1 index injected into the System Prompt."""
        if not self._skills:
            return ""
        lines = [
            "## Available Skills (Progressive Disclosure)",
            "When a user request matches one of the skills below, call `load_skill(name)` FIRST "
            "before editing files so you follow its structured workflow:",
        ]
        for skill in self._skills.values():
            trigger_hint = f" | Triggers: {', '.join(skill.triggers)}" if skill.triggers else ""
            lines.append(f"- **{skill.name}**: {skill.description}{trigger_hint}")
        return "\n".join(lines)

    def register_tool(self, registry: ToolRegistry) -> None:
        """Expose `load_skill(name)` to the Agent Loop."""

        def load_skill(name: str) -> str:
            skill = self._skills.get(name)
            if skill is None:
                return f"Error: skill '{name}' not found. Available skills: {', '.join(self._skills)}"
            return f"<skill name=\"{skill.name}\">\n{skill.body}\n</skill>"

        registry.register(
            ToolSpec(
                name="load_skill",
                description=(
                    "Load the full SOP instructions for a specialized skill before executing a matching task. "
                    f"Available: {', '.join(self._skills) or 'none'}."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Exact name of the skill to load.",
                            "enum": self.names() or ["none"],
                        }
                    },
                    "required": ["name"],
                },
                handler=load_skill,
                permission=PermissionLevel.READ_ONLY,
                source="skill",
            )
        )
