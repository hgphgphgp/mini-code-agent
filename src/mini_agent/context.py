"""Context & Memory Management for long-horizon Coding Agents.

Three-layer token budget defense:
1. Tool Output Head+Tail Truncation: preserves top headers (60%) and bottom tracebacks (40%).
2. Micro-Compaction: shrinks stale tool outputs older than the recent window while strictly
   preserving assistant.tool_calls <-> tool.tool_call_id pairing integrity.
3. Structured Summary Compaction: condenses older dialogue turns into a structured
   <conversation_summary> block when total tokens exceed the configured budget threshold.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class CompactionStats:
    truncations: int = 0
    micro_compactions: int = 0
    summary_compactions: int = 0
    estimated_tokens_saved: int = 0


def estimate_text_tokens(text: str) -> int:
    """Fast heuristic token estimator supporting both English (~4 chars/tok) and CJK (~1.5 chars/tok)."""
    if not text:
        return 0
    cjk_chars = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other_chars = len(text) - cjk_chars
    return max(1, math.ceil(cjk_chars / 1.5 + other_chars / 3.8))


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate total prompt tokens across OpenAI-format chat messages."""
    total = 0
    for msg in messages:
        total += 4  # per-message framing overhead
        content = msg.get("content")
        if isinstance(content, str):
            total += estimate_text_tokens(content)
        elif content is not None:
            total += estimate_text_tokens(json.dumps(content, ensure_ascii=False))
        if "tool_calls" in msg and msg["tool_calls"]:
            total += estimate_text_tokens(json.dumps(msg["tool_calls"], ensure_ascii=False))
    return total


class ContextManager:
    """Manages tool output truncation, micro-compaction, and summary compaction."""

    def __init__(
        self,
        max_context_tokens: int = 24000,
        trigger_ratio: float = 0.75,
        keep_recent_messages: int = 6,
        tool_output_max_chars: int = 6000,
        enabled: bool = True,
    ) -> None:
        self.max_context_tokens = max_context_tokens
        self.trigger_ratio = trigger_ratio
        self.keep_recent_messages = keep_recent_messages
        self.tool_output_max_chars = tool_output_max_chars
        self.enabled = enabled
        self.stats = CompactionStats()

    def truncate_tool_output(self, output: str, max_chars: int | None = None) -> str:
        """Keep head (60%) and tail (40%) so command headers and error tracebacks both survive."""
        limit = max_chars or self.tool_output_max_chars
        if not self.enabled or len(output) <= limit:
            return output

        head_len = int(limit * 0.6)
        tail_len = max(200, limit - head_len - 120)
        omitted = len(output) - head_len - tail_len
        self.stats.truncations += 1
        self.stats.estimated_tokens_saved += estimate_text_tokens(output) - estimate_text_tokens(
            output[:head_len] + output[-tail_len:]
        )
        return (
            f"{output[:head_len]}\n\n"
            f"... [truncated {omitted} chars from middle of tool output; use narrower line ranges or grep] ...\n\n"
            f"{output[-tail_len:]}"
        )

    def compact_if_needed(
        self,
        messages: list[dict[str, Any]],
        summarizer: Callable[[str], str] | None = None,
    ) -> list[dict[str, Any]]:
        """Apply micro-compaction first, then summary compaction if still over budget."""
        if not self.enabled or len(messages) <= self.keep_recent_messages + 2:
            return messages

        threshold = int(self.max_context_tokens * self.trigger_ratio)
        current_tokens = estimate_messages_tokens(messages)
        if current_tokens < threshold:
            return messages

        # Layer 2: Micro-compact bulky older tool outputs in-place
        compacted = self.micro_compact(messages)
        after_micro = estimate_messages_tokens(compacted)
        if after_micro < threshold:
            return compacted

        # Layer 3: Full summary compaction of old turns while keeping tool_call groups atomic
        return self.summarize_older_turns(compacted, summarizer=summarizer)

    def micro_compact(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Replace large historical tool outputs with compact stubs, keeping recent turns untouched."""
        cutoff = max(1, len(messages) - self.keep_recent_messages)
        result: list[dict[str, Any]] = []
        saved_tokens = 0
        changed = False

        for idx, msg in enumerate(messages):
            if idx < cutoff and msg.get("role") == "tool":
                content = str(msg.get("content", ""))
                if len(content) > 400 and not content.startswith("[compacted tool output"):
                    preview = content[:180].replace("\n", " ")
                    stub = f"[compacted tool output: tool={msg.get('name', 'unknown')}, orig_chars={len(content)}, preview={preview!r}]"
                    saved_tokens += max(0, estimate_text_tokens(content) - estimate_text_tokens(stub))
                    new_msg = dict(msg)
                    new_msg["content"] = stub
                    result.append(new_msg)
                    changed = True
                    continue
            result.append(msg)

        if changed:
            self.stats.micro_compactions += 1
            self.stats.estimated_tokens_saved += saved_tokens
        return result

    def summarize_older_turns(
        self,
        messages: list[dict[str, Any]],
        summarizer: Callable[[str], str] | None = None,
    ) -> list[dict[str, Any]]:
        """Fold older messages into a single structured summary without splitting tool-call pairs."""
        system_msgs = [m for m in messages if m.get("role") == "system"]
        non_system = [m for m in messages if m.get("role") != "system"]
        if len(non_system) <= self.keep_recent_messages:
            return messages

        # Find a safe split boundary that does not orphan a `tool` message from its assistant `tool_calls`
        split_idx = max(1, len(non_system) - self.keep_recent_messages)
        while split_idx < len(non_system) and non_system[split_idx].get("role") == "tool":
            split_idx += 1
        if split_idx >= len(non_system):
            return messages

        older = non_system[:split_idx]
        recent = non_system[split_idx:]
        transcript = self._render_transcript(older)

        if summarizer is not None:
            try:
                summary_body = summarizer(transcript).strip()
            except Exception:
                summary_body = self._extractive_summary(older)
        else:
            summary_body = self._extractive_summary(older)

        summary_msg = {
            "role": "user",
            "content": (
                "<conversation_summary>\n"
                "Earlier steps were compacted to fit the context window. Key state:\n"
                f"{summary_body}\n"
                "</conversation_summary>"
            ),
        }
        new_messages = [*system_msgs, summary_msg, *recent]
        before = estimate_messages_tokens(messages)
        after = estimate_messages_tokens(new_messages)
        self.stats.summary_compactions += 1
        self.stats.estimated_tokens_saved += max(0, before - after)
        return new_messages

    @staticmethod
    def _render_transcript(messages: list[dict[str, Any]]) -> str:
        lines: list[str] = []
        for msg in messages:
            role = msg.get("role", "unknown")
            if role == "assistant" and msg.get("tool_calls"):
                names = [tc.get("function", {}).get("name", "?") for tc in msg["tool_calls"]]
                lines.append(f"ASSISTANT called tools: {', '.join(names)}")
                if msg.get("content"):
                    lines.append(f"ASSISTANT thought: {str(msg['content'])[:300]}")
            elif role == "tool":
                lines.append(f"TOOL({msg.get('name', '?')}): {str(msg.get('content', ''))[:300]}")
            else:
                lines.append(f"{role.upper()}: {str(msg.get('content', ''))[:400]}")
        return "\n".join(lines)

    @staticmethod
    def _extractive_summary(messages: list[dict[str, Any]]) -> str:
        """Deterministic fallback summary when no LLM summarizer is invoked."""
        goals: list[str] = []
        actions: list[str] = []
        for msg in messages:
            role = msg.get("role")
            if role == "user" and not str(msg.get("content", "")).startswith("<conversation_summary>"):
                goals.append(str(msg.get("content", ""))[:240])
            elif role == "assistant" and msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    actions.append(f"- {fn.get('name')}({str(fn.get('arguments', ''))[:100]})")
        goal_block = goals[0] if goals else "(see recent messages)"
        action_block = "\n".join(actions[-12:]) if actions else "- (no tool calls)"
        return f"Original goal: {goal_block}\nCompleted tool actions:\n{action_block}"
