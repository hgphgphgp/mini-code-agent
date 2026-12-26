"""LLM Client abstraction supporting any OpenAI-compatible API plus a deterministic MockClient."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""


@dataclass
class UsageStats:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0

    def add(self, prompt: int, completion: int) -> None:
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += prompt + completion
        self.calls += 1


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"


class LLMClient(Protocol):
    usage: UsageStats

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse: ...


class OpenAICompatibleClient:
    """Thin wrapper over openai.OpenAI supporting OpenAI, DeepSeek, Qwen, SiliconFlow, etc."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        max_retries: int = 3,
    ) -> None:
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing. Set it in .env or environment variables, "
                "or run with --mock for offline demonstration."
            )
        from openai import OpenAI

        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.usage = UsageStats()

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                choice = resp.choices[0]
                msg = choice.message
                tool_calls: list[ToolCall] = []

                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        raw = tc.function.arguments or "{}"
                        try:
                            parsed = json.loads(raw)
                            if not isinstance(parsed, dict):
                                parsed = {"_raw": parsed}
                        except json.JSONDecodeError:
                            parsed = {"_parse_error": raw}
                        tool_calls.append(
                            ToolCall(
                                id=tc.id,
                                name=tc.function.name,
                                arguments=parsed,
                                raw_arguments=raw,
                            )
                        )

                p_tok = getattr(resp.usage, "prompt_tokens", 0) or 0
                c_tok = getattr(resp.usage, "completion_tokens", 0) or 0
                self.usage.add(p_tok, c_tok)
                return LLMResponse(
                    content=msg.content or "",
                    tool_calls=tool_calls,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    finish_reason=choice.finish_reason or "stop",
                )
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(min(2**attempt, 8))
        raise RuntimeError(f"LLM API call failed after {self.max_retries} retries: {last_err}") from last_err


class ScriptedMockClient:
    """Deterministic scripted LLM client for offline unit tests and reproducible harness demos."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self._index = 0
        self.usage = UsageStats()
        self.recorded_requests: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        self.recorded_requests.append({"messages": list(messages), "tools": tools})
        if self._index >= len(self._responses):
            resp = LLMResponse(content="Done.", prompt_tokens=100, completion_tokens=10)
        else:
            resp = self._responses[self._index]
            self._index += 1
        self.usage.add(resp.prompt_tokens, resp.completion_tokens)
        return resp
