"""OpenAI 兼容 LLM 客户端封装。

支持 DeepSeek、阿里云 DashScope（Qwen）等兼容 OpenAI Chat Completions 的服务。
DashScope 显式缓存：messages 中 system content 使用 array + cache_control。
"""

from __future__ import annotations

import logging
from typing import Any, Iterator, List, Optional, TYPE_CHECKING

from openai import OpenAI

from llm_usage import LLMCallUsage, parse_usage_from_response

if TYPE_CHECKING:
    from llm_usage import LLMUsageTracker

logger = logging.getLogger(__name__)

Message = dict  # {"role": "system"|"user"|"assistant", "content": str | list}


def build_cached_system_message(text: str) -> Message:
    """构造带 DashScope 显式缓存标记的 system message。"""
    return {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": text,
                "cache_control": {"type": "ephemeral"},
            }
        ],
    }


class LLMClient:
    """对 OpenAI 兼容 Chat API 的薄封装。"""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-chat",
        *,
        provider: str = "deepseek",
        reasoning_effort: Optional[str] = None,
        thinking_enabled: bool = False,
        usage_tracker: Optional["LLMUsageTracker"] = None,
        usage_channel: str = "default",
    ) -> None:
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._model = model
        self._provider = provider
        self._reasoning_effort = reasoning_effort
        self._thinking_enabled = thinking_enabled
        self._usage_tracker = usage_tracker
        self._usage_channel = usage_channel
        self._last_usage = LLMCallUsage()
        self.cache_control_supported = provider == "dashscope"

    @property
    def model(self) -> str:
        return self._model

    @property
    def last_usage(self) -> LLMCallUsage:
        return self._last_usage

    @staticmethod
    def _flatten_message_content(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, dict):
                    parts.append(str(block.get("text", "")))
                else:
                    parts.append(str(block))
            return "".join(parts)
        return str(content)

    def _strip_cache_control(self, messages: List[Message]) -> List[Message]:
        """将 array content（含 cache_control）摊平为普通字符串 content。"""
        out: List[Message] = []
        for message in messages:
            content = message.get("content")
            if isinstance(content, list):
                out.append({**message, "content": self._flatten_message_content(content)})
            else:
                out.append(message)
        return out

    @staticmethod
    def _is_cache_control_error(exc: Exception) -> bool:
        text = str(exc).lower()
        keywords = ("cache_control", "cache control", "unsupported", "invalid", "unknown")
        return any(word in text for word in keywords)

    def _apply_thinking_kwargs(
        self,
        kwargs: dict[str, Any],
        *,
        thinking: bool,
        reasoning_effort: Optional[str],
    ) -> None:
        if self._provider == "dashscope":
            # Qwen 兼容模式：必须显式传 enable_thinking（含 false）
            extra = dict(kwargs.get("extra_body") or {})
            extra["enable_thinking"] = thinking
            kwargs["extra_body"] = extra
            return

        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort
        if thinking:
            extra = dict(kwargs.get("extra_body") or {})
            extra["thinking"] = {"type": "enabled"}
            kwargs["extra_body"] = extra

    def _build_kwargs(
        self,
        messages: List[Message],
        *,
        temperature: float,
        max_tokens: Optional[int],
        json_mode: bool,
        stream: bool,
        reasoning_effort: Optional[str],
        thinking_enabled: Optional[bool],
    ) -> dict[str, Any]:
        effort = self._reasoning_effort if reasoning_effort is None else reasoning_effort
        thinking = self._thinking_enabled if thinking_enabled is None else thinking_enabled

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "stream": stream,
        }
        if max_tokens is not None:
            # thinking 会先消耗 reasoning tokens；预算过小会导致 content 为空
            if thinking and max_tokens < 1536:
                max_tokens = max_tokens + 1024
            kwargs["max_tokens"] = max_tokens
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        self._apply_thinking_kwargs(kwargs, thinking=thinking, reasoning_effort=effort)
        return kwargs

    def _create_completion(self, kwargs: dict[str, Any]):
        return self._client.chat.completions.create(**kwargs)

    def chat(
        self,
        messages: List[Message],
        *,
        temperature: float = 0.8,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
        reasoning_effort: Optional[str] = None,
        thinking_enabled: Optional[bool] = None,
    ) -> str:
        """一次性返回完整字符串。json_mode=True 时强制返回合法 JSON。"""
        request_messages = messages
        if not self.cache_control_supported:
            request_messages = self._strip_cache_control(messages)

        kwargs = self._build_kwargs(
            request_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            stream=False,
            reasoning_effort=reasoning_effort,
            thinking_enabled=thinking_enabled,
        )

        try:
            resp = self._create_completion(kwargs)
        except Exception as exc:
            if self.cache_control_supported and self._is_cache_control_error(exc):
                logger.warning(
                    "DashScope cache_control rejected, falling back to plain messages: %s",
                    exc,
                )
                self.cache_control_supported = False
                fallback_kwargs = self._build_kwargs(
                    self._strip_cache_control(messages),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                    stream=False,
                    reasoning_effort=reasoning_effort,
                    thinking_enabled=thinking_enabled,
                )
                resp = self._create_completion(fallback_kwargs)
            else:
                raise

        self._last_usage = parse_usage_from_response(resp)
        if self._usage_tracker is not None:
            self._usage_tracker.record(self._usage_channel, self._last_usage)
        return resp.choices[0].message.content or ""

    def stream(
        self,
        messages: List[Message],
        *,
        temperature: float = 0.8,
        max_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
        thinking_enabled: Optional[bool] = None,
    ) -> Iterator[str]:
        """流式返回，每次 yield 当前已收到的增量片段（delta）。"""
        request_messages = (
            messages
            if self.cache_control_supported
            else self._strip_cache_control(messages)
        )
        kwargs = self._build_kwargs(
            request_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=False,
            stream=True,
            reasoning_effort=reasoning_effort,
            thinking_enabled=thinking_enabled,
        )
        stream = self._client.chat.completions.create(**kwargs)
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
