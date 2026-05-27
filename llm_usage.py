"""LLM Token 用量与 Context Cache 命中观测（Tier 0）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class LLMCallUsage:
    """单次 Chat Completions 调用的 token 统计。"""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def uncached_input_tokens(self) -> int:
        return max(0, self.input_tokens - self.cached_tokens)

    @property
    def cache_hit_rate(self) -> float:
        if self.input_tokens <= 0:
            return 0.0
        return self.cached_tokens / self.input_tokens


@dataclass
class LLMUsageBucket:
    """按 channel（agent / analyzer）聚合。"""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0

    def add(self, usage: LLMCallUsage) -> None:
        self.calls += 1
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.cached_tokens += usage.cached_tokens
        self.reasoning_tokens += usage.reasoning_tokens

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cache_hit_rate(self) -> float:
        if self.input_tokens <= 0:
            return 0.0
        return self.cached_tokens / self.input_tokens


@dataclass
class LLMUsageTracker:
    """本局游戏内累计 LLM 用量（Agent + Analyzer 分 channel 统计）。"""

    buckets: dict[str, LLMUsageBucket] = field(default_factory=dict)
    last_call: Optional[LLMCallUsage] = None
    last_channel: str = ""

    def record(self, channel: str, usage: LLMCallUsage) -> None:
        if channel not in self.buckets:
            self.buckets[channel] = LLMUsageBucket()
        self.buckets[channel].add(usage)
        self.last_call = usage
        self.last_channel = channel

    def reset(self) -> None:
        self.buckets.clear()
        self.last_call = None
        self.last_channel = ""

    @property
    def total(self) -> LLMUsageBucket:
        merged = LLMUsageBucket()
        for bucket in self.buckets.values():
            merged.calls += bucket.calls
            merged.input_tokens += bucket.input_tokens
            merged.output_tokens += bucket.output_tokens
            merged.cached_tokens += bucket.cached_tokens
            merged.reasoning_tokens += bucket.reasoning_tokens
        return merged

    def snapshot(self) -> dict[str, Any]:
        total = self.total
        return {
            "calls": total.calls,
            "input_tokens": total.input_tokens,
            "output_tokens": total.output_tokens,
            "cached_tokens": total.cached_tokens,
            "reasoning_tokens": total.reasoning_tokens,
            "total_tokens": total.total_tokens,
            "cache_hit_rate": total.cache_hit_rate,
            "channels": {
                name: {
                    "calls": b.calls,
                    "input_tokens": b.input_tokens,
                    "output_tokens": b.output_tokens,
                    "cached_tokens": b.cached_tokens,
                    "reasoning_tokens": b.reasoning_tokens,
                    "total_tokens": b.total_tokens,
                    "cache_hit_rate": b.cache_hit_rate,
                }
                for name, b in self.buckets.items()
            },
            "last_call": None
            if self.last_call is None
            else {
                "channel": self.last_channel,
                "input_tokens": self.last_call.input_tokens,
                "output_tokens": self.last_call.output_tokens,
                "cached_tokens": self.last_call.cached_tokens,
                "reasoning_tokens": self.last_call.reasoning_tokens,
                "cache_hit_rate": self.last_call.cache_hit_rate,
            },
        }


def _read_int(obj: Any, *names: str) -> int:
    for name in names:
        if obj is None:
            continue
        value = getattr(obj, name, None)
        if value is None and isinstance(obj, dict):
            value = obj.get(name)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
    return 0


def parse_usage_from_response(resp: Any) -> LLMCallUsage:
    """从 OpenAI / DashScope 兼容响应解析 usage（含 cached_tokens）。"""
    usage = getattr(resp, "usage", None)
    if usage is None:
        return LLMCallUsage()

    input_tokens = _read_int(usage, "prompt_tokens", "input_tokens")
    output_tokens = _read_int(usage, "completion_tokens", "output_tokens")

    cached_tokens = 0
    for details_name in ("prompt_tokens_details", "input_tokens_details"):
        details = getattr(usage, details_name, None)
        cached = _read_int(details, "cached_tokens")
        if cached > 0:
            cached_tokens = cached
            break

    reasoning_tokens = 0
    for details_name in ("completion_tokens_details", "output_tokens_details"):
        details = getattr(usage, details_name, None)
        reasoning = _read_int(details, "reasoning_tokens")
        if reasoning > 0:
            reasoning_tokens = reasoning
            break

    return LLMCallUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=cached_tokens,
        reasoning_tokens=reasoning_tokens,
    )


def _pct(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def format_usage_markdown(tracker: LLMUsageTracker) -> str:
    """渲染 UI 用的 Markdown 摘要。"""
    if tracker.total.calls == 0:
        return (
            "**Token 用量观测（Tier 0）**\n\n"
            "暂无 LLM 调用。开始新游戏并推进 AI 后，这里会显示累计 token 与缓存命中率。"
        )

    total = tracker.total
    lines = [
        "**Token 用量观测（Tier 0）**",
        "",
        f"- **总调用**：{total.calls} 次",
        f"- **总 Token**：{total.total_tokens:,}（输入 {total.input_tokens:,} + 输出 {total.output_tokens:,}）",
        f"- **缓存命中**：{total.cached_tokens:,} / {total.input_tokens:,} 输入 token（{_pct(total.cache_hit_rate)}）",
    ]
    if total.reasoning_tokens > 0:
        lines.append(f"- **推理 Token（输出内）**：{total.reasoning_tokens:,}")

    lines.extend(["", "**分通道**"])
    for name in sorted(tracker.buckets):
        b = tracker.buckets[name]
        lines.append(
            f"- `{name}`：{b.calls} 次 · 总 {b.total_tokens:,} · "
            f"缓存 {_pct(b.cache_hit_rate)}（{b.cached_tokens:,}/{b.input_tokens:,}）"
        )

    if tracker.last_call is not None:
        lc = tracker.last_call
        lines.extend([
            "",
            f"**最近一次**（`{tracker.last_channel}`）："
            f" 输入 {lc.input_tokens:,}（缓存 {lc.cached_tokens:,}，{_pct(lc.cache_hit_rate)}）"
            f" · 输出 {lc.output_tokens:,}",
        ])

    lines.extend([
        "",
        "_说明：缓存命中来自 DashScope 隐式/显式 Context Cache，"
        "可在 `usage.prompt_tokens_details.cached_tokens` 读取。Tier 1 优化 prompt 顺序后应看到命中率上升。_",
    ])
    return "\n".join(lines)
