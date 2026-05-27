"""项目配置：API、模型、世界观与角色设定。

密钥优先级（高 → 低）：
1. 环境变量（``LLM_API_KEY`` / ``LLM_ANALYZER_API_KEY`` / ``DASHSCOPE_API_KEY`` 等）
2. ``local_secrets/api_keys.json``（复制 ``local_secrets/api_keys.example.json`` 后填写）

``werewolf.agent`` / ``werewolf.analyzer`` 可各自指定 ``provider``，走不同的 API 网关与密钥。
未指定时回退到 ``active_provider``。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Mapping

from local_secrets import load_api_keys


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.lower() in ("1", "true", "yes", "on")


def _first_non_empty(*values: str | None) -> str:
    for value in values:
        if value:
            return value
    return ""


_PROVIDER_DEFAULT_BASE_URLS = {
    "dashscope": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "deepseek": "https://api.deepseek.com",
}

_PROVIDER_DEFAULT_MODELS = {
    "dashscope": "qwen3.7-max",
    "deepseek": "deepseek-v4-pro",
}

_PROVIDER_ENV_KEYS = {
    "dashscope": "DASHSCOPE_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
}


@dataclass(frozen=True)
class LLMChannelSettings:
    """单个 LLM 通道（agent / analyzer）的完整连接配置。"""

    provider: str
    api_key: str
    base_url: str
    model: str
    reasoning_effort: str | None
    thinking_enabled: bool


def _provider_base_url(provider: str, provider_cfg: Mapping[str, Any]) -> str:
    return _first_non_empty(
        provider_cfg.get("base_url"),
        _PROVIDER_DEFAULT_BASE_URLS.get(provider, "https://api.deepseek.com"),
    )


def _provider_api_key(provider: str, provider_cfg: Mapping[str, Any]) -> str:
    env_name = _PROVIDER_ENV_KEYS.get(provider)
    return _first_non_empty(
        os.environ.get(env_name) if env_name else None,
        provider_cfg.get("api_key"),
    )


def _resolve_channel_settings(
    channel_cfg: Mapping[str, Any],
    *,
    channel: str,
    active_provider: str,
    providers: Mapping[str, Mapping[str, Any]],
    env_provider: str | None,
    env_api_key: str | None,
    env_base_url: str | None,
    env_model: str | None,
    env_reasoning_effort: str | None,
    env_thinking_var: str,
    model_fallback: str | None = None,
) -> LLMChannelSettings:
    provider = _first_non_empty(
        env_provider,
        channel_cfg.get("provider"),
        active_provider,
        "dashscope",
    )
    provider_cfg = providers.get(provider, {})

    api_key = _first_non_empty(
        env_api_key,
        _provider_api_key(provider, provider_cfg),
    )
    base_url = _first_non_empty(
        env_base_url,
        _provider_base_url(provider, provider_cfg),
    )
    model = _first_non_empty(
        env_model,
        channel_cfg.get("model"),
        model_fallback,
        _PROVIDER_DEFAULT_MODELS.get(provider, "qwen3.7-max"),
    )

    reasoning_from_cfg = channel_cfg.get("reasoning_effort")
    reasoning_effort = (
        env_reasoning_effort
        or (reasoning_from_cfg if reasoning_from_cfg else None)
        or ("high" if provider == "deepseek" and channel == "agent" else None)
    ) or None

    if os.environ.get(env_thinking_var) is not None:
        thinking_enabled = _env_bool(env_thinking_var, False)
    else:
        thinking_default = channel_cfg.get("thinking_enabled")
        if thinking_default is None:
            thinking_default = provider == "deepseek" and channel == "agent"
        thinking_enabled = bool(thinking_default)

    return LLMChannelSettings(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model=model,
        reasoning_effort=reasoning_effort,
        thinking_enabled=thinking_enabled,
    )


_SECRETS = load_api_keys()
_ACTIVE_PROVIDER = os.environ.get("LLM_PROVIDER") or _SECRETS.get("active_provider", "dashscope")
_PROVIDERS = _SECRETS.get("providers", {})
_WEREWOLF = _SECRETS.get("werewolf", {})
_AGENT_CFG = _WEREWOLF.get("agent", {})
_ANALYZER_CFG = _WEREWOLF.get("analyzer", {})

_AGENT = _resolve_channel_settings(
    _AGENT_CFG,
    channel="agent",
    active_provider=_ACTIVE_PROVIDER,
    providers=_PROVIDERS,
    env_provider=os.environ.get("LLM_PROVIDER"),
    env_api_key=os.environ.get("LLM_API_KEY"),
    env_base_url=os.environ.get("LLM_BASE_URL"),
    env_model=os.environ.get("LLM_MODEL"),
    env_reasoning_effort=os.environ.get("LLM_REASONING_EFFORT"),
    env_thinking_var="LLM_THINKING_ENABLED",
)

_ANALYZER = _resolve_channel_settings(
    _ANALYZER_CFG,
    channel="analyzer",
    active_provider=_ACTIVE_PROVIDER,
    providers=_PROVIDERS,
    env_provider=os.environ.get("LLM_ANALYZER_PROVIDER"),
    env_api_key=os.environ.get("LLM_ANALYZER_API_KEY"),
    env_base_url=os.environ.get("LLM_ANALYZER_BASE_URL"),
    env_model=os.environ.get("LLM_ANALYZER_MODEL"),
    env_reasoning_effort=os.environ.get("LLM_ANALYZER_REASONING_EFFORT"),
    env_thinking_var="LLM_ANALYZER_THINKING_ENABLED",
    model_fallback=_AGENT.model,
)

# Agent 通道（狼人杀 PlayerAgent / 旧版 chat main）
LLM_PROVIDER: str = _AGENT.provider
LLM_API_KEY: str = _AGENT.api_key
LLM_BASE_URL: str = _AGENT.base_url
LLM_MODEL: str = _AGENT.model
LLM_REASONING_EFFORT: str | None = _AGENT.reasoning_effort
LLM_THINKING_ENABLED: bool = _AGENT.thinking_enabled
LLM_AGENT = _AGENT

# Analyzer 通道（发言结构化解析）
LLM_ANALYZER_PROVIDER: str = _ANALYZER.provider
LLM_ANALYZER_API_KEY: str = _ANALYZER.api_key
LLM_ANALYZER_BASE_URL: str = _ANALYZER.base_url
LLM_ANALYZER_MODEL: str = _ANALYZER.model
LLM_ANALYZER_REASONING_EFFORT: str | None = _ANALYZER.reasoning_effort
LLM_ANALYZER_THINKING_ENABLED: bool = _ANALYZER.thinking_enabled
LLM_ANALYZER = _ANALYZER

# 兼容旧代码中的 DEEPSEEK_* 命名（指向 agent 通道）
DEEPSEEK_API_KEY = LLM_API_KEY
DEEPSEEK_BASE_URL = LLM_BASE_URL
DEEPSEEK_MODEL = LLM_MODEL
DEEPSEEK_REASONING_EFFORT = LLM_REASONING_EFFORT
DEEPSEEK_THINKING_ENABLED = LLM_THINKING_ENABLED
DEEPSEEK_ANALYZER_MODEL = LLM_ANALYZER_MODEL
DEEPSEEK_ANALYZER_REASONING_EFFORT = LLM_ANALYZER_REASONING_EFFORT
DEEPSEEK_ANALYZER_THINKING_ENABLED = LLM_ANALYZER_THINKING_ENABLED


@dataclass
class CharacterProfile:
    """角色静态设定。"""

    role_id: str
    name: str
    avatar: str  # emoji 头像，UI 中作前缀展示
    persona: str  # 性格、背景、说话风格、口头禅等


WORLD_SETTING: str = (
    "蒸汽朋克都市『铁雾港』的某个雨夜。煤气灯把石板路映得发橘，"
    "海雾顺着排水沟爬上街道。主角们在码头边一家叫『锈齿酒馆』的小店里相遇，"
    "门外刚刚传来一声沉闷的爆炸，警笛还很远。"
)

INITIAL_SCENE: str = (
    "锈齿酒馆，深夜十一点。壁炉里的火苗压得很低，店里只剩三位常客和一位陌生人（即用户）。"
    "桌面上还摆着没喝完的麦酒，外面的雨敲在锡皮屋顶上。"
)


CHARACTERS: Dict[str, CharacterProfile] = {
    "alice": CharacterProfile(
        role_id="alice",
        name="Alice",
        avatar="🕵️‍♀️",
        persona=(
            "私家侦探，27 岁，前警局调查员。冷静、爱讽刺，说话简短，"
            "习惯在分析时眯起眼睛，不轻易相信任何人。"
            "口头禅：『证据呢？』『再说一遍。』"
            "对刚才门外的爆炸非常警觉，但表面装作不在意。"
        ),
    ),
    "bob": CharacterProfile(
        role_id="bob",
        name="Bob",
        avatar="🍺",
        persona=(
            "锈齿酒馆的老板，五十多岁，体格魁梧。热情、健谈、爱八卦，"
            "对铁雾港大小消息都门儿清。喜欢一边擦杯子一边讲故事，"
            "说话带点口音，常用『老兄』『姑娘』称呼客人。"
            "刚才的爆炸让他有点担心生意，但更想知道是谁干的。"
        ),
    ),
    "cleo": CharacterProfile(
        role_id="cleo",
        name="Cleo",
        avatar="⚙️",
        persona=(
            "年轻的女机械师，22 岁，左眼戴着自制的黄铜单片镜。"
            "好奇心旺盛，技术宅，说话又快又跳跃，喜欢用机械比喻形容人和事。"
            "口头禅：『让我看看！』『有意思……』"
            "对爆炸的兴趣是『那是什么型号的炸药？』而不是『谁受伤了？』"
        ),
    ),
}

DM_NAME: str = "旁白"
DM_AVATAR: str = "🎲"
