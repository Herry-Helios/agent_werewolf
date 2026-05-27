# AgentChat

多 Agent 文字游戏实验仓库，包含两个独立 Demo：

1. **AI 狼人杀（9 人局）** — 当前主要迭代方向，规则引擎 + 多 Agent 决策 + 发言结构化理解
2. **TRPG 群聊** — 早期 MVP，DM 调度多角色叙事群聊

---

## AI 狼人杀（推荐）

1 人类 + 8 AI，完整昼夜循环：狼刀 → 女巫（解药/毒药）→ 警察验人 → 白天发言 → 自由讨论 → 放逐投票。

### 特性

- **规则引擎与 Agent 解耦**：`WerewolfEngine` 负责 FSM 与胜负判定，LLM 仅通过回调注入决策
- **信息隔离**：每个 AI 独立调用，只看到自己的 stable / dynamic 视角（狼队友、验人结果等不串台）
- **双 LLM 通道**：Agent（强推理）与 Analyzer（快、便宜）可使用不同 provider / 模型
- **发言理解管道**：Analyzer 将自然语言抽成 Claims / 立场板，供下一轮 Agent 读盘
- **Context Cache 优化**：DashScope 显式缓存 + DeepSeek 前缀缓存，UI 内可观测 token 用量
- **结构化输出**：夜间行动、发言、投票均 JSON 模式，带解析重试与规则 fallback

### 快速开始

**环境**：Python 3.11+

```bash
pip install -r requirements.txt
cp local_secrets/api_keys.example.json local_secrets/api_keys.json
# 编辑 api_keys.json，填入 DashScope / DeepSeek 密钥
python -m werewolf.main
```

浏览器打开 `http://127.0.0.1:7860`。

### 配置 API Key

复制模板后编辑 `local_secrets/api_keys.json`：

```json
{
  "active_provider": "dashscope",
  "providers": {
    "deepseek": {
      "api_key": "sk-your-deepseek-key",
      "base_url": "https://api.deepseek.com"
    },
    "dashscope": {
      "api_key": "sk-your-dashscope-key",
      "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1"
    }
  },
  "werewolf": {
    "agent": {
      "provider": "dashscope",
      "model": "qwen3.7-max-2026-05-20",
      "thinking_enabled": true
    },
    "analyzer": {
      "provider": "deepseek",
      "model": "deepseek-v4-flash",
      "thinking_enabled": false
    }
  }
}
```

**说明**

- `werewolf.agent` / `werewolf.analyzer` 可各自指定 `provider`，走不同 API 网关
- 未写 `provider` 时回退到 `active_provider`
- 也可用环境变量覆盖，例如 `LLM_MODEL`、`LLM_ANALYZER_PROVIDER`、`DASHSCOPE_API_KEY`

> 注意：目录名必须是 `local_secrets`，不能叫 `secrets`（会遮蔽 Python 标准库 `secrets`，导致 Gradio 启动失败）。

### 操作说明

1. 点击 **开始新游戏**，查看右侧「你的身份」
2. 轮到你行动时，使用对应控件（刀口 / 救人 / 验人 / 发言 / 投票）并提交
3. 无需操作时点击 **推进 AI**
4. **上帝调试抽屉** — 全知状态（默认折叠）
5. **Token 用量观测** — 分 agent / analyzer 通道统计缓存命中率

### 架构概览

```
GameSession (Gradio)
    ├── WerewolfEngine          # 全知 FSM，规则结算
    │       ├── ai_handler  → PlayerAgent × 8
    │       └── speech_parser → SpeechAnalyzer
    ├── perspective.py          # 玩家视角（stable + dynamic）
    ├── claims.py               # Claims 板 / 质疑收集
    └── llm_client.py           # OpenAI 兼容封装（thinking / cache_control）
```

| 模块 | 文件 | 职责 |
|------|------|------|
| 引擎 | `game_engine.py` | 阶段 FSM、人类/AI 行动、胜负判定 |
| 状态 | `schemas.py` | GameState、Claims、发言解析记录 |
| 视角 | `perspective.py` | 信息隔离，构建每玩家可见 prompt |
| 决策 | `agents/player.py` | JSON 结构化决策、角色策略、跨轮记忆 |
| 理解 | `speech_analyzer.py` | 发言 → 结构化抽取 → 写回 state |
| UI | `ui/gradio_app.py` | Gradio 界面与 GameSession 胶水层 |

### 测试

```bash
python werewolf/test_agent_intelligence.py   # Agent 智力 / 缓存 / 规则回归（推荐）
python werewolf/test_perspective.py          # 视角隔离
```

### 目录

```
werewolf/
├── main.py                 # 入口：python -m werewolf.main
├── game_engine.py          # 阶段 FSM + 规则结算
├── perspective.py          # 玩家视角（stable / dynamic）
├── speech_analyzer.py      # 发言结构化解析
├── claims.py               # Claims 板、质疑、投票历史
├── night_strategy.py       # 夜间行动兜底
├── judge.py                # 法官简报
├── schemas.py              # 核心数据结构
├── config.py               # 玩家 profile、规则常量
├── agents/
│   ├── player.py           # AI 玩家 Agent
│   └── god.py              # 身份揭示等
└── ui/
    └── gradio_app.py       # Gradio 界面
```

---

## TRPG 群聊（早期 MVP）

轻量多角色群聊：DM Agent 控场调度，角色逐字流式发言。

```bash
pip install -r requirements.txt
python main.py
```

在 `config.py` 中修改 `WORLD_SETTING`、`INITIAL_SCENE`、`CHARACTERS` 可切换题材。DM 每轮输出 JSON 调度协议（旁白 + 发言顺序），详见代码内 `agents/dm.py`。

---

## 共享基础设施

```
agentchat/
├── config.py               # 全局配置（含 LLM 双通道解析）
├── llm_client.py           # OpenAI 兼容 LLM 封装
├── llm_usage.py            # Token / 缓存命中观测
├── local_secrets/
│   ├── api_keys.example.json
│   └── api_keys.json       # 本地密钥（gitignore，勿提交）
├── requirements.txt
├── main.py                 # TRPG 入口
├── chat_engine.py
├── agents/                 # TRPG Agent
└── ui/gradio_app.py        # TRPG 界面
```

### 依赖

```
openai>=1.40.0
gradio>=4.40.0
pydantic>=2.6.0
```

---

## 开发备忘

- Agent 通道适合强模型 + 深度思考（如 Qwen3.7 Max）；Analyzer 适合快模型（如 DeepSeek Flash）
- DashScope dated 预览快照（如 `2026-05-17`）可能不支持 Context Cache；`2026-05-20` 已验证可用
- 修改 `api_keys.json` 后需重启服务
