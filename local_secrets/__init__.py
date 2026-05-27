"""本地密钥加载（local_secrets/api_keys.json，勿提交 git）。

注意：目录名不能叫 ``secrets``，否则会遮蔽 Python 标准库 ``secrets`` 模块，
导致 gradio / huggingface_hub 等依赖导入失败。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_SECRETS_FILE = Path(__file__).resolve().parent / "api_keys.json"


def load_api_keys() -> dict[str, Any]:
    if not _SECRETS_FILE.exists():
        return {}
    try:
        return json.loads(_SECRETS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
