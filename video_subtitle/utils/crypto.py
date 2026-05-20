from __future__ import annotations

import base64


def mask_secret(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}{'*' * (len(value) - 8)}{value[-4:]}"


def encode_secret(value: str) -> str:
    # 仅用于本地配置避免明文直观展示；不是安全边界。
    return base64.urlsafe_b64encode(value.encode("utf-8")).decode("ascii")


def decode_secret(value: str) -> str:
    try:
        return base64.urlsafe_b64decode(value.encode("ascii")).decode("utf-8")
    except Exception:
        return value
