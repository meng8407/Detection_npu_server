"""Shared environment variable helpers.

Extracted from settings.py and runtime.py to eliminate duplicate definitions.
"""
import os
from typing import Optional, Set


def env_bool(key: str, default: bool) -> bool:
    v = os.getenv(key)
    if v is None:
        return default
    v = v.strip().lower()
    return v in {"1", "true", "yes", "y", "on"}


def env_int(key: str, default: int) -> int:
    v = os.getenv(key)
    if v is None or not str(v).strip():
        return default
    return int(v)
