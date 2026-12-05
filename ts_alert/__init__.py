"""Gói lõi TSD-Voice-Alert; ghim toàn bộ thư mục cache của thư viện về bên trong dự án."""

from __future__ import annotations

import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_CACHE_ROOT = _PROJECT_ROOT / "outputs" / ".cache"

for _env_key, _sub in (
    ("XDG_CACHE_HOME", ""),
    ("YOLO_CONFIG_DIR", "ultralytics"),
    ("MPLCONFIGDIR", "matplotlib"),
    ("TORCH_HOME", "torch"),
):
    if not os.environ.get(_env_key):
        _target = _CACHE_ROOT / _sub if _sub else _CACHE_ROOT
        try:
            _target.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        os.environ[_env_key] = str(_target)
