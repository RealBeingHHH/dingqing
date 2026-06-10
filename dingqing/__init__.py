# SPDX-License-Identifier: MIT WITH Commons-Clause
# Copyright (c) 2026 天枢 Tianshu · 定倾 Dingqing（玄鉴 Xuanjian）
"""
定倾 — 有质量的注意力引擎

定倾 = 念念的不变之一。念念一定会为某个实体倾斜。

用法:
    from dingqing import DingqingEngine

    dq = DingqingEngine()
    dq.attend("hermes", "user_42")
    kappa = dq.inertia("hermes", "user_42")
    cost = dq.release_cost("hermes", "user_42")
    dq.decay("hermes", "user_42", rounds=10)
"""

from .engine import DingqingEngine
from .config import DingqingConfig
from .storage import MassStorage

__all__ = ["DingqingEngine", "DingqingConfig", "MassStorage"]
