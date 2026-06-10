# SPDX-License-Identifier: MIT WITH Commons-Clause
# Copyright (c) 2026 天枢 Tianshu · 定倾 Dingqing（玄鉴 Xuanjian）
1|"""定倾适配器 — 接入各种系统的即插即用模块。

可用适配器:
    DingqingVoyagerAdapter  — 织星 Pipeline
    DingqingHermesAdapter   — Hermes 对话系统
    DingqingRAG             — 知识检索
    DingqingCompanion       — AI 伴侣/语音助手
    DingqingCodeReview      — 代码审查
    DingqingRLHF            — RLHF 偏好对齐
"""

from .voyager_adapter import DingqingVoyagerAdapter
from .hermes_adapter import DingqingHermesAdapter
from .rag_adapter import DingqingRAG
from .companion_adapter import DingqingCompanion
from .codereview_adapter import DingqingCodeReview
from .rlhf_adapter import DingqingRLHF

__all__ = [
    "DingqingVoyagerAdapter",
    "DingqingHermesAdapter",
    "DingqingRAG",
    "DingqingCompanion",
    "DingqingCodeReview",
    "DingqingRLHF",
]
