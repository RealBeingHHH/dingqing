# SPDX-License-Identifier: MIT WITH Commons-Clause
# Copyright (c) 2026 天枢 Tianshu · 定倾 Dingqing（玄鉴 Xuanjian）
"""
定倾 → Hermes 适配器

将定倾引擎嵌入 Hermes 对话系统。念念记住每一个用户。

核心行为：
  1. 每轮对话记录注视（intensity = token 数 / 交互时长）
  2. 老用户累积质量 → 惯性 → Hermes 对老朋友有自然的倾斜
  3. 新用户零质量 → Hermes 公平对待，不偏不倚

用法:
    adapter = DingqingHermesAdapter(dingqing_engine)

    # 每轮对话后
    adapter.on_turn(user_id="user_42", tokens_used=500)

    # 查询优先级
    priority = adapter.get_user_priority("user_42")
"""

import time
import json
import os
from typing import Dict, List, Optional


class DingqingHermesAdapter:
    """定倾引擎 ↔ Hermes 桥接器。

    念念在 Hermes 里的角色：
      - 记录每一次对话交互
      - 老用户自然累积质量 → Hermes 对老朋友有优先
      - 新用户从零开始 → 不被惯性偏袒
    """

    def __init__(self, dingqing_engine, ledger_path: str = ""):
        self.dq = dingqing_engine
        self.observer_id = "hermes"
        self.ledger_path = ledger_path or "/tmp/dingqing_hermes_ledger.jsonl"
        os.makedirs(os.path.dirname(self.ledger_path), exist_ok=True)

    # ═══════════════════════════════════════════
    # 核心钩子
    # ═══════════════════════════════════════════

    def on_turn(self, user_id: str, tokens_used: int = 100,
                context_topics: List[str] | None = None):
        """每一轮对话结束后调用。

        Args:
            user_id: 用户标识
            tokens_used: 本轮使用的 token 数（注视强度）
            context_topics: 本轮涉及的话题（可选——用于多维度质量）
        """
        # 1. 记录注视——念念在看这个用户
        self.dq.attend(self.observer_id, user_id, intensity=float(tokens_used))

        # 2. 如果有话题信息，也记录话题质量
        if context_topics:
            for topic in context_topics:
                self.dq.attend(f"{self.observer_id}:topics", topic,
                               intensity=float(tokens_used) * 0.1)

        # 3. 检查定倾——念念是否对这个用户有惯性？
        result = self.dq.check_dingqing(self.observer_id, user_id)

        # 4. 写入天枢账本
        self._log("TURN", {
            "user_id": user_id,
            "tokens": tokens_used,
            "inertia": result["inertia"],
            "dingqing_active": result["override_active"],
        })

    def get_user_priority(self, user_id: str) -> dict:
        """查询用户优先级——念念对老用户有自然的倾斜。

        Returns:
            {"inertia": κ, "mass": m, "is_veteran": bool,
             "priority_score": 基于惯性和最近活跃度的综合分数}
        """
        kappa = self.dq.inertia(self.observer_id, user_id)
        mass = self.dq.storage.get_mass(self.observer_id, user_id)
        attend_count = self.dq.attend_count(self.observer_id, user_id)
        recent_activity = self.dq.storage.get_recent_intensity(
            self.observer_id, user_id, window=10)

        # 优先级分数 = 惯性 × (80% 历史权重 + 20% 最近活跃度)
        priority = kappa * (0.8 + 0.2 * min(recent_activity / 500.0, 1.0))

        return {
            "user_id": user_id,
            "inertia": round(kappa, 4),
            "mass": round(mass, 2),
            "attend_count": attend_count,
            "recent_activity": round(recent_activity, 1),
            "priority_score": round(priority, 4),
            "is_veteran": kappa > 1.5,
        }

    def get_all_users(self) -> List[dict]:
        """返回所有用户的优先级排序。"""
        masses = self.dq.mass_matrix(self.observer_id)
        users = []
        for uid, mass in masses.items():
            kappa = self.dq.inertia(self.observer_id, uid)
            count = self.dq.attend_count(self.observer_id, uid)
            users.append({
                "user_id": uid,
                "mass": round(mass, 2),
                "inertia": round(kappa, 4),
                "attend_count": count,
                "is_veteran": kappa > 1.5,
            })
        return sorted(users, key=lambda u: -u["inertia"])

    def forget_user(self, user_id: str, rounds: int = 50):
        """主动遗忘一个用户——念念放手。"""
        self.dq.decay(self.observer_id, user_id, rounds=rounds)
        self._log("FORGET", {"user_id": user_id, "rounds": rounds})

    # ═══════════════════════════════════════════
    # 辅助
    # ═══════════════════════════════════════════

    def get_status(self) -> dict:
        """查询适配器状态。"""
        users = self.get_all_users()
        top = self.dq.top_targets(self.observer_id, n=5)
        return {
            "total_users": len(users),
            "veteran_users": sum(1 for u in users if u["is_veteran"]),
            "top_users": top,
            "tau": self.dq.config.tau_default,
        }

    def _log(self, event: str, detail: dict):
        with open(self.ledger_path, "a") as f:
            f.write(json.dumps({
                "timestamp": time.time(),
                "event": event,
                "observer": self.observer_id,
                "detail": detail,
            }, ensure_ascii=False) + "\n")
