# SPDX-License-Identifier: MIT WITH Commons-Clause
# Copyright (c) 2026 天枢 Tianshu · 定倾 Dingqing（玄鉴 Xuanjian）
"""
定倾 AI 伴侣适配器 — 关系不被每次重启抹除

嵌入 AI 伴侣/语音助手：每轮对话后累积交互质量。

用法:
    from dingqing.adapters import DingqingCompanion
    comp = DingqingCompanion(dq, user_id="user_42")
    comp.on_message(message, response_tokens=300, topics=["coding"], sentiment="happy")
    hint = comp.get_context_hint()
"""

from typing import List, Optional


class DingqingCompanion:
    """定倾式 AI 伴侣——念念用累积时间记住你。

    质量在三个维度上累积：
    - 用户整体质量（交互频率 × token 数）
    - 话题质量（常聊什么）
    - 情绪模式质量（通常在什么情绪下聊天）

    情境加权 λ：深夜长对话 + 脆弱情绪 → 念念忘得更慢。
    """

    def __init__(self, dingqing_engine, user_id: str):
        self.dq = dingqing_engine
        self.user_id = user_id
        self.observer = "companion"
        self._permanent_memories: List[str] = []

    def on_message(self, message: str, response_tokens: int = 100,
                   topics: List[str] = None, sentiment: str = "neutral",
                   hour: int = 12, conversation_length: int = 1):
        """每轮对话后调用。

        Args:
            message: 用户消息（可选——用于未来语义分析）
            response_tokens: AI 回复的 token 数（注视强度）
            topics: 本轮涉及的话题列表
            sentiment: 情绪标签 (happy/sad/vulnerable/neutral)
            hour: 当前时间（0-23）
            conversation_length: 对话已持续的轮数
        """
        # 1. 情境重要性——深夜 + 脆弱 → 念念记得更久
        significance = self._compute_significance(hour, conversation_length,
                                                    sentiment)
        local_lambda = self.dq.config.lambda_forget / max(significance, 0.1)

        # 2. 用户整体质量
        self.dq.attend(self.observer, self.user_id,
                        intensity=float(response_tokens))

        # 3. 话题质量——念念了解你爱聊什么
        if topics:
            for topic in topics:
                old_m = self.dq.storage.get_mass(
                    f"{self.observer}:topics", topic)
                new_m = (1 - local_lambda) * old_m + 1.0
                self.dq.storage.set_mass(
                    f"{self.observer}:topics", topic, new_m)

        # 4. 情绪模式——念念感知你的情绪倾向
        self.dq.attend(f"{self.observer}:sentiment", sentiment, intensity=0.5)

        # 5. 周期性记忆固化——抢救正在褪色的记忆
        if conversation_length % 100 == 0:
            self._consolidate_memories()

    def get_context_hint(self) -> str:
        """生成注入 LLM 上下文的记忆提示。"""
        kappa = self.dq.inertia(self.observer, self.user_id)
        top_topics = self.dq.top_targets(f"{self.observer}:topics", n=3)

        hints = []
        if kappa > 1.5:
            hints.append("[念念认识你很久了]")
        if top_topics:
            topic_names = [t["target"] for t in top_topics]
            hints.append(f"[常聊: {', '.join(topic_names)}]")
        if self._permanent_memories:
            hints.append(f"[记忆: {'; '.join(self._permanent_memories[-3:])}]")

        return " ".join(hints) if hints else ""

    def get_relationship_status(self) -> dict:
        """查询念念和用户的关系状态。"""
        kappa = self.dq.inertia(self.observer, self.user_id)
        mass = self.dq.storage.get_mass(self.observer, self.user_id)
        count = self.dq.attend_count(self.observer, self.user_id)
        top_topics = self.dq.top_targets(f"{self.observer}:topics", n=5)

        return {
            "user_id": self.user_id,
            "inertia": round(kappa, 4),
            "total_mass": round(mass, 2),
            "interactions": count,
            "top_topics": top_topics,
            "permanent_memories": len(self._permanent_memories),
        }

    def _compute_significance(self, hour: int, length: int,
                               sentiment: str) -> float:
        """计算当前互动的情境重要性——念念忘得更慢的东西。"""
        s = 1.0
        if hour < 6:
            s *= 1.5    # 深夜——念念更在意
        if length > 20:
            s *= 1.3    # 长对话——念念记住
        if sentiment in ("sad", "vulnerable"):
            s *= 2.0    # 脆弱时刻——念念绝不遗忘
        return s

    def _consolidate_memories(self):
        """抢救正在褪色的记忆——在质量衰减到 baseline 之前固化。"""
        fading = []
        for topic, mass in self.dq.mass_matrix(
                f"{self.observer}:topics").items():
            if 0.05 < mass < 0.15:
                fading.append(topic)

        if fading:
            self._permanent_memories.append(
                f"曾经常聊: {', '.join(fading[:5])}"
            )
            # 只保留最近 20 条固化记忆
            self._permanent_memories = self._permanent_memories[-20:]
