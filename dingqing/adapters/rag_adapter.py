# SPDX-License-Identifier: MIT WITH Commons-Clause
# Copyright (c) 2026 天枢 Tianshu · 定倾 Dingqing（玄鉴 Xuanjian）
"""
定倾 RAG 适配器 — 知识检索不被瞬间挤出

嵌入 RAG pipeline：向量搜索 → 定倾质量偏置 → reranker → top-10

用法:
    from dingqing.adapters import DingqingRAG
    rag = DingqingRAG(dq)
    docs = rag.retrieve(query_embedding, query_type="exploratory")
    rag.record_click(doc_id, user_quality=0.9)
"""

from typing import List, Optional


class DingqingRAG:
    """定倾式 RAG 检索——文档有质量的记忆。

    定倾不替代向量搜索。定倾在向量搜索之后、reranker 之前
    插入一个极小的质量偏置（α=0.01-0.06），让老朋友在边缘处
    多一个"被再看一眼"的机会。
    """

    def __init__(self, dingqing_engine, alpha_factual: float = 0.01,
                 alpha_exploratory: float = 0.06, alpha_default: float = 0.04):
        self.dq = dingqing_engine
        self.observer = "rag_system"
        self.alpha = {
            "factual": alpha_factual,
            "exploratory": alpha_exploratory,
        }
        self.alpha_default = alpha_default

    def retrieve(self, candidates: list, query_type: str = "default",
                 top_k: int = 10) -> list:
        """对向量搜索返回的候选列表应用定倾质量偏置。

        Args:
            candidates: [{"id": str, "similarity": float}, ...]
            query_type: "factual" | "exploratory" | "default"
            top_k: 返回数量

        Returns:
            按 final_score 降序排列的候选列表
        """
        alpha = self.alpha.get(query_type, self.alpha_default)

        for doc in candidates:
            kappa = self.dq.inertia(self.observer, doc["id"])
            doc["inertia"] = round(kappa, 4)
            doc["final_score"] = doc["similarity"] * (1 + alpha * kappa)

        candidates.sort(key=lambda d: -d["final_score"])
        return candidates[:top_k]

    def record_click(self, doc_id: str, user_quality: float = 0.5):
        """用户点击文档——累积质量。

        点击者的可信度影响质量增量：
        - 可信用户（高历史质量）→ 给文档更多质量
        - 可疑用户（新账号/随机点击）→ 给更少质量
        """
        intensity = max(0.1, user_quality)
        self.dq.attend(self.observer, doc_id, intensity=intensity)

    def record_ignore(self, doc_id: str):
        """文档被展示但未点击——质量微衰减。"""
        self.dq.decay(self.observer, doc_id, rounds=2)

    def get_doc_quality(self, doc_id: str) -> dict:
        """查询文档的当前质量状态。"""
        kappa = self.dq.inertia(self.observer, doc_id)
        mass = self.dq.storage.get_mass(self.observer, doc_id)
        clicks = self.dq.attend_count(self.observer, doc_id)
        return {"doc_id": doc_id, "mass": round(mass, 2),
                "inertia": round(kappa, 4), "clicks": clicks}

    def detect_seo_anomaly(self, doc_id: str, threshold: float = 2.0) -> bool:
        """检测异常点击暴增——可能是 SEO 攻击。"""
        recent = self.dq.storage.get_recent_intensity(
            self.observer, doc_id, window=20)
        # 用滑动窗口的均值作为基线近似
        all_masses = self.dq.mass_matrix(self.observer)
        avg_recent = sum(all_masses.values()) / max(len(all_masses), 1)
        return recent > threshold * avg_recent / 20
