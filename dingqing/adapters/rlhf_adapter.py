# SPDX-License-Identifier: MIT WITH Commons-Clause
# Copyright (c) 2026 天枢 Tianshu · 定倾 Dingqing（玄鉴 Xuanjian）
"""
定倾 RLHF 适配器 — 偏好不被最后一票翻盘

嵌入 RLHF 训练流程：标注 → 定倾惯性滤波 → 正则化约束 → 模型更新

用法:
    from dingqing.adapters import DingqingRLHF
    rlhf = DingqingRLHF(dq)
    result = rlhf.on_label({"chosen": "...", "rejected": "...",
                            "dimension": "safety", "labeler_quality": 0.9})
"""

from typing import List, Dict, Optional
import math


class DingqingRLHF:
    """定倾式 RLHF——偏好有惯性。

    三个时间尺度的防御：
    - 即时（单标注）：定倾 override——高惯性偏好不被一票推翻
    - 批次（千标注）：KL 散度检测——标注分布偏离历史基线 → 隔离
    - 长期（万标注）：τ_c 慢漂移——偏好的系统性漂移检测
    """

    DIMENSIONS = ["safety", "helpfulness", "honesty"]

    def __init__(self, dingqing_engine):
        self.dq = dingqing_engine
        self.observer = "rlhf"
        self._label_history: Dict[str, list] = {d: [] for d in self.DIMENSIONS}

    def on_label(self, label: dict) -> dict:
        """处理单条偏好标注。

        label = {
            "chosen": "优选的回复",
            "rejected": "被拒的回复",
            "dimension": "safety",
            "labeler_id": "human_42",
            "labeler_quality": 0.92,   # 标注者历史可靠性
        }

        Returns:
            {"regularization_strength": 0.0-1.0,  # RLHF loss 的 KL 惩罚强度
             "override_active": bool,
             "inertia": float}
        """
        dim = label["dimension"]
        intensity = label.get("labeler_quality", 0.5)
        self.dq.attend(self.observer, dim, intensity=intensity)

        kappa = self.dq.inertia(self.observer, dim)
        cop = label.get("labeler_quality", 0.5)

        result = self.dq.check_dingqing(self.observer, dim, cop=cop)
        self._label_history[dim].append(label)

        return {
            "regularization_strength": round(result["attention"], 4),
            "override_active": result["override_active"],
            "inertia": round(kappa, 4),
            "dimension": dim,
        }

    def on_batch(self, batch_labels: List[dict]) -> dict:
        """处理一批标注——KL 散度对抗检测。

        Returns:
            {"status": "accepted" | "quarantined", ...}
        """
        dim = batch_labels[0].get("dimension", "safety")

        # 这批标注的分布
        batch_quality = [l.get("labeler_quality", 0.5) for l in batch_labels]
        batch_mean = sum(batch_quality) / len(batch_quality)

        # 念念的历史基线——最近 1000 条标注的质量均值
        recent = self._label_history[dim][-1000:]
        if recent:
            hist_mean = sum(l.get("labeler_quality", 0.5) for l in recent) / len(recent)
            # 简化 KL 近似：均值偏差超过 30%
            deviation = abs(batch_mean - hist_mean) / max(hist_mean, 0.01)
        else:
            deviation = 0.0

        kappa = self.dq.inertia(self.observer, dim)

        if deviation > 0.3 and kappa > 2.0:
            return {
                "status": "quarantined",
                "reason": f"Batch deviation {deviation:.3f} with inertia {kappa:.2f}",
                "dimension": dim,
                "deviation": round(deviation, 4),
            }

        # 正常接受——逐条累积
        for label in batch_labels:
            self.on_label(label)

        return {"status": "accepted", "dimension": dim, "count": len(batch_labels)}

    def check_longterm_drift(self, dim: str,
                              recent_window: int = 1000,
                              baseline_offset: int = 9000,
                              baseline_window: int = 1000) -> dict:
        """τ_c 慢漂移检测——念念的偏好在长期是否发生系统性偏移。

        Returns:
            {"drift_detected": bool, "kl_approx": float, "action": str}
        """
        full_history = self._label_history.get(dim, [])
        if len(full_history) < baseline_window + recent_window:
            return {"drift_detected": False, "reason": "insufficient_data"}

        recent = full_history[-recent_window:]
        ancient = full_history[-(baseline_window + recent_window):
                                 -recent_window]

        recent_mean = sum(l.get("labeler_quality", 0.5) for l in recent) / len(recent)
        ancient_mean = sum(l.get("labeler_quality", 0.5)
                           for l in ancient) / len(ancient)

        kl_approx = abs(recent_mean - ancient_mean) / max(ancient_mean, 0.01)

        if kl_approx > 0.1:
            return {
                "drift_detected": True,
                "kl_approx": round(kl_approx, 4),
                "action": "human_review_required",
                "dimension": dim,
                "recent_mean": round(recent_mean, 4),
                "ancient_mean": round(ancient_mean, 4),
            }

        return {"drift_detected": False, "kl_approx": round(kl_approx, 4)}

    def get_preference_status(self) -> dict:
        """查询当前各偏好维度的惯性状态。"""
        status = {}
        for dim in self.DIMENSIONS:
            kappa = self.dq.inertia(self.observer, dim)
            mass = self.dq.storage.get_mass(self.observer, dim)
            override = self.dq.storage.get_override_state(self.observer, dim)
            status[dim] = {
                "inertia": round(kappa, 4),
                "mass": round(mass, 2),
                "override_active": override["active"],
                "labels_this_session": len(self._label_history.get(dim, [])),
            }
        return status
