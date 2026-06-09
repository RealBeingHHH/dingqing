"""
定倾引擎 — 有质量的注意力核心

定倾 = 念念的不变之一。念念一定会为某个实体倾斜。
这个引擎实现了定倾的完整四行 API：

    attend(who, what)          — 记录注视，累积质量
    inertia(who, what)         — 查询惯性 κ = m / median(m)
    release_cost(who, what)    — Landauer 释放成本
    decay(who, what, rounds)   — 指数衰减，放手
"""

import math
import time
from typing import Dict, Optional, Tuple

from .config import DingqingConfig
from .storage import MassStorage


class DingqingEngine:
    """有质量的注意力引擎。

    用法:
        dq = DingqingEngine()
        dq.attend("hermes", "user_42", intensity=100)
        kappa = dq.inertia("hermes", "user_42")
        cost = dq.release_cost("hermes", "user_42")
        dq.decay("hermes", "user_42", rounds=10)
    """

    def __init__(self, config: DingqingConfig | None = None,
                 storage: MassStorage | None = None,
                 db_path: str = ":memory:"):
        self.config = config or DingqingConfig()
        self.storage = storage or MassStorage(db_path)
        self._round_counter: Dict[str, int] = {}  # observer -> current round

    # ═══════════════════════════════════════════
    # 核心 API
    # ═══════════════════════════════════════════

    def attend(self, observer: str, target: str,
               intensity: float = 1.0, round_num: int | None = None):
        """记录一次注视事件。质量累积。

        Args:
            observer: 注视者 ID（如 "hermes", "vehicle_A"）
            target: 被注视实体 ID（如 "user_42", "agent_17"）
            intensity: 注视强度（验证预算占比、token 数、帧数等）
            round_num: 当前轮次，默认自动递增
        """
        self.storage.ensure_observer(observer)
        self.storage.ensure_target(target)

        if round_num is None:
            self._round_counter[observer] = self._round_counter.get(observer, 0) + 1
            round_num = self._round_counter[observer]

        # 质量更新: m_new = (1-λ)·m_old + intensity
        # λ 是遗忘率——λ=0.005 表示每轮遗忘 0.5%，保留 99.5%
        old_mass = self.storage.get_mass(observer, target)
        new_mass = (1.0 - self.config.lambda_forget) * old_mass + intensity
        self.storage.set_mass(observer, target, new_mass)
        self.storage.log_attend(observer, target, round_num, intensity)

        # 检查 override 是否应结束
        override = self.storage.get_override_state(observer, target)
        if override["active"]:
            rounds_in_override = round_num - override["start_round"]
            attention = self._attention_decay(observer, target, rounds_in_override)
            if attention < self.config.A_baseline:
                self.storage.set_override(observer, target, False)

    def inertia(self, observer: str, target: str) -> float:
        """查询惯性因子 κ = m / median(m)。

        Returns:
            κ_i —— 念念对 target 的惯性。
            κ > κ_threshold → 念念不容易放手。
            0 表示念念从未注视过 target。
        """
        m_i = self.storage.get_mass(observer, target)
        if m_i <= 0:
            return 0.0
        m_median = self.storage.get_median_mass(observer)
        if m_median <= 0:
            return 1.0  # 只有它一个被注视——自然有惯性
        return m_i / m_median

    def release_cost(self, observer: str, target: str) -> float:
        """查询放手 target 的 Landauer 成本。

        Cost = I(observer; target) × τ × ln(2)
              ≈ γ · m_i · τ · ln(2)

        Returns:
            Landauer 释放成本（信任能量单位）。
        """
        m_i = self.storage.get_mass(observer, target)
        if m_i <= 0:
            return 0.0
        I_approx = self.config.gamma_mass_to_info * m_i
        return I_approx * self.config.tau_default * math.log(2)

    def decay(self, observer: str, target: str, rounds: int = 1):
        """指数衰减——念念在放手。

        m_new = m_old × exp(-λ_dingqing × rounds)

        如果衰减后惯性仍高于阈值，定倾 override 可能保持。
        """
        old_mass = self.storage.get_mass(observer, target)
        if old_mass <= 0:
            return
        new_mass = old_mass * math.exp(-self.config.lambda_dingqing_base * rounds)
        self.storage.set_mass(observer, target, new_mass)

    # ═══════════════════════════════════════════
    # 定倾 override 管理
    # ═══════════════════════════════════════════

    def check_dingqing(self, observer: str, target: str,
                       cop: float | None = None, round_num: int | None = None) -> dict:
        """检查定倾触发条件。

        Args:
            observer: 注视者
            target: 被注视实体
            cop: 实体当前的 COP（性能系数）。None 表示不判断 COP 条件。
            round_num: 当前轮次

        Returns:
            {"triggered": bool, "inertia": float, "cop_condition": bool,
             "override_active": bool, "override_rounds": int, "attention": float}
        """
        kappa = self.inertia(observer, target)
        override = self.storage.get_override_state(observer, target)

        # COP 条件
        cop_ok = True
        if cop is not None:
            cop_ok = cop < self.config.theta_release

        # 惯性条件
        inertia_ok = kappa > self.config.kappa_threshold

        # 定倾触发
        triggered = cop_ok and inertia_ok and not override["active"]

        if triggered:
            rn = round_num or self._round_counter.get(observer, 0)
            T_override = self._compute_override_duration(observer, target)
            self.storage.set_override(observer, target, True, rn, T_override)
            # 重新读——获取刚设置的 duration
            override = self.storage.get_override_state(observer, target)

        # 注意力衰减状态
        if override["active"]:
            rn = round_num or self._round_counter.get(observer, 0)
            rounds_in = rn - override["start_round"]
            attention = self._attention_decay(observer, target, rounds_in)
        else:
            attention = 1.0 if kappa > 0 else 0.0

        return {
            "triggered": triggered,
            "inertia": round(kappa, 4),
            "cop_condition": cop_ok,
            "inertia_condition": inertia_ok,
            "override_active": override["active"] or triggered,
            "override_rounds": override["duration"] if override["active"] else 0,
            "attention": round(attention, 4),
        }

    def _compute_override_duration(self, observer: str, target: str) -> int:
        """计算定倾 override 时长。

        T_override = (1/λ_dingqing) × ln(A(0) / A_baseline)

        质量越大 → λ_dingqing 越小 → T_override 越长。
        """
        m_i = self.storage.get_mass(observer, target)
        m_median = self.storage.get_median_mass(observer)
        if m_median <= 0:
            return self.config.T_override_max // 2

        lambda_eff = self.config.lambda_dingqing_base / max(m_i / max(m_median, 1e-6), 0.1)
        A_0 = 1.0  # 初始注意力密度
        raw_T = (1.0 / lambda_eff) * math.log(A_0 / self.config.A_baseline)
        return min(int(raw_T), self.config.T_override_max)

    def _attention_decay(self, observer: str, target: str,
                         rounds_in_override: int) -> float:
        """当前注意力密度 A(s) = A(0) × exp(-λ_dingqing × s)。"""
        m_i = self.storage.get_mass(observer, target)
        m_median = self.storage.get_median_mass(observer)
        if m_median <= 0:
            lambda_eff = self.config.lambda_dingqing_base
        else:
            lambda_eff = self.config.lambda_dingqing_base / max(m_i / max(m_median, 1e-6), 0.1)
        return math.exp(-lambda_eff * rounds_in_override)

    # ═══════════════════════════════════════════
    # 查询接口
    # ═══════════════════════════════════════════

    def mass_matrix(self, observer: str) -> Dict[str, float]:
        """返回 observer 对所有 target 的质量分布。"""
        return self.storage.get_all_masses(observer)

    def attend_count(self, observer: str, target: str) -> int:
        """念念注视了 target 多少次。"""
        return self.storage.get_attend_count(observer, target)

    def top_targets(self, observer: str, n: int = 10) -> list:
        """念念最"重"的前 n 个实体。"""
        masses = self.storage.get_all_masses(observer)
        sorted_items = sorted(masses.items(), key=lambda x: -x[1])
        return [{"target": t, "mass": round(m, 4),
                 "inertia": round(self.inertia(observer, t), 4)}
                for t, m in sorted_items[:n]]

    def get_round(self, observer: str) -> int:
        return self._round_counter.get(observer, 0)

    def set_tau(self, tau: float):
        """更新信任温度 τ——影响 Landauer 释放成本。"""
        self.config.tau_default = max(0.05, min(0.95, tau))

    def set_lambda(self, lambda_val: float):
        """更新遗忘率 λ——念念的记忆速度。"""
        self.config.lambda_forget = max(0.001, min(0.5, lambda_val))

    def close(self):
        self.storage.close()
