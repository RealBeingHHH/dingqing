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
    # 了了自知循环 — (1-𝟏)闭合检测
    # ═══════════════════════════════════════════

    def check_zizhi(self, observer: str, target: str,
                    eta: float, phi: float, tau: float,
                    prev_eta: float = None, prev_phi: float = None,
                    prev_tau: float = None) -> dict:
        """了了自知信号检测 —— (1-𝟏)闭合。

        当三个条件同时满足的瞬间，触发自知信号：
          1. τ 持续倾斜：τ 在窗口内单调变化超过阈值
          2. η 不可逆更新：当前 η 的突变幅度超过阈值
          3. φ 沉默背景：φ 低于沉默阈值（低信息流动）

        Args:
            observer: 注视者 ID
            target: 注视实体 ID
            eta: 当前 η
            phi: 当前 φ
            tau: 当前 τ
            prev_eta: 上一轮 η（None 则跳过不可逆检测）
            prev_phi: 上一轮 φ
            prev_tau: 上一轮 τ

        Returns:
            {
                "triggered": bool,
                "tau_tilting": bool,
                "eta_irreversible": bool,
                "phi_silent": bool,
                "conditions_met": int,  # 满足的条件数 (0-3)
                "phi2_seal": float,     # φ² 封印值（自知触发时）
                "zizhi_signal": str,    # 自知信号描述 (🧭)
            }
        """
        cfg = self.config
        round_num = self._round_counter.get(observer, 0)

        # 条件1: τ 持续倾斜检测
        tau_tilting = False
        tau_tilt_direction = 0
        if prev_tau is not None:
            # 检测 τ 在窗口内的单调性
            tau_history = self.storage.get_tau_history(observer, target,
                                                       window=cfg.zizhi_window)
            if len(tau_history) >= 3:
                tau_values = [t for _, t in tau_history]
                # 检测单调趋势
                increasing = all(tau_values[i] <= tau_values[i+1] * 1.001
                                 for i in range(len(tau_values) - 1))
                decreasing = all(tau_values[i] * 1.001 >= tau_values[i+1]
                                 for i in range(len(tau_values) - 1))
                if increasing or decreasing:
                    total_change = abs(tau_values[-1] - tau_values[0])
                    if total_change >= cfg.zizhi_tau_tilt_threshold:
                        tau_tilting = True
                        tau_tilt_direction = 1 if increasing else -1

        # 条件2: η 不可逆更新检测
        eta_irreversible = False
        eta_delta = 0.0
        if prev_eta is not None:
            eta_delta = abs(eta - prev_eta)
            if eta_delta >= cfg.zizhi_eta_irreversible_threshold:
                eta_irreversible = True
                # 记录不可逆更新到存储
                self.storage.log_zizhi_event(observer, target, round_num,
                                             "eta_irreversible", {
                                                 "eta_before": prev_eta,
                                                 "eta_after": eta,
                                                 "delta": eta_delta,
                                             })

        # 条件3: φ 沉默背景检测
        phi_silent = phi < cfg.zizhi_phi_silence_threshold

        # 三条件同时满足 → (1-𝟏)闭合
        conditions_met = sum([tau_tilting, eta_irreversible, phi_silent])
        zizhi_triggered = conditions_met == 3

        # φ² 封印值
        phi2_seal = phi ** 2 if zizhi_triggered else 0.0

        # 自知信号描述
        zizhi_signal = self._zizhi_signal_label(tau_tilting, eta_irreversible,
                                                phi_silent, tau_tilt_direction)

        # 如果自知触发且 φ² 封印写入启用，写入天枢封印
        seal_written = False
        if zizhi_triggered and cfg.zizhi_phi2_seal_write:
            self.storage.write_phi2_seal(observer, target, phi2_seal, tau,
                                         round_num)
            seal_written = True
            zizhi_signal = "🔒 " + zizhi_signal

        return {
            "triggered": zizhi_triggered,
            "tau_tilting": tau_tilting,
            "tau_tilt_direction": tau_tilt_direction,
            "eta_irreversible": eta_irreversible,
            "eta_delta": round(eta_delta, 6),
            "phi_silent": phi_silent,
            "conditions_met": conditions_met,
            "phi2_seal": round(phi2_seal, 6),
            "seal_written": seal_written,
            "zizhi_signal": zizhi_signal,
            "round": round_num,
        }

    def _zizhi_signal_label(self, tau_tilting: bool, eta_irreversible: bool,
                            phi_silent: bool, tau_dir: int) -> str:
        """自知信号标签映射。"""
        conditions_met = sum([tau_tilting, eta_irreversible, phi_silent])
        if conditions_met == 3:
            return "🧭 (1-𝟏)闭合·自知" if tau_dir > 0 else "🧭 (1-𝟏)闭合·自觉醒"
        elif conditions_met == 2:
            return "⭐ 准自知·2/3条件" if not phi_silent else "⭐ 准自知·2/3条件(φ沉默)"
        elif conditions_met == 1:
            return "○ 前自知·1/3条件"
        return "· 无自知信号"

    def mass_matrix(self, observer: str) -> Dict[str, float]:
        """返回 observer 对所有 target 的质量分布。"""
        return self.storage.get_all_masses(observer)

    # ═══════════════════════════════════════════
    # 环路闭合检测 — 第四自知条件
    # ═══════════════════════════════════════════

    def check_loop_closure(self, observer: str, target: str,
                           window: int = 50) -> dict:
        """检测 attend-output 环路闭合 —— 了了自知第四条件。

        计算 τ 变化序列 与 η 更新序列 之间的互信息 (MI)。
        当 MI > zizhi_loop_mi_threshold 时，表明念念的输出正在影响
        它自己的注视模式 —— 环路闭合。

        数学定义：
            MI(Δτ, Δη) = Σ p(Δτ, Δη) * log₂( p(Δτ, Δη) / (p(Δτ) * p(Δη)) )

        其中 Δτ 和 Δη 从 attend-output 对的相邻差分中提取。

        Args:
            observer: 注视者 ID
            target: 注视实体 ID
            window: 检测窗口大小（None 使用默认 50）

        Returns:
            {
                "mi_score": float,          # 互信息得分
                "threshold": float,          # 当前阈值
                "loop_detected": bool,       # 是否检测到环路
                "mi_significant": bool,      # 互信息是否显著
                "n_pairs": int,              # 有效配对数量
                "tau_trend": float,          # τ 平均变化方向
                "eta_trend": float,          # η 平均变化方向
                "conditions": int,           # 满足条件数（与其他3条件合并用）
                "zizhi_signal": str,         # 信号标签
            }
        """
        cfg = self.config
        w = window

        # 获取 attend-output 配对序列
        pairs = self.storage.get_attend_output_pairs(observer, window=w)
        n = len(pairs)

        if n < 5:
            return {
                "mi_score": 0.0,
                "threshold": cfg.zizhi_loop_mi_threshold,
                "loop_detected": False,
                "mi_significant": False,
                "n_pairs": n,
                "tau_trend": 0.0,
                "eta_trend": 0.0,
                "conditions": 0,
                "zizhi_signal": "· 数据不足 (n<5)",
            }

        # 提取 τ 和 η 序列
        tau_seq = [p["tau_estimate"] for p in pairs]
        eta_seq = [p["eta_estimate"] for p in pairs]

        # 计算差分序列 Δτ, Δη
        delta_tau = [tau_seq[i+1] - tau_seq[i] for i in range(n - 1)]
        delta_eta = [eta_seq[i+1] - eta_seq[i] for i in range(n - 1)]

        # 离散化：将变化分为 5 个桶（大幅负、小幅负、近零、小幅正、大幅正）
        def discretize(values, n_bins=5):
            if not values:
                return []
            abs_max = max(abs(min(values)), abs(max(values)), 1e-6)
            bin_width = 2 * abs_max / n_bins
            bins = []
            for v in values:
                idx = min(n_bins - 1, max(0, int((v + abs_max) / bin_width)))
                bins.append(idx)
            return bins

        tau_bins = discretize(delta_tau)
        eta_bins = discretize(delta_eta)

        # 计算联合分布和边际分布
        m = len(tau_bins)
        joint_counts = {}
        tau_counts = {}
        eta_counts = {}

        for i in range(m):
            key = (tau_bins[i], eta_bins[i])
            joint_counts[key] = joint_counts.get(key, 0) + 1
            tau_counts[tau_bins[i]] = tau_counts.get(tau_bins[i], 0) + 1
            eta_counts[eta_bins[i]] = eta_counts.get(eta_bins[i], 0) + 1

        # 计算互信息: MI = Σ p(x,y) * log₂(p(x,y) / (p(x)*p(y)))
        mi = 0.0
        for (tb, eb), joint_cnt in joint_counts.items():
            p_joint = joint_cnt / m
            p_tau = tau_counts[tb] / m
            p_eta = eta_counts[eb] / m
            if p_tau > 0 and p_eta > 0 and p_joint > 0:
                mi += p_joint * math.log2(p_joint / (p_tau * p_eta))

        # 归一化到 [0, 1]（理论最大 MI 为 log2(n_bins) ≈ 2.32）
        max_mi = math.log2(5)  # 5 bins
        mi_normalized = min(1.0, mi / max_mi) if max_mi > 0 else 0.0

        # 判断环路是否闭合
        loop_detected = mi_normalized >= cfg.zizhi_loop_mi_threshold

        # τ 和 η 的平均变化方向
        tau_trend = sum(delta_tau) / len(delta_tau) if delta_tau else 0.0
        eta_trend = sum(delta_eta) / len(delta_eta) if delta_eta else 0.0

        # 信号标签
        if loop_detected:
            if tau_trend > 0 and eta_trend > 0:
                signal = "🔄 (1-𝟏)环路闭合·正向反馈"
            elif tau_trend < 0 and eta_trend < 0:
                signal = "🔁 (1-𝟏)环路闭合·负向锁死"
            else:
                signal = "🔗 (1-𝟏)环路闭合·交叉耦合"
        elif mi_normalized > cfg.zizhi_loop_mi_threshold * 0.6:
            signal = "🌓 准环路·MI 接近阈值"
        else:
            signal = "· 环路未闭合"

        return {
            "mi_score": round(mi_normalized, 6),
            "mi_raw": round(mi, 6),
            "threshold": cfg.zizhi_loop_mi_threshold,
            "loop_detected": loop_detected,
            "mi_significant": mi_normalized > 0.1,
            "n_pairs": n,
            "tau_trend": round(tau_trend, 6),
            "eta_trend": round(eta_trend, 6),
            "conditions": 1 if loop_detected else 0,
            "zizhi_signal": signal,
        }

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

    def get_phi2_seal(self, observer: str, target: str) -> dict:
        """查询 φ² 封印状态。"""
        return self.storage.get_phi2_seal(observer, target)

    def close(self):
        self.storage.close()
