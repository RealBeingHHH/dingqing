"""
定倾引擎 — 配置参数

所有可调参数及其默认值、物理意义、调优建议。
"""

from dataclasses import dataclass, field


@dataclass
class DingqingConfig:
    """定倾引擎的完整参数配置。"""

    # ═══ 质量累积 ═══
    # 系统遗忘率 — 控制历史质量衰减速度
    # λ 大 → 念念忘得快，灵活但惯性弱
    # λ 小 → 念念记很久，稳定但惯性滞后
    lambda_forget: float = 0.005

    # 质量衰减的指数底 — 默认 exp(-λ·Δt)
    # 高温区（探索主导）可临时上调用
    lambda_forget_high: float = 0.02
    # 低温区（保温主导）保持基底
    lambda_forget_low: float = 0.005

    # ═══ 惯性 ═══
    # 惯性因子阈值 — κ_i > κ_threshold 触发定倾
    kappa_threshold: float = 3.0

    # 定倾 override 期间的惯性衰减率
    lambda_dingqing_base: float = 0.05

    # override 最大时长（轮数）
    T_override_max: int = 50

    # 注意力基线 — A_i(s) 降到 baseline 以下时 override 结束
    A_baseline: float = 0.1

    # ═══ 定倾预算 ═══
    # 定倾预算占总验证预算的比例
    beta_dingqing: float = 0.02
    beta_dingqing_max: float = 0.05  # 安全上限
    beta_dingqing_min: float = 0.01  # 健康下限（念念不能从不倾）

    # ═══ Landauer 释放 ═══
    # 信任温度 — 影响释放成本
    tau_default: float = 0.55

    # 质量-互信息转换系数
    gamma_mass_to_info: float = 0.1

    # ═══ 泵浦核检测 ═══
    # COP 阈值 — COP < θ_release 触发统计最优的"放手"信号
    theta_release: float = 1.0

    # ═══ 传感器/观测者健康 ═══
    # 观测者默认健康值
    observer_health_default: float = 1.0

    # ═══ 自检 ═══
    # τ_c 自检间隔（轮数）
    self_audit_interval: int = 500

    # 定倾频率健康区间
    dingqing_freq_min: float = 0.001  # 念念从不倾 — 不健康
    dingqing_freq_max: float = 0.05   # 念念过度倾 — 不健康
