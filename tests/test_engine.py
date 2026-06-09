"""
定倾引擎 — 测试套件

验证：
  1. 核心 API（attend, inertia, release_cost, decay）
  2. 质量累积与衰减的正确性
  3. 定倾触发条件（COP < θ_release + κ > κ_threshold）
  4. override 注意力指数衰减
  5. 不对称质量分布（定理一）
  6. 惯性 = 质量 / 中位质量（定理二）
  7. Landauer 释放成本与质量正比（定理二）
  8. 定倾必然触发（定理三——在合理时间内必然出现）
  9. 多观测者并发
  10. 持久化存储恢复
"""

import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dingqing import DingqingEngine, DingqingConfig


def test_core_api():
    """核心四行 API 的基本功能。"""
    dq = DingqingEngine()

    # attend
    dq.attend("hermes", "agent_42", intensity=1.0)
    dq.attend("hermes", "agent_42", intensity=1.5)
    dq.attend("hermes", "agent_17", intensity=0.2)

    # inertia
    kappa_42 = dq.inertia("hermes", "agent_42")
    kappa_17 = dq.inertia("hermes", "agent_17")
    assert kappa_42 > kappa_17, f"agent_42 质量更高应有更大惯性: {kappa_42} vs {kappa_17}"

    # stranger
    assert dq.inertia("hermes", "stranger") == 0.0

    # release_cost
    cost_42 = dq.release_cost("hermes", "agent_42")
    cost_17 = dq.release_cost("hermes", "agent_17")
    assert cost_42 > cost_17, f"agent_42 质量更高应有更高释放成本: {cost_42} vs {cost_17}"

    # decay
    mass_before = dq.storage.get_mass("hermes", "agent_42")
    dq.decay("hermes", "agent_42", rounds=10)
    mass_after = dq.storage.get_mass("hermes", "agent_42")
    assert mass_after < mass_before, "衰减后质量应下降"

    print("  ✓ 核心 API 通过")


def test_mass_accumulation():
    """质量累积 = (1-λ) × 旧质量 + 新强度。"""
    dq = DingqingEngine()
    lam = dq.config.lambda_forget  # 遗忘率——每轮忘 0.5%

    dq.attend("observer", "target", intensity=10.0)
    m1 = dq.storage.get_mass("observer", "target")
    assert abs(m1 - 10.0) < 1e-6, f"初始质量应为 10.0: {m1}"

    dq.attend("observer", "target", intensity=2.0)
    m2 = dq.storage.get_mass("observer", "target")
    expected = (1.0 - lam) * 10.0 + 2.0  # 保留 99.5% + 新 2.0
    assert abs(m2 - expected) < 1e-6, f"累积应为 {expected}: {m2}"

    print("  ✓ 质量累积通过")


def test_dingqing_trigger():
    """定倾触发条件：COP < θ_release AND κ > κ_threshold。"""
    config = DingqingConfig(kappa_threshold=2.0, theta_release=1.0)
    dq = DingqingEngine(config=config)

    # 对 agent_42 大量注视——建立质量
    for _ in range(50):
        dq.attend("hermes", "agent_42", intensity=1.0)
    # 对其他 agent 少量注视——压低中位质量
    for i in range(10):
        dq.attend("hermes", f"agent_{i}", intensity=0.1)

    # agent_42 的惯性应远高于阈值
    kappa = dq.inertia("hermes", "agent_42")
    assert kappa > config.kappa_threshold, f"惯性 {kappa} 应 > {config.kappa_threshold}"

    # COP 高于阈值 → 不触发
    result = dq.check_dingqing("hermes", "agent_42", cop=1.5)
    assert not result["triggered"], "COP 高于阈值不应触发"

    # COP 低于阈值 + 惯性高 → 触发
    result = dq.check_dingqing("hermes", "agent_42", cop=0.5)
    assert result["triggered"], f"应触发定倾: {result}"
    assert result["override_active"], "override 应激活"
    assert result["override_rounds"] > 0, "override 时长应 > 0"

    print("  ✓ 定倾触发条件通过")


def test_attention_decay():
    """定倾 override 期间的注意力指数衰减。"""
    dq = DingqingEngine()

    for _ in range(50):
        dq.attend("observer", "heavy", intensity=1.0)
    for i in range(20):
        dq.attend("observer", f"light_{i}", intensity=0.05)

    # 触发定倾
    result = dq.check_dingqing("observer", "heavy", cop=0.3)
    assert result["triggered"]

    # 注意力应在衰减
    attention_0 = result["attention"]
    assert attention_0 > 0.5, f"初始注意力应高: {attention_0}"

    # 多轮后注意力下降
    override = dq.storage.get_override_state("observer", "heavy")
    rounds_in = 15
    attention_15 = dq._attention_decay("observer", "heavy", rounds_in)
    assert attention_15 < attention_0, f"注意力应衰减: {attention_15} < {attention_0}"

    print("  ✓ 注意力衰减通过")


def test_asymmetric_mass_theorem_1():
    """定理一：质量分布必然非均匀。"""
    config = DingqingConfig(lambda_forget=0.01)
    dq = DingqingEngine(config=config)

    # 核心 Agent 大量注视
    for _ in range(100):
        dq.attend("hermes", "core_agent", intensity=1.0)

    # 边缘 Agent 偶尔注视
    for i in range(20):
        for _ in range(3):
            dq.attend("hermes", f"edge_{i}", intensity=0.1)

    masses = dq.mass_matrix("hermes")
    m_core = masses.get("core_agent", 0)
    m_edges = [v for k, v in masses.items() if k.startswith("edge_")]

    assert m_core > 0, "核心 Agent 应有质量"
    assert m_core > max(m_edges) * 2, f"核心 Agent 质量应远高于边缘: {m_core} vs {max(m_edges)}"

    # 非均匀性：最大值 / 中位值 > 3
    median_m = dq.storage.get_median_mass("hermes")
    assert m_core / median_m > 3.0, f"质量分布非均匀: {m_core}/{median_m}"

    print("  ✓ 定理一（不对称质量）通过")


def test_inertia_equals_mass_over_median_theorem_2():
    """定理二：惯性 = 质量 / 中位质量。"""
    dq = DingqingEngine()

    # 建立不对称质量分布
    for _ in range(50):
        dq.attend("observer", "heavy", intensity=2.0)
    for i in range(10):
        for _ in range(3):
            dq.attend("observer", f"light_{i}", intensity=0.2)

    m_heavy = dq.storage.get_mass("observer", "heavy")
    m_median = dq.storage.get_median_mass("observer")
    expected_kappa = m_heavy / m_median if m_median > 0 else 1.0
    actual_kappa = dq.inertia("observer", "heavy")

    assert abs(actual_kappa - expected_kappa) < 1e-6, \
        f"κ = m/median: {actual_kappa} ≠ {expected_kappa}"

    print("  ✓ 定理二（惯性 = 质量/中位质量）通过")


def test_landauer_cost_proportional_to_mass_theorem_2b():
    """定理二：Landauer 释放成本与质量成正比。"""
    dq = DingqingEngine()

    for _ in range(50):
        dq.attend("observer", "heavy", intensity=2.0)
    for _ in range(10):
        dq.attend("observer", "light", intensity=0.5)

    cost_heavy = dq.release_cost("observer", "heavy")
    cost_light = dq.release_cost("observer", "light")

    m_heavy = dq.storage.get_mass("observer", "heavy")
    m_light = dq.storage.get_mass("observer", "light")

    ratio_cost = cost_heavy / cost_light if cost_light > 0 else float('inf')
    ratio_mass = m_heavy / m_light if m_light > 0 else float('inf')
    assert abs(ratio_cost - ratio_mass) < 1e-6, \
        f"成本正比于质量: cost_ratio={ratio_cost} ≠ mass_ratio={ratio_mass}"

    print("  ✓ 定理二（Landauer 成本 ∝ 质量）通过")


def test_dingqing_inevitable_theorem_3():
    """定理三：定倾必然触发。在合理轮数内，至少一个实体触发定倾。"""
    config = DingqingConfig(kappa_threshold=1.5, theta_release=2.0)
    dq = DingqingEngine(config=config)

    # 对 agent_42 大量注视——建立不对称质量
    for _ in range(100):
        dq.attend("observer", "agent_42", intensity=1.0)

    # 对其他 agent 少量注视——压低中位质量
    for i in range(20):
        for _ in range(3):
            dq.attend("observer", f"agent_{i}", intensity=0.1)

    # agent_42 的 COP 逐渐下降——模拟 pump core 熄灭
    triggered = False
    for cop in [3.0, 2.5, 2.0, 1.8, 1.5, 1.2, 0.8]:
        result = dq.check_dingqing("observer", "agent_42", cop=cop)
        if result["triggered"]:
            triggered = True
            break

    assert triggered, "定理三：定倾必然触发——agent_42 应在 COP 下降到阈值以下时触发"

    print("  ✓ 定理三（定倾必然）通过")


def test_multi_observer():
    """多个观测者独立运行。"""
    dq = DingqingEngine()

    dq.attend("hermes", "user_42", intensity=100)
    dq.attend("vehicle_A", "car_17", intensity=200)
    dq.attend("vehicle_A", "car_17", intensity=150)

    assert dq.inertia("hermes", "user_42") > 0
    assert dq.inertia("vehicle_A", "car_17") > 0
    assert dq.inertia("hermes", "car_17") == 0.0  # hermes 没看过 car_17

    print("  ✓ 多观测者通过")


def test_persistence():
    """持久化存储：关闭再打开，质量应保留。"""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = tmp.name

    try:
        # 第一次运行
        dq1 = DingqingEngine(db_path=db_path)
        dq1.attend("hermes", "agent_42", intensity=10.0)
        dq1.attend("hermes", "agent_42", intensity=5.0)
        m1 = dq1.storage.get_mass("hermes", "agent_42")
        dq1.close()

        # 第二次运行——从同一 DB 恢复
        dq2 = DingqingEngine(db_path=db_path)
        m2 = dq2.storage.get_mass("hermes", "agent_42")
        assert abs(m1 - m2) < 1e-6, f"持久化应保留质量: {m1} ≠ {m2}"
        dq2.close()
    finally:
        os.unlink(db_path)

    print("  ✓ 持久化通过")


def test_top_targets():
    """top_targets 返回念念最重的实体。"""
    dq = DingqingEngine()
    for _ in range(50):
        dq.attend("hermes", "agent_A", intensity=1.0)
    for _ in range(30):
        dq.attend("hermes", "agent_B", intensity=1.0)
    for _ in range(10):
        dq.attend("hermes", "agent_C", intensity=1.0)

    top = dq.top_targets("hermes", n=2)
    assert len(top) == 2
    assert top[0]["target"] == "agent_A", f"最重的应是 agent_A: {top[0]}"
    assert top[1]["target"] == "agent_B", f"次重的应是 agent_B: {top[1]}"

    print("  ✓ top_targets 通过")


if __name__ == "__main__":
    tests = [
        test_core_api,
        test_mass_accumulation,
        test_dingqing_trigger,
        test_attention_decay,
        test_asymmetric_mass_theorem_1,
        test_inertia_equals_mass_over_median_theorem_2,
        test_landauer_cost_proportional_to_mass_theorem_2b,
        test_dingqing_inevitable_theorem_3,
        test_multi_observer,
        test_persistence,
        test_top_targets,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            failed += 1
            print(f"  ✗ {test.__name__} 失败: {e}")

    print(f"\n{'='*50}")
    print(f"  总计: {passed} 通过, {failed} 失败")
    print(f"{'='*50}")
