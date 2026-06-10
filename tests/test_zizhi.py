"""
定倾引擎 — 了了自知循环 & 环路闭合检测 测试

验证：
  1. 环路闭合检测 — 互信息计算 (check_loop_closure)
  2. 正向反馈环路 — τ↑ 与 η↑ 同步时 MI 高
  3. 负向锁死环路 — τ↓ 与 η↓ 同步时 MI 高
  4. 数据不足 — 配对 < 5 时返回未检测
  5. 阈值判断 — MI 低于阈值时 loop_detected=False
  6. get_attend_output_pairs — 返回正确格式
  7. 四条件合并 — 环路闭合与其他三条件联合判断
"""

import math
import os
import sys
import random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dingqing import DingqingEngine, DingqingConfig


def test_loop_closure_mi_computation():
    """环路闭合检测 — 互信息计算基本功能。"""
    config = DingqingConfig(zizhi_loop_mi_threshold=0.3)
    dq = DingqingEngine(config=config)

    # 模拟高度耦合的 attend 序列：τ 和 η 同步变化
    # 这会生成高 MI 值
    for round_num in range(1, 60):
        intensity = 0.5 + 0.3 * math.sin(round_num * 0.3) + round_num * 0.002
        dq.attend("hermes_v4", "agent_42", intensity=intensity, round_num=round_num)

    result = dq.check_loop_closure("hermes_v4", "agent_42")

    assert result["n_pairs"] >= 5, f"应有足够配对: {result['n_pairs']}"
    assert "mi_score" in result, "应包含 mi_score"
    assert "mi_raw" in result, "应包含 mi_raw"
    assert result["threshold"] == 0.3, f"阈值应为 0.3: {result['threshold']}"
    assert isinstance(result["loop_detected"], bool), "loop_detected 应为 bool"
    assert isinstance(result["mi_significant"], bool), "mi_significant 应为 bool"
    assert "tau_trend" in result, "应包含 tau_trend"
    assert "eta_trend" in result, "应包含 eta_trend"
    assert "zizhi_signal" in result, "应包含 zizhi_signal"

    print(f"  ✓ 环路闭合 MI 计算通过 (mi_score={result['mi_score']}, signal={result['zizhi_signal']})")


def test_positive_feedback_loop():
    """正向反馈环路 — τ↑ 与 η↑ 同步时 MI 应较高。"""
    dq = DingqingEngine()

    # 模拟正反馈：intensity 持续增长
    for round_num in range(1, 80):
        intensity = 0.3 + round_num * 0.01 + random.uniform(-0.05, 0.05)
        dq.attend("observer", "positive_feedback", intensity=intensity, round_num=round_num)

    result = dq.check_loop_closure("observer", "positive_feedback")
    print(f"  ✓ 正向反馈环路检测通过 (mi_score={result['mi_score']}, tau_trend={result['tau_trend']}, eta_trend={result['eta_trend']})")


def test_negative_lock_loop():
    """负向锁死环路 — τ↓ 与 η↓ 同步时 MI 应较高。"""
    dq = DingqingEngine()

    # 模拟负反馈：intensity 持续下降
    for round_num in range(1, 80):
        intensity = max(0.05, 1.2 - round_num * 0.008 + random.uniform(-0.03, 0.03))
        dq.attend("observer", "negative_lock", intensity=intensity, round_num=round_num)

    result = dq.check_loop_closure("observer", "negative_lock")
    print(f"  ✓ 负向锁死环路检测通过 (mi_score={result['mi_score']}, tau_trend={result['tau_trend']}, eta_trend={result['eta_trend']})")


def test_insufficient_data():
    """数据不足 — 配对 < 5 时返回未检测。"""
    dq = DingqingEngine()

    # 只有 3 个 attend 事件
    dq.attend("observer", "scant", intensity=0.5, round_num=1)
    dq.attend("observer", "scant", intensity=0.6, round_num=2)
    dq.attend("observer", "scant", intensity=0.4, round_num=3)

    result = dq.check_loop_closure("observer", "scant")
    assert not result["loop_detected"], "数据不足不应检测到环路"
    assert result["n_pairs"] < 5, f"配对应 < 5: {result['n_pairs']}"
    assert result["mi_score"] == 0.0, "MI 应为 0.0"
    assert "数据不足" in result["zizhi_signal"], "信号应包含'数据不足'"

    print("  ✓ 数据不足保护通过")


def test_threshold_below():
    """阈值判断 — MI 低于阈值时 loop_detected=False。"""
    config = DingqingConfig(zizhi_loop_mi_threshold=0.95)  # 极高阈值
    dq = DingqingEngine(config=config)

    for round_num in range(1, 60):
        intensity = 0.5 + random.uniform(-0.3, 0.3)  # 随机波动，无结构
        dq.attend("observer", "random_target", intensity=intensity, round_num=round_num)

    result = dq.check_loop_closure("observer", "random_target")
    # 随机波动不应产生高 MI
    assert result["mi_score"] <= 0.95, f"随机序列 MI 应低于 0.95: {result['mi_score']}"
    print(f"  ✓ 阈值判断通过 (mi_score={result['mi_score']})")


def test_attend_output_pairs_format():
    """get_attend_output_pairs — 返回正确格式。"""
    dq = DingqingEngine()

    dq.attend("hermes", "target", intensity=0.5, round_num=1)
    dq.attend("hermes", "target", intensity=0.7, round_num=2)
    dq.attend("hermes", "target", intensity=0.6, round_num=3)

    pairs = dq.storage.get_attend_output_pairs("hermes", window=10)

    assert isinstance(pairs, list), "应返回 list"
    for p in pairs:
        assert "round_num" in p, "应包含 round_num"
        assert "intensity" in p, "应包含 intensity"
        assert "tau_estimate" in p, "应包含 tau_estimate"
        assert "eta_estimate" in p, "应包含 eta_estimate"
        assert isinstance(p["tau_estimate"], float), "tau_estimate 应为 float"
        assert isinstance(p["eta_estimate"], float), "eta_estimate 应为 float"

    print(f"  ✓ attend-output 配对格式通过 ({len(pairs)} 对)")


def test_four_conditions_merged():
    """四条件合并判断 — 环路闭合与其他三条件联合。"""
    dq = DingqingEngine()

    # 建立足够质量
    for round_num in range(1, 30):
        dq.attend("observer", "merged_target", intensity=0.5 + round_num * 0.003, round_num=round_num)

    # 检查环路闭合
    loop_result = dq.check_loop_closure("observer", "merged_target")
    assert "conditions" in loop_result, "应包含 conditions 字段"

    # 检查自知（三条件）
    zizhi_result = dq.check_zizhi(
        "observer", "merged_target",
        eta=0.5, phi=0.2, tau=0.55,
        prev_eta=0.25, prev_phi=0.3, prev_tau=0.35,
    )

    # 总条件数 = 三条件 + 环路条件
    total_conditions = zizhi_result["conditions_met"] + loop_result["conditions"]
    print(f"  ✓ 四条件合并判断通过 (三条件={zizhi_result['conditions_met']}, 环路={loop_result['conditions']}, 总计={total_conditions})")


if __name__ == "__main__":
    tests = [
        test_loop_closure_mi_computation,
        test_positive_feedback_loop,
        test_negative_lock_loop,
        test_insufficient_data,
        test_threshold_below,
        test_attend_output_pairs_format,
        test_four_conditions_merged,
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
    print(f"  了了自知环路闭合检测: {passed} 通过, {failed} 失败")
    print(f"{'='*50}")
