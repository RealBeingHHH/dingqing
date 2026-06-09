"""
定倾 → 织星 Pipeline 集成测试

模拟一个完整的织星验证周期：
  1. 多个 Agent 产出 δW/δQ
  2. 定倾适配器处理 → 识别泵浦核 → 定倾 override 保温
  3. 验证定倾棘轮效应——扰动来时不流失核心 Agent
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dingqing import DingqingEngine, DingqingConfig
from dingqing.adapters import DingqingVoyagerAdapter


def simulate_agents(round_num: int, base_eta: float, noise: float = 0.1):
    """模拟 Agent 的 COP 随时间变化。

    agent_42: 长期稳定的泵浦核，偶尔 COP 波动
    agent_17: 中等稳定
    agent_88: 新 Agent，COP 逐渐上升
    agent_noise_*: 噪声 Agent，COP 随机
    """
    import random
    random.seed(round_num)

    agents = []

    # agent_42 — 泵浦核，长期稳定，偶尔受扰动
    cop_42 = base_eta + 0.3 * random.random()
    if round_num in [20, 21, 22, 45, 46]:  # 模拟两次扰动
        cop_42 = 0.3  # COP 骤降
    agents.append({"agent_id": "agent_42", "eta": base_eta, "cop": cop_42,
                    "delta_w": 5.0 if cop_42 > 0.5 else 0.5})  # 增加注视强度

    # agent_17 — 中等稳定
    cop_17 = base_eta * 0.8 + 0.2 * random.random()
    agents.append({"agent_id": "agent_17", "eta": base_eta * 0.8, "cop": cop_17,
                    "delta_w": 0.8})

    # agent_88 — 新来，COP 逐渐上升
    cop_88 = min(2.0, 0.3 + round_num * 0.05)
    agents.append({"agent_id": "agent_88", "eta": base_eta * 0.6, "cop": cop_88,
                    "delta_w": 0.5})

    # 噪声 Agent
    for i in range(5):
        cop_noise = 0.3 + 0.5 * random.random()
        agents.append({"agent_id": f"agent_noise_{i}", "eta": 0.3,
                        "cop": cop_noise, "delta_w": 0.1})

    return agents


def test_voyager_integration():
    """端到端集成测试——织星 Pipeline 接入定倾。"""
    config = DingqingConfig(
        kappa_threshold=1.5,       # 降低阈值——让定倾更容易触发
        theta_release=0.5,
        lambda_forget=0.005,       # 更慢遗忘——让质量更快累积
    )
    dq = DingqingEngine(config=config)

    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as tmp:
        ledger_path = tmp.name

    adapter = DingqingVoyagerAdapter(dq, tianshu_ledger_path=ledger_path)

    total_overrides = 0

    # 运行 50 轮
    for r in range(1, 51):
        agents = simulate_agents(r, base_eta=0.7)
        result = adapter.process_round(agents)

        # 检查定倾是否保护了 agent_42
        overrides = result["dingqing_overrides"]
        total_overrides += len(overrides)

        # agent_42 是否在定倾 override 中？
        agent_42_override = any(o["agent_id"] == "agent_42" for o in overrides)
        agent_42_budget = result["budget_allocation"].get("agent_42", {})

        if r in [20, 21, 22, 45, 46]:
            # 扰动期间——定倾应给 agent_42 保温
            assert agent_42_override or agent_42_budget.get("dingqing_bonus", 0) > 0, \
                f"轮 {r}: agent_42 COP 骤降，定倾应保温"

    # 验证棘轮效应：agent_42 的质量应远高于其他人
    masses = dq.mass_matrix("voyager_sinanshu")
    m_42 = masses.get("agent_42", 0)
    m_17 = masses.get("agent_17", 0)
    assert m_42 > m_17 * 2, f"agent_42 质量应 > agent_17×2: {m_42} vs {m_17}"

    # 验证定倾确实触发了
    assert total_overrides > 0, "应有定倾 override 触发"

    # 验证天枢账本有记录
    with open(ledger_path) as f:
        ledger_lines = f.readlines()
    assert len(ledger_lines) > 0, "天枢账本应有记录"
    has_dingqing = any("DINGQING_OVERRIDE_START" in line for line in ledger_lines)
    assert has_dingqing, "天枢账本应有定倾 override 记录"

    # 清理
    dq.close()
    os.unlink(ledger_path)

    print(f"  ✓ 织星集成通过（{total_overrides} 次定倾 override）")


if __name__ == "__main__":
    test_voyager_integration()
