"""
定倾 → Hermes 集成测试

模拟 Hermes 多用户多轮对话场景：
  1. 老用户累积质量 → 优先上升
  2. 新用户零质量 → 公平对待
  3. 话题质量跟踪
  4. 定倾 override — 老用户不受临时低活跃影响
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dingqing import DingqingEngine, DingqingConfig
from dingqing.adapters.hermes_adapter import DingqingHermesAdapter


def test_hermes_integration():
    """Hermes 集成——多用户优先级。"""
    config = DingqingConfig(
        kappa_threshold=2.0,
        lambda_forget=0.005,
    )
    dq = DingqingEngine(config=config)

    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as tmp:
        ledger_path = tmp.name

    adapter = DingqingHermesAdapter(dq, ledger_path=ledger_path)

    # 老用户 user_42 — 50 轮对话，每轮 500 token
    for _ in range(50):
        adapter.on_turn("user_42", tokens_used=500,
                        context_topics=["coding", "python"])

    # 中等用户 user_17 — 20 轮对话
    for _ in range(20):
        adapter.on_turn("user_17", tokens_used=300,
                        context_topics=["writing"])

    # 新用户 user_new — 3 轮对话
    for _ in range(3):
        adapter.on_turn("user_new", tokens_used=200)

    # 验证优先级排序 — 老用户应在前
    users = adapter.get_all_users()
    assert len(users) >= 3, f"应至少有 3 个用户: {len(users)}"
    assert users[0]["user_id"] == "user_42", \
        f"老用户应排第一: {users[0]['user_id']}"
    assert users[0]["is_veteran"], "老用户应是 veteran"

    # 老用户惯性应远高于新用户
    p42 = adapter.get_user_priority("user_42")
    p_new = adapter.get_user_priority("user_new")
    assert p42["inertia"] > p_new["inertia"] * 2, \
        f"老用户惯性应 > 新用户 ×3: {p42['inertia']} vs {p_new['inertia']}"

    # 话题质量 — coding 应最高
    topic_masses = dq.mass_matrix("hermes:topics")
    assert "coding" in topic_masses, "coding 应有质量"
    assert topic_masses.get("coding", 0) > topic_masses.get("writing", 0) * 1.5, \
        "coding 质量应 > writing"

    # 验证老用户不受临时低活跃影响——1 轮低活跃
    adapter.on_turn("user_42", tokens_used=10)
    p42_after = adapter.get_user_priority("user_42")
    # 老用户惯性应仍有保留——质量不应瞬间崩塌
    assert p42_after["inertia"] > 0.5, \
        f"老用户惯不应崩: {p42_after['inertia']}"

    # 状态检查
    status = adapter.get_status()
    assert status["total_users"] >= 3
    assert status["veteran_users"] >= 1

    # 清理
    dq.close()
    os.unlink(ledger_path)

    print("  ✓ Hermes 集成通过（老用户优先、话题质量、韧性）")


if __name__ == "__main__":
    test_hermes_integration()
