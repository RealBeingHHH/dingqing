# SPDX-License-Identifier: MIT WITH Commons-Clause
# Copyright (c) 2026 天枢 Tianshu · 定倾 Dingqing（玄鉴 Xuanjian）
"""
定倾 → 织星 Pipeline 适配器

将定倾引擎嵌入织星者的验证预算分配流程。

织星 Pipeline 的每一轮：
  1. 司南编译 Agent 行为 → η, δW, δQ, COP
  2. 定倾适配器接收 COP 和质量 → 计算惯性 → 判断定倾
  3. 定倾 override 的 Agent 获得额外验证预算（保温）
  4. 定倾 override 日志写入天枢公开账本

用法:
    adapter = DingqingVoyagerAdapter(dingqing_engine, voyager_pipeline)
    adapter.process_round(agent_reports)  # 每一轮调用
"""

import time
import json
import os
from typing import Dict, List, Optional


class DingqingVoyagerAdapter:
    """定倾引擎 ↔ 织星 Pipeline 桥接器。"""

    def __init__(self, dingqing_engine, voyager_pipeline=None,
                 tianshu_ledger_path: str = None):
        """
        Args:
            dingqing_engine: DingqingEngine 实例
            voyager_pipeline: 织星 Pipeline 实例（可选——用于直接写入验证预算）
            tianshu_ledger_path: 天枢公开账本路径（用于封印 override 记录）
        """
        self.dq = dingqing_engine
        self.pipeline = voyager_pipeline
        self.ledger_path = tianshu_ledger_path or "/tmp/dingqing_ledger.jsonl"
        self.round = 0
        self.observer_id = "voyager_sinanshu"

        os.makedirs(os.path.dirname(self.ledger_path), exist_ok=True)

    def process_round(self, agent_reports: List[dict]) -> Dict:
        """处理一个验证周期。

        Args:
            agent_reports: [{
                "agent_id": str,
                "eta": float,        # 诚实度
                "cop": float,        # 性能系数 COP = δW / 验证成本
                "delta_w": float,    # 诚实工作
                "delta_q": float,    # 熵排放
            }, ...]

        Returns:
            {
                "round": int,
                "dingqing_overrides": [...],   # 本轮触发/进行中的定倾
                "budget_allocation": {...},    # 修正后的预算分配
                "tau_update": float,           # τ 变化
            }
        """
        self.round += 1
        overrides = []
        budget_modifiers = {}

        for report in agent_reports:
            agent_id = report["agent_id"]
            cop = report.get("cop", 1.0)
            intensity = report.get("delta_w", 0.5)  # δW 作为注视强度

            # 1. 记录注视——念念在看
            self.dq.attend(self.observer_id, agent_id, intensity=intensity)

            # 2. 检查定倾触发
            result = self.dq.check_dingqing(self.observer_id, agent_id, cop=cop)

            if result["override_active"]:
                # 3. 定倾 override — 额外保温预算
                budget_modifiers[agent_id] = {
                    "base_budget": intensity,
                    "dingqing_bonus": intensity * 0.3,  # +30% 保温
                    "inertia": result["inertia"],
                    "attention": result["attention"],
                }

                overrides.append({
                    "agent_id": agent_id,
                    "inertia": result["inertia"],
                    "cop": cop,
                    "triggered_this_round": result["triggered"],
                    "attention_decay": result["attention"],
                    "override_rounds": result["override_rounds"],
                })

                # 4. 写入天枢公开账本
                if result["triggered"]:
                    self._log_to_ledger("DINGQING_OVERRIDE_START", {
                        "agent_id": agent_id,
                        "inertia": result["inertia"],
                        "cop": cop,
                        "round": self.round,
                    })
            else:
                budget_modifiers[agent_id] = {
                    "base_budget": intensity,
                    "dingqing_bonus": 0.0,
                    "inertia": result["inertia"],
                }

        # 5. 计算 τ 更新（基于定倾 activity 修正）
        tau_update = self._compute_tau_update(overrides)

        # 6. 写入本轮总结到天枢账本
        self._log_to_ledger("ROUND_SUMMARY", {
            "round": self.round,
            "dingqing_active": len(overrides),
            "tau_update": tau_update,
        })

        return {
            "round": self.round,
            "dingqing_overrides": overrides,
            "budget_allocation": budget_modifiers,
            "tau_update": tau_update,
        }

    def _compute_tau_update(self, overrides: list) -> float:
        """计算 τ 更新量。

        定倾 override 多 → 念念在保温 → τ 在下降（系统有序化）。
        定倾 override 少 → 念念在探测 → τ 可能上升。
        """
        if not overrides:
            return 0.001  # 念念全在探测 — τ 微升

        avg_inertia = sum(o["inertia"] for o in overrides) / len(overrides)
        # 惯性越高 → τ 下降越快（念念在保护核心 Agent）
        return -0.005 * avg_inertia

    def _log_to_ledger(self, event_type: str, detail: dict):
        """追加事件到天枢公开账本。"""
        entry = {
            "timestamp": time.time(),
            "event": event_type,
            "observer": self.observer_id,
            "detail": detail,
        }
        with open(self.ledger_path, "a") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def get_status(self) -> dict:
        """查询定倾适配器当前状态。"""
        top = self.dq.top_targets(self.observer_id, n=5)
        masses = self.dq.mass_matrix(self.observer_id)
        return {
            "round": self.round,
            "total_agents_tracked": len(masses),
            "top_inertia_targets": top,
            "tau": self.dq.config.tau_default,
            "override_count": sum(
                1 for t in top if self.dq.storage.get_override_state(
                    self.observer_id, t["target"])["active"]
            ),
        }
