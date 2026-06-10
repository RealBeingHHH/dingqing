# SPDX-License-Identifier: MIT WITH Commons-Clause
# Copyright (c) 2026 天枢 Tianshu · 定倾 Dingqing（玄鉴 Xuanjian）
"""
定倾代码审查适配器 — bug 多的文件被多看几眼

嵌入 code review 流程：PR 打开时分配审阅注意力。

用法:
    from dingqing.adapters import DingqingCodeReview
    cr = DingqingCodeReview(dq)
    plan = cr.on_pr_opened([{"path": "core/db.py"}, {"path": "utils/str.py"}])
    cr.on_bug_found("core/db.py")
"""

from typing import List, Dict


class DingqingCodeReview:
    """定倾式代码审查——念念用历史 bug 密度分配审阅时间。

    念念不替代 reviewer 的判断。念念用建议审阅时间来表达
    "这个文件历史上出过最多 bug——值得多看"。
    """

    def __init__(self, dingqing_engine, base_seconds: int = 30,
                 max_multiplier: float = 5.0):
        self.dq = dingqing_engine
        self.observer = "reviewer"
        self.base_seconds = base_seconds
        self.max_multiplier = max_multiplier

    def on_pr_opened(self, changed_files: List[dict]) -> List[dict]:
        """PR 打开时——分配审阅注意力。

        Args:
            changed_files: [{"path": "core/db.py"}, ...]

        Returns:
            按建议审阅时间降序的分配计划
        """
        plan = []
        for f in changed_files:
            path = f["path"]
            kappa = self.dq.inertia(self.observer, path)
            multiplier = min(1.0 + 0.5 * kappa, self.max_multiplier)
            suggested = int(self.base_seconds * multiplier)

            plan.append({
                "file": path,
                "inertia": round(kappa, 2),
                "mass": round(self.dq.storage.get_mass(self.observer, path), 2),
                "suggested_seconds": suggested,
            })

        plan.sort(key=lambda p: -p["inertia"])
        return plan

    def on_bug_found(self, file_path: str):
        """发现 bug——念念对文件的注视显著加深。"""
        self.dq.attend(self.observer, file_path, intensity=3.0)

    def on_pr_merged(self, file_path: str, had_bugs: bool = False):
        """PR 合并。无 bug——微弱注视维持质量。有 bug——已在 on_bug_found 处理。"""
        if not had_bugs:
            self.dq.attend(self.observer, file_path, intensity=0.3)

    def on_reviewer_joined(self, reviewer_id: str,
                           from_reviewer: str = None):
        """新 reviewer 加入——从老 reviewer 继承文件质量轮廓。"""
        if from_reviewer:
            masses = self.dq.mass_matrix(from_reviewer)
            for path, m in masses.items():
                if m > 0:
                    # 只继承 10%——新 reviewer 需要自己确认
                    self.dq.attend(reviewer_id, path, intensity=m * 0.1)

    def get_team_insights(self, reviewer_ids: List[str]) -> dict:
        """查询团队级别的审阅洞察——跨 reviewer 质量分布。"""
        team_mass = {}
        for rid in reviewer_ids:
            masses = self.dq.mass_matrix(rid)
            for path, m in masses.items():
                team_mass[path] = max(team_mass.get(path, 0), m)

        sorted_files = sorted(team_mass.items(), key=lambda x: -x[1])
        return {
            "total_files_tracked": len(sorted_files),
            "top_risky_files": [{"path": p, "mass": round(m, 2)}
                                for p, m in sorted_files[:10]],
        }
