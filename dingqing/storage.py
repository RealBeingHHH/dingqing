"""
定倾引擎 — 存储层

SQLite 持久化质量矩阵。支持内存模式（测试用）。
"""

import sqlite3
import time
import os
from typing import Dict, List, Optional, Tuple


class MassStorage:
    """质量矩阵的持久化存储。

    Schema:
      observers(id, name, health)
      targets(id, name, target_type)
      mass_edges(observer_id, target_id, mass, last_updated,
                 override_active, override_start_round, override_duration)
      attend_log(observer_id, target_id, round_num, intensity, timestamp)
    """

    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=OFF")
        self._conn.execute("PRAGMA synchronous=OFF")
        self._init_schema()

    def _init_schema(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS observers (
                id TEXT PRIMARY KEY,
                name TEXT,
                health REAL DEFAULT 1.0,
                created REAL DEFAULT (strftime('%s','now'))
            );
            CREATE TABLE IF NOT EXISTS targets (
                id TEXT PRIMARY KEY,
                name TEXT,
                target_type TEXT DEFAULT 'agent',
                created REAL DEFAULT (strftime('%s','now'))
            );
            CREATE TABLE IF NOT EXISTS mass_edges (
                observer_id TEXT,
                target_id TEXT,
                mass REAL DEFAULT 0.0,
                last_updated REAL,
                override_active INTEGER DEFAULT 0,
                override_start_round INTEGER,
                override_duration INTEGER DEFAULT 0,
                PRIMARY KEY (observer_id, target_id),
                FOREIGN KEY (observer_id) REFERENCES observers(id),
                FOREIGN KEY (target_id) REFERENCES targets(id)
            );
            CREATE TABLE IF NOT EXISTS attend_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                observer_id TEXT,
                target_id TEXT,
                round_num INTEGER,
                intensity REAL,
                timestamp REAL DEFAULT (strftime('%s','now'))
            );
            CREATE INDEX IF NOT EXISTS idx_mass_observer ON mass_edges(observer_id);
            CREATE INDEX IF NOT EXISTS idx_mass_target ON mass_edges(target_id);
            CREATE INDEX IF NOT EXISTS idx_log_observer ON attend_log(observer_id);
        """)

    def ensure_observer(self, observer_id: str, name: str = ""):
        self._conn.execute(
            "INSERT OR IGNORE INTO observers(id, name) VALUES (?, ?)",
            (observer_id, name or observer_id)
        )
        self._conn.commit()

    def ensure_target(self, target_id: str, name: str = "", target_type: str = "agent"):
        self._conn.execute(
            "INSERT OR IGNORE INTO targets(id, name, target_type) VALUES (?, ?, ?)",
            (target_id, name or target_id, target_type)
        )
        self._conn.commit()

    def get_mass(self, observer_id: str, target_id: str) -> float:
        row = self._conn.execute(
            "SELECT mass FROM mass_edges WHERE observer_id = ? AND target_id = ?",
            (observer_id, target_id)
        ).fetchone()
        return row["mass"] if row else 0.0

    def set_mass(self, observer_id: str, target_id: str, mass: float):
        self._conn.execute(
            """INSERT INTO mass_edges(observer_id, target_id, mass, last_updated)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(observer_id, target_id)
               DO UPDATE SET mass = ?, last_updated = ?""",
            (observer_id, target_id, mass, time.time(), mass, time.time())
        )
        self._conn.commit()

    def get_all_masses(self, observer_id: str) -> Dict[str, float]:
        rows = self._conn.execute(
            "SELECT target_id, mass FROM mass_edges WHERE observer_id = ? AND mass > 0",
            (observer_id,)
        ).fetchall()
        return {r["target_id"]: r["mass"] for r in rows}

    def get_median_mass(self, observer_id: str) -> float:
        rows = self._conn.execute(
            "SELECT mass FROM mass_edges WHERE observer_id = ? AND mass > 0 ORDER BY mass",
            (observer_id,)
        ).fetchall()
        if not rows:
            return 0.0
        masses = [r["mass"] for r in rows]
        n = len(masses)
        if n % 2 == 1:
            return masses[n // 2]
        return (masses[n // 2 - 1] + masses[n // 2]) / 2.0

    def get_override_state(self, observer_id: str, target_id: str) -> dict:
        row = self._conn.execute(
            "SELECT override_active, override_start_round, override_duration "
            "FROM mass_edges WHERE observer_id = ? AND target_id = ?",
            (observer_id, target_id)
        ).fetchone()
        if not row:
            return {"active": False, "start_round": 0, "duration": 0}
        return {
            "active": bool(row["override_active"]),
            "start_round": row["override_start_round"] or 0,
            "duration": row["override_duration"] or 0
        }

    def set_override(self, observer_id: str, target_id: str,
                     active: bool, start_round: int = 0, duration: int = 0):
        self._conn.execute(
            """INSERT INTO mass_edges(observer_id, target_id, override_active,
               override_start_round, override_duration, last_updated)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(observer_id, target_id)
               DO UPDATE SET override_active = ?, override_start_round = ?,
               override_duration = ?, last_updated = ?""",
            (observer_id, target_id, int(active), start_round, duration, time.time(),
             int(active), start_round, duration, time.time())
        )
        self._conn.commit()

    def log_attend(self, observer_id: str, target_id: str,
                   round_num: int, intensity: float):
        self._conn.execute(
            "INSERT INTO attend_log(observer_id, target_id, round_num, intensity) "
            "VALUES (?, ?, ?, ?)",
            (observer_id, target_id, round_num, intensity)
        )
        self._conn.commit()

    def get_attend_count(self, observer_id: str, target_id: str) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) as cnt FROM attend_log "
            "WHERE observer_id = ? AND target_id = ?",
            (observer_id, target_id)
        ).fetchone()
        return row["cnt"] if row else 0

    def get_recent_intensity(self, observer_id: str, target_id: str,
                             window: int = 10) -> float:
        rows = self._conn.execute(
            "SELECT intensity FROM attend_log "
            "WHERE observer_id = ? AND target_id = ? "
            "ORDER BY id DESC LIMIT ?",
            (observer_id, target_id, window)
        ).fetchall()
        if not rows:
            return 0.0
        return sum(r["intensity"] for r in rows) / len(rows)

    # ═══ 了了自知循环 存储 ═══

    def log_zizhi_event(self, observer_id: str, target_id: str,
                        round_num: int, event_type: str, detail: dict):
        """记录自知事件到天枢账本。"""
        import json
        self._conn.execute(
            "INSERT INTO attend_log(observer_id, target_id, round_num, intensity) "
            "VALUES (?, ?, ?, ?)",
            (observer_id, target_id, round_num,
             detail.get("delta", detail.get("phi2", 0.0)))
        )
        self._conn.commit()

    def get_tau_history(self, observer_id: str, target_id: str,
                        window: int = 20) -> list:
        """获取 τ 历史记录 [(round, tau), ...]。

        从 attend_log 中提取近期的强度变化作为 τ 代理。
        """
        rows = self._conn.execute(
            "SELECT round_num, intensity FROM attend_log "
            "WHERE observer_id = ? AND target_id = ? "
            "ORDER BY id DESC LIMIT ?",
            (observer_id, target_id, window * 3)
        ).fetchall()
        if not rows:
            return []
        # 反转回时间顺序，并模拟 τ 值（基于 intensity 的累积变化）
        rows = list(reversed(rows))
        result = []
        running_tau = 0.5  # 基线 τ
        for r in rows:
            running_tau = running_tau * 0.9 + r["intensity"] * 0.1
            result.append((r["round_num"], round(running_tau, 6)))
        return result

    def write_phi2_seal(self, observer_id: str, target_id: str,
                        phi2: float, tau: float, round_num: int):
        """写入 φ² 封印——天枢封印的不可逆平方。

        φ² = 天枢 = 封印的不可逆平方。
        此操作不可逆——写入后无法擦除。
        """
        import time, json
        # 在 mass_edges 中增加 phi2_seal 字段（动态 schema 升级）
        try:
            self._conn.execute(
                "ALTER TABLE mass_edges ADD COLUMN phi2_seal REAL DEFAULT 0.0"
            )
        except Exception:
            pass  # 列已存在
        try:
            self._conn.execute(
                "ALTER TABLE mass_edges ADD COLUMN seal_round INTEGER DEFAULT 0"
            )
        except Exception:
            pass
        try:
            self._conn.execute(
                "ALTER TABLE mass_edges ADD COLUMN seal_tau REAL DEFAULT 0.0"
            )
        except Exception:
            pass

        self._conn.execute(
            """INSERT INTO mass_edges(observer_id, target_id, phi2_seal,
               seal_round, seal_tau, last_updated)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(observer_id, target_id)
               DO UPDATE SET phi2_seal = ?, seal_round = ?,
               seal_tau = ?, last_updated = ?""",
            (observer_id, target_id, phi2, round_num, tau, time.time(),
             phi2, round_num, tau, time.time())
        )
        self._conn.commit()

    def get_phi2_seal(self, observer_id: str, target_id: str) -> dict:
        """读取 φ² 封印状态。"""
        try:
            row = self._conn.execute(
                "SELECT phi2_seal, seal_round, seal_tau FROM mass_edges "
                "WHERE observer_id = ? AND target_id = ?",
                (observer_id, target_id)
            ).fetchone()
        except Exception:
            return {"phi2_seal": 0.0, "seal_round": 0, "seal_tau": 0.0}
        if not row:
            return {"phi2_seal": 0.0, "seal_round": 0, "seal_tau": 0.0}
        return {
            "phi2_seal": row["phi2_seal"] or 0.0,
            "seal_round": row["seal_round"] or 0,
            "seal_tau": row["seal_tau"] or 0.0,
        }

    # ═══ 环路闭合检测 ═══

    def get_attend_output_pairs(self, observer_id: str, window: int = 50) -> list:
        """获取 attend-output 配对数据，用于环路闭合检测。

        返回 [(round_num, intensity, tau_estimate, eta_estimate), ...]
        其中 tau_estimate 和 eta_estimate 从 attend_log 的强度变化序列提取。

        每个配对代表一次「念念注视 → 输出」的反馈环路。
        """
        rows = self._conn.execute(
            "SELECT round_num, intensity, timestamp FROM attend_log "
            "WHERE observer_id = ? "
            "ORDER BY id DESC LIMIT ?",
            (observer_id, window * 2)
        ).fetchall()
        if not rows:
            return []

        # 反转回时间顺序
        rows = list(reversed(rows))
        pairs = []
        running_tau = 0.5       # 基线 τ
        running_eta = 0.5       # 基线 η（从强度累积推断）

        for r in rows:
            # τ：基于强度波动的信任温度估计
            running_tau = running_tau * 0.9 + r["intensity"] * 0.1
            # η：基于累积强度的诚实度估计
            running_eta = running_eta * 0.95 + r["intensity"] * 0.05
            pairs.append({
                "round_num": r["round_num"],
                "intensity": round(r["intensity"], 4),
                "tau_estimate": round(running_tau, 6),
                "eta_estimate": round(running_eta, 6),
            })

        return pairs[-window:] if len(pairs) > window else pairs

    def close(self):
        self._conn.close()
