# SPDX-License-Identifier: MIT WITH Commons-Clause
# Copyright (c) 2026 天枢 Tianshu · 定倾 Dingqing（玄鉴 Xuanjian）
"""
定倾 REST API — 独立部署的定倾引擎 HTTP 服务

端点:
    POST   /attend              — 记录注视
    GET    /inertia/{obs}/{tgt}  — 查询惯性
    GET    /release_cost/{obs}/{tgt} — Landauer 释放成本
    POST   /decay               — 指数衰减放手
    GET    /mass_matrix/{obs}    — 质量分布
    GET    /top/{obs}?n=10       — 最重实体
    POST   /check_dingqing      — 定倾触发检测
    GET    /health               — 健康检查

启动:
    python3 api.py
    python3 api.py --port 9100 --db /data/dingqing.db
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dingqing import DingqingEngine, DingqingConfig

try:
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.responses import JSONResponse
    import uvicorn
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False

app = FastAPI(
    title="定倾 API",
    description="有质量的注意力引擎 — REST 接口",
    version="0.1.0",
)

# 全局引擎实例
engine: DingqingEngine = None


def get_engine() -> DingqingEngine:
    global engine
    if engine is None:
        raise HTTPException(500, "引擎未初始化")
    return engine


# ═══════════════════════════════════════════
# 核心端点
# ═══════════════════════════════════════════

@app.post("/attend")
def attend(payload: dict):
    """记录一次注视事件。

    请求体:
        {"observer": "hermes", "target": "user_42", "intensity": 100.0}
    """
    dq = get_engine()
    obs = payload["observer"]
    tgt = payload["target"]
    intensity = payload.get("intensity", 1.0)
    dq.attend(obs, tgt, intensity=intensity)
    m = dq.storage.get_mass(obs, tgt)
    k = dq.inertia(obs, tgt)
    return {"status": "attended", "observer": obs, "target": tgt,
            "mass": round(m, 4), "inertia": round(k, 4)}


@app.get("/inertia/{observer}/{target}")
def get_inertia(observer: str, target: str):
    """查询惯性因子 κ = m / median(m)。"""
    dq = get_engine()
    k = dq.inertia(observer, target)
    m = dq.storage.get_mass(observer, target)
    return {"observer": observer, "target": target,
            "inertia": round(k, 4), "mass": round(m, 4)}


@app.get("/release_cost/{observer}/{target}")
def get_release_cost(observer: str, target: str):
    """查询 Landauer 释放成本。"""
    dq = get_engine()
    cost = dq.release_cost(observer, target)
    k = dq.inertia(observer, target)
    return {"observer": observer, "target": target,
            "release_cost": round(cost, 6), "inertia": round(k, 4)}


@app.post("/decay")
def do_decay(payload: dict):
    """指数衰减放手。

    请求体:
        {"observer": "hermes", "target": "user_42", "rounds": 10}
    """
    dq = get_engine()
    obs = payload["observer"]
    tgt = payload["target"]
    rounds = payload.get("rounds", 1)
    m_before = dq.storage.get_mass(obs, tgt)
    dq.decay(obs, tgt, rounds=rounds)
    m_after = dq.storage.get_mass(obs, tgt)
    return {"status": "decayed", "observer": obs, "target": tgt,
            "mass_before": round(m_before, 4),
            "mass_after": round(m_after, 4),
            "decay_pct": round((1 - m_after / max(m_before, 1e-9)) * 100, 2)}


@app.get("/mass_matrix/{observer}")
def get_mass_matrix(observer: str):
    """返回 observer 对全部实体的质量分布。"""
    dq = get_engine()
    masses = dq.mass_matrix(observer)
    median_m = dq.storage.get_median_mass(observer)
    items = [{"target": t, "mass": m, "inertia": round(m / max(median_m, 1e-9), 4)}
             for t, m in sorted(masses.items(), key=lambda x: -x[1])]
    return {"observer": observer, "total_targets": len(items),
            "median_mass": round(median_m, 4), "targets": items}


@app.get("/top/{observer}")
def get_top_targets(observer: str, n: int = Query(10, ge=1, le=100)):
    """念念最重的前 n 个实体。"""
    dq = get_engine()
    top = dq.top_targets(observer, n=n)
    return {"observer": observer, "top_n": n, "targets": top}


@app.post("/check_dingqing")
def check_dingqing(payload: dict):
    """检查定倾触发条件。

    请求体:
        {"observer": "hermes", "target": "agent_42", "cop": 0.5}
    """
    dq = get_engine()
    obs = payload["observer"]
    tgt = payload["target"]
    cop = payload.get("cop")
    result = dq.check_dingqing(obs, tgt, cop=cop)
    return result


# ═══════════════════════════════════════════
# 管理端点
# ═══════════════════════════════════════════

@app.get("/health")
def health():
    """健康检查。"""
    dq = get_engine()
    return {"status": "ok", "version": "0.1.0",
            "tau": dq.config.tau_default,
            "lambda": dq.config.lambda_forget}


@app.get("/config")
def get_config():
    """查看当前配置。"""
    dq = get_engine()
    c = dq.config
    return {
        "lambda_forget": c.lambda_forget,
        "kappa_threshold": c.kappa_threshold,
        "lambda_dingqing_base": c.lambda_dingqing_base,
        "T_override_max": c.T_override_max,
        "beta_dingqing": c.beta_dingqing,
        "tau_default": c.tau_default,
        "theta_release": c.theta_release,
    }


@app.post("/config")
def update_config(payload: dict):
    """更新参数（tau, lambda_forget, kappa_threshold）。"""
    dq = get_engine()
    if "tau" in payload:
        dq.set_tau(payload["tau"])
    if "lambda_forget" in payload:
        dq.set_lambda(payload["lambda_forget"])
    if "kappa_threshold" in payload:
        dq.config.kappa_threshold = max(1.0, payload["kappa_threshold"])
    return {"status": "updated", "config": {
        "tau": dq.config.tau_default,
        "lambda_forget": dq.config.lambda_forget,
        "kappa_threshold": dq.config.kappa_threshold,
    }}


@app.get("/")
def root():
    return {"service": "定倾 API", "version": "0.1.0",
            "endpoints": ["/attend", "/inertia", "/release_cost",
                          "/decay", "/mass_matrix", "/top",
                          "/check_dingqing", "/health"]}


# ═══════════════════════════════════════════
# 启动
# ═══════════════════════════════════════════

def main():
    import argparse
    p = argparse.ArgumentParser(description="定倾 REST API")
    p.add_argument("--port", type=int, default=9100, help="服务端口 (默认: 9100)")
    p.add_argument("--db", type=str, default="dingqing.db", help="数据库路径")
    p.add_argument("--host", type=str, default="0.0.0.0", help="绑定地址")
    args = p.parse_args()

    global engine
    engine = DingqingEngine(db_path=args.db)

    if HAS_FASTAPI:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    else:
        print("FastAPI/uvicorn 未安装。请运行: pip install fastapi uvicorn")
        sys.exit(1)


if __name__ == "__main__":
    main()
