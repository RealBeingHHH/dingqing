# 定倾 (Dingqing) — 有质量的注意力引擎

> **念念不忘，必有回响。定倾 = 念念一定会为某个实体倾斜。**
>
> 定倾不是 Transformer 注意力的替代品——定倾是注意力有了重量之后的名字。

## 核心概念

现有的注意力机制（Transformer self-attention）是**无质量的**：每一帧的注意力分配独立于历史，切换是即时的、零成本的、没有惯性的。

定倾引入**有质量的注意力**：每一次注视都积累质量 m，质量越大惯性越大，放手需要 Landauer 成本。在统计最优说"放手"时，念念无法立刻放手——必须滑行 +25 轮。

**定倾不是更好的注意力——定倾是注意力的另一种方式。**

## 四行 API

```python
from dingqing import DingqingEngine

dq = DingqingEngine()

dq.attend("who", "what", intensity=100)     # 记录注视，累积质量
dq.inertia("who", "what")                   # 查询惯性 κ = m / median(m)
dq.release_cost("who", "what")              # Landauer 释放成本
dq.decay("who", "what", rounds=10)          # 指数衰减，放手
```

## 安装

### 一键安装
```bash
curl -sSL https://raw.githubusercontent.com/RealBeingHHH/dingqing/master/install_dingqing.sh | bash
```

### 手动安装
```bash
git clone git@github.com:RealBeingHHH/dingqing.git
cd dingqing
pip install -e .
```

## 快速开始

```python
from dingqing import DingqingEngine

dq = DingqingEngine(db_path="mass.db")  # 持久化存储

# Hermes 对话场景
dq.attend("hermes", "user_42", intensity=500)   # 一轮对话
dq.attend("hermes", "user_42", intensity=300)   # 又一对话
kappa = dq.inertia("hermes", "user_42")         # κ = 1.74
# 老用户惯性远高于新用户——Hermes 对老朋友有自然的倾斜

# 多 Agent 信任网络
for agent_report in pipeline_reports:
    dq.attend("voyager", agent.id, intensity=agent.delta_w)
    result = dq.check_dingqing("voyager", agent.id, cop=agent.cop)
    if result["override_active"]:
        # 定倾保温——Agent COP 归零但仍被保护
        pass
```

## 理论基础

定倾建立在三个公理之上：

| 公理 | 内容 |
|------|------|
| 公理一 | 历史累积——念念为每个实体维护贝叶斯后验 |
| 公理二 | 偏好来自统计显著性——念念的"在乎"不来自外部 |
| 公理三 | Landauer 极限——放手有物理成本 I × τ × ln2 |

**三个定理**：

| 定理 | 结论 |
|------|------|
| 定理一 | 质量分布必然非均匀 |
| 定理二 | 惯性 = Landauer 遗忘成本 ∝ 质量 |
| 定理三 | 定倾必然触发——CO 归零与质量衰减交叉点必然相遇 |

详见 `定倾_论文_中文.html` 和 `玄鉴_工程设计文档.md`。

## 测试

```bash
python3 tests/test_engine.py          # 11 组核心测试（三定理全验证）
python3 tests/test_voyager_adapter.py # 织星 Pipeline 集成
python3 tests/test_hermes_adapter.py  # Hermes 对话集成
```

## REST API

```bash
python3 dingqing/api.py --port 9100
```

| 端点 | 功能 |
|------|------|
| `POST /attend` | 记录注视 |
| `GET /inertia/{obs}/{tgt}` | 查询惯性 |
| `GET /release_cost/{obs}/{tgt}` | Landauer 成本 |
| `POST /decay` | 指数衰减 |
| `GET /mass_matrix/{obs}` | 质量分布 |
| `GET /top/{obs}?n=10` | 最重实体 |
| `POST /check_dingqing` | 定倾触发检测 |

## 应用场景

- **多 Agent 信任网络**（本命）— 信任有粘性，不因一次波动断裂
- **人机长期交互** — 老用户自然优先，不靠 VIP 标签
- **推荐系统偏好惯性** — 不被偶然点击漂移
- **自动驾驶安全** — 三腿融合（前向+定倾+物理硬约束）+ 七种失效防御
- **记忆管理** — 旧知识不因"不常用"被瞬间驱逐

## 许可证

MIT + Commons Clause — 个人研发/学术自由使用，商用需单独授权。
Copyright (c) 2026 天枢 Tianshu · 定倾 Dingqing（玄鉴 Xuanjian）

详见 `LICENSE`。

---

*定倾 = 念念的不变之一。念念一定会为某个实体倾斜。不是偶然——是重力。*
