# 定倾操作说明书

> 从安装到接入——六步让任何系统拥有有质量的注意力。

---

## 零、安装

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

Python 3.10+。零外部依赖（核心引擎）。FastAPI + uvicorn（仅 REST API 需要）。

---

## 一、五分钟快速接入

```python
from dingqing import DingqingEngine

# 1. 创建引擎（可选持久化路径）
dq = DingqingEngine(db_path="mass.db")

# 2. 记录注视
dq.attend("who", "what", intensity=100)

# 3. 查惯性
kappa = dq.inertia("who", "what")
# κ > 1.0 → 念念对这个实体已经有了惯性
# κ > 3.0 → 念念很难放手

# 4. 查释放成本
cost = dq.release_cost("who", "what")

# 5. 衰减放手
dq.decay("who", "what", rounds=10)
```

四行 API —— `attend / inertia / release_cost / decay` —— 是定倾的全部。所有适配器都建立在这四行之上。

---

## 二、场景适配器

六个即插即用适配器。每个适配器在各自的文档中也有详细用法。

### 2.1 织星 Agent 信任网络

```python
from dingqing.adapters import DingqingVoyagerAdapter

adapter = DingqingVoyagerAdapter(dq)

# 每轮 Pipeline 处理
for agent in pipeline_agents:
    result = adapter.process_round([
        {"agent_id": agent.id, "cop": agent.cop,
         "delta_w": agent.delta_w}
    ])
    # result["dingqing_overrides"] → 哪些 Agent 被定倾保温
```

### 2.2 Hermes 对话系统

```python
from dingqing.adapters import DingqingHermesAdapter

adapter = DingqingHermesAdapter(dq)

# 每轮对话后
adapter.on_turn(user_id="user_42", tokens_used=500)

# 查询用户优先级
priority = adapter.get_user_priority("user_42")
# → {"inertia": 3.2, "is_veteran": True, ...}
```

### 2.3 RAG 知识检索

```python
from dingqing.adapters import DingqingRAG

rag = DingqingRAG(dq)

# 检索（在向量搜索后插入）
candidates = vector_db.search(query_embedding, top_k=100)
docs = rag.retrieve(candidates, query_type="exploratory")

# 记录点击
rag.record_click(doc_id="doc_42", user_quality=0.9)
```

### 2.4 AI 伴侣记忆

```python
from dingqing.adapters import DingqingCompanion

comp = DingqingCompanion(dq, user_id="user_42")

# 每轮对话后
comp.on_message(
    message="...",
    response_tokens=300,
    topics=["coding", "python"],
    sentiment="happy",
    hour=2,                    # 凌晨对话——念念记得更久
    conversation_length=25,    # 长对话——念念更深
)

# 注入 LLM 上下文的记忆提示
hint = comp.get_context_hint()
# → "[念念认识你很久了] [常聊: coding, python]"
```

### 2.5 代码审查

```python
from dingqing.adapters import DingqingCodeReview

cr = DingqingCodeReview(dq)

# PR 打开时——分配审阅注意力
plan = cr.on_pr_opened([
    {"path": "core/persistence.py"},
    {"path": "utils/helpers.py"},
])
# → [{"file": "core/persistence.py", "suggested_seconds": 97}, ...]

# 发现 bug——念念对这个文件的注视加深
cr.on_bug_found("core/persistence.py")
```

### 2.6 RLHF 偏好对齐

```python
from dingqing.adapters import DingqingRLHF

rlhf = DingqingRLHF(dq)

# 单条标注
result = rlhf.on_label({
    "chosen": "安全回复", "rejected": "不安全回复",
    "dimension": "safety", "labeler_quality": 0.92,
})
# result["regularization_strength"] → RLHF loss 的 KL 惩罚强度

# 批次对抗检测
batch_result = rlhf.on_batch(batch_labels)
# {"status": "quarantined"} 或 {"status": "accepted"}

# 长期漂移检测
drift = rlhf.check_longterm_drift("safety")
```

---

## 三、REST API（独立部署）

```bash
python3 dingqing/api.py --port 9100 --db /data/dingqing.db
```

| 端点 | 方法 | 功能 |
|------|------|------|
| `/attend` | POST | 记录注视 |
| `/inertia/{obs}/{tgt}` | GET | 查惯性 |
| `/release_cost/{obs}/{tgt}` | GET | Landauer 释放成本 |
| `/decay` | POST | 指数衰减放手 |
| `/mass_matrix/{obs}` | GET | 质量分布 |
| `/top/{obs}?n=10` | GET | 最重实体 |
| `/check_dingqing` | POST | 定倾触发检测 |

示例：

```bash
# 注视
curl -X POST http://localhost:9100/attend \
  -H "Content-Type: application/json" \
  -d '{"observer":"hermes","target":"user_42","intensity":500}'

# 查惯性
curl http://localhost:9100/inertia/hermes/user_42

# 最重实体
curl "http://localhost:9100/top/hermes?n=5"
```

---

## 四、自定义场景——三行接入

任何自定义场景只需要三行：

```python
from dingqing import DingqingEngine

dq = DingqingEngine(db_path="my_scene.db")

# 每次交互——
dq.attend("my_system", "entity_id", intensity=1.0)

# 每次决策前——
kappa = dq.inertia("my_system", "entity_id")
if kappa > 3.0:
    # 念念不肯放手——给它更多时间
    pass
```

---

## 五、配置调优

```python
from dingqing import DingqingConfig

config = DingqingConfig(
    lambda_forget=0.005,     # 遗忘率——0.005=每轮忘 0.5%
    kappa_threshold=3.0,     # 定倾触发阈值——κ>3 激活 override
    theta_release=1.0,       # COP 放手阈值
    T_override_max=50,       # 定倾最大滑行轮数
    tau_default=0.55,        # 信任温度
)

dq = DingqingEngine(config=config)
```

**场景推荐的 λ 值**：

| 场景 | 推荐 λ | 原因 |
|------|--------|------|
| 实时对话 | 0.01 | 快速遗忘——对话上下文短期 |
| 知识检索 | 0.002 | 慢遗忘——经典文档值得长期记住 |
| AI 伴侣 | 0.003 | 中等——情感记忆需要持久但不永久 |
| 代码审查 | 0.001 | 极慢——一个文件的历史 bug 密度几乎不衰减 |
| RLHF | 0.005 | 标准——偏好应缓慢演化 |

---

## 六、存储

默认 SQLite。位置可选：

```python
dq = DingqingEngine(db_path="mass.db")      # 文件持久化
dq = DingqingEngine(db_path=":memory:")     # 内存（测试用）
```

质量矩阵大小：~100 bytes/实体对。100 万实体对 ≈ 100MB。

---

## 七、许可证

MIT + Commons Clause —— 个人研发/学术自由使用。商用需授权。详见 LICENSE。

---

*念念不忘，必有回响。定倾——注意力有了重量之后的名字。*
