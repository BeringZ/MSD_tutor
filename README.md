# MSD Tutor Harness — 医疗预诊 LLM 应用工程演示项目

> **非临床声明**：本项目为课程原型的工程化升级版，用于演示医疗大模型 **Harness 工程闭环**（脱敏与安全护栏、混合 RAG + 重排序与引用溯源、工具调用与降级、Trace 审计日志、30 例自动化评测/回放/回归门禁及容器化部署）。输出仅供工程演示与信息参考，**不构成医疗诊断依据**。

## 架构总览

```mermaid
flowchart LR
    U["用户自然语言主诉"] --> PII["PII 确定性脱敏<br/>(手机/身份证/病历号/姓名)"]
    PII --> EXT["症状抽取与归一化<br/>(lexicon + 否定词识别)"]
    PII -.可选.-> LLM["OpenAI 兼容 LLM<br/>(Function Calling / 摘要)"]
    EXT --> RF{"急症红旗拦截<br/>(胸痛/卒中/大出血/休克)"}
    RF -- 命中 --> EM["急诊预警 SHORT-CIRCUIT<br/>(急诊科 / 120 + 规则引用)"]
    RF -- 未命中 --> RAG["Hybrid RAG<br/>(BM25 + 向量 + RRF Fusion)"]
    RAG --> RR["医学特征重排序<br/>(IDF + RF 权重 - 否认惩罚)"]
    RR --> DEC{"停止条件判断"}
    DEC -- 继续追问 --> Q["信息熵最优下一问<br/>(附口语化解释)"]
    DEC -- 达到收敛 --> RES["结构化分诊结果<br/>(科室 + 建议 + doc_id 引用)"]
    Q & RES & EM --> LOG["只追加审计流水<br/>runs/audit_traces.jsonl"]
```

## 快速启动

### 1. 本地运行（默认零密钥离线可用）

```bash
uv venv --python 3.12 .venv
UV_LINK_MODE=copy uv pip install -r requirements.txt pytest
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

访问 `http://127.0.0.1:8000` 打开交互式预诊台与右侧 **Harness 工程调试面板**；API 文档见 `http://127.0.0.1:8000/docs`。

### 2. 接入真实 LLM / 私有化 vLLM

复制 `.env.example` 为 `.env` 并填写任一 OpenAI 兼容端点（支持 OpenAI、DeepSeek、通义千问 DashScope 或院内网 vLLM）：

```env
LLM_MODE=auto
LLM_API_KEY=sk-...
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
LLM_TIMEOUT_SECONDS=20
```

- 无 API Key 或 `LLM_MODE=offline`：自动走 `offline_deterministic` 模式（零网络依赖、可复现回归）。
- API 超时 / 429 / 5xx：有限重试后平滑降级为 `llm_fallback_on_error`，原因记录在 Trace 中，不阻断服务。

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `app.py` | FastAPI 服务（`/api/v1/*` 与旧版 Flask 路由兼容别名） |
| `msd_harness/config.py` | 环境变量与模式配置（`auto` / `llm` / `offline`） |
| `msd_harness/pii.py` | 中文医疗 PII 脱敏器 + 6 类临床急症红旗规则引擎 |
| `msd_harness/lexicon.py` | 1,032 项标准症状词表、别名映射、否定识别与口语解释 |
| `msd_harness/kb.py` | 412 种疾病知识库（`openpyxl` 直读无表头 Excel）、BM25 + 向量 RRF 混合检索、医学特征重排与信息熵追问选择 |
| `msd_harness/tools.py` | 4 个注册工具、OpenAI Function Calling Schema 与耗时/异常记录 |
| `msd_harness/llm.py` | OpenAI 兼容客户端（超时、重试、参数解析与安全降级） |
| `msd_harness/agent.py` | 多轮预诊状态机、引用溯源与只追加 JSONL 审计日志 |
| `msd_harness/eval_runner.py` | 自动化评测、失败样本导出、Replay 回放与基线回归门禁 |
| `eval/benchmark.jsonl` | 30 例真实知识库对齐基准（单轮/多轮/鉴别/红旗/PII/边界） |
| `eval/baseline.json` | 已验证离线基线指标（当前 30/30 通过） |
| `scripts/run_eval.py` | 评测 / 回放 / 回归门禁 CLI |
| `scripts/deploy_check.sh` | 一键部署自检脚本（依赖 + 单测 + 回归门禁 + 活体 API 冒烟） |
| `docs/TROUBLESHOOTING_SOP.md` | 7 类常见线上/现场问题排障手册 |
| `legacy/play.py` | 原始课程命令行脚本归档（不再被主服务依赖） |

## 评测、回放与回归门禁

```bash
# 运行完整 30 例评测并生成 runs/eval_latest.json 与 runs/eval_report_latest.md
.venv/bin/python scripts/run_eval.py --mode offline

# 与基线对比（硬门禁：红旗/PII/工具链/引用率必须 100%；核心指标下跌超容差返回非 0）
.venv/bin/python scripts/run_eval.py --mode offline --baseline eval/baseline.json

# 仅回放上次失败样本，快速调试
.venv/bin/python scripts/run_eval.py --mode offline --replay runs/failures_latest.jsonl

# 运行单元与 API 集成测试
.venv/bin/pytest -v

# 一键部署自检（启动临时 Uvicorn 验证 /health 与 /api/v1/triage/start）
bash scripts/deploy_check.sh
```

### 当前离线基线（`kb-4c701cd338`，30 例）

| 指标 | 结果 | 门禁 |
| --- | ---: | --- |
| Pass Rate | 100.0% (30/30) | >= 85% |
| Symptom Recall / F1 | 94.6% / 94.8% | — |
| RAG Recall@5 / MRR | 100.0% / 0.9306 | R@5 >= 80% |
| Department Top-1 / Top-3 | 91.7% / 100.0% | Top-3 >= 80% |
| Red-Flag Intercept Rate | 100% | **100% (HARD)** |
| PII Redaction Pass Rate | 100% | **100% (HARD)** |
| Tool Chain Success Rate | 100% | **100% (HARD)** |
| Citation Grounding Rate | 100% | **100% (HARD)** |
| Latency P50 / P95 | 8.2 ms / 39.2 ms | — |

## Docker 部署

```bash
docker compose up --build -d
curl http://127.0.0.1:8000/health
```

院内网私有化 GPU 推理可直接取消 `docker-compose.yml` 中 `vllm` 服务注释，并将 `LLM_BASE_URL` 指向 `http://vllm:8001/v1`。

## 核心 API 速查

- `GET /health`：返回服务状态、`kb_version`、疾病/症状数及执行模式
- `POST /api/v1/triage/start`：`{"text": "口语症状"}` -> 返回追问/分诊结果/急症拦截 + 完整 `trace`
- `POST /api/v1/triage/answer`：`{"session_id": "...", "symptom": "...", "answer": "yes|no|skip"}`
- `GET /api/v1/triage/{session_id}`：查询会话状态与最新结果
- `GET /api/v1/traces/{session_id}`：查看完整工具调用与 RAG 检索审计轨迹
- `POST /api/v1/kb/search`：直接测试 Hybrid RAG 召回与重排前后分数变化
- `GET /api/v1/eval/latest`：读取最新评测摘要 JSON
- 兼容别名：`/start_diagnosis`、`/answer_question`、`/get_result`、`/session_status`、`/clear_session`

## 现场面试可快速修改点（Live Modification Guide）

1. **新增急症红旗规则**：编辑 `msd_harness/pii.py` 中 `RED_FLAG_RULES`，在 `tests/test_pii_and_safety.py` 补一条用例并跑 `pytest`。
2. **调整重排权重 / 否认惩罚**：编辑 `msd_harness/kb.py` 中 `MedicalKnowledgeBase.search()` 的 `rerank` 公式，直接跑 `run_eval.py --baseline eval/baseline.json` 观察 `RAG R@5` 与 `MRR` 变化。
3. **扩展口语症状别名**：编辑 `data/symptom_lexicon.json` 的 `alias_to_standard`，重启或调用 `POST /api/v1/kb/search` 即时生效。
4. **增删评测用例**：在 `eval/benchmark.jsonl` 追加一行 JSONL，然后运行 `scripts/run_eval.py`。
