# 排障手册（Troubleshooting SOP）

覆盖医疗大模型应用 Harness 现场交付与运维中最常见的 7 类异常。

---

## 1. 接口异常（400 / 404 / 500 / 鉴权失败）

- **现象**：前端提示会话不存在、参数校验失败或 `/api/v1/triage/start` 返回 5xx。
- **排查步骤**：
  1. `curl -s http://127.0.0.1:8000/health` 确认服务存活与 `kb_version`。
  2. 检查请求是否携带 `session_id`（重启进程后内存态会话会清空，属预期行为；若需跨实例请接入 Redis）。
  3. 检查 `runs/audit_traces.jsonl` 最新一条 `trace_id` 对应 `tool_calls[].error`。
- **处置**：对 4xx 修正请求体；对 5xx 检查 `data/` 文件只读挂载与权限。

## 2. 检索漂移（Retrieval Drift）

- **现象**：相同主诉召回疾病顺序变化，或 `eval` 中 `RAG Recall@5` / `MRR` 下降。
- **排查步骤**：
  1. 对比 `runs/eval_latest.json` 与 `eval/baseline.json` 的 `kb_version` 是否一致（哈希变更说明 Excel 知识库被改动）。
  2. 调用 `POST /api/v1/kb/search` 查看 `debug.pre_rerank_top5` vs `debug.post_rerank_top5`、`sparse_rank` 与 `dense_rank`。
  3. 核查 `data/标准化结果_20260102_142815/标准化数据集.xlsx` 是否被误加了表头行（本系统固定按无表头读取，避免丢失第 1 行「酸中毒」）。
- **处置**：运行 `.venv/bin/python scripts/run_eval.py --mode offline --replay runs/failures_latest.jsonl` 定位退化样本，修复别名表或重排权重后更新基线。

## 3. 推理超时（LLM Timeout / 429 / 5xx）

- **现象**：Trace 中 `execution_mode` 变为 `llm_fallback_on_error`，`fallback_reason` 显示 `ReadTimeout` 或 `HTTP 429/503`。
- **排查步骤**：
  1. 检查 `LLM_BASE_URL`、`LLM_MODEL` 与网络连通性（院内网确认 vLLM 容器 `nvidia-smi` 与显存水位）。
  2. 查看 `.env` 中 `LLM_TIMEOUT_SECONDS` 与 `LLM_MAX_RETRIES`。
- **处置**：Harness 默认在有限重试后自动降级到 `offline_deterministic` 保活业务；恢复推理服务或临时切 `LLM_MODE=offline`。

## 4. 工具调用失败（Tool Call Failure）

- **现象**：`trace.tool_calls` 中某一项 `ok=false`，或评测硬门禁 `tool_chain_success_rate < 1.0`。
- **排查步骤**：
  1. 在 `runs/audit_traces.jsonl` 中过滤 `ok: false`，检查 `tool_name`、`arguments` 与 `error`。
  2. 若为 LLM 生成了非法参数名或缺失必填字段，确认 `msd_harness/tools.py` 的 `TOOL_SCHEMAS` 与 `agent.py` 参数兜底逻辑。
- **处置**：修复校验/兜底后运行 `.venv/bin/pytest tests/test_agent_and_api.py`。

## 5. 部署失败（启动报错 / 端口占用 / 容器健康检查失败）

- **现象**：`uvicorn` 或 `docker compose up` 无法通过 `/health`。
- **排查步骤**：
  1. 本地执行 `bash scripts/deploy_check.sh` 定位卡在依赖、单测、回归还是端口启动阶段。
  2. 确认无遗留进程占用端口：`lsof -i :8000`。
  3. 确认容器内 `runs/` 对 `appuser` 可写、`data/` 与 `processed_results/` 已只读挂载。
- **处置**：清理冲突进程或修正卷权限后重新启动并核对 `GET /health`。

## 6. 数据脱敏异常（PII Redaction Anomaly）

- **现象**：评测硬门禁 `pii_redaction_pass_rate < 1.0`，或疑似在响应/日志中发现明文敏感信息。
- **排查步骤**：
  1. **立即停止扩大采集**，在 `msd_harness/pii.py` 中用漏检样本复现 `redact_pii()`。
  2. 排查 `runs/audit_traces.jsonl` 确认是否仅包含 `[PHONE]`、`[ID_CARD]`、`[MRN]`、`[NAME]`、`[EMAIL]` 占位符。
- **处置**：补全正则规则并写入 `tests/test_pii_and_safety.py` 回归测试，重新运行全量评测确认门禁回到 100%。

## 7. 评测结果不稳定（Eval Flakiness）

- **现象**：多次运行 `run_eval.py` 指标波动。
- **排查步骤**：
  1. 确认评测命令是否误用了在线随机采样模式（默认应使用 `--mode offline` 进行确定性回归；在线 LLM 评测需固定 `temperature=0` 并记录模型版本与日期）。
  2. 对比 `runs/eval_latest.json` 中的 `kb_version` 与 `cases[].trace_id`。
- **处置**：将确定性 CI 门禁与在线 LLM 抽样评测分离，任何指标波动必须先用 `--replay runs/failures_latest.jsonl` 复现差异。
