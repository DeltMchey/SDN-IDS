# SDN-IDS

基于 **Ryu (OpenFlow 1.3) + Flask + LightGBM** 的单域 SDN 入侵检测与自动阻断系统。

项目采用控制平面与推理平面解耦的分进程架构：Ryu 负责南向流表下发、三级防御前两级快速拦截与 OpenFlow 流统计采集，独立 Flask 推理服务负责 6 维流统计特征的原生 LightGBM 实时二分类并通过 Ryu REST API 下发窄匹配临时阻断流表。

## 架构概览

```text
数据平面 (Mininet / Open vSwitch)
        │ OpenFlow 1.3 (TCP 6653)
        ▼
控制平面 (sdn-ids-controller: ryu.app.ofctl_rest + sdn_ids.controller.app, WSAPI 127.0.0.1:8080)
  ├── Tier 1: PacketIn 前置启发式（有界 LRU+TTL 端口扫描 / IP 横向扫描）
  ├── Tier 2: FlowStats (3s) 慢速隐蔽流规则 + ICMP 会话关联与分片门控
  └── Tier 3: AIEngineClient（有界队列 256 / 1x 瞬态重试 / 熔断降级 + HMAC-SHA256 签名）
        │ HTTP + JSON + HMAC-SHA256 (127.0.0.1:5000/detect)
        ▼
推理平面 (sdn-ids-ai: Flask + 原生 LightGBM Booster + /healthz + /readyz)
        │ 预测为攻击 (pred == 1) -> POST /stats/flowentry/add (127.0.0.1:8080)
        ▼
Open vSwitch 窄匹配临时 Drop 流表 (hard_timeout=60, actions=[])
```

## 三级防御与关键参数

| 层级 | 触发路径 | 判定条件 / 核心机制 | 阻断流表参数 |
|------|----------|---------------------|--------------|
| **Tier 1 前置启发式** | `PacketIn`（TCP 主动 SYN 或 UDP，10s 滑窗，有界 4096 LRU） | 端口扫描：同源目标端口数 `> 30`；IP 扫描：同源目标 IP 数 `> 1` | `priority=45000`, `hard_timeout=60`, `actions=[]` |
| **Tier 2 慢速流规则** | `FlowStatsReply`（每 3s 轮询，跳过 `priority=0`、`priority>=40000`、ARP/IPv6 与 `packet_count<20`） | `duration_sec > 30` 且 `avg_pkt_len < 60` 且 `0 < flow_pkts_s < 10`；ICMP 流量严格走窄 Drop | `priority=45000`, `hard_timeout=60`, `actions=[]` |
| **Tier 3 LightGBM 推理** | `AIEngineClient` 异步 `POST /detect` | 6 维特征原生 Booster 二分类；`pred == 1` 时仅按发起者方向 + 协议（ICMP 含 `icmpv4_type`/`icmpv4_code`）构造窄 Drop，无宽匹配回退 | `priority=40000`, `hard_timeout=60`, `actions=[]` |

- **ICMP 会话关联与分片门控**：开启 `OFPC_FRAG_NX_MATCH` 分片感知与 64-bit Cookie 标记，对双向 ICMP Echo Request/Reply 执行端点反转 + Identifier/Sequence + Payload 哈希校验与 20 ms `PendingReply` 乱序缓冲，防止大包 ICMP 攻击中受害者的正常 Echo Reply 触发误封，同时对伪造或超额回复保持 Fail-Closed；`DEAD_DISPATCHER` 断开时全量清理交换机状态。
- **6 维模型特征**：`Flow Duration`、`Tot Fwd Pkts`、`TotLen Fwd Pkts`、`Flow Byts/s`、`Flow Pkts/s`、`Pkt Len Mean`。

## 目录结构

```text
SDN-IDS/
├── .env.example
├── .github/workflows/
│   ├── ci.yml                     # Python 3.8 + 3.12 PR CI（AST/ruff/pytest/卫生门/pip-audit）
│   └── e2e-mininet.yml            # 自托管 Linux+Mininet 手动触发 E2E 冒烟
├── LICENSE
├── README.md
├── SECURITY.md
├── pyproject.toml                 # sdn-ids 包与 CLI 入口定义
├── config/default.json            # 默认 JSON 配置（可由 SDN_IDS_* 环境变量覆盖）
├── deploy/
│   ├── Dockerfile.controller
│   ├── Dockerfile.inference
│   └── docker-compose.yml         # 可选控制+推理容器编排（Mininet/OVS 位于宿主机）
├── scripts/
│   ├── setup_ubuntu.sh            # Ubuntu 20.04/22.04 环境检查与安装
│   ├── download_insdn.sh          # 公开 InSDN 数据集校验与 SHA-256 记录
│   ├── run_local.sh               # 本地一键启动 sdn-ids-ai + Ryu（含 /readyz 就绪等待）
│   └── stop_local.sh              # 优雅停止本地服务（支持 --clean-mn）
├── src/
│   ├── sdn_ids/
│   │   ├── common/                # config, constants, logging（脱敏）, auth（HMAC/mTLS）, model_io
│   │   ├── controller/            # app, cli, ai_client, icmp_sessions, icmp_dataplane, heuristics, flow_stats
│   │   ├── inference/             # app, routes, ryu_client, schema, security
│   │   ├── training/              # dataset, pipeline（70/15/15 无泄漏 + Train-only SMOTE）, artifacts, cli
│   │   └── tools/                 # evaluate_plots, ldos_sim（实验室护栏）
│   ├── ids_ryu_app.py             # 向后兼容薄壳
│   ├── icmp_sessions.py           # 向后兼容薄壳
│   ├── ai_engine.py               # 向后兼容薄壳
│   ├── train_lgbm.py              # 向后兼容薄壳
│   └── tools/{gpp.py,ldos.py}     # 向后兼容薄壳
└── tests/
```

## 安装与环境准备

实机验证环境：**Ubuntu 20.04/22.04 LTS + Python 3.8+ + Ryu 4.34 + Open vSwitch 2.13+ + Mininet 2.3+**。

```bash
# Ubuntu 裸机/VM 一键检查与安装
bash scripts/setup_ubuntu.sh
source .venv/bin/activate
```

或通过 `pyproject.toml` 按需安装分层依赖：

```bash
pip install -e "."                        # 推理核心（Flask, requests, lightgbm, numpy）
pip install -e ".[controller]"            # + Ryu 4.34 / eventlet（需 Python 3.8）
pip install -e ".[training]"              # + pandas / scikit-learn / imbalanced-learn
pip install -e ".[tools,dev]"             # + 绘图、仿真、pytest / ruff / pip-audit
```

## 无泄漏训练与原生模型导出

本仓库**不包含**任何原始数据集或 `.pkl`/`.joblib` 模型文件，推理服务默认拒绝加载 `pickle`/`joblib` 工件。

1. 获取公开 **InSDN** 数据集并将 `Normal_data.csv`、`OVS.csv`、`metasploitable-2.csv` 放入 `dataset/`，执行校验：
   ```bash
   bash scripts/download_insdn.sh dataset
   ```
2. 执行无泄漏训练（分层 `70% Train / 15% Val / 15% Test`，**仅在 Train 折执行 SMOTE**）并导出原生 `model.txt` + `model_manifest.json`（含 SHA-256 与 `atol=1e-12` 等价性验证）：
   ```bash
   sdn-ids-train --data-dir dataset --output-dir artifacts/model --verify-equivalence
   ```
3. 基于已导出的原生模型工件执行评估与绘图（不再重新训练）：
   ```bash
   sdn-ids-eval --manifest artifacts/model/model_manifest.json --data-dir dataset --output-dir artifacts/plots
   ```

## 配置与本地一键启停

1. 复制 `.env.example` 为 `.env` 并生成强随机 `SDN_IDS_HMAC_SECRET`：
   ```bash
   cp .env.example .env
   python3 -c "import secrets; print(secrets.token_hex(32))"
   ```
2. 一键启动推理服务（等待 `GET /readyz` 就绪）与 Ryu 控制器：
   ```bash
   bash scripts/run_local.sh
   ```
3. 启动 Mininet 实验拓扑：
   ```bash
   sudo mn --topo single,3 --mac --switch ovsk,protocols=OpenFlow13 --controller remote,ip=127.0.0.1,port=6653
   ```
4. 停止服务（可附加 `--clean-mn` 清理 Mininet 拓扑）：
   ```bash
   bash scripts/stop_local.sh --clean-mn
   ```

也可直接调用各 CLI 入口：`sdn-ids-ai --config config/default.json`、`sdn-ids-controller --config config/default.json`。

## 可选容器化部署

`deploy/docker-compose.yml` 提供控制平面与推理平面的可选容器编排（Mininet 与 Open vSwitch 依赖 Linux 内核网络命名空间，仍在宿主机 Linux/VM 运行并连接 `127.0.0.1:6653`）：

```bash
export SDN_IDS_HMAC_SECRET="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
docker compose -f deploy/docker-compose.yml up --build -d
```

## 自动化测试与 CI

本地运行全量测试（无需真实 OVS/Ryu）：

```bash
pytest -p no:cacheprovider -v
```

GitHub Actions（`.github/workflows/ci.yml`）在每次 `push` / `pull_request` 上自动执行 **Python 3.8 (`ubuntu-22.04`) + Python 3.12 (`ubuntu-latest`)** 双矩阵验证：Python 3.8 AST 与 `py_compile` 检查、`ruff check`、`pytest`、仓库卫生门（禁止 `.pkl`/`.joblib` 与 `>5 MiB` 文件）及 `pip-audit` 依赖扫描。

## 首版覆盖范围与已知限制

- **首版覆盖**：单域单控制器 OpenFlow 1.3 环境下的 Tier 1 扫描/横向探测阻断、Tier 2 慢速隐蔽流与 ICMP 会话关联/分片门控、Tier 3 6 维流统计 LightGBM 实时推理与窄 Drop、HMAC/mTLS 接口加固与熔断降级。
- **已知限制（LDoS AI 漏报）**：低速率脉冲型 LDoS（Shrew）流量在 3s 粗粒度流统计窗口下的 6 维特征与正常突发流量高度重叠，Tier 3 LightGBM 模型对低速率脉冲 LDoS 仍存在一定漏报风险；生产中需结合 Tier 1/Tier 2 启发式阈值调优或引入更细粒度时序特征进一步收敛。

## 安全与许可证

- 信任边界、鉴权、模型完整性校验与漏洞报告说明见 [SECURITY.md](SECURITY.md)。
- 源代码采用 [Apache License 2.0](LICENSE) 许可协议。
