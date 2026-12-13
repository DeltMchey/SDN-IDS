# SDN-IDS (`v0.3.0`)

基于 **OS-Ken / Ryu (OpenFlow 1.3) + Production WSGI (Flask/Gunicorn/Waitress) + Native LightGBM** 的解耦式 SDN 多层入侵检测、分级限速与自适应抗饱和防御系统。

`v0.3.0` 完成控制面与推理面全面架构升级：迁移至支持 Python 3.10–3.13 的 **`os-ken` 主栈**（保留 `_of_backend.py` 薄回退层兼容 Python 3.8 `ryu==4.34`），**彻底废除无鉴权的 `:8080` `ofctl_rest` 北向写端口**，实现 `/detect` v2.0 同步闭环与控制器本地二次窄匹配校验、OVS 南向抗饱和加固与迟滞水位自适应 `idle_timeout`、13 维 InSDN Biflow 双向特征与静默期防抖、OpenFlow 1.3 Meter 分级容错状态机、在线滑窗 PSI 概念漂移监测、离线物理约束对抗评估 CLI（`sdn-ids-robustness`）以及双端只读 Prometheus `/metrics` 可观测体系。

## 架构概览

```text
数据平面: Mininet / Open vSwitch 2.13+ (scripts/harden_ovs.sh)
  ├── Controller 令牌桶限速 (rate_limit=1000 pps, burst=200) + 可选南向 OpenFlow 1.3 mTLS
  └── Flow_Table 0 (flow_limit=4096, overflow_policy=evict, groups="NXM_OF_IN_PORT[]" 公平淘汰)
        │
        │ OpenFlow 1.3 (:6653 TCP/SSL — PacketIn / Multipart FlowStats / FlowMod / MeterMod / ErrorMsg)
        ▼
控制平面: sdn-ids-controller (os-ken 主栈 / ryu 回退) | 只读指标 127.0.0.1:9108/metrics
  ├── Tier 1: PacketIn 前置启发式（有界 LRU+TTL 扫描拦截）+ 4 元组 BiflowCorrelator 发起/响应角色关联
  ├── Tier 2: Multipart FlowStats xid 重组 + SwitchWatermarkManager (70%/90%, 5% 迟滞自适应超时)
  │           + 慢速隐蔽流拦截 + ICMP 会话/分片门控 (20ms 乱序吸收) + Active-Delta Gate (静默流跳过)
  └── Tier 3: AIEngineClient (有界队列 256 / 1x 重试 / 熔断器) ──► POST /detect (HMAC-SHA256)
                                                                      │
        ┌─────────────────────────────────────────────────────────────┘
        ▼
推理平面: sdn-ids-ai (Gunicorn gthread / Waitress, 单进程 workers=1, threads=4) | 127.0.0.1:5000
  ├── Native LightGBM 13-Dim Biflow Booster (SHA-256 校验, 禁 pickle/joblib)
  ├── OnlineDriftDetector (增量滑窗 PSI + 阳性率漂移告警) + GET /healthz /readyz /metrics
  └── Sync HTTP 200 v2.0 JSON (decision_band, recommended_action, narrow_match, drift_alert)
        │
        ▼
控制器本地纵深防御执行 (DispositionAndMeterManager — 零 :8080 REST 暴露)
  ├── 二次 build_narrow_drop_match 校验（拒绝任何宽泛/篡改匹配）
  ├── Suspect (0.50..0.85): 第 1 次防抖观测 → 第 2..3 次 OFPMeterMod (512 kbps) + prio=30000 限速流
  │   (遇 OFPET_METER_MOD_FAILED 自动闩锁降级 narrow_drop 30s 或 skip_meter) → 第 >=4 次升级 Drop
  └── Malicious (>= 0.85): 立即下发 prio=40000 窄 Drop (hard_timeout=60s) 并回收既有 Meter ID
```

## 核心防御层级与关键机制

| 层级 / 模块 | 触发路径 | 核心判定与容错机制 | OpenFlow 处置参数 |
|---|---|---|---|
| **Tier 1 扫描启发式** | `PacketIn`（10s 滑窗，4096 LRU） | 同源目标端口 `> 30` 或目标 IP `> 1` | `priority=45000`, `hard_timeout=60s`, `actions=[]` |
| **南向水位自适应** | Multipart `FlowStatsReply` 完整快照 | `NORMAL (<70%)` → `HIGH (70%–90%, 回落 <65%)` → `CRITICAL (>=90%, 回落 <85%)`；清零非 Table-Miss L2 永久流 | IPv4 `10s → 5s → 2s`；非 IPv4 L2 `30s → 15s → 5s` |
| **Tier 2 慢速流与静默门控** | `FlowStatsReply`（每 3s） | 慢速流：`duration > 30s & pkt_len < 60B & 0 < pps < 10`；静默门控：非首轮且 `delta_total_pkts <= 0` 跳过送检 | 慢速流 `priority=45000` Drop；静默流 `0` 误送检 |
| **Tier 3 Suspect 分级限速** | `/detect` `0.50 <= prob < 0.85` | 第 1 次防抖；连续 `2..3` 次下发 Meter 限速；不支持 Meter 的数据面自动降级 `narrow_drop` (`30s`) | `OFPMeterMod(512kbps)` + `priority=30000`, `hard_timeout=30s` |
| **Tier 3 Malicious / 升级阻断** | `/detect` `prob >= 0.85` 或连续可疑 `>= 4` 次 | 本地二次 `build_narrow_drop_match` 校验通过后直发窄 Drop，并回收关联 Meter ID / 分片 ICMP 状态 | `priority=40000`, `hard_timeout=60s`, `actions=[]` |

### 13 维 InSDN Biflow 特征集（离线归正与在线 L4 载荷对齐）

- **离线清洗归正**：针对 CICFlowMeter v3 对部分单向洪泛记录为 `Tot Fwd Pkts == 0, Tot Bwd Pkts > 0` 的现象，训练加载器自动原地对调正反向列并置 `Down/Up Ratio = 0.0`。
- **在线 4 元组配对与协议头扣除**：保持 4 元组转发流表抗随机源端口 `PacketIn` 风暴，通过有界 `BiflowCorrelator` 关联发起流与响应流（已关联 TCP/UDP 响应流与已验证 ICMP Echo Reply 免于单独误封），扣除协议头开销（TCP `54B`、UDP/ICMP `42B`、其他 IPv4 `34B`）对齐 L4 载荷字节，并以截断整除 `float(int(P_bwd // P_fwd))` 对齐 `Down/Up Ratio`：
  1. `Flow Duration` ($\mu\text{s}$) · 2. `Tot Fwd Pkts` · 3. `TotLen Fwd Pkts` · 4. `Flow Byts/s` · 5. `Flow Pkts/s` · 6. `Pkt Len Mean` · 7. `Tot Bwd Pkts` · 8. `TotLen Bwd Pkts` · 9. `Fwd Pkt Len Mean` · 10. `Bwd Pkt Len Mean` · 11. `Fwd Pkts/s` · 12. `Bwd Pkts/s` · 13. `Down/Up Ratio`。

## 目录结构

```text
SDN-IDS/
├── .env.example
├── .github/workflows/
│   ├── ci.yml                     # Python 3.8 + 3.12 双矩阵 CI（Py3.12 真实安装并 pip-audit os-ken）
│   └── e2e-mininet.yml            # 自托管 Linux+Mininet OpenFlow 1.3 冒烟工作流
├── config/default.json            # 默认 JSON 配置（支持 SDN_IDS_* 环境变量覆盖与旧键兼容忽略）
├── deploy/
│   ├── Dockerfile.controller      # Python 3.12-slim + os-ken（暴露 6653 / 9108，零 8080）
│   ├── Dockerfile.inference       # Python 3.12-slim + 生产单进程 WSGI（暴露 5000）
│   └── docker-compose.yml
├── scripts/
│   ├── setup_ubuntu.sh            # Ubuntu 自动优选 Python 3.10+ (os-ken) / 回退 3.8 (ryu)
│   ├── harden_ovs.sh              # OVS 幂等限速、Flow_Table 公平淘汰与南向 OpenFlow mTLS 脚本
│   ├── download_insdn.sh          # 公开 InSDN 数据集校验与 SHA-256 记录
│   ├── run_local.sh               # 本地启动生产 WSGI sdn-ids-ai + sdn-ids-controller
│   └── stop_local.sh              # 优雅停止本地服务（支持 --clean-mn）
├── src/sdn_ids/
│   ├── common/                    # config, constants, logging, auth, model_io, metrics (Prometheus 0.0.4)
│   ├── controller/                # _of_backend, app, cli, ai_client, watermark, meter_manager,
│   │                              # metrics_server (:9108), flow_stats (BiflowCorrelator), heuristics,
│   │                              # icmp_sessions, icmp_dataplane
│   ├── inference/                 # app, wsgi (单进程守卫), routes (/detect v2 + /metrics), drift (PSI),
│   │                              # schema, security, ryu_client (deprecated compat)
│   ├── training/                  # dataset (单向归正), pipeline (pre-SMOTE PSI 基线), artifacts (v2.0), cli
│   └── tools/                     # evaluate_plots (sdn-ids-eval), robustness (sdn-ids-robustness), ldos_sim
└── tests/                         # 全量单元与集成测试套件（零外部守护进程依赖、零 sys.modules 泄漏）
```

## 安装与环境准备

支持 **Python 3.10–3.13（推荐，原生 `os-ken` + `gunicorn`/`waitress`）** 及 **Ubuntu 20.04 Python 3.8（自动回退 `ryu==4.34`）**：

```bash
# Ubuntu 一键检查与安装（自动探测 Python 3.12/3.11/3.10 -> os-ken，回退 Python 3.8 -> ryu）
bash scripts/setup_ubuntu.sh
source .venv/bin/activate
```

或按需分层安装：

```bash
pip install -e ".[wsgi]"                        # 推理核心 + 生产 WSGI (gunicorn / waitress)
pip install -e ".[controller]"                  # 控制平面 (Py>=3.10 自动装 os-ken; Py<3.10 装 ryu==4.34)
pip install -e ".[training,tools,dev]"          # 训练、对抗评估、绘图、pytest / ruff / pip-audit
```

## 无泄漏 13 维训练、评估与物理约束对抗评测

1. 校验公开 **InSDN** 数据集（`Normal_data.csv`、`OVS.csv`、`metasploitable-2.csv`）：
   ```bash
   bash scripts/download_insdn.sh dataset
   ```
2. 执行无泄漏训练（单向归正清洗 → 分层 `70/15/15` → pre-SMOTE 10 分位 PSI 基准提取 → 仅 Train 折 SMOTE → 导出 `schema_version="2.0"` `model.txt` + `model_manifest.json` + `atol=1e-12` 等价校验）：
   ```bash
   sdn-ids-train --data-dir dataset --output-dir artifacts/model --verify-equivalence
   ```
3. 生成 Holdout Test 评估图表与离线二维物理约束对抗鲁棒性报告（包长填充 `0..512 B/pkt`，严守 `<= 1460 B/pkt` 上限 × 速率拉伸 `1.0x..10.0x`，对比纯模型逃逸率与叠加 Tier 2 后的系统净逃逸率）：
   ```bash
   sdn-ids-eval --manifest artifacts/model/model_manifest.json --data-dir dataset --output-dir artifacts/plots
   sdn-ids-robustness --manifest artifacts/model/model_manifest.json --data-dir dataset --output-dir artifacts/robustness
   ```

## 南向 OVS 加固、本地启停与可观测指标

1. 配置 `.env` 并启动生产 WSGI 推理服务与 OpenFlow 控制器：
   ```bash
   cp .env.example .env
   # 编辑 .env 填入 python3 -c "import secrets; print(secrets.token_hex(32))" 生成的 SDN_IDS_HMAC_SECRET
   bash scripts/run_local.sh
   ```
2. 启动 Mininet OpenFlow 1.3 拓扑并对交换机施加南向抗饱和加固（幂等无孤儿表）：
   ```bash
   sudo mn --topo single,3 --mac --switch ovsk,protocols=OpenFlow13 --controller remote,ip=127.0.0.1,port=6653
   sudo bash scripts/harden_ovs.sh --bridge s1 --rate-limit 1000 --burst-limit 200 --flow-limit 4096
   sudo bash scripts/harden_ovs.sh --bridge s1 --verify
   ```
   如需开启南向 OpenFlow 1.3 双向 TLS，可在仓库外目录初始化 PKI（例如 `sudo bash scripts/harden_ovs.sh --init-pki /etc/sdn-ids/pki --bridge s1 --enable-tls --controller-ip 127.0.0.1 --port 6653`）并在 `.env` 中开启 `SDN_IDS_TLS_ENABLED=true`。
3. 抓取双端 Prometheus `0.0.4` 实时监控指标：
   ```bash
   curl -fsS http://127.0.0.1:5000/metrics   # 推理延迟直方图、分级决策计数、401 细分原因、13 维 PSI 漂移与模型指纹
   curl -fsS http://127.0.0.1:9108/metrics   # 控制器 AI 队列/熔断、静默跳过数、活跃 Meter/降级计数、流表水位与自适应超时
   ```
4. 停止服务：
   ```bash
   bash scripts/stop_local.sh --clean-mn
   ```

## `v0.3.0` 发布质量门（Release Gate `L1-09`）

- **离线泛化质量门**：公开 InSDN Holdout Test `ROC-AUC >= 0.990`、`Recall >= 0.980`、`FPR <= 0.010`，原生 `Booster` 等价误差 `max_abs_diff <= 1e-12`。
- **控制面与数据面安全门**：业务模块零直接 `import ryu`，`:8080` 零监听，控制器只读 `:9108` 写方法返回 `405`，`HMAC` 模式下多进程 WSGI (`workers > 1`) 100% 启动期 fail-fast 阻断。
- **在线性能与零误封门**：受害者/服务端正常响应流（ICMP Echo Reply 及 TCP/UDP 关联响应流）与静默期老化流误封率 `= 0%`，本地 `/detect` v2.0 同步推理延迟 `p95 <= 15 ms`。

## 自动化测试与许可证

```bash
pytest -p no:cacheprovider -v
```

- 信任边界、鉴权策略、南向加固护栏与漏洞披露规范详见 [SECURITY.md](SECURITY.md)。
- 源代码采用 [Apache License 2.0](LICENSE) 许可协议。
