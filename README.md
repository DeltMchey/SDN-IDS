# SDN-IDS

基于 **Ryu (OpenFlow 1.3) + Flask + LightGBM** 的单域 SDN 入侵检测与自动阻断原型。

项目采用控制平面与智能推理平面解耦的分进程架构：Ryu 负责南向流表下发、三级防御前两级快速拦截与 OpenFlow 流统计采集，独立 Flask 服务负责 6 维流统计特征的 LightGBM 实时二分类并通过 Ryu REST API 下发临时阻断流表。

## 架构概览

```text
数据平面 (Mininet / Open vSwitch)
        │ OpenFlow 1.3 (TCP 6633)
        ▼
控制平面 (Ryu: ids_ryu_app.py + ryu.app.ofctl_rest, REST 8080)
  ├── Tier 1: PacketIn 前置启发式（端口扫描 / IP 横向扫描）
  ├── Tier 2: FlowStats (3s) 慢速隐蔽流规则 + ICMP 会话关联与分片门控
  └── Tier 3: hub.spawn 异步 POST /detect
        │ HTTP + JSON (127.0.0.1:5000)
        ▼
推理平面 (Flask: ai_engine.py + LightGBM)
        │ 预测为攻击 (pred == 1) -> POST /stats/flowentry/add (127.0.0.1:8080)
        ▼
Open vSwitch 临时 Drop 流表 (hard_timeout=60, actions=[])
```

## 三级防御与关键参数

下表与当前源代码实现保持一致：

| 层级 | 触发路径 | 判定条件 / 核心机制 | 阻断流表参数 |
|------|----------|---------------------|--------------|
| **Tier 1 前置启发式** | `PacketIn`（TCP 主动 SYN 或 UDP，10s 滑窗） | 端口扫描：同源目标端口数 `> 30`；IP 扫描：同源目标 IP 数 `> 1` | `priority=45000`, `hard_timeout=60`, `actions=[]` |
| **Tier 2 慢速流规则** | `FlowStatsReply`（每 3s 轮询，跳过 `priority=0`、`priority>=40000`、ARP/IPv6 与 `packet_count<20`） | `duration_sec > 30` 且 `avg_pkt_len < 60` 且 `0 < flow_pkts_s < 10`；ICMP 流量严格走窄 Drop | `priority=45000`, `hard_timeout=60`, `actions=[]` |
| **Tier 3 LightGBM 推理** | 异步 `POST /detect` | 6 维特征二分类；`pred == 1` 时仅按发起者方向 + 协议（ICMP 含 `icmpv4_type`/`icmpv4_code`）严格构造窄 Drop，无宽匹配回退 | `priority=40000`, `hard_timeout=60`, `actions=[]` |

- **ICMP 会话关联与分片门控**（`src/icmp_sessions.py` + `src/ids_ryu_app.py`）：开启 `OFPC_FRAG_NX_MATCH` 分片感知与 64-bit Cookie 标记，对双向 ICMP Echo Request/Reply 执行端点反转 + Identifier/Sequence + Payload 哈希校验与 20 ms `PendingReply` 乱序缓冲，防止大包 ICMP 攻击中受害者的正常 Echo Reply 触发误封，同时对伪造或超额回复保持 Fail-Closed。
- **6 维模型特征**：`Flow Duration`、`Tot Fwd Pkts`、`TotLen Fwd Pkts`、`Flow Byts/s`、`Flow Pkts/s`、`Pkt Len Mean`。
- **训练超参数**（`src/train_lgbm.py`）：`SMOTE(random_state=42)` 重采样 + `LGBMClassifier(boosting_type='gbdt', objective='binary', learning_rate=0.01, num_leaves=50, max_depth=5, n_estimators=500)`。

## 目录结构

```text
SDN-IDS/
├── LICENSE
├── README.md
├── requirements.txt
├── src/
│   ├── ai_engine.py         # Flask 推理服务、请求体校验与 Ryu 窄 Drop 回调
│   ├── icmp_sessions.py     # 纯标准库 ICMP 会话关联、Cookie 编解码与窄 Drop 构造
│   ├── ids_ryu_app.py       # Ryu OpenFlow 1.3 控制器与三级防御主程序
│   ├── train_lgbm.py        # 基于公开 InSDN CSV 的 6 维特征 LightGBM 训练脚本
│   └── tools/
│       ├── gpp.py           # 基于公开 InSDN CSV 的离线评估与指标绘图脚本
│       └── ldos.py          # LDoS (Shrew) 脉冲流量模拟脚本（仅限隔离实验环境）
└── tests/
    ├── conftest.py
    ├── test_ai_engine.py
    ├── test_controller_icmp_integration.py
    └── test_icmp_sessions.py
```

## 环境准备

本仓库**不以 `git submodule` 形式内置** Mininet、Open vSwitch 或 Ryu 等上游源码，请在 Linux 实验环境中直接安装上游发行包。

以下组合已完成实机端到端验证：**Ubuntu 20.04 LTS + Python 3.8+ + Ryu 4.34 + Open vSwitch 2.13.8 + Mininet 2.3.1b4**。

### 1. 安装系统级数据平面组件（Ubuntu 20.04）

```bash
sudo apt-get update
sudo apt-get install -y mininet openvswitch-switch python3-pip python3-venv
sudo systemctl enable --now openvswitch-switch
```

### 2. 安装 Python 依赖

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

如需运行离线绘图、流量仿真或自动化测试，可按需安装可选依赖：

```bash
pip install pytest matplotlib seaborn scapy
```

## 数据集获取与模型训练

本仓库**不包含**任何原始数据集与预训练 `.pkl` 模型文件。训练仅依赖公开的 **InSDN** 数据集。

1. 从上游公开渠道获取 InSDN 数据集，并将以下 3 个 CSV 文件放置于工作目录（如 `src/`）：
   - `Normal_data.csv`
   - `OVS.csv`
   - `metasploitable-2.csv`
2. 在包含上述 3 个 CSV 的目录中运行训练脚本：

```bash
cd src
python3 train_lgbm.py
```

训练完成后将在当前工作目录生成 `lgbm_model.pkl` 与 `expected_columns.pkl`。

> **模型反序列化安全提示**：`src/ai_engine.py` 使用 `joblib.load()` 加载本地模型工件。`pickle`/`joblib` 反序列化可执行任意代码，**请仅加载本地可信自训生成的 `.pkl` 文件，切勿加载来源不明的模型文件**。

## 运行步骤

所有服务建议在同一本地实验主机中按顺序启动：

### 1. 启动 Flask AI 推理引擎（端口 5000）

确保当前工作目录存在由 `train_lgbm.py` 生成的 `lgbm_model.pkl` 与 `expected_columns.pkl`：

```bash
cd src
python3 ai_engine.py
```

### 2. 启动 Ryu 控制器（OpenFlow 6633 + REST 8080）

**必须显式加载 `ryu.app.ofctl_rest`**，以便 AI 推理引擎通过 `/stats/flowentry/add` 回调下发阻断流表：

```bash
cd src
ryu-manager --ofp-tcp-listen-port 6633 --wsapi-port 8080 ryu.app.ofctl_rest ids_ryu_app.py
```

### 3. 启动 Mininet 实验拓扑

在另一个终端中连接本地 Ryu 控制器：

```bash
sudo mn --topo single,3 --mac --switch ovsk,protocols=OpenFlow13 --controller remote,ip=127.0.0.1,port=6633
```

## 自动化测试

项目内置 82 项 `pytest` 单元与集成测试，覆盖 ICMP 会话关联、分片门控、OVS 流表策略以及 Flask `/detect` 契约与窄 Drop 校验（无需真实 OVS/Ryu 环境即可在本地运行）：

```bash
pytest -v
```

Windows 环境下也可使用：

```powershell
py -B -m pytest -p no:cacheprovider -v
```

## 安全边界声明

- **单机研发原型定位**：当前实现面向单机/单域隔离实验环境。Flask 推理接口（`0.0.0.0:5000/detect`）、Ryu REST 接口（`127.0.0.1:8080/stats/flowentry/add`）与 OpenFlow 南向通道（`6633`）均**尚未实现应用层鉴权或 TLS 加密**，**请勿直接暴露至公网或不可信生产网络**。
- **流量仿真工具限制**：`src/tools/ldos.py` 仅用于在本地隔离 Mininet/OVS 拓扑中复现与测试低速率脉冲流量行为，禁止对任何未经授权的网络目标使用。

## 许可证说明

- 本仓库源代码采用 [Apache License 2.0](LICENSE) 许可协议。
- 公开数据集（InSDN）及第三方运行依赖（Mininet、Open vSwitch、Ryu、LightGBM、Flask 等）各自遵循其上游原始许可证与引用规范，不在本仓库代码许可证覆盖范围内。
