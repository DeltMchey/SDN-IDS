"""Shared protocol, feature, OpenFlow, and default capacity constants."""

from __future__ import annotations

from typing import Dict, Tuple

# Legacy v0.2.x 6-dimensional CIC-IDS flow feature schema (retained for v1 manifest compatibility)
LEGACY_6_FEATURE_COLUMNS: Tuple[str, ...] = (
    "Flow Duration",
    "Tot Fwd Pkts",
    "TotLen Fwd Pkts",
    "Flow Byts/s",
    "Flow Pkts/s",
    "Pkt Len Mean",
)

# v0.3.0 13-dimensional InSDN Biflow feature schema (shared by controller, inference, training)
FEATURE_COLUMNS: Tuple[str, ...] = (
    "Flow Duration",
    "Tot Fwd Pkts",
    "TotLen Fwd Pkts",
    "Flow Byts/s",
    "Flow Pkts/s",
    "Pkt Len Mean",
    "Tot Bwd Pkts",
    "TotLen Bwd Pkts",
    "Fwd Pkt Len Mean",
    "Bwd Pkt Len Mean",
    "Fwd Pkts/s",
    "Bwd Pkts/s",
    "Down/Up Ratio",
)

# L2+L3+L4 byte overhead per packet subtracted online to align OpenFlow byte_count with L4 payload bytes
PROTO_HEADER_BYTES: Dict[int, int] = {
    6: 54,   # Eth(14) + IPv4(20) + TCP(20)
    17: 42,  # Eth(14) + IPv4(20) + UDP(8)
    1: 42,   # Eth(14) + IPv4(20) + ICMP(8)
}
DEFAULT_IPV4_HEADER_BYTES = 34  # Eth(14) + IPv4(20)
MAX_TCP_PAYLOAD_BYTES = 1460.0

# Ethernet & IP / L4 protocol constants
ETH_TYPE_IPV4 = 0x0800
ETH_TYPE_ARP = 0x0806
ETH_TYPE_IPV6 = 0x86DD
IP_PROTO_ICMP = 1
IP_PROTO_TCP = 6
IP_PROTO_UDP = 17
ICMP_ECHO_REPLY = 0
ICMP_ECHO_REQUEST = 8
ICMP_CODE_ZERO = 0
IPV4_MF_FLAG = 0x1
TCP_SYN_FLAG = 0x02
TCP_ACK_FLAG = 0x10
TCP_RST_ACK_MASK = 0x14

# OpenFlow backend selector defaults
ENV_OF_BACKEND = "SDN_IDS_OF_BACKEND"
VALID_OF_BACKENDS: Tuple[str, ...] = ("auto", "os_ken", "ryu")

# OpenFlow switch config & flow priorities
OFPC_FRAG_NX_MATCH = 3
OFPMPF_REPLY_MORE = 1
FLOW_PRIORITY_TABLE_MISS = 0
FLOW_PRIORITY_NORMAL = 10
FLOW_PRIORITY_ICMP_NON_ECHO = 15
FLOW_PRIORITY_METER = 30000
FLOW_PRIORITY_AI_MIN = 40000
FLOW_PRIORITY_DROP = 45000

# OpenFlow timeouts, flow-table watermark & telemetry defaults
FLOW_IDLE_TIMEOUT_SEC = 10
FLOW_IDLE_TIMEOUT_MIN_SEC = 2
L2_FLOW_IDLE_TIMEOUT_SEC = 30
DEFAULT_MAX_SWITCH_FLOWS = 4096
DEFAULT_WATERMARK_HIGH_RATIO = 0.70
DEFAULT_WATERMARK_CRITICAL_RATIO = 0.90
DEFAULT_WATERMARK_HYSTERESIS = 0.05
DROP_HARD_TIMEOUT_SEC = 60
STATS_MIN_PACKET_COUNT = 20
STATS_POLL_INTERVAL_SEC = 3.0

# Tier 1 & Tier 2 heuristic defense defaults
SCAN_WINDOW_SEC = 10.0
SWEEP_DST_IP_THRESHOLD = 1
SCAN_PORT_THRESHOLD = 30
DEFAULT_MAX_SCAN_TRACKER_ENTRIES = 4096
DEFAULT_MAX_FLOW_HISTORY_ENTRIES = 10000
TIER2_SLOW_DURATION_SEC = 30.0
TIER2_SLOW_AVG_PKT_LEN = 60.0
TIER2_SLOW_MAX_PKTS_PER_SEC = 10.0

# ICMP cookie & tap/fragment gating constants
ICMP_COOKIE_MAGIC = 0x49434D50  # "ICMP"
ICMP_COOKIE_VALID_BIT = 1 << 16
ICMP_COOKIE_FRAG_BIT = 1 << 17
DEFAULT_MAX_SESSIONS_PER_REQUESTER = 128
DEFAULT_REORDER_WINDOW_SEC = 0.02
DEFAULT_MAX_PENDING_REPLIES = 256
DEFAULT_MAX_PENDING_REPLIES_PER_DIRECTION = 32

CONTROLLER_TAP_MAX_LEN = 1600
TAP_VIOLATION_THRESHOLD = 5
MAX_TAP_VIOLATIONS = 4096
FRAG_BLOCK_TTL_SEC = 60.0
MAX_BLOCKED_FRAG_ICMP = 2048
FRAG_ID_TTL_SEC = 10.0
MAX_ALLOWED_FRAG_IDS = 4096
ECHO_BACKLOG_TAP_THRESHOLD = DEFAULT_MAX_SESSIONS_PER_REQUESTER
