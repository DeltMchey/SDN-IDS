"""Backward-compatible shim re-exporting ``sdn_ids.controller.app``."""

from __future__ import annotations

import importlib
import sys
import time

import sdn_ids.controller.app as _app_mod

# Reload controller.app when test harnesses replace stubbed ryu/requests modules in sys.modules
if (
    _app_mod.hub is not getattr(sys.modules.get("ryu.lib"), "hub", _app_mod.hub)
    or _app_mod.requests is not sys.modules.get("requests", _app_mod.requests)
    or _app_mod.icmp is not sys.modules.get("ryu.lib.packet.icmp", _app_mod.icmp)
):
    _app_mod = importlib.reload(_app_mod)

from sdn_ids.controller.app import (  # noqa: E402
    CONTROLLER_TAP_MAX_LEN,
    DROP_HARD_TIMEOUT_SEC,
    ECHO_BACKLOG_TAP_THRESHOLD,
    ETH_TYPE_ARP,
    ETH_TYPE_IPV4,
    ETH_TYPE_IPV6,
    FLOW_IDLE_TIMEOUT_SEC,
    FLOW_PRIORITY_AI_MIN,
    FLOW_PRIORITY_DROP,
    FLOW_PRIORITY_ICMP_NON_ECHO,
    FLOW_PRIORITY_NORMAL,
    FLOW_PRIORITY_TABLE_MISS,
    FRAG_BLOCK_TTL_SEC,
    FRAG_ID_TTL_SEC,
    ICMP_CODE_ZERO,
    ICMP_ECHO_REPLY,
    ICMP_ECHO_REQUEST,
    IP_PROTO_ICMP,
    IPV4_MF_FLAG,
    MAX_ALLOWED_FRAG_IDS,
    MAX_BLOCKED_FRAG_ICMP,
    MAX_TAP_VIOLATIONS,
    OFPC_FRAG_NX_MATCH,
    SCAN_PORT_THRESHOLD,
    SCAN_WINDOW_SEC,
    STATS_MIN_PACKET_COUNT,
    SWEEP_DST_IP_THRESHOLD,
    TAP_VIOLATION_THRESHOLD,
    TCP_RST_ACK_MASK,
    TCP_SYN_FLAG,
    Decoupled_IDS_App,
    EchoPacket,
    ICMPSessionTable,
    ReplyDisposition,
    _match_flow_id,
    _match_to_dict,
    build_narrow_drop_match,
    decode_icmp_cookie,
    encode_icmp_cookie,
    hub,
)

__all__ = [
    "CONTROLLER_TAP_MAX_LEN",
    "DROP_HARD_TIMEOUT_SEC",
    "ECHO_BACKLOG_TAP_THRESHOLD",
    "ETH_TYPE_ARP",
    "ETH_TYPE_IPV4",
    "ETH_TYPE_IPV6",
    "FLOW_IDLE_TIMEOUT_SEC",
    "FLOW_PRIORITY_AI_MIN",
    "FLOW_PRIORITY_DROP",
    "FLOW_PRIORITY_ICMP_NON_ECHO",
    "FLOW_PRIORITY_NORMAL",
    "FLOW_PRIORITY_TABLE_MISS",
    "FRAG_BLOCK_TTL_SEC",
    "FRAG_ID_TTL_SEC",
    "ICMP_CODE_ZERO",
    "ICMP_ECHO_REPLY",
    "ICMP_ECHO_REQUEST",
    "IP_PROTO_ICMP",
    "IPV4_MF_FLAG",
    "MAX_ALLOWED_FRAG_IDS",
    "MAX_BLOCKED_FRAG_ICMP",
    "MAX_TAP_VIOLATIONS",
    "OFPC_FRAG_NX_MATCH",
    "SCAN_PORT_THRESHOLD",
    "SCAN_WINDOW_SEC",
    "STATS_MIN_PACKET_COUNT",
    "SWEEP_DST_IP_THRESHOLD",
    "TAP_VIOLATION_THRESHOLD",
    "TCP_RST_ACK_MASK",
    "TCP_SYN_FLAG",
    "Decoupled_IDS_App",
    "EchoPacket",
    "ICMPSessionTable",
    "ReplyDisposition",
    "_match_flow_id",
    "_match_to_dict",
    "build_narrow_drop_match",
    "decode_icmp_cookie",
    "encode_icmp_cookie",
    "hub",
    "time",
]
