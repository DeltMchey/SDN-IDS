"""Thin OpenFlow 1.3 controller event router for SDN-IDS (os-ken primary / ryu fallback)."""

from __future__ import annotations

from collections import OrderedDict
import csv
import importlib
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

import sdn_ids.controller._of_backend as _of_backend
from sdn_ids.common.config import SDNIDSConfig, load_config
from sdn_ids.common.constants import (
    CONTROLLER_TAP_MAX_LEN,
    DROP_HARD_TIMEOUT_SEC,
    ECHO_BACKLOG_TAP_THRESHOLD,
    ETH_TYPE_ARP,
    ETH_TYPE_IPV4,
    ETH_TYPE_IPV6,
    FEATURE_COLUMNS,
    FLOW_IDLE_TIMEOUT_SEC,
    FLOW_PRIORITY_AI_MIN,
    FLOW_PRIORITY_DROP,
    FLOW_PRIORITY_ICMP_NON_ECHO,
    FLOW_PRIORITY_METER,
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
    OFPMPF_REPLY_MORE,
    SCAN_PORT_THRESHOLD,
    SCAN_WINDOW_SEC,
    STATS_MIN_PACKET_COUNT,
    SWEEP_DST_IP_THRESHOLD,
    TAP_VIOLATION_THRESHOLD,
    TCP_RST_ACK_MASK,
    TCP_SYN_FLAG,
)
from sdn_ids.common.lru import lru_upsert
from sdn_ids.common.metrics import MetricsRegistry
from sdn_ids.controller.ai_client import AIEngineClient
from sdn_ids.controller.flow_stats import (
    BiflowCorrelator,
    FlowFeatureExtractor,
    match_flow_id,
    match_to_dict,
)
from sdn_ids.controller.heuristics import HeuristicDefense
from sdn_ids.controller.icmp_dataplane import ICMPDataPlaneManager
from sdn_ids.controller.icmp_sessions import (
    EchoPacket,
    ICMPSessionTable,
    ReplyDisposition,
    build_narrow_drop_match,
    decode_icmp_cookie,
    encode_icmp_cookie,
)
from sdn_ids.controller.meter_manager import (
    DispositionAndMeterManager,
    OFPMC_ADD,
    OFPMC_DELETE,
    OFPMC_MODIFY,
    OFPMF_BURST,
    OFPMF_KBPS,
)
from sdn_ids.controller.metrics_server import ControllerMetricsServer
from sdn_ids.controller.watermark import SwitchWatermarkManager

if _of_backend._is_backend_stale():
    _of_backend = importlib.reload(_of_backend)

BACKEND_NAME = _of_backend.BACKEND_NAME
CONFIG_DISPATCHER = _of_backend.CONFIG_DISPATCHER
DEAD_DISPATCHER = _of_backend.DEAD_DISPATCHER
MAIN_DISPATCHER = _of_backend.MAIN_DISPATCHER
MANAGER_CLI_BIN = _of_backend.MANAGER_CLI_BIN
OFControllerApp = _of_backend.OFControllerApp
app_manager = _of_backend.app_manager
ether_types = _of_backend.ether_types
ethernet = _of_backend.ethernet
hub = _of_backend.hub
icmp = _of_backend.icmp
ipv4 = _of_backend.ipv4
ofp_event = _of_backend.ofp_event
ofproto_v1_3 = _of_backend.ofproto_v1_3
packet = _of_backend.packet
set_ev_cls = _of_backend.set_ev_cls
tcp = _of_backend.tcp
udp = _of_backend.udp

# Backward-compatible private helper aliases
_match_to_dict = match_to_dict
_match_flow_id = match_flow_id
_EVENT_METER_FEATURES_REPLY = getattr(
    ofp_event, "EventOFPMeterFeaturesStatsReply", None
)


def _extract_forward_out_port(stat_or_actions: Any, ofproto: Any) -> Optional[int]:
    """Extract the first non-controller/non-flood forwarding output port from OpenFlow actions."""
    ctrl_port = getattr(ofproto, "OFPP_CONTROLLER", 0xFFFFFFFD)
    flood_port = getattr(ofproto, "OFPP_FLOOD", 0xFFFFFFFB)
    any_port = getattr(ofproto, "OFPP_ANY", 0xFFFFFFFF)
    reserved = (ctrl_port, flood_port, any_port)

    if isinstance(stat_or_actions, (list, tuple)):
        for act in stat_or_actions:
            port = getattr(act, "port", None)
            if isinstance(port, int) and not isinstance(port, bool) and port not in reserved:
                return port
        return None

    for inst in getattr(stat_or_actions, "instructions", None) or ():
        for act in getattr(inst, "actions", None) or ():
            port = getattr(act, "port", None)
            if isinstance(port, int) and not isinstance(port, bool) and port not in reserved:
                return port

    for act in getattr(stat_or_actions, "actions", None) or ():
        port = getattr(act, "port", None)
        if isinstance(port, int) and not isinstance(port, bool) and port not in reserved:
            return port

    return None


class Decoupled_IDS_App(OFControllerApp):
    """Thin OpenFlow controller app coordinating events with modular defense components."""

    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        explicit_config: Optional[SDNIDSConfig] = kwargs.pop("config", None)
        super(Decoupled_IDS_App, self).__init__(*args, **kwargs)
        self.config: SDNIDSConfig = (
            explicit_config if explicit_config is not None else load_config()
        )
        ctrl_cfg = self.config.controller

        self.mac_to_port = {}
        self.datapaths = {}
        self._multipart_flow_stats: Dict[int, Tuple[Any, List[Any]]] = {}
        self._dropped_multipart_xids: Dict[int, Any] = {}
        self._ai_request_timeout_sec = ctrl_cfg.ai_request_timeout_sec
        self._stats_poll_interval_sec = ctrl_cfg.stats_poll_interval_sec
        self._stats_min_packet_count = ctrl_cfg.stats_min_packet_count
        self._flow_idle_timeout_sec = ctrl_cfg.flow_idle_timeout_sec
        self._drop_hard_timeout_sec = ctrl_cfg.drop_hard_timeout_sec

        base_ipv4_idle = ctrl_cfg.flow_idle_timeout_sec
        min_ipv4_idle = ctrl_cfg.flow_idle_timeout_min_sec
        high_ipv4_idle = max(min_ipv4_idle, base_ipv4_idle // 2)
        base_l2_idle = ctrl_cfg.l2_flow_idle_timeout_sec
        min_l2_idle = min(base_l2_idle, max(5, min_ipv4_idle))
        high_l2_idle = max(min_l2_idle, base_l2_idle // 2)
        self.watermark_manager = SwitchWatermarkManager(
            max_switch_flows=ctrl_cfg.max_switch_flows,
            high_ratio=ctrl_cfg.watermark_high_ratio,
            critical_ratio=ctrl_cfg.watermark_critical_ratio,
            hysteresis=ctrl_cfg.watermark_hysteresis,
            base_ipv4_idle=base_ipv4_idle,
            high_ipv4_idle=high_ipv4_idle,
            min_ipv4_idle=min_ipv4_idle,
            base_l2_idle=base_l2_idle,
            high_l2_idle=high_l2_idle,
            min_l2_idle=min_l2_idle,
            logger=self.logger,
        )

        self.ai_client = AIEngineClient(
            url=ctrl_cfg.ai_engine_url,
            post_fn=lambda *a, **k: requests.post(*a, **k),
            timeout_sec=ctrl_cfg.ai_request_timeout_sec,
            queue_max=ctrl_cfg.ai_queue_max,
            max_workers=ctrl_cfg.ai_max_workers,
            cb_fail_threshold=ctrl_cfg.ai_cb_fail_threshold,
            cb_cooldown_sec=ctrl_cfg.ai_cb_cooldown_sec,
            retry_backoff_sec=ctrl_cfg.ai_retry_backoff_sec,
            fail_policy=ctrl_cfg.ai_fail_policy,
            sleep_fn=lambda s: hub.sleep(s),
            logger=self.logger,
            auth_mode=self.config.security.auth_mode,
            hmac_secret=self.config.security.hmac_secret,
        )
        self.ai_engine_url = ctrl_cfg.ai_engine_url

        # Modular defense components
        self.silent_flows_skipped_count: int = 0
        self._flow_out_ports: OrderedDict = OrderedDict()
        self.metrics_registry = MetricsRegistry()
        self._init_controller_metrics()
        self.metrics_server: Optional[ControllerMetricsServer] = None

        self.meter_manager = DispositionAndMeterManager(
            suspect_confirm_polls=ctrl_cfg.suspect_confirm_polls,
            escalate_to_drop_polls=ctrl_cfg.escalate_to_drop_polls,
            block_confirm_polls=ctrl_cfg.block_confirm_polls,
            meter_enabled=ctrl_cfg.meter_enabled,
            meter_rate_kbps=ctrl_cfg.meter_rate_kbps,
            meter_burst_kb=ctrl_cfg.meter_burst_kb,
            meter_hard_timeout_sec=ctrl_cfg.meter_hard_timeout_sec,
            drop_hard_timeout_sec=ctrl_cfg.drop_hard_timeout_sec,
            max_meters_per_switch=ctrl_cfg.max_meters_per_switch,
            meter_fallback_action=ctrl_cfg.meter_fallback_action,
            on_fallback=self._record_meter_fallback_metric,
            logger=self.logger,
        )
        self.biflow_correlator = BiflowCorrelator(
            max_entries=ctrl_cfg.max_flow_history_entries
        )
        self.flow_extractor = FlowFeatureExtractor(
            max_entries=ctrl_cfg.max_flow_history_entries,
            payload_byte_alignment=ctrl_cfg.payload_byte_alignment,
        )
        self.heuristics = HeuristicDefense(
            scan_window_sec=ctrl_cfg.scan_window_sec,
            sweep_dst_ip_threshold=ctrl_cfg.sweep_dst_ip_threshold,
            scan_port_threshold=ctrl_cfg.scan_port_threshold,
            max_tracker_entries=ctrl_cfg.max_scan_tracker_entries,
            tier2_slow_duration_sec=ctrl_cfg.tier2_slow_duration_sec,
            tier2_slow_avg_pkt_len=ctrl_cfg.tier2_slow_avg_pkt_len,
            tier2_slow_max_pkts_per_sec=ctrl_cfg.tier2_slow_max_pkts_per_sec,
        )
        self.icmp_sessions = ICMPSessionTable()
        self.icmp_dataplane = ICMPDataPlaneManager(
            app=self,
            enable_fragment_gating=ctrl_cfg.enable_fragment_gating,
            flow_idle_timeout_sec=ctrl_cfg.flow_idle_timeout_sec,
            is_echo_data=lambda obj: isinstance(obj, icmp.echo),
        )

        # Direct references preserving all legacy attribute names & identity
        self.flow_history = self.flow_extractor.flow_history
        self.scan_tracker = self.heuristics.scan_tracker
        self.sweep_tracker = self.heuristics.sweep_tracker
        self.blocked_frag_icmp = self.icmp_dataplane.blocked_frag_icmp
        self.allowed_frag_ids = self.icmp_dataplane.allowed_frag_ids
        self._active_frag_flows = self.icmp_dataplane.active_frag_flows
        self._active_reply_tap_flows = self.icmp_dataplane.active_reply_tap_flows
        self._tap_violation_counts = self.icmp_dataplane.tap_violation_counts
        self._tap_stripped_flows = self.icmp_dataplane.tap_stripped_flows

        # Data collection mode
        self.data_collection_mode = ctrl_cfg.data_collection_mode
        self.traffic_label = ctrl_cfg.traffic_label
        self.csv_filepath = ctrl_cfg.csv_filepath

        if self.data_collection_mode and not os.path.exists(self.csv_filepath):
            with open(self.csv_filepath, mode="w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(list(FEATURE_COLUMNS) + ["Label"])

        self.ai_client.start_workers(hub.spawn)
        self.monitor_thread = hub.spawn(self._monitor)
        self.logger.info("SDN L4 智能安全多维防御控制器已启动 (前置防御版)")

    def _init_controller_metrics(self) -> None:
        reg = self.metrics_registry
        self._g_ai_queue_depth = reg.gauge(
            "sdn_ids_controller_ai_queue_depth",
            "Current number of queued FlowStats payloads awaiting AI detection.",
        )
        self._c_ai_queue_dropped = reg.counter(
            "sdn_ids_controller_ai_queue_dropped_total",
            "Total FlowStats payloads dropped due to bounded AI queue backpressure.",
        )
        self._g_ai_cb_state = reg.gauge(
            "sdn_ids_controller_ai_circuit_breaker_state",
            "AI engine circuit-breaker state (0=closed, 1=open/degraded).",
        )
        self._c_ai_requests = reg.counter(
            "sdn_ids_controller_ai_requests_total",
            "Total AI inference client outcomes.",
            label_names=("outcome",),
        )
        self._c_silent_skipped = reg.counter(
            "sdn_ids_controller_silent_flows_skipped_total",
            "Total silent aging flows (delta_pkts==0) skipped by Active-Delta Gate.",
        )
        self._c_defense_actions = reg.counter(
            "sdn_ids_controller_defense_actions_total",
            "Total mitigation actions enforced across defense tiers.",
            label_names=("tier", "action"),
        )
        self._g_active_meters = reg.gauge(
            "sdn_ids_controller_active_meters",
            "Active OpenFlow 1.3 meter leases currently allocated per switch.",
            label_names=("dpid",),
        )
        self._c_meter_fallbacks = reg.counter(
            "sdn_ids_controller_meter_fallbacks_total",
            "Total OpenFlow meter fallback activations by switch, reason, and fallback action.",
            label_names=("dpid", "reason", "fallback_action"),
        )
        self._g_switch_flows = reg.gauge(
            "sdn_ids_controller_switch_active_flows",
            "Active OpenFlow entries reported in the latest full FlowStats snapshot.",
            label_names=("dpid",),
        )
        self._g_switch_util = reg.gauge(
            "sdn_ids_controller_switch_flow_utilization_ratio",
            "Switch flow-table utilization ratio against max_switch_flows.",
            label_names=("dpid",),
        )
        self._g_switch_wm_state = reg.gauge(
            "sdn_ids_controller_switch_watermark_state",
            "Switch flow-table watermark band (0=normal, 1=high, 2=critical).",
            label_names=("dpid",),
        )
        self._g_switch_idle_sec = reg.gauge(
            "sdn_ids_controller_switch_effective_idle_timeout_seconds",
            "Effective adaptive IPv4 flow idle_timeout in seconds.",
            label_names=("dpid",),
        )
        self._c_icmp_reorder = reg.counter(
            "sdn_ids_controller_icmp_reorder_settled_total",
            "Total settled ICMP reorder-window replies by outcome.",
            label_names=("outcome",),
        )
        reg.register_collector(self._sync_controller_metrics)

    def _record_meter_fallback_metric(
        self, dpid: int, reason: str, fallback_action: str
    ) -> None:
        self._c_meter_fallbacks.inc(
            dpid=str(dpid), reason=reason, fallback_action=fallback_action
        )

    def _sync_controller_metrics(self) -> None:
        self._g_ai_queue_depth.set(float(self.ai_client.queue_size))
        self._c_ai_queue_dropped.set_monotonic(float(self.ai_client.dropped_count))
        self._g_ai_cb_state.set(1.0 if self.ai_client.degraded else 0.0)
        self._c_ai_requests.set_monotonic(
            float(self.ai_client.requests_success_count), outcome="success"
        )
        self._c_ai_requests.set_monotonic(
            float(self.ai_client.requests_failure_count), outcome="failure"
        )
        self._c_ai_requests.set_monotonic(
            float(self.ai_client.requests_skipped_cb_count),
            outcome="skipped_circuit_open",
        )
        self._c_ai_requests.set_monotonic(
            float(self.ai_client.dropped_count), outcome="dropped_queue_full"
        )
        self._c_silent_skipped.set_monotonic(float(self.silent_flows_skipped_count))
        self._c_icmp_reorder.set_monotonic(
            float(self.icmp_sessions.reorder_absorbed_verified_count),
            outcome="absorbed_verified",
        )
        self._c_icmp_reorder.set_monotonic(
            float(self.icmp_sessions.reorder_confirmed_violation_count),
            outcome="confirmed_violation",
        )

        self._g_active_meters.clear()
        self._g_switch_flows.clear()
        self._g_switch_util.clear()
        self._g_switch_wm_state.clear()
        self._g_switch_idle_sec.clear()

        known_dpids = sorted(
            set(self.datapaths.keys()) | set(self.watermark_manager._snapshots.keys())
        )
        for dpid in known_dpids:
            dpid_str = str(dpid)
            self._g_active_meters.set(
                float(self.meter_manager.active_meter_count(dpid)), dpid=dpid_str
            )
            snap = self.watermark_manager._snapshots.get(dpid)
            if snap is not None:
                self._g_switch_flows.set(float(snap.active_flows), dpid=dpid_str)
                self._g_switch_util.set(snap.utilization_ratio, dpid=dpid_str)
                self._g_switch_wm_state.set(float(snap.state), dpid=dpid_str)
                self._g_switch_idle_sec.set(
                    float(snap.ipv4_idle_timeout), dpid=dpid_str
                )
            else:
                ipv4_idle, _ = self.watermark_manager.get_timeouts(dpid)
                self._g_switch_flows.set(0.0, dpid=dpid_str)
                self._g_switch_util.set(0.0, dpid=dpid_str)
                self._g_switch_wm_state.set(0.0, dpid=dpid_str)
                self._g_switch_idle_sec.set(float(ipv4_idle), dpid=dpid_str)

    def start_metrics_server(
        self, host: Optional[str] = None, port: Optional[int] = None
    ) -> Optional[int]:
        """Start read-only Prometheus HTTP server on ``127.0.0.1:9108`` (or custom host/port)."""
        if self.metrics_server is not None and self.metrics_server.running:
            return self.metrics_server.bound_port
        ctrl_cfg = self.config.controller
        bind_host = ctrl_cfg.metrics_host if host is None else host
        bind_port = ctrl_cfg.metrics_port if port is None else int(port)
        srv = ControllerMetricsServer(
            registry=self.metrics_registry, host=bind_host, port=bind_port
        )
        bound = srv.start()
        self.metrics_server = srv
        return bound

    def stop_metrics_server(self) -> None:
        if self.metrics_server is not None:
            self.metrics_server.stop()
            self.metrics_server = None

    def start(self) -> Any:
        if self.config.controller.metrics_enabled:
            try:
                self.start_metrics_server()
            except OSError as exc:
                self.logger.warning(
                    f"Controller Prometheus metrics server bind failed: {exc}"
                )
        super_start = getattr(super(Decoupled_IDS_App, self), "start", None)
        return super_start() if callable(super_start) else None

    def close(self) -> None:
        self.stop_metrics_server()
        super_close = getattr(super(Decoupled_IDS_App, self), "close", None)
        if callable(super_close):
            super_close()

    @property
    def enable_fragment_gating(self) -> bool:
        return self.icmp_dataplane.enable_fragment_gating

    @enable_fragment_gating.setter
    def enable_fragment_gating(self, value: bool) -> None:
        self.icmp_dataplane.enable_fragment_gating = bool(value)

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev: Any) -> None:
        datapath = ev.msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        match = parser.OFPMatch()
        actions = [
            parser.OFPActionOutput(ofproto.OFPP_CONTROLLER, ofproto.OFPCML_NO_BUFFER)
        ]
        self.add_flow(datapath, FLOW_PRIORITY_TABLE_MISS, match, actions)

        # 协商分片感知匹配模式 (OFPC_FRAG_NX_MATCH = 3)
        frag_flags = getattr(ofproto, "OFPC_FRAG_NX_MATCH", OFPC_FRAG_NX_MATCH)
        set_config = parser.OFPSetConfig(
            datapath,
            flags=frag_flags,
            miss_send_len=ofproto.OFPCML_NO_BUFFER,
        )
        datapath.send_msg(set_config)
        self.meter_manager.on_switch_features(datapath)

    def _meter_features_stats_reply_handler(self, ev: Any) -> None:
        msg = ev.msg
        datapath = getattr(msg, "datapath", None)
        if datapath is not None:
            self.meter_manager.on_meter_features_reply(
                datapath.id, getattr(msg, "body", ())
            )

    @set_ev_cls(ofp_event.EventOFPErrorMsg, [CONFIG_DISPATCHER, MAIN_DISPATCHER])
    def _error_msg_handler(self, ev: Any) -> None:
        msg = ev.msg
        datapath = getattr(msg, "datapath", None)
        ofproto = getattr(datapath, "ofproto", None)
        if datapath is not None:
            remediation = self.meter_manager.on_openflow_error(
                datapath.id, msg, ofproto
            )
            if remediation is not None:
                parser = datapath.ofproto_parser
                for del_match in remediation.deleted_meter_matches:
                    self.delete_flow(
                        datapath,
                        FLOW_PRIORITY_METER,
                        parser.OFPMatch(**del_match),
                        strict=True,
                    )
                for mid in remediation.recycled_meter_ids:
                    self._send_meter_delete(datapath, mid)
                for fb_match in remediation.fallback_drop_matches:
                    self._send_drop_flow(
                        datapath,
                        parser.OFPMatch(**fb_match),
                        priority=FLOW_PRIORITY_AI_MIN,
                        hard_timeout=remediation.fallback_hard_timeout,
                    )
                    self._c_defense_actions.inc(tier="tier3", action="fallback_drop")
                return

        switch_cfg_failed = getattr(ofproto, "OFPET_SWITCH_CONFIG_FAILED", 10)
        if getattr(msg, "type", None) == switch_cfg_failed:
            self.logger.warning(
                f"交换机 {getattr(datapath, 'id', '?')} 拒绝 OFPC_FRAG_NX_MATCH 配置 "
                f"(code={getattr(msg, 'code', '?')})，将按兼容模式运行"
            )
        else:
            self.logger.warning(
                f"收到 OpenFlow 错误消息: dpid={getattr(datapath, 'id', '?')}, "
                f"type={getattr(msg, 'type', '?')}, code={getattr(msg, 'code', '?')}"
            )

    def add_flow(
        self,
        datapath: Any,
        priority: int,
        match: Any,
        actions: Any,
        buffer_id: Any = None,
        idle_timeout: int = 0,
        hard_timeout: int = 0,
        cookie: int = 0,
        flags: int = 0,
    ) -> None:
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        kwargs = {
            "datapath": datapath,
            "priority": priority,
            "match": match,
            "instructions": inst,
            "idle_timeout": idle_timeout,
            "hard_timeout": hard_timeout,
            "cookie": cookie,
            "flags": flags,
        }
        no_buffer = getattr(ofproto, "OFP_NO_BUFFER", 0xFFFFFFFF)
        if buffer_id is not None and buffer_id != no_buffer:
            kwargs["buffer_id"] = buffer_id
        mod = parser.OFPFlowMod(**kwargs)
        datapath.send_msg(mod)
        if priority in (FLOW_PRIORITY_NORMAL, FLOW_PRIORITY_ICMP_NON_ECHO):
            fwd_port = _extract_forward_out_port(actions, ofproto)
            if fwd_port is not None:
                lru_upsert(
                    self._flow_out_ports,
                    _match_flow_id(datapath.id, match),
                    fwd_port,
                    self.config.controller.max_flow_history_entries,
                )

    def _send_meter_delete(self, datapath: Any, meter_id: int) -> None:
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        meter_mod_cls = getattr(parser, "OFPMeterMod", None)
        if not callable(meter_mod_cls):
            return
        del_cmd = getattr(ofproto, "OFPMC_DELETE", OFPMC_DELETE)
        datapath.send_msg(
            meter_mod_cls(
                datapath=datapath,
                command=del_cmd,
                flags=0,
                meter_id=int(meter_id),
                bands=[],
            )
        )

    def _install_metered_flow(
        self,
        datapath: Any,
        meter_id: int,
        validated_match: Dict[str, Any],
        out_port: int,
        hard_timeout: int,
        is_refresh: bool = False,
    ) -> bool:
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        meter_mod_cls = getattr(parser, "OFPMeterMod", None)
        band_drop_cls = getattr(parser, "OFPMeterBandDrop", None)
        inst_meter_cls = getattr(parser, "OFPInstructionMeter", None)
        if not (
            callable(meter_mod_cls)
            and callable(band_drop_cls)
            and callable(inst_meter_cls)
        ):
            return False

        band = band_drop_cls(
            rate=self.meter_manager.meter_rate_kbps,
            burst_size=self.meter_manager.meter_burst_kb,
        )
        kbps_flag = getattr(ofproto, "OFPMF_KBPS", OFPMF_KBPS)
        burst_flag = getattr(ofproto, "OFPMF_BURST", OFPMF_BURST)
        flags = (
            (kbps_flag | burst_flag)
            if self.meter_manager.meter_burst_kb > 0
            else kbps_flag
        )
        cmd = (
            getattr(ofproto, "OFPMC_MODIFY", OFPMC_MODIFY)
            if is_refresh
            else getattr(ofproto, "OFPMC_ADD", OFPMC_ADD)
        )
        meter_mod = meter_mod_cls(
            datapath=datapath,
            command=cmd,
            flags=flags,
            meter_id=int(meter_id),
            bands=[band],
        )
        set_xid_fn = getattr(datapath, "set_xid", None)
        if getattr(meter_mod, "xid", None) is None and callable(set_xid_fn):
            set_xid_fn(meter_mod)
        datapath.send_msg(meter_mod)
        self.meter_manager.record_meter_mod_xid(
            datapath.id, int(meter_id), getattr(meter_mod, "xid", None)
        )

        instructions = [
            inst_meter_cls(int(meter_id)),
            parser.OFPInstructionActions(
                ofproto.OFPIT_APPLY_ACTIONS,
                [parser.OFPActionOutput(int(out_port))],
            ),
        ]
        send_flow_rem = getattr(ofproto, "OFPFF_SEND_FLOW_REM", 1)
        flow_mod = parser.OFPFlowMod(
            datapath=datapath,
            priority=FLOW_PRIORITY_METER,
            hard_timeout=int(hard_timeout),
            flags=send_flow_rem,
            match=parser.OFPMatch(**validated_match),
            instructions=instructions,
        )
        datapath.send_msg(flow_mod)
        return True

    def modify_flow_actions(
        self,
        datapath: Any,
        priority: int,
        match: Any,
        actions: Any,
        cookie: int = 0,
        cookie_mask: int = 0,
        idle_timeout: int = 0,
        hard_timeout: int = 0,
        flags: int = 0,
    ) -> None:
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        mod = parser.OFPFlowMod(
            datapath=datapath,
            command=getattr(ofproto, "OFPFC_MODIFY_STRICT", 2),
            cookie=cookie,
            cookie_mask=cookie_mask,
            idle_timeout=idle_timeout,
            hard_timeout=hard_timeout,
            priority=priority,
            flags=flags,
            match=match,
            instructions=inst,
        )
        datapath.send_msg(mod)

    def delete_flow(
        self, datapath: Any, priority: int, match: Any, strict: bool = False
    ) -> None:
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        command = (
            getattr(ofproto, "OFPFC_DELETE_STRICT", 4)
            if strict
            else getattr(ofproto, "OFPFC_DELETE", 3)
        )
        mod = parser.OFPFlowMod(
            datapath=datapath,
            command=command,
            out_port=getattr(ofproto, "OFPP_ANY", 0xFFFFFFFF),
            out_group=getattr(ofproto, "OFPG_ANY", 0xFFFFFFFF),
            priority=priority,
            match=match,
        )
        datapath.send_msg(mod)
        self.icmp_dataplane.cleanup_active_reply_tap_for_delete(
            datapath.id, priority, match, strict
        )

    def _send_drop_flow(
        self,
        datapath: Any,
        block_match: Any,
        priority: int = FLOW_PRIORITY_DROP,
        hard_timeout: Optional[int] = None,
    ) -> None:
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        effective_timeout = (
            self._drop_hard_timeout_sec if hard_timeout is None else hard_timeout
        )
        drop_inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, [])]
        mod = parser.OFPFlowMod(
            datapath=datapath,
            priority=priority,
            match=block_match,
            instructions=drop_inst,
            hard_timeout=effective_timeout,
        )
        datapath.send_msg(mod)

    def _send_packet_out(
        self, datapath: Any, msg: Any, in_port: int, actions: Any
    ) -> None:
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        data = None
        if msg.buffer_id == ofproto.OFP_NO_BUFFER:
            data = msg.data
        out = parser.OFPPacketOut(
            datapath=datapath,
            buffer_id=msg.buffer_id,
            in_port=in_port,
            actions=actions,
            data=data,
        )
        datapath.send_msg(out)

    # Backward-compatible delegation methods for ICMPDataPlaneManager
    def _block_frag_icmp_flow(
        self,
        dpid: int,
        src: str,
        dst: str,
        icmp_type: int,
        icmp_code: int,
        now: Optional[float] = None,
    ) -> None:
        self.icmp_dataplane.block_frag_icmp_flow(dpid, src, dst, icmp_type, icmp_code, now)

    def _flush_pending_icmp_violations(
        self, datapath: Any = None, now: Optional[float] = None
    ) -> None:
        self.icmp_dataplane.flush_pending_icmp_violations(datapath, now)

    def _install_icmp_flow(
        self,
        datapath: Any,
        priority: int,
        flow_match: Any,
        flow_id: Any,
        out_port: int,
        cookie: int,
        wants_tap: bool,
        strip_now: bool,
        reset_violations: bool = True,
    ) -> None:
        self.icmp_dataplane.install_icmp_flow(
            datapath,
            priority,
            flow_match,
            flow_id,
            out_port,
            cookie,
            wants_tap,
            strip_now,
            reset_violations=reset_violations,
        )

    def _handle_icmp_packet(
        self,
        msg: Any,
        datapath: Any,
        in_port: int,
        eth: Any,
        ip_pkt: Any,
        icmp_pkt: Any,
        is_tap_copy: bool,
    ) -> None:
        self.icmp_dataplane.handle_icmp_packet(
            msg, datapath, in_port, eth, ip_pkt, icmp_pkt, is_tap_copy
        )

    def _observe_icmp_packet(
        self, dpid: int, ip_pkt: Any, icmp_pkt: Any, now: float
    ) -> Any:
        return self.icmp_dataplane.observe_icmp_packet(dpid, ip_pkt, icmp_pkt, now)

    def _observe_icmp_echo(self, dpid: int, ip_pkt: Any, icmp_pkt: Any) -> Any:
        return self.icmp_dataplane.observe_icmp_packet(
            dpid, ip_pkt, icmp_pkt, time.monotonic()
        )

    def _is_flow_exempt_from_ai(
        self, dpid: int, match: Any, decoded_cookie: Any, now: float
    ) -> bool:
        return self.icmp_dataplane.is_flow_exempt_from_ai(
            dpid, match, decoded_cookie, now
        )

    def _get_ipv4_idle_timeout(self, dpid: int) -> int:
        ipv4_idle, _ = self.watermark_manager.get_timeouts(dpid)
        return ipv4_idle

    def _log_warning_structured(self, message: str, **fields: Any) -> None:
        log_fn = getattr(self.logger, "warning", None)
        if not callable(log_fn):
            return
        try:
            log_fn(message, extra={"structured": fields})
        except TypeError:
            log_fn(message)

    def _cleanup_datapath_state(self, dpid: Optional[int]) -> None:
        """Clean up all controller state associated with a disconnected datapath."""
        if dpid is None:
            return
        self.datapaths.pop(dpid, None)
        self.mac_to_port.pop(dpid, None)
        self._multipart_flow_stats.pop(dpid, None)
        self._dropped_multipart_xids.pop(dpid, None)
        stale_ports = [fid for fid in self._flow_out_ports if fid[0] == dpid]
        for fid in stale_ports:
            self._flow_out_ports.pop(fid, None)
        self.meter_manager.clear_datapath(dpid)
        self.watermark_manager.clear_datapath(dpid)
        self.biflow_correlator.clear_datapath(dpid)
        self.flow_extractor.clear_datapath(dpid)
        self.icmp_dataplane.clear_datapath(dpid)
        self.icmp_sessions.clear_datapath(dpid)

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def _packet_in_handler(self, ev: Any) -> None:
        msg = ev.msg
        datapath = msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        in_port = msg.match["in_port"]
        reason = getattr(msg, "reason", getattr(ofproto, "OFPR_NO_MATCH", 0))
        is_tap_copy = reason == getattr(ofproto, "OFPR_ACTION", 1)

        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocol(ethernet.ethernet)

        if not eth or eth.ethertype == ether_types.ETH_TYPE_LLDP:
            return

        is_scan_pkt = False
        dst_port = None
        ipv4_src = None
        ipv4_dst = None
        ip_pkt = None
        tcp_pkt = None
        udp_pkt = None

        if eth.ethertype == ETH_TYPE_IPV4:
            ip_pkt = pkt.get_protocol(ipv4.ipv4)
            if ip_pkt:
                ipv4_src = ip_pkt.src
                ipv4_dst = ip_pkt.dst
                if ip_pkt.proto == IP_PROTO_ICMP:
                    icmp_pkt = pkt.get_protocol(icmp.icmp)
                    self._handle_icmp_packet(
                        msg, datapath, in_port, eth, ip_pkt, icmp_pkt, is_tap_copy
                    )
                    return

                if not is_tap_copy:
                    tcp_pkt = pkt.get_protocol(tcp.tcp)
                    udp_pkt = pkt.get_protocol(udp.udp)

                    if tcp_pkt:
                        dst_port = tcp_pkt.dst_port
                        # 仅把主动发起的 SYN 包当做探测包
                        if (tcp_pkt.bits & TCP_SYN_FLAG) and not (
                            tcp_pkt.bits & TCP_RST_ACK_MASK
                        ):
                            is_scan_pkt = True
                    elif udp_pkt:
                        dst_port = udp_pkt.dst_port
                        is_scan_pkt = True

        # OFPR_ACTION 镜像仅用于有状态的 ICMP 观测/吊销，严禁 MAC 学习、建流或 PacketOut
        if is_tap_copy:
            return

        # Tier 1 启发式扫描追踪
        if is_scan_pkt and ipv4_src:
            if self.heuristics.record_scan_packet(ipv4_src, ipv4_dst, dst_port):
                self.logger.warning(
                    f"[启发式防御触发] 检测到横向渗透/高频扫描! 攻击源: {ipv4_src}，正在底层直接阻断..."
                )
                block_match = parser.OFPMatch(eth_type=ETH_TYPE_IPV4, ipv4_src=ipv4_src)
                self._send_drop_flow(datapath, block_match)
                self._c_defense_actions.inc(tier="tier1", action="drop")
                return

        # 常规 L2 MAC 学习和业务流表下发
        dst = eth.dst
        src = eth.src
        dpid = datapath.id

        self.mac_to_port.setdefault(dpid, {})
        self.mac_to_port[dpid][src] = in_port
        out_port = self.mac_to_port[dpid].get(dst, ofproto.OFPP_FLOOD)

        actions = [parser.OFPActionOutput(out_port)]
        send_flow_rem = getattr(ofproto, "OFPFF_SEND_FLOW_REM", 1)

        if eth.ethertype == ETH_TYPE_IPV4 and ip_pkt and ipv4_src and ipv4_dst:
            if tcp_pkt is not None:
                tcp_fid = _match_flow_id(
                    dpid,
                    {
                        "eth_type": ETH_TYPE_IPV4,
                        "ipv4_src": ipv4_src,
                        "ipv4_dst": ipv4_dst,
                        "ip_proto": ip_pkt.proto,
                        "tcp_dst": dst_port,
                    },
                )
                self.biflow_correlator.observe_packet(
                    dpid=dpid,
                    flow_id=tcp_fid,
                    ipv4_src=ipv4_src,
                    ipv4_dst=ipv4_dst,
                    ip_proto=ip_pkt.proto,
                    src_port=getattr(tcp_pkt, "src_port", None),
                    dst_port=dst_port,
                    tcp_bits=getattr(tcp_pkt, "bits", 0),
                )
            elif udp_pkt is not None:
                udp_fid = _match_flow_id(
                    dpid,
                    {
                        "eth_type": ETH_TYPE_IPV4,
                        "ipv4_src": ipv4_src,
                        "ipv4_dst": ipv4_dst,
                        "ip_proto": ip_pkt.proto,
                        "udp_dst": dst_port,
                    },
                )
                self.biflow_correlator.observe_packet(
                    dpid=dpid,
                    flow_id=udp_fid,
                    ipv4_src=ipv4_src,
                    ipv4_dst=ipv4_dst,
                    ip_proto=ip_pkt.proto,
                    src_port=getattr(udp_pkt, "src_port", None),
                    dst_port=dst_port,
                    tcp_bits=0,
                )

        if out_port != ofproto.OFPP_FLOOD:
            ipv4_idle_timeout, l2_idle_timeout = self.watermark_manager.get_timeouts(dpid)
            match = parser.OFPMatch(
                in_port=in_port, eth_dst=dst, eth_src=src, eth_type=eth.ethertype
            )
            idle_timeout = l2_idle_timeout

            if eth.ethertype == ETH_TYPE_IPV4 and ip_pkt:
                match = parser.OFPMatch(
                    eth_type=ETH_TYPE_IPV4,
                    ipv4_src=ipv4_src,
                    ipv4_dst=ipv4_dst,
                    ip_proto=ip_pkt.proto,
                )
                idle_timeout = ipv4_idle_timeout

                if tcp_pkt:
                    match = parser.OFPMatch(
                        eth_type=ETH_TYPE_IPV4,
                        ipv4_src=ipv4_src,
                        ipv4_dst=ipv4_dst,
                        ip_proto=ip_pkt.proto,
                        tcp_dst=dst_port,
                    )
                elif udp_pkt:
                    match = parser.OFPMatch(
                        eth_type=ETH_TYPE_IPV4,
                        ipv4_src=ipv4_src,
                        ipv4_dst=ipv4_dst,
                        ip_proto=ip_pkt.proto,
                        udp_dst=dst_port,
                    )

            if msg.buffer_id != ofproto.OFP_NO_BUFFER:
                self.add_flow(
                    datapath,
                    FLOW_PRIORITY_NORMAL,
                    match,
                    actions,
                    msg.buffer_id,
                    idle_timeout=idle_timeout,
                    flags=send_flow_rem,
                )
                return
            self.add_flow(
                datapath,
                FLOW_PRIORITY_NORMAL,
                match,
                actions,
                idle_timeout=idle_timeout,
                flags=send_flow_rem,
            )

        self._send_packet_out(datapath, msg, in_port, actions)

    @set_ev_cls(ofp_event.EventOFPFlowRemoved, MAIN_DISPATCHER)
    def _flow_removed_handler(self, ev: Any) -> None:
        msg = ev.msg
        datapath = msg.datapath
        match = _match_to_dict(msg.match)
        flow_id = _match_flow_id(datapath.id, match)
        priority = getattr(msg, "priority", None)
        recycled_mid = self.meter_manager.on_flow_removed(
            datapath.id, priority, match
        )
        if recycled_mid is not None:
            self._send_meter_delete(datapath, recycled_mid)
        if priority == FLOW_PRIORITY_METER:
            self.flow_extractor.remove_flow(
                flow_id, priority=FLOW_PRIORITY_METER, only_priority=True
            )
            return
        self._flow_out_ports.pop(flow_id, None)
        self.biflow_correlator.remove_flow(flow_id)
        self.flow_extractor.remove_flow(flow_id)
        self.icmp_dataplane.on_flow_removed(datapath.id, match, flow_id)

    @set_ev_cls(ofp_event.EventOFPStateChange)
    def _state_change_handler(self, ev: Any) -> None:
        datapath = ev.datapath
        if ev.state == MAIN_DISPATCHER:
            if datapath.id not in self.datapaths:
                self.logger.info(f"交换机已连接: {datapath.id}")
                self.datapaths[datapath.id] = datapath
        elif ev.state == DEAD_DISPATCHER:
            self.logger.info(f"交换机已断开: {datapath.id}")
            if datapath.id is not None:
                self._cleanup_datapath_state(datapath.id)

    def _sweep_expired_meters(self, now: Optional[float] = None) -> None:
        for dpid, mid in self.meter_manager.expire_leases(now=now):
            dp = self.datapaths.get(dpid)
            if dp is not None:
                self._send_meter_delete(dp, mid)

    def _monitor(self) -> None:
        while True:
            now = time.monotonic()
            self._sweep_expired_meters(now)
            for dp in list(self.datapaths.values()):
                self._flush_pending_icmp_violations(dp, now)
                self._request_stats(dp)
            hub.sleep(self._stats_poll_interval_sec)

    def _request_stats(self, datapath: Any) -> None:
        parser = datapath.ofproto_parser
        req = parser.OFPFlowStatsRequest(datapath)
        datapath.send_msg(req)

    def _reassemble_multipart_flow_stats(
        self, dpid: int, msg: Any, ofproto: Any
    ) -> Optional[List[Any]]:
        """Buffer ``OFPMPF_REPLY_MORE`` fragments per ``(dpid, xid)`` with bounded entry cap."""
        part_body = list(getattr(msg, "body", ()) or ())
        xid = getattr(msg, "xid", 0)
        flags = getattr(msg, "flags", 0) or 0
        reply_more_flag = getattr(ofproto, "OFPMPF_REPLY_MORE", OFPMPF_REPLY_MORE)
        has_more = bool(flags & reply_more_flag)
        max_entries = max(int(self.config.controller.max_switch_flows) * 2, 16384)

        if (
            dpid in self._dropped_multipart_xids
            and self._dropped_multipart_xids[dpid] == xid
        ):
            if not has_more:
                self._dropped_multipart_xids.pop(dpid, None)
            return None
        self._dropped_multipart_xids.pop(dpid, None)

        pending = self._multipart_flow_stats.get(dpid)
        if pending is not None and pending[0] == xid:
            total_len = len(pending[1]) + len(part_body)
            if total_len > max_entries:
                self._multipart_flow_stats.pop(dpid, None)
                if has_more:
                    self._dropped_multipart_xids[dpid] = xid
                self._log_warning_structured(
                    (
                        f"[Multipart 防护] multipart_flow_stats_overflow_dropped: dpid={dpid} "
                        f"xid={xid} 重组流表数 {total_len} 超过上限 {max_entries}，已丢弃缓冲防 OOM"
                    ),
                    event="multipart_flow_stats_overflow_dropped",
                    dpid=dpid,
                    xid=xid,
                    accumulated_entries=total_len,
                    max_entries=max_entries,
                )
                return None
            pending[1].extend(part_body)
            if has_more:
                return None
            self._multipart_flow_stats.pop(dpid, None)
            return pending[1]

        if len(part_body) > max_entries:
            self._multipart_flow_stats.pop(dpid, None)
            if has_more:
                self._dropped_multipart_xids[dpid] = xid
            self._log_warning_structured(
                (
                    f"[Multipart 防护] multipart_flow_stats_overflow_dropped: dpid={dpid} "
                    f"xid={xid} 单片流表数 {len(part_body)} 超过上限 {max_entries}，已丢弃缓冲防 OOM"
                ),
                event="multipart_flow_stats_overflow_dropped",
                dpid=dpid,
                xid=xid,
                accumulated_entries=len(part_body),
                max_entries=max_entries,
            )
            return None

        if has_more:
            self._multipart_flow_stats[dpid] = (xid, part_body)
            return None

        self._multipart_flow_stats.pop(dpid, None)
        return part_body

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def _flow_stats_reply_handler(self, ev: Any) -> None:
        msg = ev.msg
        datapath = msg.datapath
        dpid = datapath.id
        ofproto = getattr(datapath, "ofproto", None)
        parser = datapath.ofproto_parser

        full_body = self._reassemble_multipart_flow_stats(dpid, msg, ofproto)
        if full_body is None:
            return

        now = time.monotonic()
        self.watermark_manager.update(dpid, len(full_body))
        self._flush_pending_icmp_violations(datapath, now)

        def _accum_bwd(
            prev: Optional[Tuple[int, int, int, int]],
            b_cnt: int,
            p_cnt: int,
            d_sec: int,
            d_nsec: int,
        ) -> Tuple[int, int, int, int]:
            if prev is None:
                return (int(b_cnt), int(p_cnt), int(d_sec), int(d_nsec))
            pb, pp, ps, pns = prev
            if (int(d_sec), int(d_nsec)) > (ps, pns):
                ms, mns = int(d_sec), int(d_nsec)
            else:
                ms, mns = ps, pns
            return (pb + int(b_cnt), pp + int(p_cnt), ms, mns)

        # Pass 1: Aggregate linked TCP/UDP responder flows and verified ICMP Echo Reply flows
        bwd_by_parent: Dict[Tuple[Any, ...], Tuple[int, int, int, int]] = {}
        icmp_verified_bwd: Dict[Tuple[str, str], Tuple[int, int, int, int]] = {}
        linked_responder_ids = set()
        exempt_icmp_ids = set()
        candidate_by_fid: OrderedDict = OrderedDict()

        for stat in full_body:
            if (
                stat.priority == FLOW_PRIORITY_TABLE_MISS
                or stat.priority >= FLOW_PRIORITY_AI_MIN
            ):
                continue

            match = _match_to_dict(stat.match)
            eth_type = match.get("eth_type", 0)
            if eth_type in (ETH_TYPE_ARP, ETH_TYPE_IPV6):
                continue

            flow_id = _match_flow_id(dpid, match)
            parsed_out_port = _extract_forward_out_port(stat, ofproto)
            if parsed_out_port is not None:
                lru_upsert(
                    self._flow_out_ports,
                    flow_id,
                    parsed_out_port,
                    self.config.controller.max_flow_history_entries,
                )

            decoded_cookie = decode_icmp_cookie(getattr(stat, "cookie", 0))

            parent_fid = self.biflow_correlator.get_parent_flow_id(flow_id)
            if parent_fid is not None:
                linked_responder_ids.add(flow_id)
                bwd_by_parent[parent_fid] = _accum_bwd(
                    bwd_by_parent.get(parent_fid),
                    stat.byte_count,
                    stat.packet_count,
                    stat.duration_sec,
                    stat.duration_nsec,
                )
                continue

            if match.get("ip_proto") == IP_PROTO_ICMP and self._is_flow_exempt_from_ai(
                dpid, match, decoded_cookie, now
            ):
                exempt_icmp_ids.add(flow_id)
                src_ip = match.get("ipv4_src")
                dst_ip = match.get("ipv4_dst")
                if isinstance(src_ip, str) and isinstance(dst_ip, str):
                    icmp_verified_bwd[(src_ip, dst_ip)] = _accum_bwd(
                        icmp_verified_bwd.get((src_ip, dst_ip)),
                        stat.byte_count,
                        stat.packet_count,
                        stat.duration_sec,
                        stat.duration_nsec,
                    )
                continue

            existing_cand = candidate_by_fid.get(flow_id)
            if existing_cand is None or stat.priority > existing_cand[0].priority:
                candidate_by_fid[flow_id] = (
                    stat,
                    match,
                    flow_id,
                    decoded_cookie,
                    parsed_out_port,
                )

        # Pass 2: Extract 13-dim Biflow features, run Tier 2 heuristic, and enforce Active-Delta Gate
        for stat, match, flow_id, decoded_cookie, stat_out_port in candidate_by_fid.values():
            if flow_id in linked_responder_ids or flow_id in exempt_icmp_ids:
                continue

            packet_count = stat.packet_count
            if packet_count < self._stats_min_packet_count:
                continue

            is_frag = decoded_cookie[2] if decoded_cookie is not None else False
            if match.get("ip_proto") != IP_PROTO_ICMP and self._is_flow_exempt_from_ai(
                dpid, match, decoded_cookie, now
            ):
                continue

            match_dict = dict(match)
            if decoded_cookie is not None:
                match_dict.setdefault("icmpv4_type", decoded_cookie[0])
                match_dict.setdefault("icmpv4_code", decoded_cookie[1])
            if match_dict.get("ip_proto") == IP_PROTO_ICMP and (
                "icmpv4_type" not in match_dict or "icmpv4_code" not in match_dict
            ):
                match_dict = self.icmp_sessions.match_with_icmp_metadata(
                    dpid, match_dict, now
                )

            if flow_id in bwd_by_parent:
                bwd_bytes, bwd_pkts, bwd_sec, bwd_nsec = bwd_by_parent[flow_id]
            elif (
                match_dict.get("ip_proto") == IP_PROTO_ICMP
                and match_dict.get("icmpv4_type") == ICMP_ECHO_REQUEST
                and match_dict.get("icmpv4_code") == ICMP_CODE_ZERO
            ):
                bwd_bytes, bwd_pkts, bwd_sec, bwd_nsec = icmp_verified_bwd.get(
                    (str(match_dict.get("ipv4_dst", "")), str(match_dict.get("ipv4_src", ""))),
                    (0, 0, 0, 0),
                )
            else:
                bwd_bytes, bwd_pkts, bwd_sec, bwd_nsec = (0, 0, 0, 0)

            hist_key = (
                (dpid, FLOW_PRIORITY_METER, flow_id[1])
                if stat.priority == FLOW_PRIORITY_METER
                else None
            )
            _, feature_dict, delta_total_pkts, is_first_obs = (
                self.flow_extractor.extract_biflow(
                    dpid,
                    match,
                    stat.byte_count,
                    packet_count,
                    stat.duration_sec,
                    stat.duration_nsec,
                    bwd_byte_count=bwd_bytes,
                    bwd_packet_count=bwd_pkts,
                    bwd_duration_sec=bwd_sec,
                    bwd_duration_nsec=bwd_nsec,
                    history_key=hist_key,
                )
            )
            avg_pkt_len = feature_dict["Pkt Len Mean"]
            flow_pkts_s = feature_dict["Flow Pkts/s"]

            # 启发式慢速隐蔽攻击 / 僵尸连接防御 (Tier 2)
            if self.heuristics.is_slow_stealth_flow(
                stat.duration_sec, avg_pkt_len, flow_pkts_s
            ):
                if match_dict.get("ip_proto") == IP_PROTO_ICMP:
                    narrow_match = build_narrow_drop_match(match_dict)
                    if narrow_match is None:
                        self.logger.warning(
                            "[启发式防御跳过] 慢速 ICMP 流缺少方向或 type/code 字段，已跳过宽范围封禁。"
                        )
                    else:
                        self.logger.warning(
                            "[启发式防御触发] 检测到慢速隐蔽 ICMP 攻击! 正在下发窄匹配阻断流表..."
                        )
                        self._send_drop_flow(datapath, parser.OFPMatch(**narrow_match))
                        self._c_defense_actions.inc(tier="tier2", action="drop")
                        if is_frag:
                            self._block_frag_icmp_flow(
                                dpid,
                                narrow_match["ipv4_src"],
                                narrow_match["ipv4_dst"],
                                narrow_match["icmpv4_type"],
                                narrow_match["icmpv4_code"],
                                now,
                            )
                        continue
                else:
                    self.logger.warning(
                        "[启发式防御触发] 检测到慢速隐蔽攻击/僵尸连接! 正在强制清理流表以释放资源..."
                    )
                    ipv4_src = match.get("ipv4_src")
                    if ipv4_src:
                        block_match = parser.OFPMatch(
                            eth_type=ETH_TYPE_IPV4, ipv4_src=ipv4_src
                        )
                        self._send_drop_flow(datapath, block_match)
                        self._c_defense_actions.inc(tier="tier2", action="drop")
                        continue

            # Active-Delta Gate: skip silent flows awaiting idle_timeout aging
            if not is_first_obs and delta_total_pkts <= 0:
                self.silent_flows_skipped_count += 1
                continue

            if self.data_collection_mode:
                hub.spawn(self._save_features_to_csv, feature_dict)

            if stat_out_port is not None:
                lru_upsert(
                    self._flow_out_ports,
                    _match_flow_id(dpid, match_dict),
                    stat_out_port,
                    self.config.controller.max_flow_history_entries,
                )
            self._enqueue_ai_detection(dpid, feature_dict, match_dict, is_frag)

    def _save_features_to_csv(self, features: dict) -> None:
        try:
            with open(self.csv_filepath, mode="a", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(
                    [features[col] for col in FEATURE_COLUMNS] + [self.traffic_label]
                )
        except Exception as e:
            self.logger.error(f"写入CSV失败: {e}")

    def _handle_ai_detection_result(
        self,
        dpid: int,
        match_dict: dict,
        is_frag: bool,
        result: dict,
        out_port: Optional[int] = None,
    ) -> None:
        """Apply graded /detect v2 mitigation (debounce -> OpenFlow Meter -> narrow Drop) locally."""
        if not isinstance(result, dict):
            return
        pred = result.get("prediction")
        action = result.get("recommended_action")
        raw_band = result.get("decision_band")
        raw_narrow = result.get("narrow_match")
        expected_match = build_narrow_drop_match(match_dict)

        if pred != 1 and action not in ("drop", "rate_limit"):
            if expected_match is None:
                return
            if raw_narrow is not None and build_narrow_drop_match(raw_narrow) != expected_match:
                self._log_warning_structured(
                    (
                        "[AI 协同防御拦截] narrow_match_mismatch_rejected: "
                        f"远端窄匹配与本地权威流不一致 (dpid={dpid}): "
                        f"expected={expected_match!r}, got={raw_narrow!r}"
                    ),
                    event="narrow_match_mismatch_rejected",
                    dpid=dpid,
                )
                return
            self.meter_manager.evaluate_and_plan(
                dpid, expected_match, "benign", "allow"
            )
            return

        if action == "allow":
            return

        datapath = self.datapaths.get(dpid)
        if datapath is None:
            return

        if expected_match is None:
            self._log_warning_structured(
                f"[AI 协同防御拦截] 本地权威窄匹配校验拒绝宽泛或非法规则 (dpid={dpid}): {match_dict!r}",
                event="narrow_match_local_rejected",
                dpid=dpid,
            )
            return

        if raw_narrow is not None:
            remote_narrow = build_narrow_drop_match(raw_narrow)
            if remote_narrow != expected_match:
                self._log_warning_structured(
                    (
                        "[AI 协同防御拦截] narrow_match_mismatch_rejected: "
                        f"远端窄匹配与本地权威流不一致或非法 (dpid={dpid}): "
                        f"expected={expected_match!r}, got={raw_narrow!r}"
                    ),
                    event="narrow_match_mismatch_rejected",
                    dpid=dpid,
                )
                return

        validated_match = expected_match

        if raw_band in ("benign", "suspect", "malicious"):
            band = str(raw_band)
        elif action == "rate_limit":
            band = "suspect"
        else:
            band = "malicious"

        effective_action = (
            str(action)
            if action in ("allow", "rate_limit", "drop")
            else ("rate_limit" if band == "suspect" else "drop")
        )
        effective_out_port = (
            out_port
            if out_port is not None
            else self._flow_out_ports.get(
                _match_flow_id(dpid, validated_match),
                self._flow_out_ports.get(_match_flow_id(dpid, match_dict)),
            )
        )

        plan = self.meter_manager.evaluate_and_plan(
            dpid=dpid,
            validated_narrow_match=validated_match,
            decision_band=band,
            recommended_action=effective_action,
            out_port=effective_out_port,
        )

        if plan.action in ("allow", "suspect_hold", "malicious_hold", "fallback_skip"):
            return

        parser = datapath.ofproto_parser
        if plan.delete_meter_flow:
            self.delete_flow(
                datapath,
                FLOW_PRIORITY_METER,
                parser.OFPMatch(**validated_match),
                strict=True,
            )
        if plan.recycle_meter_id is not None:
            self._send_meter_delete(datapath, plan.recycle_meter_id)

        if plan.action == "meter" and plan.meter_id is not None and plan.out_port is not None:
            installed = self._install_metered_flow(
                datapath=datapath,
                meter_id=plan.meter_id,
                validated_match=validated_match,
                out_port=plan.out_port,
                hard_timeout=plan.hard_timeout,
                is_refresh=plan.is_refresh,
            )
            if installed:
                self._c_defense_actions.inc(tier="tier3", action="meter")
                return
            # Stub parser lacks OFPMeterMod/OFPInstructionMeter -> recycle & fallback cleanly
            self.meter_manager.on_flow_removed(dpid, FLOW_PRIORITY_METER, validated_match)
            self._record_meter_fallback_metric(
                dpid, "parser_meter_unavailable", self.meter_manager.meter_fallback_action
            )
            if self.meter_manager.meter_fallback_action != "narrow_drop":
                return
            drop_timeout = self.meter_manager.meter_hard_timeout_sec
            drop_action_label = "fallback_drop"
        else:
            drop_timeout = plan.hard_timeout
            drop_action_label = plan.action

        self._send_drop_flow(
            datapath,
            parser.OFPMatch(**validated_match),
            priority=FLOW_PRIORITY_AI_MIN,
            hard_timeout=drop_timeout,
        )
        self._c_defense_actions.inc(tier="tier3", action=drop_action_label)
        if is_frag and validated_match.get("ip_proto") == IP_PROTO_ICMP:
            self._block_frag_icmp_flow(
                dpid,
                validated_match["ipv4_src"],
                validated_match["ipv4_dst"],
                validated_match["icmpv4_type"],
                validated_match["icmpv4_code"],
            )

    def _build_ai_result_handler(
        self,
        dpid: int,
        match: dict,
        is_frag: bool,
        out_port: Optional[int] = None,
    ) -> Any:
        def _on_result(result: dict) -> None:
            self._handle_ai_detection_result(
                dpid, match, is_frag, result, out_port=out_port
            )

        return _on_result

    def _enqueue_ai_detection(
        self,
        dpid: int,
        features: dict,
        match: dict,
        is_frag: bool = False,
        out_port: Optional[int] = None,
    ) -> bool:
        """Submit flow features to the bounded AIEngineClient backpressure queue."""
        self.ai_client.url = self.ai_engine_url
        payload = {
            "dpid": dpid,
            "features": features,
            "match": match,
        }
        return self.ai_client.submit(
            payload,
            on_result=self._build_ai_result_handler(
                dpid, match, is_frag, out_port=out_port
            ),
        )

    def _send_to_ai_engine(
        self,
        dpid: int,
        features: dict,
        match: dict,
        is_frag: bool = False,
        out_port: Optional[int] = None,
    ) -> None:
        self.ai_client.url = self.ai_engine_url
        payload = {
            "dpid": dpid,
            "features": features,
            "match": match,
        }
        self.ai_client.process_payload(
            payload,
            on_result=self._build_ai_result_handler(
                dpid, match, is_frag, out_port=out_port
            ),
        )


if _EVENT_METER_FEATURES_REPLY is not None:
    Decoupled_IDS_App._meter_features_stats_reply_handler = set_ev_cls(  # type: ignore[method-assign]
        _EVENT_METER_FEATURES_REPLY, [CONFIG_DISPATCHER, MAIN_DISPATCHER]
    )(Decoupled_IDS_App._meter_features_stats_reply_handler)


__all__ = [
    "BACKEND_NAME",
    "CONTROLLER_TAP_MAX_LEN",
    "DROP_HARD_TIMEOUT_SEC",
    "ECHO_BACKLOG_TAP_THRESHOLD",
    "ETH_TYPE_ARP",
    "ETH_TYPE_IPV4",
    "ETH_TYPE_IPV6",
    "FEATURE_COLUMNS",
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
    "MANAGER_CLI_BIN",
    "MAX_ALLOWED_FRAG_IDS",
    "MAX_BLOCKED_FRAG_ICMP",
    "MAX_TAP_VIOLATIONS",
    "OFControllerApp",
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
    "icmp",
    "requests",
]
