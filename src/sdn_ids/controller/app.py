"""Thin OpenFlow 1.3 RyuApp event router for SDN-IDS."""

from __future__ import annotations

import csv
import os
import time
from typing import Any, Optional

from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import (
    CONFIG_DISPATCHER,
    DEAD_DISPATCHER,
    MAIN_DISPATCHER,
    set_ev_cls,
)
from ryu.lib import hub
from ryu.lib.packet import ether_types, ethernet, icmp, ipv4, packet, tcp, udp
from ryu.ofproto import ofproto_v1_3
import requests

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
)
from sdn_ids.controller.ai_client import AIEngineClient
from sdn_ids.controller.flow_stats import FlowFeatureExtractor, match_flow_id, match_to_dict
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

# Backward-compatible private helper aliases
_match_to_dict = match_to_dict
_match_flow_id = match_flow_id


class Decoupled_IDS_App(app_manager.RyuApp):
    """Thin RyuApp coordinating OpenFlow events with modular defense components."""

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
        self._ai_request_timeout_sec = ctrl_cfg.ai_request_timeout_sec
        self._stats_poll_interval_sec = ctrl_cfg.stats_poll_interval_sec
        self._stats_min_packet_count = ctrl_cfg.stats_min_packet_count
        self._flow_idle_timeout_sec = ctrl_cfg.flow_idle_timeout_sec
        self._drop_hard_timeout_sec = ctrl_cfg.drop_hard_timeout_sec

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
        self.flow_extractor = FlowFeatureExtractor(
            max_entries=ctrl_cfg.max_flow_history_entries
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

    @set_ev_cls(ofp_event.EventOFPErrorMsg, [CONFIG_DISPATCHER, MAIN_DISPATCHER])
    def _error_msg_handler(self, ev: Any) -> None:
        msg = ev.msg
        datapath = getattr(msg, "datapath", None)
        ofproto = getattr(datapath, "ofproto", None)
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

    def _cleanup_datapath_state(self, dpid: int) -> None:
        """Clean up all controller state associated with a disconnected datapath."""
        self.datapaths.pop(dpid, None)
        self.mac_to_port.pop(dpid, None)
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

        if out_port != ofproto.OFPP_FLOOD:
            match = parser.OFPMatch(
                in_port=in_port, eth_dst=dst, eth_src=src, eth_type=eth.ethertype
            )
            idle_timeout = 0

            if eth.ethertype == ETH_TYPE_IPV4 and ip_pkt:
                match = parser.OFPMatch(
                    eth_type=ETH_TYPE_IPV4,
                    ipv4_src=ipv4_src,
                    ipv4_dst=ipv4_dst,
                    ip_proto=ip_pkt.proto,
                )
                idle_timeout = self._flow_idle_timeout_sec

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
            self._cleanup_datapath_state(datapath.id)

    def _monitor(self) -> None:
        while True:
            now = time.monotonic()
            for dp in list(self.datapaths.values()):
                self._flush_pending_icmp_violations(dp, now)
                self._request_stats(dp)
            hub.sleep(self._stats_poll_interval_sec)

    def _request_stats(self, datapath: Any) -> None:
        parser = datapath.ofproto_parser
        req = parser.OFPFlowStatsRequest(datapath)
        datapath.send_msg(req)

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def _flow_stats_reply_handler(self, ev: Any) -> None:
        body = ev.msg.body
        datapath = ev.msg.datapath
        parser = datapath.ofproto_parser
        self._flush_pending_icmp_violations(datapath, time.monotonic())

        for stat in body:
            if (
                stat.priority == FLOW_PRIORITY_TABLE_MISS
                or stat.priority >= FLOW_PRIORITY_AI_MIN
            ):
                continue

            match = _match_to_dict(stat.match)
            eth_type = match.get("eth_type", 0)
            if eth_type in (ETH_TYPE_ARP, ETH_TYPE_IPV6):
                continue

            packet_count = stat.packet_count
            if packet_count < self._stats_min_packet_count:
                continue

            now = time.monotonic()
            decoded_cookie = decode_icmp_cookie(getattr(stat, "cookie", 0))
            is_frag = decoded_cookie[2] if decoded_cookie is not None else False

            if self._is_flow_exempt_from_ai(datapath.id, match, decoded_cookie, now):
                continue

            _, feature_dict = self.flow_extractor.extract(
                datapath.id,
                match,
                stat.byte_count,
                packet_count,
                stat.duration_sec,
                stat.duration_nsec,
            )
            avg_pkt_len = feature_dict["Pkt Len Mean"]
            flow_pkts_s = feature_dict["Flow Pkts/s"]

            match_dict = dict(match)
            if decoded_cookie is not None:
                match_dict.setdefault("icmpv4_type", decoded_cookie[0])
                match_dict.setdefault("icmpv4_code", decoded_cookie[1])
            if match_dict.get("ip_proto") == IP_PROTO_ICMP and (
                "icmpv4_type" not in match_dict or "icmpv4_code" not in match_dict
            ):
                match_dict = self.icmp_sessions.match_with_icmp_metadata(
                    datapath.id, match_dict, now
                )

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
                        if is_frag:
                            self._block_frag_icmp_flow(
                                datapath.id,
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
                        continue

            if self.data_collection_mode:
                hub.spawn(self._save_features_to_csv, feature_dict)

            self._enqueue_ai_detection(datapath.id, feature_dict, match_dict, is_frag)

    def _save_features_to_csv(self, features: dict) -> None:
        try:
            with open(self.csv_filepath, mode="a", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(
                    [features[col] for col in FEATURE_COLUMNS] + [self.traffic_label]
                )
        except Exception as e:
            self.logger.error(f"写入CSV失败: {e}")

    def _build_ai_result_handler(
        self, dpid: int, match: dict, is_frag: bool
    ) -> Any:
        def _on_result(result: dict) -> None:
            if result.get("prediction") != 1:
                return
            if is_frag and isinstance(match, dict):
                src = match.get("ipv4_src")
                dst = match.get("ipv4_dst")
                icmp_type = match.get("icmpv4_type")
                icmp_code = match.get("icmpv4_code")
                if (
                    isinstance(src, str)
                    and src
                    and isinstance(dst, str)
                    and dst
                    and isinstance(icmp_type, int)
                    and not isinstance(icmp_type, bool)
                    and isinstance(icmp_code, int)
                    and not isinstance(icmp_code, bool)
                ):
                    self._block_frag_icmp_flow(dpid, src, dst, icmp_type, icmp_code)

        return _on_result

    def _enqueue_ai_detection(
        self, dpid: int, features: dict, match: dict, is_frag: bool = False
    ) -> bool:
        """Submit flow features to the bounded AIEngineClient backpressure queue."""
        self.ai_client.url = self.ai_engine_url
        payload = {
            "dpid": dpid,
            "features": features,
            "match": match,
        }
        return self.ai_client.submit(
            payload, on_result=self._build_ai_result_handler(dpid, match, is_frag)
        )

    def _send_to_ai_engine(
        self, dpid: int, features: dict, match: dict, is_frag: bool = False
    ) -> None:
        self.ai_client.url = self.ai_engine_url
        payload = {
            "dpid": dpid,
            "features": features,
            "match": match,
        }
        self.ai_client.process_payload(
            payload, on_result=self._build_ai_result_handler(dpid, match, is_frag)
        )


__all__ = [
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
    "icmp",
    "requests",
]
