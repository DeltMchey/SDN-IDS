# ids_ryu_app.py
from collections import OrderedDict
import csv
import os
import time

from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import CONFIG_DISPATCHER, DEAD_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
from ryu.lib import hub
from ryu.lib.packet import ether_types, ethernet, icmp, ipv4, packet, tcp, udp
from ryu.ofproto import ofproto_v1_3
import requests

from icmp_sessions import (
    DEFAULT_MAX_SESSIONS_PER_REQUESTER,
    ETH_TYPE_IPV4,
    ICMP_CODE_ZERO,
    ICMP_ECHO_REPLY,
    ICMP_ECHO_REQUEST,
    IP_PROTO_ICMP,
    EchoPacket,
    ICMPSessionTable,
    ReplyDisposition,
    build_narrow_drop_match,
    coerce_match_mapping,
    decode_icmp_cookie,
    encode_icmp_cookie,
    lru_upsert,
)


OFPC_FRAG_NX_MATCH = 3
ETH_TYPE_ARP = 0x0806
ETH_TYPE_IPV6 = 0x86DD
IPV4_MF_FLAG = 0x1
TCP_SYN_FLAG = 0x02
TCP_RST_ACK_MASK = 0x14

FLOW_PRIORITY_TABLE_MISS = 0
FLOW_PRIORITY_NORMAL = 10
FLOW_PRIORITY_ICMP_NON_ECHO = 15
FLOW_PRIORITY_AI_MIN = 40000
FLOW_PRIORITY_DROP = 45000

FLOW_IDLE_TIMEOUT_SEC = 10
DROP_HARD_TIMEOUT_SEC = 60
STATS_MIN_PACKET_COUNT = 20
SCAN_WINDOW_SEC = 10
SWEEP_DST_IP_THRESHOLD = 1
SCAN_PORT_THRESHOLD = 30

CONTROLLER_TAP_MAX_LEN = 1600
TAP_VIOLATION_THRESHOLD = 5
MAX_TAP_VIOLATIONS = 4096
FRAG_BLOCK_TTL_SEC = 60.0
MAX_BLOCKED_FRAG_ICMP = 2048
FRAG_ID_TTL_SEC = 10.0
MAX_ALLOWED_FRAG_IDS = 4096
ECHO_BACKLOG_TAP_THRESHOLD = DEFAULT_MAX_SESSIONS_PER_REQUESTER


def _match_to_dict(match):
    if type(match) is dict:
        return match
    coerced = coerce_match_mapping(match)
    if coerced is None:
        return {}
    return coerced if type(coerced) is dict else dict(coerced)


def _match_flow_id(dpid, match):
    return (dpid, tuple(sorted(_match_to_dict(match).items())))


class Decoupled_IDS_App(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super(Decoupled_IDS_App, self).__init__(*args, **kwargs)
        self.mac_to_port = {}
        self.datapaths = {}
        self.flow_history = {}
        self.ai_engine_url = 'http://127.0.0.1:5000/detect'

        # 启发式追踪器：防端口扫描
        self.scan_tracker = {}
        # 启发式追踪器：防内网横向 IP 扫描 (Sweep)
        self.sweep_tracker = {}
        # 有界 ICMP Echo 会话关联；判定逻辑不依赖 Ryu
        self.icmp_sessions = ICMPSessionTable()
        # 有界分片安全缓存、在役分片流跟踪、活跃回复 tap 流与 tap 降级计数
        self.blocked_frag_icmp = OrderedDict()
        self.allowed_frag_ids = OrderedDict()
        self._active_frag_flows = OrderedDict()
        self._active_reply_tap_flows = OrderedDict()
        self._tap_violation_counts = OrderedDict()
        self._tap_stripped_flows = OrderedDict()
        self.enable_fragment_gating = True

        # =================================================================
        # 数据采集模式配置 (Data Augmentation)
        # =================================================================
        self.data_collection_mode = False  # 测试时可设为False，采集数据时设为True
        self.traffic_label = 0             # 当前采集的流量标签 (1代表攻击，0代表正常)
        self.csv_filepath = 'collected_flows.csv'

        if self.data_collection_mode and not os.path.exists(self.csv_filepath):
            with open(self.csv_filepath, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow([
                    'Flow Duration', 'Tot Fwd Pkts', 'TotLen Fwd Pkts',
                    'Flow Byts/s', 'Flow Pkts/s', 'Pkt Len Mean', 'Label',
                ])
        # =================================================================

        self.monitor_thread = hub.spawn(self._monitor)
        self.logger.info("SDN L4 智能安全多维防御控制器已启动 (前置防御版)")

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        datapath = ev.msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        match = parser.OFPMatch()
        actions = [parser.OFPActionOutput(ofproto.OFPP_CONTROLLER, ofproto.OFPCML_NO_BUFFER)]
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
    def _error_msg_handler(self, ev):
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
        datapath,
        priority,
        match,
        actions,
        buffer_id=None,
        idle_timeout=0,
        hard_timeout=0,
        cookie=0,
        flags=0,
    ):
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
        datapath,
        priority,
        match,
        actions,
        cookie=0,
        cookie_mask=0,
        idle_timeout=0,
        hard_timeout=0,
        flags=0,
    ):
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

    def delete_flow(self, datapath, priority, match, strict=False):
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
        self._cleanup_active_reply_tap_for_delete(datapath.id, priority, match, strict)

    def _cleanup_active_reply_tap_for_delete(self, dpid, priority, match, strict):
        match_dict = _match_to_dict(match)
        if strict:
            flow_id = _match_flow_id(dpid, match_dict)
            src = match_dict.get("ipv4_src")
            dst = match_dict.get("ipv4_dst")
            if src and dst:
                active = self._active_reply_tap_flows.get((dpid, src, dst))
                if active is not None and active[1] == flow_id and active[3] == priority:
                    self._active_reply_tap_flows.pop((dpid, src, dst), None)
                return
            stale = [
                key
                for key, active in self._active_reply_tap_flows.items()
                if key[0] == dpid and active[1] == flow_id and active[3] == priority
            ]
            for key in stale:
                self._active_reply_tap_flows.pop(key, None)
            return

        stale = []
        for key, active in self._active_reply_tap_flows.items():
            if key[0] != dpid:
                continue
            active_match = _match_to_dict(active[0])
            if all(active_match.get(k) == v for k, v in match_dict.items()):
                stale.append(key)
        for key in stale:
            self._active_reply_tap_flows.pop(key, None)

    def _send_drop_flow(
        self,
        datapath,
        block_match,
        priority=FLOW_PRIORITY_DROP,
        hard_timeout=DROP_HARD_TIMEOUT_SEC,
    ):
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        drop_inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, [])]
        mod = parser.OFPFlowMod(
            datapath=datapath,
            priority=priority,
            match=block_match,
            instructions=drop_inst,
            hard_timeout=hard_timeout,
        )
        datapath.send_msg(mod)

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def _packet_in_handler(self, ev):
        msg = ev.msg
        datapath = msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        in_port = msg.match['in_port']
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
                        if (tcp_pkt.bits & TCP_SYN_FLAG) and not (tcp_pkt.bits & TCP_RST_ACK_MASK):
                            is_scan_pkt = True
                    elif udp_pkt:
                        dst_port = udp_pkt.dst_port
                        is_scan_pkt = True

        # OFPR_ACTION 镜像仅用于有状态的 ICMP 观测/吊销，严禁 MAC 学习、建流或 PacketOut
        if is_tap_copy:
            return

        # 如果确认为扫描包，进行追踪
        if is_scan_pkt and ipv4_src:
            current_time = time.time()

            # [追踪器 1]：防内网横向 IP 扫描 (Sweep)
            if ipv4_src not in self.sweep_tracker or (
                current_time - self.sweep_tracker[ipv4_src]['last_time'] > SCAN_WINDOW_SEC
            ):
                self.sweep_tracker[ipv4_src] = {'dst_ips': set(), 'last_time': current_time}
            if ipv4_dst:
                self.sweep_tracker[ipv4_src]['dst_ips'].add(ipv4_dst)
                self.sweep_tracker[ipv4_src]['last_time'] = current_time

            # [追踪器 2]：防单一目标的端口扫描 (Port Scan)
            if ipv4_src not in self.scan_tracker or (
                current_time - self.scan_tracker[ipv4_src]['last_time'] > SCAN_WINDOW_SEC
            ):
                self.scan_tracker[ipv4_src] = {'ports': set(), 'last_time': current_time}
            if dst_port:
                self.scan_tracker[ipv4_src]['ports'].add(dst_port)
                self.scan_tracker[ipv4_src]['last_time'] = current_time

            if (
                len(self.sweep_tracker[ipv4_src]['dst_ips']) > SWEEP_DST_IP_THRESHOLD
                or len(self.scan_tracker[ipv4_src]['ports']) > SCAN_PORT_THRESHOLD
            ):
                self.logger.warning(f"[启发式防御触发] 检测到横向渗透/高频扫描! 攻击源: {ipv4_src}，正在底层直接阻断...")
                block_match = parser.OFPMatch(eth_type=ETH_TYPE_IPV4, ipv4_src=ipv4_src)
                self._send_drop_flow(datapath, block_match)
                self.sweep_tracker.pop(ipv4_src, None)
                self.scan_tracker.pop(ipv4_src, None)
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
            match = parser.OFPMatch(in_port=in_port, eth_dst=dst, eth_src=src, eth_type=eth.ethertype)
            idle_timeout = 0

            if eth.ethertype == ETH_TYPE_IPV4 and ip_pkt:
                match = parser.OFPMatch(
                    eth_type=ETH_TYPE_IPV4,
                    ipv4_src=ipv4_src,
                    ipv4_dst=ipv4_dst,
                    ip_proto=ip_pkt.proto,
                )
                idle_timeout = FLOW_IDLE_TIMEOUT_SEC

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

    def _send_packet_out(self, datapath, msg, in_port, actions):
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

    def _is_frag_tuple_blocked(self, dpid, ipv4_src, ipv4_dst, icmp_type, icmp_code, now):
        key = (dpid, ipv4_src, ipv4_dst, icmp_type, icmp_code)
        expires_at = self.blocked_frag_icmp.get(key)
        if expires_at is None:
            return False
        if now >= expires_at:
            self.blocked_frag_icmp.pop(key, None)
            return False
        return True

    def _is_frag_direction_blocked(self, dpid, ipv4_src, ipv4_dst, now):
        expired = []
        blocked = False
        for key, expires_at in self.blocked_frag_icmp.items():
            if now >= expires_at:
                expired.append(key)
            elif key[:3] == (dpid, ipv4_src, ipv4_dst):
                blocked = True
        for key in expired:
            self.blocked_frag_icmp.pop(key, None)
        return blocked

    def _is_frag_id_allowed(self, dpid, ipv4_src, ipv4_dst, ip_id, now):
        key = (dpid, ipv4_src, ipv4_dst, ip_id)
        expires_at = self.allowed_frag_ids.get(key)
        if expires_at is None:
            return False
        if now >= expires_at:
            self.allowed_frag_ids.pop(key, None)
            return False
        return True

    def _delete_unfragmented_echo_flows(self, datapath, ipv4_src, ipv4_dst):
        parser = datapath.ofproto_parser
        for icmp_type in (ICMP_ECHO_REQUEST, ICMP_ECHO_REPLY):
            clear_match = parser.OFPMatch(
                eth_type=ETH_TYPE_IPV4,
                ipv4_src=ipv4_src,
                ipv4_dst=ipv4_dst,
                ip_proto=IP_PROTO_ICMP,
                icmpv4_type=icmp_type,
                icmpv4_code=ICMP_CODE_ZERO,
            )
            self.delete_flow(datapath, FLOW_PRIORITY_NORMAL, clear_match, strict=True)

    def _delete_conflicting_exact_flows(self, datapath, ipv4_src, ipv4_dst, icmp_type, icmp_code):
        self._delete_unfragmented_echo_flows(datapath, ipv4_src, ipv4_dst)
        if (icmp_type, icmp_code) not in (
            (ICMP_ECHO_REQUEST, ICMP_CODE_ZERO),
            (ICMP_ECHO_REPLY, ICMP_CODE_ZERO),
        ):
            parser = datapath.ofproto_parser
            exact_match = parser.OFPMatch(
                eth_type=ETH_TYPE_IPV4,
                ipv4_src=ipv4_src,
                ipv4_dst=ipv4_dst,
                ip_proto=IP_PROTO_ICMP,
                icmpv4_type=icmp_type,
                icmpv4_code=icmp_code,
            )
            self.delete_flow(datapath, FLOW_PRIORITY_NORMAL, exact_match, strict=True)
            self.delete_flow(datapath, FLOW_PRIORITY_ICMP_NON_ECHO, exact_match, strict=True)

    def _retire_active_frag_flow(self, datapath, dpid, ipv4_src, ipv4_dst):
        parser = datapath.ofproto_parser
        frag_match = parser.OFPMatch(
            eth_type=ETH_TYPE_IPV4,
            ipv4_src=ipv4_src,
            ipv4_dst=ipv4_dst,
            ip_proto=IP_PROTO_ICMP,
        )
        self.delete_flow(datapath, FLOW_PRIORITY_NORMAL, frag_match, strict=True)
        self._active_frag_flows.pop((dpid, ipv4_src, ipv4_dst), None)
        frag_flow_id = _match_flow_id(dpid, frag_match)
        self.flow_history.pop(frag_flow_id, None)
        self._tap_violation_counts.pop(frag_flow_id, None)
        self._tap_stripped_flows.pop(frag_flow_id, None)

    def _block_frag_icmp_flow(self, dpid, src, dst, icmp_type, icmp_code, now=None):
        now = time.monotonic() if now is None else now
        lru_upsert(
            self.blocked_frag_icmp,
            (dpid, src, dst, icmp_type, icmp_code),
            now + FRAG_BLOCK_TTL_SEC,
            MAX_BLOCKED_FRAG_ICMP,
        )
        datapath = self.datapaths.get(dpid)
        if datapath is not None:
            self._retire_active_frag_flow(datapath, dpid, src, dst)

    def _resolve_out_port(self, datapath, in_port, eth, is_tap_copy):
        dpid = datapath.id
        ofproto = datapath.ofproto
        if is_tap_copy:
            return self.mac_to_port.get(dpid, {}).get(eth.dst, ofproto.OFPP_FLOOD)
        self.mac_to_port.setdefault(dpid, {})
        self.mac_to_port[dpid][eth.src] = in_port
        return self.mac_to_port[dpid].get(eth.dst, ofproto.OFPP_FLOOD)

    def _handle_trailing_fragment(self, msg, datapath, in_port, eth, ip_pkt, is_tap_copy, now):
        if is_tap_copy:
            return
        dpid = datapath.id
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        ip_id = getattr(ip_pkt, "identification", 0)
        if self._is_frag_direction_blocked(dpid, ip_pkt.src, ip_pkt.dst, now):
            return
        if self.enable_fragment_gating and not self._is_frag_id_allowed(
            dpid, ip_pkt.src, ip_pkt.dst, ip_id, now
        ):
            return
        out_port = self.mac_to_port.get(dpid, {}).get(eth.dst, ofproto.OFPP_FLOOD)
        self._send_packet_out(datapath, msg, in_port, [parser.OFPActionOutput(out_port)])

    def _resolve_tap_policy(self, dpid, ipv4_src, ipv4_dst, flow_id, kind, disposition, now):
        if kind == "echo_request":
            backlog = self.icmp_sessions.active_unanswered_count(dpid, ipv4_src, ipv4_dst, now)
            strip_now = backlog >= ECHO_BACKLOG_TAP_THRESHOLD
            return (not strip_now, strip_now)
        if kind == "echo_reply":
            if disposition in (
                ReplyDisposition.VERIFIED_RESPONSE,
                ReplyDisposition.PENDING_REORDER,
            ):
                return (True, False)
            violations = self._tap_violation_counts.get(flow_id, 0) + 1
            lru_upsert(self._tap_violation_counts, flow_id, violations, MAX_TAP_VIOLATIONS)
            strip_now = violations >= TAP_VIOLATION_THRESHOLD
            return (not strip_now, strip_now)
        return (False, False)

    def _strip_flow_tap_in_place(self, datapath, priority, flow_match, flow_id, out_port, cookie):
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        if out_port == ofproto.OFPP_FLOOD or self._tap_stripped_flows.get(flow_id):
            return
        self.modify_flow_actions(
            datapath,
            priority,
            flow_match,
            [parser.OFPActionOutput(out_port)],
            cookie=cookie,
            cookie_mask=0,
        )
        lru_upsert(self._tap_stripped_flows, flow_id, True, MAX_TAP_VIOLATIONS)
        match_dict = _match_to_dict(flow_match)
        src = match_dict.get("ipv4_src")
        dst = match_dict.get("ipv4_dst")
        if src and dst:
            active = self._active_reply_tap_flows.get((datapath.id, src, dst))
            if active is not None and active[1] == flow_id:
                self._active_reply_tap_flows.pop((datapath.id, src, dst), None)

    def _flush_pending_icmp_violations(self, datapath=None, now=None):
        now = time.monotonic() if now is None else now
        violations_by_dir = self.icmp_sessions.drain_confirmed_violations(now)
        for (dpid, ipv4_src, ipv4_dst), count in violations_by_dir.items():
            if count <= 0:
                continue
            active = self._active_reply_tap_flows.get((dpid, ipv4_src, ipv4_dst))
            if active is None:
                continue
            flow_match, flow_id, out_port, priority, cookie = active
            total = self._tap_violation_counts.get(flow_id, 0) + count
            lru_upsert(self._tap_violation_counts, flow_id, total, MAX_TAP_VIOLATIONS)
            if total >= TAP_VIOLATION_THRESHOLD:
                target_dp = self.datapaths.get(dpid)
                if target_dp is None and datapath is not None and datapath.id == dpid:
                    target_dp = datapath
                if target_dp is not None:
                    self._strip_flow_tap_in_place(
                        target_dp, priority, flow_match, flow_id, out_port, cookie
                    )

    def _install_icmp_flow(
        self,
        datapath,
        priority,
        flow_match,
        flow_id,
        out_port,
        cookie,
        wants_tap,
        strip_now,
        reset_violations=True,
    ):
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        if wants_tap:
            # 方案 B：CONTROLLER tap 先于 out_port，从源头降低 OVS 多线程 upcall 竞态
            flow_actions = [
                parser.OFPActionOutput(ofproto.OFPP_CONTROLLER, CONTROLLER_TAP_MAX_LEN),
                parser.OFPActionOutput(out_port),
            ]
            self._tap_stripped_flows.pop(flow_id, None)
            if reset_violations:
                self._tap_violation_counts.pop(flow_id, None)
        else:
            flow_actions = [parser.OFPActionOutput(out_port)]
            if strip_now:
                lru_upsert(self._tap_stripped_flows, flow_id, True, MAX_TAP_VIOLATIONS)

        send_flow_rem = getattr(ofproto, "OFPFF_SEND_FLOW_REM", 1)
        self.add_flow(
            datapath,
            priority,
            flow_match,
            flow_actions,
            idle_timeout=FLOW_IDLE_TIMEOUT_SEC,
            cookie=cookie,
            flags=send_flow_rem,
        )

    def _handle_frag1_icmp(self, msg, datapath, in_port, eth, ip_pkt, icmp_pkt, is_tap_copy, now):
        dpid = datapath.id
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        ipv4_src = ip_pkt.src
        ipv4_dst = ip_pkt.dst
        ip_id = getattr(ip_pkt, "identification", 0)
        icmp_type = icmp_pkt.type
        icmp_code = icmp_pkt.code

        if self._is_frag_tuple_blocked(dpid, ipv4_src, ipv4_dst, icmp_type, icmp_code, now):
            if is_tap_copy:
                self._delete_conflicting_exact_flows(
                    datapath, ipv4_src, ipv4_dst, icmp_type, icmp_code
                )
                self._retire_active_frag_flow(datapath, dpid, ipv4_src, ipv4_dst)
            return

        # 无论 OFPR_NO_MATCH 还是 OFPR_ACTION，未封禁 Frag 1 都必须登记 allowed_frag_ids
        lru_upsert(
            self.allowed_frag_ids,
            (dpid, ipv4_src, ipv4_dst, ip_id),
            now + FRAG_ID_TTL_SEC,
            MAX_ALLOWED_FRAG_IDS,
        )

        kind, disposition = self._observe_icmp_packet(dpid, ip_pkt, icmp_pkt, now)
        out_port = self._resolve_out_port(datapath, in_port, eth, is_tap_copy)

        frag_match = parser.OFPMatch(
            eth_type=ETH_TYPE_IPV4,
            ipv4_src=ipv4_src,
            ipv4_dst=ipv4_dst,
            ip_proto=IP_PROTO_ICMP,
        )
        frag_cookie = encode_icmp_cookie(icmp_type, icmp_code, is_frag=True)
        frag_flow_id = _match_flow_id(dpid, frag_match)
        wants_tap, strip_now = self._resolve_tap_policy(
            dpid, ipv4_src, ipv4_dst, frag_flow_id, kind, disposition, now
        )
        reset_violations = not (
            kind == "echo_reply" and disposition != ReplyDisposition.VERIFIED_RESPONSE
        )

        active_frag = self._active_frag_flows.get((dpid, ipv4_src, ipv4_dst))
        need_install = active_frag is None or not is_tap_copy
        if active_frag is not None and (active_frag[1], active_frag[2]) != (icmp_type, icmp_code):
            self.icmp_sessions.revoke_direction(
                dpid, ipv4_src, ipv4_dst, include_verified_type0=False, now=now
            )
            need_install = True

        if need_install:
            if out_port != ofproto.OFPP_FLOOD:
                self._delete_conflicting_exact_flows(
                    datapath, ipv4_src, ipv4_dst, icmp_type, icmp_code
                )
                self._install_icmp_flow(
                    datapath,
                    FLOW_PRIORITY_NORMAL,
                    frag_match,
                    frag_flow_id,
                    out_port,
                    frag_cookie,
                    wants_tap,
                    strip_now,
                    reset_violations=reset_violations,
                )
                lru_upsert(
                    self._active_frag_flows,
                    (dpid, ipv4_src, ipv4_dst),
                    (frag_match, icmp_type, icmp_code, frag_cookie),
                    MAX_TAP_VIOLATIONS,
                )
                if kind == "echo_reply" and wants_tap:
                    lru_upsert(
                        self._active_reply_tap_flows,
                        (dpid, ipv4_src, ipv4_dst),
                        (frag_match, frag_flow_id, out_port, FLOW_PRIORITY_NORMAL, frag_cookie),
                        MAX_TAP_VIOLATIONS,
                    )
                else:
                    active_reply = self._active_reply_tap_flows.get((dpid, ipv4_src, ipv4_dst))
                    if active_reply is not None and active_reply[1] == frag_flow_id:
                        self._active_reply_tap_flows.pop((dpid, ipv4_src, ipv4_dst), None)
        elif strip_now:
            self._strip_flow_tap_in_place(
                datapath,
                FLOW_PRIORITY_NORMAL,
                frag_match,
                frag_flow_id,
                out_port,
                active_frag[3],
            )

        if not is_tap_copy:
            self._send_packet_out(datapath, msg, in_port, [parser.OFPActionOutput(out_port)])

    def _handle_unfragmented_icmp(
        self, msg, datapath, in_port, eth, ip_pkt, icmp_pkt, is_tap_copy, now
    ):
        dpid = datapath.id
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        ipv4_src = ip_pkt.src
        ipv4_dst = ip_pkt.dst
        icmp_type = icmp_pkt.type
        icmp_code = icmp_pkt.code

        kind, disposition = self._observe_icmp_packet(dpid, ip_pkt, icmp_pkt, now)
        out_port = self._resolve_out_port(datapath, in_port, eth, is_tap_copy)

        switched_from_mixed_frag = False
        active_frag = self._active_frag_flows.get((dpid, ipv4_src, ipv4_dst))
        if active_frag is not None:
            frag_match, frag_type, frag_code, frag_cookie = active_frag
            if (icmp_type, icmp_code) == (frag_type, frag_code):
                if is_tap_copy:
                    frag_flow_id = _match_flow_id(dpid, frag_match)
                    _, strip_now = self._resolve_tap_policy(
                        dpid, ipv4_src, ipv4_dst, frag_flow_id, kind, disposition, now
                    )
                    if strip_now:
                        self._strip_flow_tap_in_place(
                            datapath,
                            FLOW_PRIORITY_NORMAL,
                            frag_match,
                            frag_flow_id,
                            out_port,
                            frag_cookie,
                        )
                    return
                self._active_frag_flows.pop((dpid, ipv4_src, ipv4_dst), None)
            else:
                # 混流切换：删除混杂分片流、吊销同向无类型豁免并切回精确流
                self.icmp_sessions.revoke_direction(
                    dpid, ipv4_src, ipv4_dst, include_verified_type0=False, now=now
                )
                self._retire_active_frag_flow(datapath, dpid, ipv4_src, ipv4_dst)
                switched_from_mixed_frag = True

        priority = FLOW_PRIORITY_ICMP_NON_ECHO if kind == "non_echo" else FLOW_PRIORITY_NORMAL
        exact_match = parser.OFPMatch(
            eth_type=ETH_TYPE_IPV4,
            ipv4_src=ipv4_src,
            ipv4_dst=ipv4_dst,
            ip_proto=IP_PROTO_ICMP,
            icmpv4_type=icmp_type,
            icmpv4_code=icmp_code,
        )
        exact_cookie = encode_icmp_cookie(icmp_type, icmp_code, is_frag=False)
        exact_flow_id = _match_flow_id(dpid, exact_match)
        wants_tap, strip_now = self._resolve_tap_policy(
            dpid, ipv4_src, ipv4_dst, exact_flow_id, kind, disposition, now
        )
        reset_violations = not (
            kind == "echo_reply" and disposition != ReplyDisposition.VERIFIED_RESPONSE
        )

        if is_tap_copy and not switched_from_mixed_frag:
            if strip_now:
                self._strip_flow_tap_in_place(
                    datapath, priority, exact_match, exact_flow_id, out_port, exact_cookie
                )
            return

        if out_port != ofproto.OFPP_FLOOD:
            self._install_icmp_flow(
                datapath,
                priority,
                exact_match,
                exact_flow_id,
                out_port,
                exact_cookie,
                wants_tap,
                strip_now,
                reset_violations=reset_violations,
            )
            if kind == "echo_reply" and wants_tap:
                lru_upsert(
                    self._active_reply_tap_flows,
                    (dpid, ipv4_src, ipv4_dst),
                    (exact_match, exact_flow_id, out_port, priority, exact_cookie),
                    MAX_TAP_VIOLATIONS,
                )
            elif kind == "echo_reply":
                active_reply = self._active_reply_tap_flows.get((dpid, ipv4_src, ipv4_dst))
                if active_reply is not None and active_reply[1] == exact_flow_id:
                    self._active_reply_tap_flows.pop((dpid, ipv4_src, ipv4_dst), None)

        if not is_tap_copy:
            self._send_packet_out(datapath, msg, in_port, [parser.OFPActionOutput(out_port)])

    def _handle_icmp_packet(self, msg, datapath, in_port, eth, ip_pkt, icmp_pkt, is_tap_copy):
        ip_flags = getattr(ip_pkt, "flags", 0) or 0
        ip_offset = getattr(ip_pkt, "offset", 0) or 0
        is_fragment = bool((ip_flags & IPV4_MF_FLAG) or (ip_offset > 0))
        now = time.monotonic()

        if ip_offset > 0:
            self._handle_trailing_fragment(
                msg, datapath, in_port, eth, ip_pkt, is_tap_copy, now
            )
            self._flush_pending_icmp_violations(datapath, now)
            return

        if icmp_pkt is None:
            self._flush_pending_icmp_violations(datapath, now)
            return

        if is_fragment:
            self._handle_frag1_icmp(
                msg, datapath, in_port, eth, ip_pkt, icmp_pkt, is_tap_copy, now
            )
        else:
            self._handle_unfragmented_icmp(
                msg, datapath, in_port, eth, ip_pkt, icmp_pkt, is_tap_copy, now
            )
        self._flush_pending_icmp_violations(datapath, now)

    def _observe_icmp_packet(self, dpid, ip_pkt, icmp_pkt, now):
        """解析 ICMP 载荷并更新有界会话表或同方向吊销状态。"""
        if icmp_pkt.code != ICMP_CODE_ZERO or icmp_pkt.type not in (
            ICMP_ECHO_REPLY,
            ICMP_ECHO_REQUEST,
        ):
            self.icmp_sessions.observe_flow_metadata(
                dpid, ip_pkt.src, ip_pkt.dst, icmp_pkt.type, icmp_pkt.code, now
            )
            if icmp_pkt.type == ICMP_ECHO_REPLY and icmp_pkt.code != ICMP_CODE_ZERO:
                self.icmp_sessions.revoke_direction(
                    dpid, ip_pkt.src, ip_pkt.dst, include_verified_type0=True, now=now
                )
            return ("non_echo", None)

        echo = icmp_pkt.data
        if not isinstance(echo, icmp.echo):
            self.icmp_sessions.observe_flow_metadata(
                dpid, ip_pkt.src, ip_pkt.dst, icmp_pkt.type, icmp_pkt.code, now
            )
            self.icmp_sessions.revoke_direction(
                dpid, ip_pkt.src, ip_pkt.dst, include_verified_type0=True, now=now
            )
            return ("malformed_echo", None)

        observation = EchoPacket(
            dpid=dpid,
            ipv4_src=ip_pkt.src,
            ipv4_dst=ip_pkt.dst,
            identifier=echo.id,
            sequence=echo.seq,
            payload=echo.data or b'',
        )
        if icmp_pkt.type == ICMP_ECHO_REQUEST:
            self.icmp_sessions.observe_request(observation, now)
            return ("echo_request", None)

        disposition = self.icmp_sessions.classify_reply(observation, now)
        return ("echo_reply", disposition)

    def _observe_icmp_echo(self, dpid, ip_pkt, icmp_pkt):
        """保留向后兼容入口，委托至统一 ICMP 观测方法。"""
        return self._observe_icmp_packet(dpid, ip_pkt, icmp_pkt, time.monotonic())

    @set_ev_cls(ofp_event.EventOFPFlowRemoved, MAIN_DISPATCHER)
    def _flow_removed_handler(self, ev):
        msg = ev.msg
        datapath = msg.datapath
        match = _match_to_dict(msg.match)
        flow_id = _match_flow_id(datapath.id, match)
        self.flow_history.pop(flow_id, None)
        self._tap_violation_counts.pop(flow_id, None)
        self._tap_stripped_flows.pop(flow_id, None)
        if match.get('ip_proto') == IP_PROTO_ICMP:
            src = match.get('ipv4_src')
            dst = match.get('ipv4_dst')
            if src and dst:
                active_reply = self._active_reply_tap_flows.get((datapath.id, src, dst))
                if active_reply is not None and active_reply[1] == flow_id:
                    self._active_reply_tap_flows.pop((datapath.id, src, dst), None)
                if 'icmpv4_type' not in match and 'icmpv4_code' not in match:
                    active = self._active_frag_flows.get((datapath.id, src, dst))
                    if active is not None and _match_flow_id(datapath.id, active[0]) == flow_id:
                        self._active_frag_flows.pop((datapath.id, src, dst), None)

    @set_ev_cls(ofp_event.EventOFPStateChange)
    def _state_change_handler(self, ev):
        datapath = ev.datapath
        if ev.state == MAIN_DISPATCHER:
            if datapath.id not in self.datapaths:
                self.logger.info(f"交换机已连接: {datapath.id}")
                self.datapaths[datapath.id] = datapath
        elif ev.state == DEAD_DISPATCHER:
            if datapath.id in self.datapaths:
                self.logger.info(f"交换机已断开: {datapath.id}")
                del self.datapaths[datapath.id]

    def _monitor(self):
        while True:
            now = time.monotonic()
            for dp in list(self.datapaths.values()):
                self._flush_pending_icmp_violations(dp, now)
                self._request_stats(dp)
            hub.sleep(3)

    def _request_stats(self, datapath):
        parser = datapath.ofproto_parser
        req = parser.OFPFlowStatsRequest(datapath)
        datapath.send_msg(req)

    def _is_flow_exempt_from_ai(self, dpid, match, decoded_cookie, now):
        match_dict = _match_to_dict(match)
        if decoded_cookie is None:
            if match_dict.get('ip_proto') == IP_PROTO_ICMP and (
                'icmpv4_type' not in match_dict or 'icmpv4_code' not in match_dict
            ):
                return False
            return not self.icmp_sessions.should_send_flow_to_ai(dpid, match_dict, now)

        cookie_type, cookie_code, is_frag = decoded_cookie
        if is_frag:
            if (cookie_type, cookie_code) != (ICMP_ECHO_REPLY, ICMP_CODE_ZERO):
                return False
            # 分片聚合同方向流保持无 type/code，受 _untyped_revoked 与 untyped_allowed 约束。
            return not self.icmp_sessions.should_send_flow_to_ai(dpid, match_dict, now)
        if 'icmpv4_type' not in match_dict or 'icmpv4_code' not in match_dict:
            check_match = dict(match_dict)
            check_match.setdefault('icmpv4_type', cookie_type)
            check_match.setdefault('icmpv4_code', cookie_code)
            return not self.icmp_sessions.should_send_flow_to_ai(dpid, check_match, now)
        return not self.icmp_sessions.should_send_flow_to_ai(dpid, match_dict, now)

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def _flow_stats_reply_handler(self, ev):
        body = ev.msg.body
        datapath = ev.msg.datapath
        parser = datapath.ofproto_parser
        self._flush_pending_icmp_violations(datapath, time.monotonic())

        for stat in body:
            if stat.priority == FLOW_PRIORITY_TABLE_MISS or stat.priority >= FLOW_PRIORITY_AI_MIN:
                continue

            match = _match_to_dict(stat.match)
            eth_type = match.get('eth_type', 0)
            if eth_type in (ETH_TYPE_ARP, ETH_TYPE_IPV6):
                continue

            packet_count = stat.packet_count
            if packet_count < STATS_MIN_PACKET_COUNT:
                continue

            now = time.monotonic()
            decoded_cookie = decode_icmp_cookie(getattr(stat, 'cookie', 0))
            is_frag = decoded_cookie[2] if decoded_cookie is not None else False

            if self._is_flow_exempt_from_ai(datapath.id, match, decoded_cookie, now):
                continue

            byte_count = stat.byte_count
            duration_sec = stat.duration_sec
            duration_nsec = stat.duration_nsec
            current_time = duration_sec + (duration_nsec / 1e9)
            flow_duration_micro = current_time * 1e6

            flow_id = _match_flow_id(datapath.id, match)

            if flow_id in self.flow_history:
                prev_bytes, prev_pkts, prev_time = self.flow_history[flow_id]
                time_diff = current_time - prev_time

                if packet_count < prev_pkts:
                    flow_byts_s = byte_count / current_time if current_time > 0 else 0
                    flow_pkts_s = packet_count / current_time if current_time > 0 else 0
                elif time_diff > 0:
                    flow_byts_s = (byte_count - prev_bytes) / time_diff
                    flow_pkts_s = (packet_count - prev_pkts) / time_diff
                else:
                    flow_byts_s, flow_pkts_s = 0, 0
            else:
                flow_byts_s = byte_count / current_time if current_time > 0 else 0
                flow_pkts_s = packet_count / current_time if current_time > 0 else 0

            self.flow_history[flow_id] = (byte_count, packet_count, current_time)
            avg_pkt_len = byte_count / packet_count if packet_count > 0 else 0

            feature_dict = {
                'Flow Duration': flow_duration_micro,
                'Tot Fwd Pkts': packet_count,
                'TotLen Fwd Pkts': byte_count,
                'Flow Byts/s': flow_byts_s,
                'Flow Pkts/s': flow_pkts_s,
                'Pkt Len Mean': avg_pkt_len,
            }

            match_dict = dict(match)
            if decoded_cookie is not None:
                match_dict.setdefault('icmpv4_type', decoded_cookie[0])
                match_dict.setdefault('icmpv4_code', decoded_cookie[1])
            if match_dict.get('ip_proto') == IP_PROTO_ICMP and (
                'icmpv4_type' not in match_dict or 'icmpv4_code' not in match_dict
            ):
                match_dict = self.icmp_sessions.match_with_icmp_metadata(
                    datapath.id, match_dict, now
                )

            # 启发式慢速隐蔽攻击 / 僵尸连接防御 (Tier 2)
            if duration_sec > 30 and avg_pkt_len < 60 and 0 < flow_pkts_s < 10:
                if match_dict.get('ip_proto') == IP_PROTO_ICMP:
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
                                narrow_match['ipv4_src'],
                                narrow_match['ipv4_dst'],
                                narrow_match['icmpv4_type'],
                                narrow_match['icmpv4_code'],
                                now,
                            )
                        continue
                else:
                    self.logger.warning(
                        "[启发式防御触发] 检测到慢速隐蔽攻击/僵尸连接! 正在强制清理流表以释放资源..."
                    )
                    ipv4_src = match.get('ipv4_src')
                    if ipv4_src:
                        block_match = parser.OFPMatch(
                            eth_type=ETH_TYPE_IPV4, ipv4_src=ipv4_src
                        )
                        self._send_drop_flow(datapath, block_match)
                        continue

            if self.data_collection_mode:
                hub.spawn(self._save_features_to_csv, feature_dict)

            hub.spawn(self._send_to_ai_engine, datapath.id, feature_dict, match_dict, is_frag)

    # 写入CSV的方法
    def _save_features_to_csv(self, features):
        try:
            with open(self.csv_filepath, mode='a', newline='') as file:
                writer = csv.writer(file)
                writer.writerow([
                    features['Flow Duration'],
                    features['Tot Fwd Pkts'],
                    features['TotLen Fwd Pkts'],
                    features['Flow Byts/s'],
                    features['Flow Pkts/s'],
                    features['Pkt Len Mean'],
                    self.traffic_label,
                ])
        except Exception as e:
            self.logger.error(f"写入CSV失败: {e}")

    def _send_to_ai_engine(self, dpid, features, match, is_frag=False):
        payload = {
            "dpid": dpid,
            "features": features,
            "match": match,
        }
        try:
            response = requests.post(self.ai_engine_url, json=payload, timeout=1.0)
            if getattr(response, "status_code", 200) != 200:
                return
            result = response.json()
        except (requests.exceptions.RequestException, ValueError, TypeError, AttributeError):
            return

        if not isinstance(result, dict) or result.get("prediction") != 1:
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
