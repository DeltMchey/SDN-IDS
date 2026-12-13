"""ICMP data-plane manager: fragment gating, controller-tap lifecycle, and cookie-backed flows.

Pure Python (no top-level ``ryu`` import); interacts with OpenFlow datapaths
through the owning controller app reference.
"""

from __future__ import annotations

from collections import OrderedDict
import time
from typing import Any, Callable, Optional, Tuple

from sdn_ids.common.constants import (
    CONTROLLER_TAP_MAX_LEN,
    ECHO_BACKLOG_TAP_THRESHOLD,
    ETH_TYPE_IPV4,
    FLOW_IDLE_TIMEOUT_SEC,
    FLOW_PRIORITY_ICMP_NON_ECHO,
    FLOW_PRIORITY_NORMAL,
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
    TAP_VIOLATION_THRESHOLD,
)
from sdn_ids.controller.flow_stats import match_flow_id, match_to_dict
from sdn_ids.controller.icmp_sessions import (
    EchoPacket,
    ReplyDisposition,
    encode_icmp_cookie,
    lru_upsert,
)


def _default_is_echo_data(obj: Any) -> bool:
    return (
        obj is not None
        and hasattr(obj, "id")
        and hasattr(obj, "seq")
        and hasattr(obj, "data")
    )


class ICMPDataPlaneManager:
    """Manages fragmented/unfragmented ICMP flows, tap stripping, and violation flushing."""

    def __init__(
        self,
        app: Any,
        enable_fragment_gating: bool = True,
        flow_idle_timeout_sec: int = FLOW_IDLE_TIMEOUT_SEC,
        is_echo_data: Optional[Callable[[Any], bool]] = None,
    ) -> None:
        self._app = app
        self.enable_fragment_gating = bool(enable_fragment_gating)
        self.flow_idle_timeout_sec = int(flow_idle_timeout_sec)
        self._is_echo_data = _default_is_echo_data if is_echo_data is None else is_echo_data

        self.blocked_frag_icmp: OrderedDict = OrderedDict()
        self.allowed_frag_ids: OrderedDict = OrderedDict()
        self.active_frag_flows: OrderedDict = OrderedDict()
        self.active_reply_tap_flows: OrderedDict = OrderedDict()
        self.tap_violation_counts: OrderedDict = OrderedDict()
        self.tap_stripped_flows: OrderedDict = OrderedDict()

    def clear_datapath(self, dpid: int) -> int:
        """Remove all per-datapath ICMP data-plane caches."""
        removed = 0
        for cache in (
            self.blocked_frag_icmp,
            self.allowed_frag_ids,
            self.active_frag_flows,
            self.active_reply_tap_flows,
            self.tap_violation_counts,
            self.tap_stripped_flows,
        ):
            stale_keys = [key for key in cache if key[0] == dpid]
            for key in stale_keys:
                cache.pop(key, None)
                removed += 1
        return removed

    def cleanup_active_reply_tap_for_delete(
        self, dpid: int, priority: int, match: Any, strict: bool
    ) -> None:
        match_dict = match_to_dict(match)
        if strict:
            flow_id = match_flow_id(dpid, match_dict)
            src = match_dict.get("ipv4_src")
            dst = match_dict.get("ipv4_dst")
            if src and dst:
                active = self.active_reply_tap_flows.get((dpid, src, dst))
                if active is not None and active[1] == flow_id and active[3] == priority:
                    self.active_reply_tap_flows.pop((dpid, src, dst), None)
                return
            stale = [
                key
                for key, active in self.active_reply_tap_flows.items()
                if key[0] == dpid and active[1] == flow_id and active[3] == priority
            ]
            for key in stale:
                self.active_reply_tap_flows.pop(key, None)
            return

        stale = []
        for key, active in self.active_reply_tap_flows.items():
            if key[0] != dpid:
                continue
            active_match = match_to_dict(active[0])
            if all(active_match.get(k) == v for k, v in match_dict.items()):
                stale.append(key)
        for key in stale:
            self.active_reply_tap_flows.pop(key, None)

    def is_frag_tuple_blocked(
        self,
        dpid: int,
        ipv4_src: str,
        ipv4_dst: str,
        icmp_type: int,
        icmp_code: int,
        now: float,
    ) -> bool:
        key = (dpid, ipv4_src, ipv4_dst, icmp_type, icmp_code)
        expires_at = self.blocked_frag_icmp.get(key)
        if expires_at is None:
            return False
        if now >= expires_at:
            self.blocked_frag_icmp.pop(key, None)
            return False
        return True

    def is_frag_direction_blocked(
        self, dpid: int, ipv4_src: str, ipv4_dst: str, now: float
    ) -> bool:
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

    def is_frag_id_allowed(
        self, dpid: int, ipv4_src: str, ipv4_dst: str, ip_id: int, now: float
    ) -> bool:
        key = (dpid, ipv4_src, ipv4_dst, ip_id)
        expires_at = self.allowed_frag_ids.get(key)
        if expires_at is None:
            return False
        if now >= expires_at:
            self.allowed_frag_ids.pop(key, None)
            return False
        return True

    def delete_unfragmented_echo_flows(
        self, datapath: Any, ipv4_src: str, ipv4_dst: str
    ) -> None:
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
            self._app.delete_flow(datapath, FLOW_PRIORITY_NORMAL, clear_match, strict=True)

    def delete_conflicting_exact_flows(
        self,
        datapath: Any,
        ipv4_src: str,
        ipv4_dst: str,
        icmp_type: int,
        icmp_code: int,
    ) -> None:
        self.delete_unfragmented_echo_flows(datapath, ipv4_src, ipv4_dst)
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
            self._app.delete_flow(datapath, FLOW_PRIORITY_NORMAL, exact_match, strict=True)
            self._app.delete_flow(
                datapath, FLOW_PRIORITY_ICMP_NON_ECHO, exact_match, strict=True
            )

    def retire_active_frag_flow(
        self, datapath: Any, dpid: int, ipv4_src: str, ipv4_dst: str
    ) -> None:
        parser = datapath.ofproto_parser
        frag_match = parser.OFPMatch(
            eth_type=ETH_TYPE_IPV4,
            ipv4_src=ipv4_src,
            ipv4_dst=ipv4_dst,
            ip_proto=IP_PROTO_ICMP,
        )
        self._app.delete_flow(datapath, FLOW_PRIORITY_NORMAL, frag_match, strict=True)
        self.active_frag_flows.pop((dpid, ipv4_src, ipv4_dst), None)
        frag_flow_id = match_flow_id(dpid, frag_match)
        self._app.flow_history.pop(frag_flow_id, None)
        self.tap_violation_counts.pop(frag_flow_id, None)
        self.tap_stripped_flows.pop(frag_flow_id, None)

    def block_frag_icmp_flow(
        self,
        dpid: int,
        src: str,
        dst: str,
        icmp_type: int,
        icmp_code: int,
        now: Optional[float] = None,
    ) -> None:
        now = time.monotonic() if now is None else now
        lru_upsert(
            self.blocked_frag_icmp,
            (dpid, src, dst, icmp_type, icmp_code),
            now + FRAG_BLOCK_TTL_SEC,
            MAX_BLOCKED_FRAG_ICMP,
        )
        datapath = self._app.datapaths.get(dpid)
        if datapath is not None:
            self.retire_active_frag_flow(datapath, dpid, src, dst)

    def resolve_out_port(
        self, datapath: Any, in_port: int, eth: Any, is_tap_copy: bool
    ) -> int:
        dpid = datapath.id
        ofproto = datapath.ofproto
        if is_tap_copy:
            return self._app.mac_to_port.get(dpid, {}).get(eth.dst, ofproto.OFPP_FLOOD)
        self._app.mac_to_port.setdefault(dpid, {})
        self._app.mac_to_port[dpid][eth.src] = in_port
        return self._app.mac_to_port[dpid].get(eth.dst, ofproto.OFPP_FLOOD)

    def handle_trailing_fragment(
        self,
        msg: Any,
        datapath: Any,
        in_port: int,
        eth: Any,
        ip_pkt: Any,
        is_tap_copy: bool,
        now: float,
    ) -> None:
        if is_tap_copy:
            return
        dpid = datapath.id
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        ip_id = getattr(ip_pkt, "identification", 0)
        if self.is_frag_direction_blocked(dpid, ip_pkt.src, ip_pkt.dst, now):
            return
        if self.enable_fragment_gating and not self.is_frag_id_allowed(
            dpid, ip_pkt.src, ip_pkt.dst, ip_id, now
        ):
            return
        out_port = self._app.mac_to_port.get(dpid, {}).get(eth.dst, ofproto.OFPP_FLOOD)
        self._app._send_packet_out(
            datapath, msg, in_port, [parser.OFPActionOutput(out_port)]
        )

    def resolve_tap_policy(
        self,
        dpid: int,
        ipv4_src: str,
        ipv4_dst: str,
        flow_id: Tuple[Any, ...],
        kind: str,
        disposition: Optional[ReplyDisposition],
        now: float,
    ) -> Tuple[bool, bool]:
        if kind == "echo_request":
            backlog = self._app.icmp_sessions.active_unanswered_count(
                dpid, ipv4_src, ipv4_dst, now
            )
            strip_now = backlog >= ECHO_BACKLOG_TAP_THRESHOLD
            return (not strip_now, strip_now)
        if kind == "echo_reply":
            if disposition in (
                ReplyDisposition.VERIFIED_RESPONSE,
                ReplyDisposition.PENDING_REORDER,
            ):
                return (True, False)
            violations = self.tap_violation_counts.get(flow_id, 0) + 1
            lru_upsert(self.tap_violation_counts, flow_id, violations, MAX_TAP_VIOLATIONS)
            strip_now = violations >= TAP_VIOLATION_THRESHOLD
            return (not strip_now, strip_now)
        return (False, False)

    def strip_flow_tap_in_place(
        self,
        datapath: Any,
        priority: int,
        flow_match: Any,
        flow_id: Tuple[Any, ...],
        out_port: int,
        cookie: int,
    ) -> None:
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        if out_port == ofproto.OFPP_FLOOD or self.tap_stripped_flows.get(flow_id):
            return
        self._app.modify_flow_actions(
            datapath,
            priority,
            flow_match,
            [parser.OFPActionOutput(out_port)],
            cookie=cookie,
            cookie_mask=0,
        )
        lru_upsert(self.tap_stripped_flows, flow_id, True, MAX_TAP_VIOLATIONS)
        match_dict = match_to_dict(flow_match)
        src = match_dict.get("ipv4_src")
        dst = match_dict.get("ipv4_dst")
        if src and dst:
            active = self.active_reply_tap_flows.get((datapath.id, src, dst))
            if active is not None and active[1] == flow_id:
                self.active_reply_tap_flows.pop((datapath.id, src, dst), None)

    def flush_pending_icmp_violations(
        self, datapath: Any = None, now: Optional[float] = None
    ) -> None:
        now = time.monotonic() if now is None else now
        violations_by_dir = self._app.icmp_sessions.drain_confirmed_violations(now)
        for (dpid, ipv4_src, ipv4_dst), count in violations_by_dir.items():
            if count <= 0:
                continue
            active = self.active_reply_tap_flows.get((dpid, ipv4_src, ipv4_dst))
            if active is None:
                continue
            flow_match, flow_id, out_port, priority, cookie = active
            total = self.tap_violation_counts.get(flow_id, 0) + count
            lru_upsert(self.tap_violation_counts, flow_id, total, MAX_TAP_VIOLATIONS)
            if total >= TAP_VIOLATION_THRESHOLD:
                target_dp = self._app.datapaths.get(dpid)
                if target_dp is None and datapath is not None and datapath.id == dpid:
                    target_dp = datapath
                if target_dp is not None:
                    self.strip_flow_tap_in_place(
                        target_dp, priority, flow_match, flow_id, out_port, cookie
                    )

    def install_icmp_flow(
        self,
        datapath: Any,
        priority: int,
        flow_match: Any,
        flow_id: Tuple[Any, ...],
        out_port: int,
        cookie: int,
        wants_tap: bool,
        strip_now: bool,
        reset_violations: bool = True,
    ) -> None:
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        if wants_tap:
            # 方案 B：CONTROLLER tap 先于 out_port，从源头降低 OVS 多线程 upcall 竞态
            flow_actions = [
                parser.OFPActionOutput(ofproto.OFPP_CONTROLLER, CONTROLLER_TAP_MAX_LEN),
                parser.OFPActionOutput(out_port),
            ]
            self.tap_stripped_flows.pop(flow_id, None)
            if reset_violations:
                self.tap_violation_counts.pop(flow_id, None)
        else:
            flow_actions = [parser.OFPActionOutput(out_port)]
            if strip_now:
                lru_upsert(self.tap_stripped_flows, flow_id, True, MAX_TAP_VIOLATIONS)

        send_flow_rem = getattr(ofproto, "OFPFF_SEND_FLOW_REM", 1)
        get_ipv4_idle = getattr(self._app, "_get_ipv4_idle_timeout", None)
        effective_idle = (
            get_ipv4_idle(datapath.id)
            if callable(get_ipv4_idle)
            else self.flow_idle_timeout_sec
        )
        self._app.add_flow(
            datapath,
            priority,
            flow_match,
            flow_actions,
            idle_timeout=effective_idle,
            cookie=cookie,
            flags=send_flow_rem,
        )

    def handle_frag1_icmp(
        self,
        msg: Any,
        datapath: Any,
        in_port: int,
        eth: Any,
        ip_pkt: Any,
        icmp_pkt: Any,
        is_tap_copy: bool,
        now: float,
    ) -> None:
        dpid = datapath.id
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        ipv4_src = ip_pkt.src
        ipv4_dst = ip_pkt.dst
        ip_id = getattr(ip_pkt, "identification", 0)
        icmp_type = icmp_pkt.type
        icmp_code = icmp_pkt.code

        if self.is_frag_tuple_blocked(dpid, ipv4_src, ipv4_dst, icmp_type, icmp_code, now):
            if is_tap_copy:
                self.delete_conflicting_exact_flows(
                    datapath, ipv4_src, ipv4_dst, icmp_type, icmp_code
                )
                self.retire_active_frag_flow(datapath, dpid, ipv4_src, ipv4_dst)
            return

        # 无论 OFPR_NO_MATCH 还是 OFPR_ACTION，未封禁 Frag 1 都必须登记 allowed_frag_ids
        lru_upsert(
            self.allowed_frag_ids,
            (dpid, ipv4_src, ipv4_dst, ip_id),
            now + FRAG_ID_TTL_SEC,
            MAX_ALLOWED_FRAG_IDS,
        )

        kind, disposition = self.observe_icmp_packet(dpid, ip_pkt, icmp_pkt, now)
        out_port = self.resolve_out_port(datapath, in_port, eth, is_tap_copy)

        frag_match = parser.OFPMatch(
            eth_type=ETH_TYPE_IPV4,
            ipv4_src=ipv4_src,
            ipv4_dst=ipv4_dst,
            ip_proto=IP_PROTO_ICMP,
        )
        frag_cookie = encode_icmp_cookie(icmp_type, icmp_code, is_frag=True)
        frag_flow_id = match_flow_id(dpid, frag_match)
        wants_tap, strip_now = self.resolve_tap_policy(
            dpid, ipv4_src, ipv4_dst, frag_flow_id, kind, disposition, now
        )
        reset_violations = not (
            kind == "echo_reply" and disposition != ReplyDisposition.VERIFIED_RESPONSE
        )

        active_frag = self.active_frag_flows.get((dpid, ipv4_src, ipv4_dst))
        need_install = active_frag is None or not is_tap_copy
        if active_frag is not None and (active_frag[1], active_frag[2]) != (
            icmp_type,
            icmp_code,
        ):
            self._app.icmp_sessions.revoke_direction(
                dpid, ipv4_src, ipv4_dst, include_verified_type0=False, now=now
            )
            need_install = True

        if need_install:
            if out_port != ofproto.OFPP_FLOOD:
                self.delete_conflicting_exact_flows(
                    datapath, ipv4_src, ipv4_dst, icmp_type, icmp_code
                )
                self.install_icmp_flow(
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
                    self.active_frag_flows,
                    (dpid, ipv4_src, ipv4_dst),
                    (frag_match, icmp_type, icmp_code, frag_cookie),
                    MAX_TAP_VIOLATIONS,
                )
                if kind == "echo_reply" and wants_tap:
                    lru_upsert(
                        self.active_reply_tap_flows,
                        (dpid, ipv4_src, ipv4_dst),
                        (
                            frag_match,
                            frag_flow_id,
                            out_port,
                            FLOW_PRIORITY_NORMAL,
                            frag_cookie,
                        ),
                        MAX_TAP_VIOLATIONS,
                    )
                else:
                    active_reply = self.active_reply_tap_flows.get(
                        (dpid, ipv4_src, ipv4_dst)
                    )
                    if active_reply is not None and active_reply[1] == frag_flow_id:
                        self.active_reply_tap_flows.pop((dpid, ipv4_src, ipv4_dst), None)
        elif strip_now:
            self.strip_flow_tap_in_place(
                datapath,
                FLOW_PRIORITY_NORMAL,
                frag_match,
                frag_flow_id,
                out_port,
                active_frag[3],
            )

        if not is_tap_copy:
            self._app._send_packet_out(
                datapath, msg, in_port, [parser.OFPActionOutput(out_port)]
            )

    def handle_unfragmented_icmp(
        self,
        msg: Any,
        datapath: Any,
        in_port: int,
        eth: Any,
        ip_pkt: Any,
        icmp_pkt: Any,
        is_tap_copy: bool,
        now: float,
    ) -> None:
        dpid = datapath.id
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        ipv4_src = ip_pkt.src
        ipv4_dst = ip_pkt.dst
        icmp_type = icmp_pkt.type
        icmp_code = icmp_pkt.code

        kind, disposition = self.observe_icmp_packet(dpid, ip_pkt, icmp_pkt, now)
        out_port = self.resolve_out_port(datapath, in_port, eth, is_tap_copy)

        switched_from_mixed_frag = False
        active_frag = self.active_frag_flows.get((dpid, ipv4_src, ipv4_dst))
        if active_frag is not None:
            frag_match, frag_type, frag_code, frag_cookie = active_frag
            if (icmp_type, icmp_code) == (frag_type, frag_code):
                if is_tap_copy:
                    frag_flow_id = match_flow_id(dpid, frag_match)
                    _, strip_now = self.resolve_tap_policy(
                        dpid, ipv4_src, ipv4_dst, frag_flow_id, kind, disposition, now
                    )
                    if strip_now:
                        self.strip_flow_tap_in_place(
                            datapath,
                            FLOW_PRIORITY_NORMAL,
                            frag_match,
                            frag_flow_id,
                            out_port,
                            frag_cookie,
                        )
                    return
                self.active_frag_flows.pop((dpid, ipv4_src, ipv4_dst), None)
            else:
                # 混流切换：删除混杂分片流、吊销同向无类型豁免并切回精确流
                self._app.icmp_sessions.revoke_direction(
                    dpid, ipv4_src, ipv4_dst, include_verified_type0=False, now=now
                )
                self.retire_active_frag_flow(datapath, dpid, ipv4_src, ipv4_dst)
                switched_from_mixed_frag = True

        priority = (
            FLOW_PRIORITY_ICMP_NON_ECHO if kind == "non_echo" else FLOW_PRIORITY_NORMAL
        )
        exact_match = parser.OFPMatch(
            eth_type=ETH_TYPE_IPV4,
            ipv4_src=ipv4_src,
            ipv4_dst=ipv4_dst,
            ip_proto=IP_PROTO_ICMP,
            icmpv4_type=icmp_type,
            icmpv4_code=icmp_code,
        )
        exact_cookie = encode_icmp_cookie(icmp_type, icmp_code, is_frag=False)
        exact_flow_id = match_flow_id(dpid, exact_match)
        wants_tap, strip_now = self.resolve_tap_policy(
            dpid, ipv4_src, ipv4_dst, exact_flow_id, kind, disposition, now
        )
        reset_violations = not (
            kind == "echo_reply" and disposition != ReplyDisposition.VERIFIED_RESPONSE
        )

        if is_tap_copy and not switched_from_mixed_frag:
            if strip_now:
                self.strip_flow_tap_in_place(
                    datapath, priority, exact_match, exact_flow_id, out_port, exact_cookie
                )
            return

        if out_port != ofproto.OFPP_FLOOD:
            self.install_icmp_flow(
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
                    self.active_reply_tap_flows,
                    (dpid, ipv4_src, ipv4_dst),
                    (exact_match, exact_flow_id, out_port, priority, exact_cookie),
                    MAX_TAP_VIOLATIONS,
                )
            elif kind == "echo_reply":
                active_reply = self.active_reply_tap_flows.get((dpid, ipv4_src, ipv4_dst))
                if active_reply is not None and active_reply[1] == exact_flow_id:
                    self.active_reply_tap_flows.pop((dpid, ipv4_src, ipv4_dst), None)

        if not is_tap_copy:
            self._app._send_packet_out(
                datapath, msg, in_port, [parser.OFPActionOutput(out_port)]
            )

    def handle_icmp_packet(
        self,
        msg: Any,
        datapath: Any,
        in_port: int,
        eth: Any,
        ip_pkt: Any,
        icmp_pkt: Any,
        is_tap_copy: bool,
    ) -> None:
        ip_flags = getattr(ip_pkt, "flags", 0) or 0
        ip_offset = getattr(ip_pkt, "offset", 0) or 0
        is_fragment = bool((ip_flags & IPV4_MF_FLAG) or (ip_offset > 0))
        now = time.monotonic()

        if ip_offset > 0:
            self.handle_trailing_fragment(
                msg, datapath, in_port, eth, ip_pkt, is_tap_copy, now
            )
            self.flush_pending_icmp_violations(datapath, now)
            return

        if icmp_pkt is None:
            self.flush_pending_icmp_violations(datapath, now)
            return

        if is_fragment:
            self.handle_frag1_icmp(
                msg, datapath, in_port, eth, ip_pkt, icmp_pkt, is_tap_copy, now
            )
        else:
            self.handle_unfragmented_icmp(
                msg, datapath, in_port, eth, ip_pkt, icmp_pkt, is_tap_copy, now
            )
        self.flush_pending_icmp_violations(datapath, now)

    def observe_icmp_packet(
        self, dpid: int, ip_pkt: Any, icmp_pkt: Any, now: float
    ) -> Tuple[str, Optional[ReplyDisposition]]:
        """Parse ICMP payload and update bounded session table or direction revocation."""
        if icmp_pkt.code != ICMP_CODE_ZERO or icmp_pkt.type not in (
            ICMP_ECHO_REPLY,
            ICMP_ECHO_REQUEST,
        ):
            self._app.icmp_sessions.observe_flow_metadata(
                dpid, ip_pkt.src, ip_pkt.dst, icmp_pkt.type, icmp_pkt.code, now
            )
            if icmp_pkt.type == ICMP_ECHO_REPLY and icmp_pkt.code != ICMP_CODE_ZERO:
                self._app.icmp_sessions.revoke_direction(
                    dpid, ip_pkt.src, ip_pkt.dst, include_verified_type0=True, now=now
                )
            return ("non_echo", None)

        echo = icmp_pkt.data
        if not self._is_echo_data(echo):
            self._app.icmp_sessions.observe_flow_metadata(
                dpid, ip_pkt.src, ip_pkt.dst, icmp_pkt.type, icmp_pkt.code, now
            )
            self._app.icmp_sessions.revoke_direction(
                dpid, ip_pkt.src, ip_pkt.dst, include_verified_type0=True, now=now
            )
            return ("malformed_echo", None)

        observation = EchoPacket(
            dpid=dpid,
            ipv4_src=ip_pkt.src,
            ipv4_dst=ip_pkt.dst,
            identifier=echo.id,
            sequence=echo.seq,
            payload=echo.data or b"",
        )
        if icmp_pkt.type == ICMP_ECHO_REQUEST:
            self._app.icmp_sessions.observe_request(observation, now)
            return ("echo_request", None)

        disposition = self._app.icmp_sessions.classify_reply(observation, now)
        return ("echo_reply", disposition)

    def is_flow_exempt_from_ai(
        self,
        dpid: int,
        match: Any,
        decoded_cookie: Optional[Tuple[int, int, bool]],
        now: float,
    ) -> bool:
        match_dict = match_to_dict(match)
        if decoded_cookie is None:
            if match_dict.get("ip_proto") == IP_PROTO_ICMP and (
                "icmpv4_type" not in match_dict or "icmpv4_code" not in match_dict
            ):
                return False
            return not self._app.icmp_sessions.should_send_flow_to_ai(dpid, match_dict, now)

        cookie_type, cookie_code, is_frag = decoded_cookie
        if is_frag:
            if (cookie_type, cookie_code) != (ICMP_ECHO_REPLY, ICMP_CODE_ZERO):
                return False
            # 分片聚合同方向流保持无 type/code，受 _untyped_revoked 与 untyped_allowed 约束。
            return not self._app.icmp_sessions.should_send_flow_to_ai(dpid, match_dict, now)
        if "icmpv4_type" not in match_dict or "icmpv4_code" not in match_dict:
            check_match = dict(match_dict)
            check_match.setdefault("icmpv4_type", cookie_type)
            check_match.setdefault("icmpv4_code", cookie_code)
            return not self._app.icmp_sessions.should_send_flow_to_ai(dpid, check_match, now)
        return not self._app.icmp_sessions.should_send_flow_to_ai(dpid, match_dict, now)

    def on_flow_removed(
        self, dpid: int, match_dict: dict, flow_id: Tuple[Any, ...]
    ) -> None:
        self.tap_violation_counts.pop(flow_id, None)
        self.tap_stripped_flows.pop(flow_id, None)
        if match_dict.get("ip_proto") == IP_PROTO_ICMP:
            src = match_dict.get("ipv4_src")
            dst = match_dict.get("ipv4_dst")
            if src and dst:
                active_reply = self.active_reply_tap_flows.get((dpid, src, dst))
                if active_reply is not None and active_reply[1] == flow_id:
                    self.active_reply_tap_flows.pop((dpid, src, dst), None)
                if "icmpv4_type" not in match_dict and "icmpv4_code" not in match_dict:
                    active = self.active_frag_flows.get((dpid, src, dst))
                    if active is not None and match_flow_id(dpid, active[0]) == flow_id:
                        self.active_frag_flows.pop((dpid, src, dst), None)
