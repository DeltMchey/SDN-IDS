"""Bounded BiflowCorrelator and 13-dimensional differential InSDN feature extraction."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Set, Tuple

from sdn_ids.common.constants import (
    DEFAULT_IPV4_HEADER_BYTES,
    DEFAULT_MAX_FLOW_HISTORY_ENTRIES,
    IP_PROTO_TCP,
    IP_PROTO_UDP,
    PROTO_HEADER_BYTES,
    TCP_ACK_FLAG,
    TCP_SYN_FLAG,
)
from sdn_ids.controller.icmp_sessions import coerce_match_mapping, lru_upsert

ROLE_INITIATOR = "INITIATOR"
ROLE_RESPONDER = "RESPONDER"
ROLE_UNTRACKED = "UNTRACKED"


def match_to_dict(match: Any) -> Dict[str, Any]:
    if type(match) is dict:
        return match
    coerced = coerce_match_mapping(match)
    if coerced is None:
        return {}
    return coerced if type(coerced) is dict else dict(coerced)


def match_flow_id(dpid: int, match: Any) -> Tuple[Any, ...]:
    return (dpid, tuple(sorted(match_to_dict(match).items())))


def align_payload_bytes(
    byte_count: int,
    packet_count: int,
    ip_proto: Optional[int],
    enabled: bool = True,
) -> float:
    """Subtract L2+L3+L4 protocol header bytes and clamp to ``>= 0.0``."""
    raw_bytes = max(0, int(byte_count))
    if not enabled:
        return float(raw_bytes)
    pkts = max(0, int(packet_count))
    proto_key = int(ip_proto) if isinstance(ip_proto, int) and not isinstance(ip_proto, bool) else -1
    header_len = PROTO_HEADER_BYTES.get(proto_key, DEFAULT_IPV4_HEADER_BYTES)
    return float(max(0, raw_bytes - pkts * header_len))


@dataclass
class _InitiatorRecord:
    dpid: int
    initiator_key: Tuple[int, str, str, int, int]
    flow_id: Tuple[Any, ...]
    children: Set[Tuple[Any, ...]] = field(default_factory=set)


@dataclass
class _FlowRoleRecord:
    dpid: int
    role: str
    initiator_key: Tuple[int, str, str, int, int]
    parent_flow_id: Optional[Tuple[Any, ...]] = None


class BiflowCorrelator:
    """Bounded LRU control-plane correlator pairing 4-tuple TCP/UDP initiator and responder flows."""

    def __init__(self, max_entries: int = DEFAULT_MAX_FLOW_HISTORY_ENTRIES) -> None:
        if not isinstance(max_entries, int) or isinstance(max_entries, bool) or max_entries <= 0:
            raise ValueError("max_entries must be a positive integer")
        self.max_entries = int(max_entries)
        self._initiators: OrderedDict = OrderedDict()
        self._flow_roles: OrderedDict = OrderedDict()

    def _unlink_initiator_record(self, init_rec: _InitiatorRecord) -> None:
        self._flow_roles.pop(init_rec.flow_id, None)
        for child_fid in list(init_rec.children):
            self._flow_roles.pop(child_fid, None)
        init_rec.children.clear()

    def _evict_role_if_full(self, incoming_flow_id: Tuple[Any, ...]) -> None:
        if incoming_flow_id in self._flow_roles:
            return
        while len(self._flow_roles) >= self.max_entries:
            evicted_fid, evicted_role = self._flow_roles.popitem(last=False)
            if evicted_role.role == ROLE_INITIATOR:
                init_rec = self._initiators.pop(evicted_role.initiator_key, None)
                if init_rec is not None:
                    for child_fid in list(init_rec.children):
                        self._flow_roles.pop(child_fid, None)
                    init_rec.children.clear()
            elif evicted_role.role == ROLE_RESPONDER:
                init_rec = self._initiators.get(evicted_role.initiator_key)
                if init_rec is not None:
                    init_rec.children.discard(evicted_fid)

    def _register_initiator(
        self,
        dpid: int,
        init_key: Tuple[int, str, str, int, int],
        flow_id: Tuple[Any, ...],
    ) -> str:
        existing_init = self._initiators.get(init_key)
        if existing_init is not None:
            if existing_init.flow_id != flow_id:
                self._unlink_initiator_record(existing_init)
                existing_init.flow_id = flow_id
            self._initiators.move_to_end(init_key)
        else:
            if len(self._initiators) >= self.max_entries:
                _, evicted_init = self._initiators.popitem(last=False)
                self._unlink_initiator_record(evicted_init)
            existing_init = _InitiatorRecord(
                dpid=dpid, initiator_key=init_key, flow_id=flow_id
            )
            self._initiators[init_key] = existing_init

        self._evict_role_if_full(flow_id)
        self._flow_roles[flow_id] = _FlowRoleRecord(
            dpid=dpid,
            role=ROLE_INITIATOR,
            initiator_key=init_key,
            parent_flow_id=None,
        )
        self._flow_roles.move_to_end(flow_id)
        return ROLE_INITIATOR

    def _register_responder(
        self,
        dpid: int,
        flow_id: Tuple[Any, ...],
        parent_rec: _InitiatorRecord,
    ) -> str:
        self._initiators.move_to_end(parent_rec.initiator_key)
        parent_rec.children.add(flow_id)
        self._evict_role_if_full(flow_id)
        self._flow_roles[flow_id] = _FlowRoleRecord(
            dpid=dpid,
            role=ROLE_RESPONDER,
            initiator_key=parent_rec.initiator_key,
            parent_flow_id=parent_rec.flow_id,
        )
        self._flow_roles.move_to_end(flow_id)
        return ROLE_RESPONDER

    def _check_existing_role(self, flow_id: Tuple[Any, ...]) -> Optional[str]:
        existing_role = self._flow_roles.get(flow_id)
        if existing_role is None:
            return None
        if existing_role.role == ROLE_INITIATOR:
            self._flow_roles.move_to_end(flow_id)
            if existing_role.initiator_key in self._initiators:
                self._initiators.move_to_end(existing_role.initiator_key)
            return ROLE_INITIATOR
        if self.get_parent_flow_id(flow_id) is not None:
            self._flow_roles.move_to_end(flow_id)
            return ROLE_RESPONDER
        return None

    def observe_packet(
        self,
        dpid: int,
        flow_id: Tuple[Any, ...],
        ipv4_src: str,
        ipv4_dst: str,
        ip_proto: int,
        src_port: Optional[int],
        dst_port: Optional[int],
        tcp_bits: int = 0,
    ) -> str:
        """Classify and link a 4-tuple TCP/UDP flow on ``PacketIn`` without using 5-tuple rules."""
        if (
            not isinstance(ipv4_src, str)
            or not ipv4_src
            or not isinstance(ipv4_dst, str)
            or not ipv4_dst
            or not isinstance(src_port, int)
            or isinstance(src_port, bool)
            or not isinstance(dst_port, int)
            or isinstance(dst_port, bool)
        ):
            return ROLE_UNTRACKED

        fwd_init_key = (dpid, ipv4_src, ipv4_dst, ip_proto, dst_port)
        rev_init_key = (dpid, ipv4_dst, ipv4_src, ip_proto, src_port)

        if ip_proto == IP_PROTO_TCP:
            is_syn_only = bool(tcp_bits & TCP_SYN_FLAG) and not bool(
                tcp_bits & TCP_ACK_FLAG
            )
            if is_syn_only:
                return self._register_initiator(dpid, fwd_init_key, flow_id)
            if bool(tcp_bits & TCP_ACK_FLAG):
                existing = self._check_existing_role(flow_id)
                if existing is not None:
                    return existing
                parent_rec = self._initiators.get(rev_init_key)
                if parent_rec is not None and parent_rec.flow_id != flow_id:
                    return self._register_responder(dpid, flow_id, parent_rec)
            return ROLE_UNTRACKED

        if ip_proto == IP_PROTO_UDP:
            existing = self._check_existing_role(flow_id)
            if existing is not None:
                return existing
            parent_rec = self._initiators.get(rev_init_key)
            if parent_rec is not None and parent_rec.flow_id != flow_id:
                return self._register_responder(dpid, flow_id, parent_rec)
            return self._register_initiator(dpid, fwd_init_key, flow_id)

        return ROLE_UNTRACKED

    def get_parent_flow_id(
        self, flow_id: Tuple[Any, ...]
    ) -> Optional[Tuple[Any, ...]]:
        """Return active parent initiator ``flow_id`` if ``flow_id`` is a linked responder, else ``None``."""
        role_rec = self._flow_roles.get(flow_id)
        if role_rec is None or role_rec.role != ROLE_RESPONDER:
            return None
        parent_rec = self._initiators.get(role_rec.initiator_key)
        if parent_rec is None or parent_rec.flow_id != role_rec.parent_flow_id:
            self._flow_roles.pop(flow_id, None)
            return None
        return role_rec.parent_flow_id

    def is_linked_responder(self, flow_id: Tuple[Any, ...]) -> bool:
        return self.get_parent_flow_id(flow_id) is not None

    def remove_flow(self, flow_id: Tuple[Any, ...]) -> None:
        """Remove flow and Fail-Closed unlink all child responders if it was an initiator."""
        role_rec = self._flow_roles.pop(flow_id, None)
        if role_rec is None:
            return
        if role_rec.role == ROLE_INITIATOR:
            init_rec = self._initiators.pop(role_rec.initiator_key, None)
            if init_rec is not None:
                for child_fid in list(init_rec.children):
                    self._flow_roles.pop(child_fid, None)
                init_rec.children.clear()
        elif role_rec.role == ROLE_RESPONDER:
            init_rec = self._initiators.get(role_rec.initiator_key)
            if init_rec is not None:
                init_rec.children.discard(flow_id)

    def clear_datapath(self, dpid: int) -> int:
        """Remove all initiator and responder role state for disconnected ``dpid``."""
        removed = 0
        stale_inits = [k for k in self._initiators if k[0] == dpid]
        for k in stale_inits:
            self._initiators.pop(k, None)
            removed += 1
        stale_roles = [fid for fid, rec in self._flow_roles.items() if rec.dpid == dpid]
        for fid in stale_roles:
            self._flow_roles.pop(fid, None)
            removed += 1
        return removed


class FlowFeatureExtractor:
    """Maintains bounded per-flow stat history and computes 13-dim InSDN Biflow features."""

    def __init__(
        self,
        max_entries: int = DEFAULT_MAX_FLOW_HISTORY_ENTRIES,
        payload_byte_alignment: bool = True,
    ) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be a positive integer")
        self.max_entries = int(max_entries)
        self.payload_byte_alignment = bool(payload_byte_alignment)
        self.flow_history: OrderedDict = OrderedDict()

    def extract_biflow(
        self,
        dpid: int,
        match: Any,
        fwd_byte_count: int,
        fwd_packet_count: int,
        fwd_duration_sec: int,
        fwd_duration_nsec: int,
        bwd_byte_count: int = 0,
        bwd_packet_count: int = 0,
        bwd_duration_sec: int = 0,
        bwd_duration_nsec: int = 0,
        align_payload: Optional[bool] = None,
        history_key: Optional[Tuple[Any, ...]] = None,
    ) -> Tuple[Tuple[Any, ...], Dict[str, float], int, bool]:
        """Compute 13-dim Biflow features and return ``(flow_id, features, delta_total_pkts, is_first_obs)``."""
        match_dict = match_to_dict(match)
        flow_id = match_flow_id(dpid, match_dict)
        effective_key = flow_id if history_key is None else history_key
        ip_proto = match_dict.get("ip_proto")
        use_align = (
            self.payload_byte_alignment if align_payload is None else bool(align_payload)
        )

        p_fwd = max(0, int(fwd_packet_count))
        p_bwd = max(0, int(bwd_packet_count))
        b_fwd = align_payload_bytes(fwd_byte_count, p_fwd, ip_proto, enabled=use_align)
        b_bwd = align_payload_bytes(bwd_byte_count, p_bwd, ip_proto, enabled=use_align)

        t_fwd = max(0.0, float(fwd_duration_sec) + (float(fwd_duration_nsec) / 1e9))
        t_bwd = max(0.0, float(bwd_duration_sec) + (float(bwd_duration_nsec) / 1e9))
        current_time = max(t_fwd, t_bwd)
        flow_duration_micro = current_time * 1e6

        total_pkts = p_fwd + p_bwd
        total_bytes = b_fwd + b_bwd

        if effective_key in self.flow_history:
            prev_entry = self.flow_history[effective_key]
            if len(prev_entry) == 5:
                prev_b_fwd, prev_p_fwd, prev_b_bwd, prev_p_bwd, prev_time = prev_entry
            else:
                prev_b_fwd, prev_p_fwd, prev_time = prev_entry
                prev_b_bwd, prev_p_bwd = 0.0, 0

            if p_fwd < prev_p_fwd:
                # Forward OpenFlow entry counter reset
                is_first_obs = True
                delta_total_pkts = total_pkts
                if current_time > 0.0:
                    fwd_pkts_s = p_fwd / current_time
                    bwd_pkts_s = p_bwd / current_time
                    flow_pkts_s = total_pkts / current_time
                    flow_byts_s = total_bytes / current_time
                else:
                    fwd_pkts_s = bwd_pkts_s = flow_pkts_s = flow_byts_s = 0.0
            else:
                is_first_obs = False
                delta_p_fwd = p_fwd - int(prev_p_fwd)
                delta_p_bwd = max(0, p_bwd - int(prev_p_bwd))
                delta_b_fwd = max(0.0, b_fwd - float(prev_b_fwd))
                delta_b_bwd = max(0.0, b_bwd - float(prev_b_bwd))
                delta_total_pkts = delta_p_fwd + delta_p_bwd
                time_diff = current_time - float(prev_time)
                if time_diff > 0.0:
                    fwd_pkts_s = delta_p_fwd / time_diff
                    bwd_pkts_s = delta_p_bwd / time_diff
                    flow_pkts_s = delta_total_pkts / time_diff
                    flow_byts_s = (delta_b_fwd + delta_b_bwd) / time_diff
                else:
                    fwd_pkts_s = bwd_pkts_s = flow_pkts_s = flow_byts_s = 0.0
        else:
            is_first_obs = True
            delta_total_pkts = total_pkts
            if current_time > 0.0:
                fwd_pkts_s = p_fwd / current_time
                bwd_pkts_s = p_bwd / current_time
                flow_pkts_s = total_pkts / current_time
                flow_byts_s = total_bytes / current_time
            else:
                fwd_pkts_s = bwd_pkts_s = flow_pkts_s = flow_byts_s = 0.0

        lru_upsert(
            self.flow_history,
            effective_key,
            (b_fwd, p_fwd, b_bwd, p_bwd, current_time),
            self.max_entries,
        )

        pkt_len_mean = (total_bytes / total_pkts) if total_pkts > 0 else 0.0
        fwd_pkt_len_mean = (b_fwd / p_fwd) if p_fwd > 0 else 0.0
        bwd_pkt_len_mean = (b_bwd / p_bwd) if p_bwd > 0 else 0.0
        down_up_ratio = float(int(p_bwd // p_fwd)) if p_fwd > 0 else 0.0

        feature_dict: Dict[str, float] = {
            "Flow Duration": float(flow_duration_micro),
            "Tot Fwd Pkts": float(p_fwd),
            "TotLen Fwd Pkts": float(b_fwd),
            "Flow Byts/s": float(flow_byts_s),
            "Flow Pkts/s": float(flow_pkts_s),
            "Pkt Len Mean": float(pkt_len_mean),
            "Tot Bwd Pkts": float(p_bwd),
            "TotLen Bwd Pkts": float(b_bwd),
            "Fwd Pkt Len Mean": float(fwd_pkt_len_mean),
            "Bwd Pkt Len Mean": float(bwd_pkt_len_mean),
            "Fwd Pkts/s": float(fwd_pkts_s),
            "Bwd Pkts/s": float(bwd_pkts_s),
            "Down/Up Ratio": float(down_up_ratio),
        }
        return flow_id, feature_dict, int(delta_total_pkts), is_first_obs

    def extract(
        self,
        dpid: int,
        match: Any,
        byte_count: int,
        packet_count: int,
        duration_sec: int,
        duration_nsec: int,
    ) -> Tuple[Tuple[Any, ...], Dict[str, float]]:
        """Backward-compatible single-flow extraction wrapper returning ``(flow_id, feature_dict)``."""
        match_dict = match_to_dict(match)
        use_align = self.payload_byte_alignment and ("ip_proto" in match_dict)
        flow_id, feature_dict, _, _ = self.extract_biflow(
            dpid=dpid,
            match=match_dict,
            fwd_byte_count=byte_count,
            fwd_packet_count=packet_count,
            fwd_duration_sec=duration_sec,
            fwd_duration_nsec=duration_nsec,
            align_payload=use_align,
        )
        return flow_id, feature_dict

    def remove_flow(
        self,
        flow_id: Tuple[Any, ...],
        priority: Optional[int] = None,
        only_priority: bool = False,
    ) -> None:
        if only_priority:
            if priority is not None and len(flow_id) >= 2:
                self.flow_history.pop((flow_id[0], int(priority), flow_id[1]), None)
            return
        self.flow_history.pop(flow_id, None)
        if priority is not None and len(flow_id) >= 2:
            self.flow_history.pop((flow_id[0], int(priority), flow_id[1]), None)

    def clear_datapath(self, dpid: int) -> int:
        stale_keys = [flow_id for flow_id in self.flow_history if flow_id[0] == dpid]
        for flow_id in stale_keys:
            self.flow_history.pop(flow_id, None)
        return len(stale_keys)


__all__ = [
    "BiflowCorrelator",
    "FlowFeatureExtractor",
    "ROLE_INITIATOR",
    "ROLE_RESPONDER",
    "ROLE_UNTRACKED",
    "align_payload_bytes",
    "match_flow_id",
    "match_to_dict",
]
