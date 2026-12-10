"""Bounded FlowStats history and 6-dimensional differential feature extraction."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, Tuple

from sdn_ids.common.constants import DEFAULT_MAX_FLOW_HISTORY_ENTRIES
from sdn_ids.controller.icmp_sessions import coerce_match_mapping, lru_upsert


def match_to_dict(match: Any) -> Dict[str, Any]:
    if type(match) is dict:
        return match
    coerced = coerce_match_mapping(match)
    if coerced is None:
        return {}
    return coerced if type(coerced) is dict else dict(coerced)


def match_flow_id(dpid: int, match: Any) -> Tuple[Any, ...]:
    return (dpid, tuple(sorted(match_to_dict(match).items())))


class FlowFeatureExtractor:
    """Maintains bounded per-flow stat history and computes 6-dim CIC-IDS features."""

    def __init__(self, max_entries: int = DEFAULT_MAX_FLOW_HISTORY_ENTRIES) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be a positive integer")
        self.max_entries = int(max_entries)
        self.flow_history: OrderedDict = OrderedDict()

    def extract(
        self,
        dpid: int,
        match: Any,
        byte_count: int,
        packet_count: int,
        duration_sec: int,
        duration_nsec: int,
    ) -> Tuple[Tuple[Any, ...], Dict[str, float]]:
        """Update bounded history and return ``(flow_id, feature_dict)``."""
        current_time = duration_sec + (duration_nsec / 1e9)
        flow_duration_micro = current_time * 1e6
        flow_id = match_flow_id(dpid, match)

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

        lru_upsert(
            self.flow_history,
            flow_id,
            (byte_count, packet_count, current_time),
            self.max_entries,
        )
        avg_pkt_len = byte_count / packet_count if packet_count > 0 else 0

        feature_dict: Dict[str, float] = {
            "Flow Duration": flow_duration_micro,
            "Tot Fwd Pkts": packet_count,
            "TotLen Fwd Pkts": byte_count,
            "Flow Byts/s": flow_byts_s,
            "Flow Pkts/s": flow_pkts_s,
            "Pkt Len Mean": avg_pkt_len,
        }
        return flow_id, feature_dict

    def remove_flow(self, flow_id: Tuple[Any, ...]) -> None:
        self.flow_history.pop(flow_id, None)

    def clear_datapath(self, dpid: int) -> int:
        stale_keys = [flow_id for flow_id in self.flow_history if flow_id[0] == dpid]
        for flow_id in stale_keys:
            self.flow_history.pop(flow_id, None)
        return len(stale_keys)
