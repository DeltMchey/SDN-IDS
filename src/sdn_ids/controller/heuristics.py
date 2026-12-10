"""Bounded Tier 1 scan/sweep and Tier 2 slow-stealth heuristic defense."""

from __future__ import annotations

from collections import OrderedDict
import time
from typing import Optional

from sdn_ids.common.constants import (
    DEFAULT_MAX_SCAN_TRACKER_ENTRIES,
    SCAN_PORT_THRESHOLD,
    SCAN_WINDOW_SEC,
    SWEEP_DST_IP_THRESHOLD,
    TIER2_SLOW_AVG_PKT_LEN,
    TIER2_SLOW_DURATION_SEC,
    TIER2_SLOW_MAX_PKTS_PER_SEC,
)
from sdn_ids.controller.icmp_sessions import lru_upsert


class HeuristicDefense:
    """Ryu-independent Tier 1 (bounded LRU+TTL) and Tier 2 heuristic rules."""

    def __init__(
        self,
        scan_window_sec: float = SCAN_WINDOW_SEC,
        sweep_dst_ip_threshold: int = SWEEP_DST_IP_THRESHOLD,
        scan_port_threshold: int = SCAN_PORT_THRESHOLD,
        max_tracker_entries: int = DEFAULT_MAX_SCAN_TRACKER_ENTRIES,
        tier2_slow_duration_sec: float = TIER2_SLOW_DURATION_SEC,
        tier2_slow_avg_pkt_len: float = TIER2_SLOW_AVG_PKT_LEN,
        tier2_slow_max_pkts_per_sec: float = TIER2_SLOW_MAX_PKTS_PER_SEC,
    ) -> None:
        if max_tracker_entries <= 0:
            raise ValueError("max_tracker_entries must be positive")
        if scan_window_sec <= 0:
            raise ValueError("scan_window_sec must be positive")

        self.scan_window_sec = float(scan_window_sec)
        self.sweep_dst_ip_threshold = int(sweep_dst_ip_threshold)
        self.scan_port_threshold = int(scan_port_threshold)
        self.max_tracker_entries = int(max_tracker_entries)
        self.tier2_slow_duration_sec = float(tier2_slow_duration_sec)
        self.tier2_slow_avg_pkt_len = float(tier2_slow_avg_pkt_len)
        self.tier2_slow_max_pkts_per_sec = float(tier2_slow_max_pkts_per_sec)

        self.scan_tracker: OrderedDict = OrderedDict()
        self.sweep_tracker: OrderedDict = OrderedDict()

    def _prune_expired(self, tracker: OrderedDict, now: float) -> None:
        expired = [
            src
            for src, entry in tracker.items()
            if (now - entry["last_time"]) > self.scan_window_sec
        ]
        for src in expired:
            tracker.pop(src, None)

    def record_scan_packet(
        self,
        ipv4_src: str,
        ipv4_dst: Optional[str],
        dst_port: Optional[int],
        now: Optional[float] = None,
    ) -> bool:
        """Update bounded Tier 1 trackers and return True when a drop rule should trigger."""
        current_time = time.time() if now is None else now

        # Sweep tracker (horizontal IP scan)
        sweep_entry = self.sweep_tracker.get(ipv4_src)
        if sweep_entry is None or (current_time - sweep_entry["last_time"]) > self.scan_window_sec:
            self._prune_expired(self.sweep_tracker, current_time)
            sweep_entry = {"dst_ips": set(), "last_time": current_time}
        if ipv4_dst:
            sweep_entry["dst_ips"].add(ipv4_dst)
            sweep_entry["last_time"] = current_time
        lru_upsert(self.sweep_tracker, ipv4_src, sweep_entry, self.max_tracker_entries)

        # Port scan tracker (vertical port scan)
        scan_entry = self.scan_tracker.get(ipv4_src)
        if scan_entry is None or (current_time - scan_entry["last_time"]) > self.scan_window_sec:
            self._prune_expired(self.scan_tracker, current_time)
            scan_entry = {"ports": set(), "last_time": current_time}
        if dst_port:
            scan_entry["ports"].add(dst_port)
            scan_entry["last_time"] = current_time
        lru_upsert(self.scan_tracker, ipv4_src, scan_entry, self.max_tracker_entries)

        if (
            len(sweep_entry["dst_ips"]) > self.sweep_dst_ip_threshold
            or len(scan_entry["ports"]) > self.scan_port_threshold
        ):
            self.sweep_tracker.pop(ipv4_src, None)
            self.scan_tracker.pop(ipv4_src, None)
            return True
        return False

    def is_slow_stealth_flow(
        self, duration_sec: float, avg_pkt_len: float, flow_pkts_s: float
    ) -> bool:
        """Evaluate Tier 2 slow/stealth flow heuristic."""
        return (
            duration_sec > self.tier2_slow_duration_sec
            and avg_pkt_len < self.tier2_slow_avg_pkt_len
            and 0 < flow_pkts_s < self.tier2_slow_max_pkts_per_sec
        )
