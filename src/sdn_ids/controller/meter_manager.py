"""OpenFlow 1.3 graded suspect debounce, Meter ID pool, and fault-tolerant fallback manager."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import logging
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from sdn_ids.common.constants import (
    DROP_HARD_TIMEOUT_SEC,
    FLOW_PRIORITY_AI_MIN,
    FLOW_PRIORITY_METER,
)
from sdn_ids.common.lru import lru_upsert

CAP_UNKNOWN = "unknown"
CAP_SUPPORTED = "supported"
CAP_UNSUPPORTED = "unsupported"

OFPMC_ADD = 0
OFPMC_MODIFY = 1
OFPMC_DELETE = 2
OFPMF_KBPS = 1
OFPMF_BURST = 4
OFPMBT_DROP = 1
OFPM_ALL = 0xFFFFFFFF

OFPET_BAD_INSTRUCTION = 3
OFPET_METER_MOD_FAILED = 12
OFPMMFC_OUT_OF_METERS = 10

DEFAULT_STREAK_LRU_MAX = 4096
DEFAULT_STREAK_TTL_SEC = 30.0
DEFAULT_XID_LRU_MAX = 1024

_DEFAULT_LOGGER = logging.getLogger("sdn_ids.controller.meter_manager")


def _log_structured(logger: Any, level: str, message: str, **extra: Any) -> None:
    log_fn = getattr(logger, level, None)
    if not callable(log_fn):
        return
    try:
        log_fn(message, extra=extra)
    except TypeError:
        log_fn(message)


def _canonical_flow_key(dpid: int, narrow_match: Mapping[str, Any]) -> Tuple[Any, ...]:
    return (int(dpid), tuple(sorted(narrow_match.items())))


def extract_meter_id_from_error_data(raw_data: Any) -> Optional[int]:
    """Parse 32-bit big-endian ``meter_id`` at offset ``[12:16]`` from an ``ofp_meter_mod`` payload."""
    if not isinstance(raw_data, (bytes, bytearray)) or len(raw_data) < 16:
        return None
    meter_id = int.from_bytes(raw_data[12:16], byteorder="big")
    return meter_id if meter_id > 0 else None


@dataclass
class StreakEntry:
    suspect_streak: int
    malicious_streak: int
    last_seen: float


@dataclass
class MeterLease:
    dpid: int
    meter_id: int
    flow_key: Tuple[Any, ...]
    narrow_match: Dict[str, Any]
    out_port: int
    expires_at: float
    xid: Optional[int] = None


@dataclass(frozen=True)
class DispositionPlan:
    """Action plan produced by :class:`DispositionAndMeterManager` for the controller datapath."""

    action: str
    narrow_match: Optional[Dict[str, Any]] = None
    priority: int = 0
    hard_timeout: int = 0
    meter_id: Optional[int] = None
    out_port: Optional[int] = None
    is_refresh: bool = False
    recycle_meter_id: Optional[int] = None
    delete_meter_flow: bool = False
    streak: int = 0
    fallback_reason: Optional[str] = None


@dataclass(frozen=True)
class ErrorRemediation:
    """Remediation actions after an asynchronous ``OFPET_METER_MOD_FAILED`` / ``OFPET_BAD_INSTRUCTION``."""

    dpid: int
    recycled_meter_ids: List[int] = field(default_factory=list)
    deleted_meter_matches: List[Dict[str, Any]] = field(default_factory=list)
    fallback_drop_matches: List[Dict[str, Any]] = field(default_factory=list)
    fallback_hard_timeout: int = 30
    latched_unsupported: bool = False
    reason: str = ""


class DispositionAndMeterManager:
    """Manages suspect streak debounce, per-switch OpenFlow Meter pools, and capability fallback."""

    def __init__(
        self,
        suspect_confirm_polls: int = 2,
        escalate_to_drop_polls: int = 4,
        block_confirm_polls: int = 1,
        meter_enabled: bool = True,
        meter_rate_kbps: int = 512,
        meter_burst_kb: int = 128,
        meter_hard_timeout_sec: int = 30,
        drop_hard_timeout_sec: int = DROP_HARD_TIMEOUT_SEC,
        max_meters_per_switch: int = 256,
        meter_fallback_action: str = "narrow_drop",
        max_streak_entries: int = DEFAULT_STREAK_LRU_MAX,
        streak_ttl_sec: float = DEFAULT_STREAK_TTL_SEC,
        on_fallback: Optional[Callable[[int, str, str], None]] = None,
        clock_fn: Optional[Callable[[], float]] = None,
        logger: Optional[Any] = None,
    ) -> None:
        if suspect_confirm_polls <= 0:
            raise ValueError("suspect_confirm_polls must be >= 1")
        if escalate_to_drop_polls <= suspect_confirm_polls:
            raise ValueError("escalate_to_drop_polls must be > suspect_confirm_polls")
        if block_confirm_polls <= 0:
            raise ValueError("block_confirm_polls must be >= 1")
        if meter_rate_kbps <= 0:
            raise ValueError("meter_rate_kbps must be >= 1")
        if meter_burst_kb < 0:
            raise ValueError("meter_burst_kb must be >= 0")
        if meter_hard_timeout_sec <= 0 or drop_hard_timeout_sec <= 0:
            raise ValueError("hard_timeout values must be >= 1")
        if max_meters_per_switch <= 0:
            raise ValueError("max_meters_per_switch must be >= 1")
        if meter_fallback_action not in ("narrow_drop", "skip_meter"):
            raise ValueError(
                f"meter_fallback_action must be 'narrow_drop' or 'skip_meter', got {meter_fallback_action!r}"
            )

        self.suspect_confirm_polls = int(suspect_confirm_polls)
        self.escalate_to_drop_polls = int(escalate_to_drop_polls)
        self.block_confirm_polls = int(block_confirm_polls)
        self.meter_enabled = bool(meter_enabled)
        self.meter_rate_kbps = int(meter_rate_kbps)
        self.meter_burst_kb = int(meter_burst_kb)
        self.meter_hard_timeout_sec = int(meter_hard_timeout_sec)
        self.drop_hard_timeout_sec = int(drop_hard_timeout_sec)
        self.max_meters_per_switch = int(max_meters_per_switch)
        self.meter_fallback_action = meter_fallback_action
        self.max_streak_entries = int(max_streak_entries)
        self.streak_ttl_sec = float(streak_ttl_sec)
        self._on_fallback = on_fallback
        self._clock_fn = time.monotonic if clock_fn is None else clock_fn
        self._logger = _DEFAULT_LOGGER if logger is None else logger

        self.switch_meter_capability: Dict[int, str] = {}
        self._streaks: OrderedDict = OrderedDict()
        self._leases_by_flow: Dict[Tuple[Any, ...], MeterLease] = {}
        self._leases_by_id: Dict[Tuple[int, int], MeterLease] = {}
        self._leases_by_xid: OrderedDict = OrderedDict()

    def active_meter_count(self, dpid: int) -> int:
        return sum(1 for (d, _) in self._leases_by_id if d == dpid)

    def _release_lease(self, lease: MeterLease) -> int:
        self._leases_by_flow.pop(lease.flow_key, None)
        self._leases_by_id.pop((lease.dpid, lease.meter_id), None)
        if lease.xid is not None:
            self._leases_by_xid.pop((lease.dpid, lease.xid), None)
        return lease.meter_id

    def _allocate_meter_id(self, dpid: int) -> Optional[int]:
        for candidate in range(1, self.max_meters_per_switch + 1):
            if (dpid, candidate) not in self._leases_by_id:
                return candidate
        return None

    def _record_fallback(self, dpid: int, reason: str) -> None:
        if callable(self._on_fallback):
            self._on_fallback(int(dpid), reason, self.meter_fallback_action)

    def _build_fallback_plan(
        self,
        dpid: int,
        narrow_match: Dict[str, Any],
        reason: str,
        streak: int,
    ) -> DispositionPlan:
        self._record_fallback(dpid, reason)
        if self.meter_fallback_action == "narrow_drop":
            return DispositionPlan(
                action="fallback_drop",
                narrow_match=dict(narrow_match),
                priority=FLOW_PRIORITY_AI_MIN,
                hard_timeout=self.meter_hard_timeout_sec,
                streak=streak,
                fallback_reason=reason,
            )
        return DispositionPlan(
            action="fallback_skip",
            narrow_match=dict(narrow_match),
            streak=streak,
            fallback_reason=reason,
        )

    def on_switch_features(self, datapath: Any) -> None:
        """Clear stale switch meters on handshake and send ``OFPMeterFeaturesStatsRequest``."""
        dpid = int(datapath.id)
        self.clear_datapath(dpid)
        self.switch_meter_capability[dpid] = (
            CAP_UNKNOWN if self.meter_enabled else CAP_UNSUPPORTED
        )
        if not self.meter_enabled:
            return

        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        meter_mod_cls = getattr(parser, "OFPMeterMod", None)
        if callable(meter_mod_cls):
            del_cmd = getattr(ofproto, "OFPMC_DELETE", OFPMC_DELETE)
            meter_all = getattr(ofproto, "OFPM_ALL", OFPM_ALL)
            datapath.send_msg(
                meter_mod_cls(
                    datapath=datapath,
                    command=del_cmd,
                    flags=0,
                    meter_id=meter_all,
                    bands=[],
                )
            )
        feat_req_cls = getattr(parser, "OFPMeterFeaturesStatsRequest", None)
        if callable(feat_req_cls):
            datapath.send_msg(feat_req_cls(datapath, 0))

    def on_meter_features_reply(self, dpid: int, body: Any) -> str:
        """Update switch meter capability from ``EventOFPMeterFeaturesStatsReply``."""
        entries = body if isinstance(body, (list, tuple)) else [body]
        max_meter = 0
        for item in entries:
            val = getattr(item, "max_meter", 0)
            if isinstance(val, int) and val > max_meter:
                max_meter = val

        if max_meter > 0:
            self.switch_meter_capability[dpid] = CAP_SUPPORTED
            return CAP_SUPPORTED

        self.switch_meter_capability[dpid] = CAP_UNSUPPORTED
        _log_structured(
            self._logger,
            "warning",
            f"Switch dpid={dpid} reported max_meter=0; latching CAP_UNSUPPORTED",
            event="ovs_meter_unsupported_downgrade",
            dpid=dpid,
            reason="max_meter_zero",
            fallback_action=self.meter_fallback_action,
        )
        return CAP_UNSUPPORTED

    def record_meter_mod_xid(
        self, dpid: int, meter_id: int, xid: Optional[int]
    ) -> None:
        """Associate an outgoing ``OFPMeterMod`` ``xid`` with its ``MeterLease`` for error recovery."""
        if not isinstance(xid, int) or isinstance(xid, bool):
            return
        lease = self._leases_by_id.get((int(dpid), int(meter_id)))
        if lease is None:
            return
        lease.xid = xid
        lru_upsert(
            self._leases_by_xid,
            (int(dpid), xid),
            (int(dpid), int(meter_id)),
            DEFAULT_XID_LRU_MAX,
        )

    def evaluate_and_plan(
        self,
        dpid: int,
        validated_narrow_match: Mapping[str, Any],
        decision_band: str,
        recommended_action: str,
        out_port: Optional[int] = None,
        now: Optional[float] = None,
    ) -> DispositionPlan:
        """Update flow streak state and return the graded OpenFlow mitigation plan."""
        ts = self._clock_fn() if now is None else float(now)
        narrow = dict(validated_narrow_match)
        flow_key = _canonical_flow_key(dpid, narrow)

        if decision_band == "benign" or recommended_action == "allow":
            self._streaks.pop(flow_key, None)
            return DispositionPlan(action="allow", narrow_match=narrow)

        existing_streak = self._streaks.get(flow_key)
        if existing_streak is not None and (ts - existing_streak.last_seen) > self.streak_ttl_sec:
            self._streaks.pop(flow_key, None)
            existing_streak = None

        if decision_band == "malicious" or recommended_action == "drop":
            mal_streak = (0 if existing_streak is None else existing_streak.malicious_streak) + 1
            if mal_streak < self.block_confirm_polls:
                lru_upsert(
                    self._streaks,
                    flow_key,
                    StreakEntry(
                        suspect_streak=0 if existing_streak is None else existing_streak.suspect_streak,
                        malicious_streak=mal_streak,
                        last_seen=ts,
                    ),
                    self.max_streak_entries,
                )
                return DispositionPlan(
                    action="malicious_hold", narrow_match=narrow, streak=mal_streak
                )

            self._streaks.pop(flow_key, None)
            active_lease = self._leases_by_flow.get(flow_key)
            recycled_id = (
                self._release_lease(active_lease) if active_lease is not None else None
            )
            return DispositionPlan(
                action="drop",
                narrow_match=narrow,
                priority=FLOW_PRIORITY_AI_MIN,
                hard_timeout=self.drop_hard_timeout_sec,
                recycle_meter_id=recycled_id,
                delete_meter_flow=(recycled_id is not None),
                streak=mal_streak,
            )

        # Suspect / rate_limit band
        sus_streak = (0 if existing_streak is None else existing_streak.suspect_streak) + 1
        lru_upsert(
            self._streaks,
            flow_key,
            StreakEntry(suspect_streak=sus_streak, malicious_streak=0, last_seen=ts),
            self.max_streak_entries,
        )

        if sus_streak < self.suspect_confirm_polls:
            return DispositionPlan(
                action="suspect_hold", narrow_match=narrow, streak=sus_streak
            )

        if sus_streak >= self.escalate_to_drop_polls:
            self._streaks.pop(flow_key, None)
            active_lease = self._leases_by_flow.get(flow_key)
            recycled_id = (
                self._release_lease(active_lease) if active_lease is not None else None
            )
            return DispositionPlan(
                action="meter_escalated_drop",
                narrow_match=narrow,
                priority=FLOW_PRIORITY_AI_MIN,
                hard_timeout=self.drop_hard_timeout_sec,
                recycle_meter_id=recycled_id,
                delete_meter_flow=(recycled_id is not None),
                streak=sus_streak,
            )

        # Confirmed suspect streak in [suspect_confirm_polls, escalate_to_drop_polls - 1]
        if not self.meter_enabled:
            return self._build_fallback_plan(dpid, narrow, "meter_disabled", sus_streak)
        if self.switch_meter_capability.get(dpid) == CAP_UNSUPPORTED:
            return self._build_fallback_plan(dpid, narrow, "cap_unsupported", sus_streak)
        if not isinstance(out_port, int) or isinstance(out_port, bool):
            return self._build_fallback_plan(dpid, narrow, "missing_out_port", sus_streak)

        active_lease = self._leases_by_flow.get(flow_key)
        if active_lease is not None:
            active_lease.out_port = out_port
            active_lease.expires_at = ts + self.meter_hard_timeout_sec
            return DispositionPlan(
                action="meter",
                narrow_match=narrow,
                priority=FLOW_PRIORITY_METER,
                hard_timeout=self.meter_hard_timeout_sec,
                meter_id=active_lease.meter_id,
                out_port=out_port,
                is_refresh=True,
                streak=sus_streak,
            )

        meter_id = self._allocate_meter_id(dpid)
        if meter_id is None:
            return self._build_fallback_plan(dpid, narrow, "pool_exhausted", sus_streak)

        lease = MeterLease(
            dpid=int(dpid),
            meter_id=meter_id,
            flow_key=flow_key,
            narrow_match=narrow,
            out_port=out_port,
            expires_at=ts + self.meter_hard_timeout_sec,
        )
        self._leases_by_flow[flow_key] = lease
        self._leases_by_id[(int(dpid), meter_id)] = lease
        return DispositionPlan(
            action="meter",
            narrow_match=narrow,
            priority=FLOW_PRIORITY_METER,
            hard_timeout=self.meter_hard_timeout_sec,
            meter_id=meter_id,
            out_port=out_port,
            is_refresh=False,
            streak=sus_streak,
        )

    def on_openflow_error(
        self, dpid: int, msg: Any, ofproto: Any
    ) -> Optional[ErrorRemediation]:
        """Handle ``OFPET_METER_MOD_FAILED`` / ``OFPET_BAD_INSTRUCTION`` with lease recycling and fallback."""
        err_type = getattr(msg, "type", None)
        err_code = getattr(msg, "code", None)
        meter_failed_type = getattr(
            ofproto, "OFPET_METER_MOD_FAILED", OFPET_METER_MOD_FAILED
        )
        bad_inst_type = getattr(
            ofproto, "OFPET_BAD_INSTRUCTION", OFPET_BAD_INSTRUCTION
        )
        out_of_meters_code = getattr(
            ofproto, "OFPMMFC_OUT_OF_METERS", OFPMMFC_OUT_OF_METERS
        )

        if err_type not in (meter_failed_type, bad_inst_type):
            return None

        target_lease: Optional[MeterLease] = None
        msg_xid = getattr(msg, "xid", None)
        if isinstance(msg_xid, int) and not isinstance(msg_xid, bool):
            lease_key = self._leases_by_xid.pop((int(dpid), msg_xid), None)
            if lease_key is not None:
                target_lease = self._leases_by_id.get(lease_key)

        if target_lease is None:
            parsed_mid = extract_meter_id_from_error_data(getattr(msg, "data", None))
            if parsed_mid is not None:
                target_lease = self._leases_by_id.get((int(dpid), parsed_mid))

        is_out_of_meters = (
            err_type == meter_failed_type and err_code == out_of_meters_code
        )
        recycled_ids: List[int] = []
        deleted_matches: List[Dict[str, Any]] = []
        fallback_drops: List[Dict[str, Any]] = []

        if is_out_of_meters:
            reason = "out_of_meters"
            if target_lease is not None:
                recycled_ids.append(self._release_lease(target_lease))
                deleted_matches.append(dict(target_lease.narrow_match))
                self._record_fallback(dpid, reason)
                if self.meter_fallback_action == "narrow_drop":
                    fallback_drops.append(dict(target_lease.narrow_match))
            return ErrorRemediation(
                dpid=int(dpid),
                recycled_meter_ids=recycled_ids,
                deleted_meter_matches=deleted_matches,
                fallback_drop_matches=fallback_drops,
                fallback_hard_timeout=self.meter_hard_timeout_sec,
                latched_unsupported=False,
                reason=reason,
            )

        # Datapath does not support OpenFlow meters -> latch CAP_UNSUPPORTED for dpid
        was_already_unsupported = (
            self.switch_meter_capability.get(int(dpid)) == CAP_UNSUPPORTED
        )
        self.switch_meter_capability[int(dpid)] = CAP_UNSUPPORTED
        reason = "ovs_meter_unsupported"
        if not was_already_unsupported:
            _log_structured(
                self._logger,
                "warning",
                (
                    f"Switch dpid={dpid} rejected OpenFlow meter (type={err_type}, code={err_code}); "
                    f"latching CAP_UNSUPPORTED with fallback={self.meter_fallback_action}"
                ),
                event="ovs_meter_unsupported_downgrade",
                dpid=int(dpid),
                err_type=err_type,
                err_code=err_code,
                fallback_action=self.meter_fallback_action,
            )

        affected_leases = [
            lease
            for (d, _), lease in sorted(self._leases_by_id.items())
            if d == int(dpid)
        ]
        if target_lease is not None and target_lease not in affected_leases:
            affected_leases.insert(0, target_lease)

        for lease in affected_leases:
            recycled_ids.append(self._release_lease(lease))
            deleted_matches.append(dict(lease.narrow_match))
            self._record_fallback(dpid, reason)
            if self.meter_fallback_action == "narrow_drop":
                fallback_drops.append(dict(lease.narrow_match))

        return ErrorRemediation(
            dpid=int(dpid),
            recycled_meter_ids=recycled_ids,
            deleted_meter_matches=deleted_matches,
            fallback_drop_matches=fallback_drops,
            fallback_hard_timeout=self.meter_hard_timeout_sec,
            latched_unsupported=True,
            reason=reason,
        )

    def on_flow_removed(
        self, dpid: int, priority: Optional[int], match_dict: Mapping[str, Any]
    ) -> Optional[int]:
        """Recycle Meter ID when a ``priority=30000`` metered flow expires or is removed."""
        if priority != FLOW_PRIORITY_METER:
            return None
        flow_key = _canonical_flow_key(dpid, match_dict)
        lease = self._leases_by_flow.get(flow_key)
        if lease is None:
            return None
        return self._release_lease(lease)

    def expire_leases(self, now: Optional[float] = None) -> List[Tuple[int, int]]:
        """Sweep expired ``MeterLease`` entries by TTL and return ``[(dpid, meter_id), ...]``."""
        ts = self._clock_fn() if now is None else float(now)
        expired = [
            lease
            for lease in list(self._leases_by_id.values())
            if ts >= lease.expires_at
        ]
        recycled: List[Tuple[int, int]] = []
        for lease in expired:
            mid = self._release_lease(lease)
            recycled.append((lease.dpid, mid))
        return recycled

    def clear_datapath(self, dpid: Optional[int]) -> int:
        """Purge all capability, streak, xid, and meter lease state for disconnected ``dpid``."""
        if dpid is None:
            return 0
        removed = 0
        self.switch_meter_capability.pop(int(dpid), None)

        stale_leases = [
            lease
            for (d, _), lease in list(self._leases_by_id.items())
            if d == int(dpid)
        ]
        for lease in stale_leases:
            self._release_lease(lease)
            removed += 1

        stale_xids = [k for k in self._leases_by_xid if k[0] == int(dpid)]
        for k in stale_xids:
            self._leases_by_xid.pop(k, None)

        stale_streaks = [k for k in self._streaks if k[0] == int(dpid)]
        for k in stale_streaks:
            self._streaks.pop(k, None)
            removed += 1

        return removed


__all__ = [
    "CAP_SUPPORTED",
    "CAP_UNKNOWN",
    "CAP_UNSUPPORTED",
    "DispositionAndMeterManager",
    "DispositionPlan",
    "ErrorRemediation",
    "MeterLease",
    "OFPET_BAD_INSTRUCTION",
    "OFPET_METER_MOD_FAILED",
    "OFPMBT_DROP",
    "OFPMC_ADD",
    "OFPMC_DELETE",
    "OFPMC_MODIFY",
    "OFPMF_BURST",
    "OFPMF_KBPS",
    "OFPMMFC_OUT_OF_METERS",
    "OFPM_ALL",
    "StreakEntry",
    "extract_meter_id_from_error_data",
]
