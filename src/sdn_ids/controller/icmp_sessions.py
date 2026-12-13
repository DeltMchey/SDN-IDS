"""Ryu-independent ICMP Echo session correlation and drop-match policy.

The classification functions in this module are pure: they do not read clocks,
mutate sessions, or depend on OpenFlow objects.  ``ICMPSessionTable`` only adds
bounded storage and explicit clock injection around those decisions.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
import hashlib
import math
import time
from typing import Any, Dict, Mapping, Optional, Tuple

from sdn_ids.common.constants import (
    DEFAULT_MAX_PENDING_REPLIES,
    DEFAULT_MAX_PENDING_REPLIES_PER_DIRECTION,
    DEFAULT_MAX_SESSIONS_PER_REQUESTER,
    DEFAULT_REORDER_WINDOW_SEC,
    ETH_TYPE_IPV4,
    ICMP_CODE_ZERO,
    ICMP_COOKIE_FRAG_BIT,
    ICMP_COOKIE_MAGIC,
    ICMP_COOKIE_VALID_BIT,
    ICMP_ECHO_REPLY,
    ICMP_ECHO_REQUEST,
    IP_PROTO_ICMP,
    IP_PROTO_TCP,
    IP_PROTO_UDP,
)
from sdn_ids.common.lru import lru_upsert

_MAX_UINT8 = 255
_MAX_UINT16 = 65535
_COOKIE_RESERVED_MASK = 0x3FFF << 18


@dataclass(frozen=True)
class EchoPacket:
    """The fields needed from an ICMP Echo Request or Echo Reply."""

    dpid: int
    ipv4_src: str
    ipv4_dst: str
    identifier: int
    sequence: int
    payload: bytes


@dataclass(frozen=True)
class ICMPFlowKey:
    """Directional OpenFlow match key for ICMP flows."""

    dpid: int
    ipv4_src: str
    ipv4_dst: str
    ip_proto: int
    icmpv4_type: Optional[int] = None
    icmpv4_code: Optional[int] = None


@dataclass
class ICMPFlowMetadata:
    icmpv4_type: int
    icmpv4_code: int
    expires_at: float


@dataclass
class ICMPSession:
    dpid: int
    requester_ip: str
    responder_ip: str
    identifier: int
    sequence: int
    payload_sha256: bytes
    first_seen: float
    last_seen: float
    expires_at: float
    outstanding_count: int = 1


@dataclass
class VerifiedResponse:
    flow_key: ICMPFlowKey
    expires_at: float
    untyped_allowed: bool = True


class ReplyDisposition(Enum):
    VERIFIED_RESPONSE = "verified_response"
    PENDING_REORDER = "pending_reorder"
    UNMATCHED = "unmatched"
    EXPIRED_SESSION = "expired_session"
    EXCESS_REPLY = "excess_reply"


_SessionKey = Tuple[int, str, str, int, int, bytes]
_DirectionKey = Tuple[int, str, str]


@dataclass
class PendingReply:
    dpid: int
    requester_ip: str
    responder_ip: str
    identifier: int
    sequence: int
    payload_sha256: bytes
    created_at: float
    expires_at: float
    responder_direction: _DirectionKey
    duplicate_seen: bool = False


def _is_nonbool_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_uint8(value: Any) -> bool:
    return _is_nonbool_int(value) and 0 <= value <= _MAX_UINT8


def _is_uint16(value: Any) -> bool:
    return _is_nonbool_int(value) and 0 <= value <= _MAX_UINT16


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _digest(payload: bytes) -> bytes:
    return hashlib.sha256(payload).digest()


_lru_upsert = lru_upsert


def encode_icmp_cookie(
    icmpv4_type: int, icmpv4_code: int, is_frag: bool = False
) -> int:
    """Encode ICMP type/code and fragmentation flag into a 64-bit OpenFlow cookie."""

    if not _is_uint8(icmpv4_type) or not _is_uint8(icmpv4_code):
        raise ValueError("icmpv4_type and icmpv4_code must be integers in 0..255")
    if not isinstance(is_frag, bool):
        raise ValueError("is_frag must be a bool")

    cookie = (
        (ICMP_COOKIE_MAGIC << 32)
        | (ICMP_COOKIE_FRAG_BIT if is_frag else 0)
        | ICMP_COOKIE_VALID_BIT
        | (icmpv4_type << 8)
        | icmpv4_code
    )
    return cookie


def decode_icmp_cookie(cookie: int) -> Optional[Tuple[int, int, bool]]:
    """Decode a 64-bit OpenFlow cookie created by ``encode_icmp_cookie``."""

    if not _is_nonbool_int(cookie) or cookie < 0:
        return None
    if (cookie >> 32) != ICMP_COOKIE_MAGIC:
        return None
    if (cookie & _COOKIE_RESERVED_MASK) != 0:
        return None
    if (cookie & ICMP_COOKIE_VALID_BIT) == 0:
        return None

    is_frag = bool(cookie & ICMP_COOKIE_FRAG_BIT)
    icmpv4_type = (cookie >> 8) & 0xFF
    icmpv4_code = cookie & 0xFF
    return (icmpv4_type, icmpv4_code, is_frag)


def _request_session_key(echo: EchoPacket) -> _SessionKey:
    # Store the reverse direction so a reply can use the same lookup key.
    return (
        echo.dpid,
        echo.ipv4_dst,
        echo.ipv4_src,
        echo.identifier,
        echo.sequence,
        _digest(echo.payload),
    )


def _reply_session_key(echo: EchoPacket) -> _SessionKey:
    return (
        echo.dpid,
        echo.ipv4_src,
        echo.ipv4_dst,
        echo.identifier,
        echo.sequence,
        _digest(echo.payload),
    )


def _verified_reply_flow_key(dpid: int, ipv4_src: str, ipv4_dst: str) -> ICMPFlowKey:
    return ICMPFlowKey(
        dpid=dpid,
        ipv4_src=ipv4_src,
        ipv4_dst=ipv4_dst,
        ip_proto=IP_PROTO_ICMP,
        icmpv4_type=ICMP_ECHO_REPLY,
        icmpv4_code=ICMP_CODE_ZERO,
    )


def _untyped_flow_key(dpid: int, ipv4_src: str, ipv4_dst: str) -> ICMPFlowKey:
    return ICMPFlowKey(
        dpid=dpid,
        ipv4_src=ipv4_src,
        ipv4_dst=ipv4_dst,
        ip_proto=IP_PROTO_ICMP,
        icmpv4_type=None,
        icmpv4_code=None,
    )


def coerce_match_mapping(match: Any) -> Optional[Mapping]:
    """Normalize a Mapping or Ryu OFPMatch-like object exposing ``.items()``."""

    if isinstance(match, Mapping):
        return match
    if match is None or isinstance(match, (str, bytes, bytearray)):
        return None
    items_fn = getattr(match, "items", None)
    if not callable(items_fn):
        return None
    try:
        items = items_fn()
        if isinstance(items, (str, bytes, bytearray)):
            return None
        return dict(items)
    except (TypeError, ValueError):
        return None


_coerce_match_mapping = coerce_match_mapping


def flow_key_from_match(dpid: int, match: Any) -> Optional[ICMPFlowKey]:
    """Convert an OpenFlow-like match object without importing OpenFlow classes.

    Partial type/code matches preserve ``None`` on the missing side so they fail
    closed and never match an explicit ``(0, 0)`` verified reply exemption.
    """

    coerced = _coerce_match_mapping(match)
    if coerced is None:
        return None
    if "eth_type" in coerced:
        eth_type = coerced.get("eth_type")
        if not _is_nonbool_int(eth_type) or eth_type != ETH_TYPE_IPV4:
            return None

    ip_proto = coerced.get("ip_proto")
    if not _is_nonbool_int(ip_proto) or ip_proto != IP_PROTO_ICMP:
        return None

    ipv4_src = coerced.get("ipv4_src")
    ipv4_dst = coerced.get("ipv4_dst")
    if not _is_nonempty_str(ipv4_src) or not _is_nonempty_str(ipv4_dst):
        return None

    raw_type = coerced.get("icmpv4_type")
    raw_code = coerced.get("icmpv4_code")
    if raw_type is not None and not _is_uint8(raw_type):
        return None
    if raw_code is not None and not _is_uint8(raw_code):
        return None

    return ICMPFlowKey(
        dpid=dpid,
        ipv4_src=ipv4_src,
        ipv4_dst=ipv4_dst,
        ip_proto=IP_PROTO_ICMP,
        icmpv4_type=raw_type,
        icmpv4_code=raw_code,
    )


def classify_echo_reply(
    session: Optional[ICMPSession], echo: EchoPacket, now: float
) -> ReplyDisposition:
    """Pure request/reply decision; every required attribute must match."""

    if session is None:
        return ReplyDisposition.UNMATCHED
    if (
        session.dpid != echo.dpid
        or session.responder_ip != echo.ipv4_src
        or session.requester_ip != echo.ipv4_dst
        or session.identifier != echo.identifier
        or session.sequence != echo.sequence
        or session.payload_sha256 != _digest(echo.payload)
    ):
        return ReplyDisposition.UNMATCHED
    if now >= session.expires_at:
        return ReplyDisposition.EXPIRED_SESSION
    if session.outstanding_count <= 0:
        return ReplyDisposition.EXCESS_REPLY
    return ReplyDisposition.VERIFIED_RESPONSE


def verified_response_is_active(
    verified: Optional[VerifiedResponse], flow_key: ICMPFlowKey, now: float
) -> bool:
    """Pure check for an unexpired, flow-specific response exemption."""

    return (
        verified is not None
        and verified.flow_key == flow_key
        and now < verified.expires_at
    )


def build_narrow_drop_match(match_info: Any) -> Optional[Dict]:
    """Build a directional drop match, or return None when it is too broad.

    Never falls back to source-only IP, MAC-only, or raw unvalidated dicts.
    """

    coerced = _coerce_match_mapping(match_info)
    if not coerced:
        return None

    if "eth_type" in coerced:
        eth_type = coerced.get("eth_type")
        if not _is_nonbool_int(eth_type) or eth_type != ETH_TYPE_IPV4:
            return None

    ipv4_src = coerced.get("ipv4_src")
    ipv4_dst = coerced.get("ipv4_dst")
    ip_proto = coerced.get("ip_proto")
    if not _is_nonempty_str(ipv4_src) or not _is_nonempty_str(ipv4_dst):
        return None
    if not _is_uint8(ip_proto):
        return None

    block_match: Dict[str, Any] = {
        "eth_type": ETH_TYPE_IPV4,
        "ipv4_src": ipv4_src,
        "ipv4_dst": ipv4_dst,
        "ip_proto": ip_proto,
    }

    if ip_proto == IP_PROTO_ICMP:
        icmp_type = coerced.get("icmpv4_type")
        icmp_code = coerced.get("icmpv4_code")
        if not _is_uint8(icmp_type) or not _is_uint8(icmp_code):
            return None
        block_match["icmpv4_type"] = icmp_type
        block_match["icmpv4_code"] = icmp_code
    elif ip_proto == IP_PROTO_TCP and "tcp_dst" in coerced and coerced["tcp_dst"] is not None:
        tcp_dst = coerced["tcp_dst"]
        if not _is_uint16(tcp_dst):
            return None
        block_match["tcp_dst"] = tcp_dst
    elif ip_proto == IP_PROTO_UDP and "udp_dst" in coerced and coerced["udp_dst"] is not None:
        udp_dst = coerced["udp_dst"]
        if not _is_uint16(udp_dst):
            return None
        block_match["udp_dst"] = udp_dst

    return block_match


class ICMPSessionTable:
    """Bounded Echo session state plus bounded verified-flow markers.

    Session entries expire after ``session_ttl`` and are bounded both globally
    (``max_sessions``) and per requester (``max_sessions_per_requester``).
    ``VerifiedResponse.expires_at`` is created/refreshed only when
    ``classify_reply`` verifies a valid ``VERIFIED_RESPONSE``; FlowStats polling
    never extends the exemption TTL.
    """

    def __init__(
        self,
        session_ttl: float = 30.0,
        verified_flow_ttl: float = 15.0,
        max_sessions: int = 1024,
        max_verified_flows: Optional[int] = None,
        max_flow_metadata: Optional[int] = None,
        max_sessions_per_requester: int = DEFAULT_MAX_SESSIONS_PER_REQUESTER,
        reorder_window_sec: float = DEFAULT_REORDER_WINDOW_SEC,
        max_pending_replies: int = DEFAULT_MAX_PENDING_REPLIES,
        max_pending_replies_per_direction: int = DEFAULT_MAX_PENDING_REPLIES_PER_DIRECTION,
    ) -> None:
        if session_ttl <= 0 or verified_flow_ttl <= 0:
            raise ValueError("TTL values must be positive")
        if not _is_nonbool_int(max_sessions) or max_sessions <= 0:
            raise ValueError("max_sessions must be a positive integer")
        if max_verified_flows is None:
            max_verified_flows = max_sessions
        if not _is_nonbool_int(max_verified_flows) or max_verified_flows <= 0:
            raise ValueError("max_verified_flows must be a positive integer")
        if max_flow_metadata is None:
            max_flow_metadata = max_sessions * 2
        if not _is_nonbool_int(max_flow_metadata) or max_flow_metadata <= 0:
            raise ValueError("max_flow_metadata must be a positive integer")
        if (
            not _is_nonbool_int(max_sessions_per_requester)
            or max_sessions_per_requester <= 0
        ):
            raise ValueError("max_sessions_per_requester must be a positive integer")
        if (
            isinstance(reorder_window_sec, bool)
            or not isinstance(reorder_window_sec, (int, float))
            or not math.isfinite(reorder_window_sec)
            or reorder_window_sec < 0.0
        ):
            raise ValueError("reorder_window_sec must be a non-negative finite number")
        if not _is_nonbool_int(max_pending_replies) or max_pending_replies <= 0:
            raise ValueError("max_pending_replies must be a positive integer")
        if (
            not _is_nonbool_int(max_pending_replies_per_direction)
            or max_pending_replies_per_direction <= 0
        ):
            raise ValueError(
                "max_pending_replies_per_direction must be a positive integer"
            )

        self.session_ttl = float(session_ttl)
        self.verified_flow_ttl = float(verified_flow_ttl)
        self.max_sessions = int(max_sessions)
        self.max_verified_flows = int(max_verified_flows)
        self.max_flow_metadata = int(max_flow_metadata)
        self.max_sessions_per_requester = int(max_sessions_per_requester)
        self.reorder_window_sec = float(reorder_window_sec)
        self.max_pending_replies = int(max_pending_replies)
        self.max_pending_replies_per_direction = int(max_pending_replies_per_direction)
        self.max_confirmed_violations = max(
            self.max_verified_flows, self.max_pending_replies
        )
        self._sessions: OrderedDict = OrderedDict()
        self._verified_flows: OrderedDict = OrderedDict()
        self._flow_metadata: OrderedDict = OrderedDict()
        self._untyped_revoked: OrderedDict = OrderedDict()
        self._pending_replies: OrderedDict = OrderedDict()
        self._confirmed_violations: OrderedDict = OrderedDict()
        self.reorder_absorbed_verified_count: int = 0
        self.reorder_confirmed_violation_count: int = 0

    @property
    def session_count(self) -> int:
        return len(self._sessions)

    @property
    def verified_flow_count(self) -> int:
        return len(self._verified_flows)

    @property
    def flow_metadata_count(self) -> int:
        return len(self._flow_metadata)

    @property
    def untyped_revoked_count(self) -> int:
        return len(self._untyped_revoked)

    @property
    def pending_reply_count(self) -> int:
        return len(self._pending_replies)

    def clear_datapath(self, dpid: int) -> int:
        """Remove all session, pending, verified, metadata, and violation state for ``dpid``."""

        removed = 0
        for cache in (
            self._sessions,
            self._pending_replies,
            self._untyped_revoked,
            self._confirmed_violations,
        ):
            stale_keys = [key for key in cache if key[0] == dpid]
            for key in stale_keys:
                cache.pop(key, None)
                removed += 1

        for flow_cache in (self._verified_flows, self._flow_metadata):
            stale_flow_keys = [key for key in flow_cache if key.dpid == dpid]
            for key in stale_flow_keys:
                flow_cache.pop(key, None)
                removed += 1

        return removed

    def revoke_direction(
        self,
        dpid: int,
        ipv4_src: str,
        ipv4_dst: str,
        include_verified_type0: bool = False,
        now: Optional[float] = None,
    ) -> None:
        """Mark directional untyped aggregate flows as unsafe for exemption."""

        now = time.monotonic() if now is None else now
        direction_key: _DirectionKey = (dpid, ipv4_src, ipv4_dst)
        lru_upsert(
            self._untyped_revoked,
            direction_key,
            now + self.verified_flow_ttl,
            self.max_verified_flows,
        )
        verified_key = _verified_reply_flow_key(dpid, ipv4_src, ipv4_dst)
        if include_verified_type0:
            self._verified_flows.pop(verified_key, None)
        else:
            existing = self._verified_flows.get(verified_key)
            if existing is not None:
                existing.untyped_allowed = False

    def active_unanswered_count(
        self,
        dpid: int,
        ipv4_src: str,
        ipv4_dst: str,
        now: Optional[float] = None,
    ) -> int:
        """Return total unanswered Echo Requests for ``(dpid, src, dst)``."""

        now = time.monotonic() if now is None else now
        total = 0
        for session in self._sessions.values():
            if (
                session.dpid == dpid
                and session.requester_ip == ipv4_src
                and session.responder_ip == ipv4_dst
                and session.outstanding_count > 0
                and now < session.expires_at
            ):
                total += session.outstanding_count
        return total

    def observe_flow_metadata(
        self,
        dpid: int,
        ipv4_src: str,
        ipv4_dst: str,
        icmpv4_type: int,
        icmpv4_code: int,
        now: Optional[float] = None,
    ) -> None:
        """Remember bounded type metadata and taint untyped flows for non-(0,0)."""

        now = time.monotonic() if now is None else now
        self._remember_flow_metadata(
            _untyped_flow_key(dpid, ipv4_src, ipv4_dst),
            icmpv4_type,
            icmpv4_code,
            now,
        )
        if icmpv4_type != ICMP_ECHO_REPLY or icmpv4_code != ICMP_CODE_ZERO:
            is_malformed_type0 = (
                icmpv4_type == ICMP_ECHO_REPLY and icmpv4_code != ICMP_CODE_ZERO
            )
            self.revoke_direction(
                dpid,
                ipv4_src,
                ipv4_dst,
                include_verified_type0=is_malformed_type0,
                now=now,
            )

    def settle_expired_pending_replies(
        self, now: Optional[float] = None
    ) -> Dict[_DirectionKey, int]:
        """Expire stale pending replies, revoke their directions, and return newly expired counts."""

        now = time.monotonic() if now is None else now
        expired_counts: Dict[_DirectionKey, int] = {}
        expired_keys = [
            key
            for key, pending in self._pending_replies.items()
            if pending.expires_at <= now
        ]
        for key in expired_keys:
            pending = self._pending_replies.pop(key)
            direction = pending.responder_direction
            expired_counts[direction] = expired_counts.get(direction, 0) + 1
            self.reorder_confirmed_violation_count += 1
            self._record_confirmed_pending_violation(pending, now)
        return expired_counts

    def drain_confirmed_violations(
        self, now: Optional[float] = None
    ) -> Dict[_DirectionKey, int]:
        """Settle expired pending replies and drain all accumulated confirmed violation counts."""

        now = time.monotonic() if now is None else now
        self.settle_expired_pending_replies(now)
        if not self._confirmed_violations:
            return {}
        drained = dict(self._confirmed_violations)
        self._confirmed_violations.clear()
        return drained

    def observe_request(self, echo: EchoPacket, now: Optional[float] = None) -> ICMPSession:
        """Record one request, reconciling any matching early reply without leaking backlog."""

        now = time.monotonic() if now is None else now
        self.settle_expired_pending_replies(now)
        self._remember_flow_metadata(
            _untyped_flow_key(echo.dpid, echo.ipv4_src, echo.ipv4_dst),
            ICMP_ECHO_REQUEST,
            ICMP_CODE_ZERO,
            now,
        )
        self.revoke_direction(
            echo.dpid,
            echo.ipv4_src,
            echo.ipv4_dst,
            include_verified_type0=False,
            now=now,
        )
        self._expire_sessions(now)
        key = _request_session_key(echo)
        pending = self._pending_replies.pop(key, None)
        session = self._sessions.get(key)

        if pending is not None:
            if session is not None:
                session.last_seen = now
                session.expires_at = now + self.session_ttl
                self._sessions.move_to_end(key)
            else:
                self._enforce_per_requester_quota(echo.dpid, echo.ipv4_src)
                if len(self._sessions) >= self.max_sessions:
                    self._sessions.popitem(last=False)
                session = ICMPSession(
                    dpid=echo.dpid,
                    requester_ip=echo.ipv4_src,
                    responder_ip=echo.ipv4_dst,
                    identifier=echo.identifier,
                    sequence=echo.sequence,
                    payload_sha256=_digest(echo.payload),
                    first_seen=min(pending.created_at, now),
                    last_seen=now,
                    expires_at=now + self.session_ttl,
                    outstanding_count=0,
                )
                self._sessions[key] = session
            if not pending.duplicate_seen:
                self.reorder_absorbed_verified_count += 1
                verified_key = _verified_reply_flow_key(
                    echo.dpid, echo.ipv4_dst, echo.ipv4_src
                )
                self._mark_verified(verified_key, now)
            return session

        if session is not None:
            session.outstanding_count += 1
            session.last_seen = now
            self._sessions.move_to_end(key)
            return session

        self._enforce_per_requester_quota(echo.dpid, echo.ipv4_src)
        if len(self._sessions) >= self.max_sessions:
            self._sessions.popitem(last=False)

        session = ICMPSession(
            dpid=echo.dpid,
            requester_ip=echo.ipv4_src,
            responder_ip=echo.ipv4_dst,
            identifier=echo.identifier,
            sequence=echo.sequence,
            payload_sha256=_digest(echo.payload),
            first_seen=now,
            last_seen=now,
            expires_at=now + self.session_ttl,
        )
        self._sessions[key] = session
        return session

    def classify_reply(
        self, echo: EchoPacket, now: Optional[float] = None
    ) -> ReplyDisposition:
        """Classify a reply, buffering eligible unmatched replies only for ``reorder_window_sec``."""

        now = time.monotonic() if now is None else now
        self.settle_expired_pending_replies(now)
        self._remember_flow_metadata(
            _untyped_flow_key(echo.dpid, echo.ipv4_src, echo.ipv4_dst),
            ICMP_ECHO_REPLY,
            ICMP_CODE_ZERO,
            now,
        )
        key = _reply_session_key(echo)
        session = self._sessions.get(key)
        verified_key = _verified_reply_flow_key(echo.dpid, echo.ipv4_src, echo.ipv4_dst)

        if session is not None:
            disposition = classify_echo_reply(session, echo, now)
            if disposition == ReplyDisposition.VERIFIED_RESPONSE:
                session.outstanding_count -= 1
                session.last_seen = now
                self._sessions.move_to_end(key)
                self._mark_verified(verified_key, now)
            else:
                # Any expired or excess reply fails closed immediately with zero reorder delay.
                self.revoke_direction(
                    echo.dpid,
                    echo.ipv4_src,
                    echo.ipv4_dst,
                    include_verified_type0=True,
                    now=now,
                )
                if disposition == ReplyDisposition.EXPIRED_SESSION:
                    self._sessions.pop(key, None)

            self._expire_sessions(now)
            return disposition

        self._expire_sessions(now)

        # Known (id, seq) with a different payload indicates tampering, not OVS reordering.
        if self._has_active_session_for_id_seq(
            echo.dpid, echo.ipv4_src, echo.ipv4_dst, echo.identifier, echo.sequence, now
        ):
            self.revoke_direction(
                echo.dpid,
                echo.ipv4_src,
                echo.ipv4_dst,
                include_verified_type0=True,
                now=now,
            )
            return ReplyDisposition.UNMATCHED

        if self.reorder_window_sec == 0.0:
            self.revoke_direction(
                echo.dpid,
                echo.ipv4_src,
                echo.ipv4_dst,
                include_verified_type0=True,
                now=now,
            )
            return ReplyDisposition.UNMATCHED

        # Duplicate exact 6-tuple pending reply is a confirmed violation, never coalesced.
        existing_pending = self._pending_replies.get(key)
        if existing_pending is not None:
            existing_pending.duplicate_seen = True
            self.reorder_confirmed_violation_count += 1
            self.revoke_direction(
                echo.dpid,
                echo.ipv4_src,
                echo.ipv4_dst,
                include_verified_type0=True,
                now=now,
            )
            return ReplyDisposition.UNMATCHED

        direction: _DirectionKey = (echo.dpid, echo.ipv4_src, echo.ipv4_dst)
        self._enforce_pending_reply_quota(direction, now)
        self._pending_replies[key] = PendingReply(
            dpid=echo.dpid,
            requester_ip=echo.ipv4_dst,
            responder_ip=echo.ipv4_src,
            identifier=echo.identifier,
            sequence=echo.sequence,
            payload_sha256=_digest(echo.payload),
            created_at=now,
            expires_at=now + self.reorder_window_sec,
            responder_direction=direction,
        )
        return ReplyDisposition.PENDING_REORDER

    def is_verified_response_flow(
        self, dpid: int, match: Any, now: Optional[float] = None
    ) -> bool:
        """Check for an unexpired verified Echo Reply flow after settling expired pending replies."""

        now = time.monotonic() if now is None else now
        self.settle_expired_pending_replies(now)
        flow_key = flow_key_from_match(dpid, match)
        if flow_key is None:
            return False

        # Half-present type/code never matches (0, 0) and always fails closed.
        has_type = flow_key.icmpv4_type is not None
        has_code = flow_key.icmpv4_code is not None
        if has_type != has_code:
            return False

        if has_type and has_code:
            if (flow_key.icmpv4_type, flow_key.icmpv4_code) != (
                ICMP_ECHO_REPLY,
                ICMP_CODE_ZERO,
            ):
                return False
            verified = self._verified_flows.get(flow_key)
            return verified_response_is_active(verified, flow_key, now)

        # Untyped aggregate match (e.g., fragmented ICMP flow):
        # exempt only if (0, 0) is active, untyped_allowed is True, and not revoked.
        revoked_until = self._untyped_revoked.get(
            (dpid, flow_key.ipv4_src, flow_key.ipv4_dst)
        )
        if revoked_until is not None and now < revoked_until:
            return False

        verified_key = _verified_reply_flow_key(
            dpid, flow_key.ipv4_src, flow_key.ipv4_dst
        )
        verified = self._verified_flows.get(verified_key)
        return (
            verified_response_is_active(verified, verified_key, now)
            and verified.untyped_allowed
        )

    def match_with_icmp_metadata(
        self, dpid: int, match: Any, now: Optional[float] = None
    ) -> Dict:
        """Add observed type/code for AI without narrowing fragment forwarding."""

        now = time.monotonic() if now is None else now
        coerced = _coerce_match_mapping(match)
        if coerced is None:
            return {}
        enriched = dict(coerced)
        flow_key = flow_key_from_match(dpid, coerced)
        if flow_key is None:
            return enriched
        if flow_key.icmpv4_type is not None and flow_key.icmpv4_code is not None:
            return enriched

        meta_key = _untyped_flow_key(dpid, flow_key.ipv4_src, flow_key.ipv4_dst)
        metadata = self._flow_metadata.get(meta_key)
        if metadata is None or now >= metadata.expires_at:
            self._flow_metadata.pop(meta_key, None)
            return enriched

        enriched.setdefault("icmpv4_type", metadata.icmpv4_type)
        enriched.setdefault("icmpv4_code", metadata.icmpv4_code)
        metadata.expires_at = now + self.verified_flow_ttl
        self._flow_metadata.move_to_end(meta_key)
        return enriched

    def should_send_flow_to_ai(
        self, dpid: int, match: Any, now: Optional[float] = None
    ) -> bool:
        """Every flow remains eligible except an unexpired verified response flow."""

        return not self.is_verified_response_flow(dpid, match, now)

    def _enforce_per_requester_quota(self, dpid: int, requester_ip: str) -> None:
        requester_keys = [
            (s_key, session)
            for s_key, session in self._sessions.items()
            if session.dpid == dpid and session.requester_ip == requester_ip
        ]
        while len(requester_keys) >= self.max_sessions_per_requester:
            evict_idx = 0
            for idx, (_, session) in enumerate(requester_keys):
                if session.outstanding_count <= 0:
                    evict_idx = idx
                    break
            evict_key, _ = requester_keys.pop(evict_idx)
            self._sessions.pop(evict_key, None)

    def _remember_flow_metadata(
        self, flow_key: ICMPFlowKey, icmpv4_type: int, icmpv4_code: int, now: float
    ) -> None:
        lru_upsert(
            self._flow_metadata,
            flow_key,
            ICMPFlowMetadata(
                icmpv4_type=icmpv4_type,
                icmpv4_code=icmpv4_code,
                expires_at=now + self.verified_flow_ttl,
            ),
            self.max_flow_metadata,
        )

    def _mark_verified(self, flow_key: ICMPFlowKey, now: float) -> None:
        direction_key: _DirectionKey = (
            flow_key.dpid,
            flow_key.ipv4_src,
            flow_key.ipv4_dst,
        )
        revoked_until = self._untyped_revoked.get(direction_key)
        existing = self._verified_flows.get(flow_key)
        still_tainted = (
            (revoked_until is not None and now < revoked_until)
            or (
                existing is not None
                and now < existing.expires_at
                and not existing.untyped_allowed
            )
        )
        lru_upsert(
            self._verified_flows,
            flow_key,
            VerifiedResponse(
                flow_key=flow_key,
                expires_at=now + self.verified_flow_ttl,
                untyped_allowed=not still_tainted,
            ),
            self.max_verified_flows,
        )

    def _record_confirmed_pending_violation(
        self, pending: PendingReply, now: float
    ) -> None:
        direction = pending.responder_direction
        self.revoke_direction(
            pending.dpid,
            pending.responder_ip,
            pending.requester_ip,
            include_verified_type0=True,
            now=now,
        )
        prev = self._confirmed_violations.get(direction, 0)
        lru_upsert(
            self._confirmed_violations,
            direction,
            prev + 1,
            self.max_confirmed_violations,
        )

    def _enforce_pending_reply_quota(
        self, direction: _DirectionKey, now: float
    ) -> None:
        direction_keys = [
            p_key
            for p_key, pending in self._pending_replies.items()
            if pending.responder_direction == direction
        ]
        while len(direction_keys) >= self.max_pending_replies_per_direction:
            evict_key = direction_keys.pop(0)
            evicted = self._pending_replies.pop(evict_key, None)
            if evicted is not None:
                self._record_confirmed_pending_violation(evicted, now)

        while len(self._pending_replies) >= self.max_pending_replies:
            _, evicted = self._pending_replies.popitem(last=False)
            self._record_confirmed_pending_violation(evicted, now)

    def _has_active_session_for_id_seq(
        self,
        dpid: int,
        responder_ip: str,
        requester_ip: str,
        identifier: int,
        sequence: int,
        now: float,
    ) -> bool:
        for session in self._sessions.values():
            if (
                session.dpid == dpid
                and session.responder_ip == responder_ip
                and session.requester_ip == requester_ip
                and session.identifier == identifier
                and session.sequence == sequence
                and now < session.expires_at
            ):
                return True
        return False

    def _expire_sessions(self, now: float) -> None:
        expired = [key for key, session in self._sessions.items() if now >= session.expires_at]
        for key in expired:
            self._sessions.pop(key, None)
