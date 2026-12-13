"""Strict payload schema validation for ``POST /detect``."""

from __future__ import annotations

from collections.abc import Mapping
import ipaddress
import math
import re
from typing import Any, Optional, Sequence, Tuple

from sdn_ids.common.constants import FEATURE_COLUMNS

_MAC_RE = re.compile(r"^([0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}$")
_MAX_DPID = (1 << 64) - 1


def _is_nonbool_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_valid_feature_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def validate_detect_payload(
    payload: Any, expected_columns: Optional[Sequence[str]] = None
) -> Tuple[bool, str]:
    """Validate ``/detect`` JSON body; returns ``(True, '')`` or ``(False, reason)``."""
    if not isinstance(payload, Mapping):
        return False, "Request body must be a JSON object"

    dpid = payload.get("dpid")
    if not _is_nonbool_int(dpid) or not (1 <= dpid <= _MAX_DPID):
        return False, "'dpid' must be an integer in 1..2^64-1"

    features = payload.get("features")
    if not isinstance(features, Mapping):
        return False, "'features' must be a JSON object"

    required_columns = FEATURE_COLUMNS if expected_columns is None else expected_columns
    for col in required_columns:
        if col not in features:
            return False, f"Missing required feature: {col}"
        if not _is_valid_feature_number(features[col]):
            return False, f"Feature '{col}' must be a finite non-negative number"

    match = payload.get("match")
    if not isinstance(match, Mapping):
        return False, "'match' must be a JSON object"

    for ip_field in ("ipv4_src", "ipv4_dst"):
        if ip_field in match:
            val = match[ip_field]
            if not isinstance(val, str):
                return False, f"match.{ip_field} must be a valid IPv4 string"
            try:
                ipaddress.IPv4Address(val)
            except ValueError:
                return False, f"match.{ip_field} is not a valid IPv4 address"

    for mac_field in ("eth_src", "eth_dst"):
        if mac_field in match:
            val = match[mac_field]
            if not isinstance(val, str) or not _MAC_RE.match(val):
                return False, f"match.{mac_field} must be a valid MAC address"

    for uint8_field in ("ip_proto", "icmpv4_type", "icmpv4_code"):
        if uint8_field in match:
            val = match[uint8_field]
            if not _is_nonbool_int(val) or not (0 <= val <= 255):
                return False, f"match.{uint8_field} must be an integer in 0..255"

    for uint16_field in ("tcp_dst", "udp_dst"):
        if uint16_field in match:
            val = match[uint16_field]
            if not _is_nonbool_int(val) or not (0 <= val <= 65535):
                return False, f"match.{uint16_field} must be an integer in 0..65535"

    return True, ""
