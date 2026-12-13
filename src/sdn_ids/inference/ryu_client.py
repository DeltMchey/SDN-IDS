"""Deprecated Ryu northbound REST client (retained only for explicit legacy compatibility).

.. deprecated:: 0.3.0
   ``POST /detect`` v2.0 returns validated ``narrow_match`` synchronously to the
   OpenFlow controller, eliminating ``ofctl_rest`` and port ``:8080``.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Mapping, Optional

import requests

from sdn_ids.common.constants import DROP_HARD_TIMEOUT_SEC, FLOW_PRIORITY_AI_MIN
from sdn_ids.controller.icmp_sessions import build_narrow_drop_match

_DEFAULT_LOGGER = logging.getLogger("sdn_ids.inference.ryu_client")
_RYU_FLOWENTRY_ADD_PATH = "/stats/flowentry/add"


def _normalize_ryu_rest_url(rest_api_url: str) -> str:
    stripped = str(rest_api_url).strip().rstrip("/")
    if not stripped:
        return f"http://127.0.0.1:8080{_RYU_FLOWENTRY_ADD_PATH}"
    if stripped.endswith(_RYU_FLOWENTRY_ADD_PATH):
        return stripped
    return f"{stripped}{_RYU_FLOWENTRY_ADD_PATH}"


class RyuRestClient:
    """Deprecated client posting narrow-match drop rules to legacy ``ofctl_rest``."""

    def __init__(
        self,
        rest_api_url: str = "http://127.0.0.1:8080/stats/flowentry/add",
        timeout_sec: float = 2.0,
        drop_priority: int = FLOW_PRIORITY_AI_MIN,
        drop_hard_timeout_sec: int = DROP_HARD_TIMEOUT_SEC,
        post_fn: Optional[Callable[..., Any]] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.rest_api_url = _normalize_ryu_rest_url(rest_api_url)
        self.timeout_sec = float(timeout_sec)
        self.drop_priority = int(drop_priority)
        self.drop_hard_timeout_sec = int(drop_hard_timeout_sec)
        self._post_fn = post_fn
        self._logger = _DEFAULT_LOGGER if logger is None else logger

    def install_narrow_drop(
        self, dpid: Any, match_info: Mapping[str, Any]
    ) -> bool:
        """Validate ``match_info`` via ``build_narrow_drop_match`` and POST a drop rule."""
        attacker_ip = match_info.get("ipv4_src")
        attacker_mac = match_info.get("eth_src", "unknown")
        attacker_id = attacker_ip if attacker_ip else f"MAC {attacker_mac}"

        block_match = build_narrow_drop_match(match_info)
        if block_match is None:
            self._logger.warning(
                "Skipping Ryu drop rule for %s: invalid or overly broad match",
                attacker_id,
                extra={"event": "ryu_drop_skipped", "dpid": dpid, "attacker": attacker_id},
            )
            return False

        block_rule: Dict[str, Any] = {
            "dpid": dpid,
            "table_id": 0,
            "priority": self.drop_priority,
            "hard_timeout": self.drop_hard_timeout_sec,
            "match": block_match,
            "actions": [],
        }

        post = requests.post if self._post_fn is None else self._post_fn
        try:
            res = post(self.rest_api_url, json=block_rule, timeout=self.timeout_sec)
            if getattr(res, "status_code", 0) == 200:
                self._logger.info(
                    "Installed narrow drop rule for %s on dpid=%s",
                    attacker_id,
                    dpid,
                    extra={"event": "ryu_drop_installed", "dpid": dpid, "attacker": attacker_id},
                )
                return True
            self._logger.warning(
                "Ryu REST returned HTTP %s for %s",
                getattr(res, "status_code", "unknown"),
                attacker_id,
                extra={"event": "ryu_drop_failed", "dpid": dpid, "attacker": attacker_id},
            )
            return False
        except Exception as exc:
            self._logger.error(
                "Failed to call Ryu REST API: %s",
                exc,
                extra={"event": "ryu_rest_error", "dpid": dpid},
            )
            return False
