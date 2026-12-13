"""Thin OpenFlow 1.3 backend selector (``os_ken`` primary, ``ryu`` fallback)."""

from __future__ import annotations

import os
import sys
from typing import Any, Tuple

from sdn_ids.common.constants import ENV_OF_BACKEND, VALID_OF_BACKENDS


def _selected_mode() -> str:
    mode = os.environ.get(ENV_OF_BACKEND, "auto").strip().lower() or "auto"
    if mode not in VALID_OF_BACKENDS:
        raise ValueError(
            f"Invalid {ENV_OF_BACKEND}={mode!r}; expected one of {VALID_OF_BACKENDS}"
        )
    return mode


def _load_os_ken() -> Tuple[Any, ...]:
    from os_ken.base import app_manager as _am
    from os_ken.controller import ofp_event as _ev
    from os_ken.controller.handler import (
        CONFIG_DISPATCHER as _cd,
        DEAD_DISPATCHER as _dd,
        MAIN_DISPATCHER as _md,
        set_ev_cls as _sec,
    )
    from os_ken.lib import hub as _hub
    from os_ken.lib.packet import (
        ether_types as _et,
        ethernet as _eth,
        icmp as _icmp,
        ipv4 as _ip4,
        packet as _pkt,
        tcp as _tcp,
        udp as _udp,
    )
    from os_ken.ofproto import ofproto_v1_3 as _ofp13

    app_cls = getattr(_am, "OSKenApp", None) or _am.RyuApp
    return (
        "os_ken",
        "os-ken-manager",
        app_cls,
        _am,
        _ev,
        _cd,
        _md,
        _dd,
        _sec,
        _hub,
        _ofp13,
        _pkt,
        _eth,
        _et,
        _ip4,
        _icmp,
        _tcp,
        _udp,
    )


def _load_ryu() -> Tuple[Any, ...]:
    from ryu.base import app_manager as _am
    from ryu.controller import ofp_event as _ev
    from ryu.controller.handler import (
        CONFIG_DISPATCHER as _cd,
        DEAD_DISPATCHER as _dd,
        MAIN_DISPATCHER as _md,
        set_ev_cls as _sec,
    )
    from ryu.lib import hub as _hub
    from ryu.lib.packet import (
        ether_types as _et,
        ethernet as _eth,
        icmp as _icmp,
        ipv4 as _ip4,
        packet as _pkt,
        tcp as _tcp,
        udp as _udp,
    )
    from ryu.ofproto import ofproto_v1_3 as _ofp13

    return (
        "ryu",
        "ryu-manager",
        _am.RyuApp,
        _am,
        _ev,
        _cd,
        _md,
        _dd,
        _sec,
        _hub,
        _ofp13,
        _pkt,
        _eth,
        _et,
        _ip4,
        _icmp,
        _tcp,
        _udp,
    )


def _resolve_backend() -> Tuple[Any, ...]:
    mode = _selected_mode()
    if mode == "os_ken":
        return _load_os_ken()
    if mode == "ryu" or ("os_ken" not in sys.modules and sys.modules.get("ryu") is not None):
        return _load_ryu()
    try:
        return _load_os_ken()
    except ImportError:
        return _load_ryu()


(
    BACKEND_NAME,
    MANAGER_CLI_BIN,
    OFControllerApp,
    app_manager,
    ofp_event,
    CONFIG_DISPATCHER,
    MAIN_DISPATCHER,
    DEAD_DISPATCHER,
    set_ev_cls,
    hub,
    ofproto_v1_3,
    packet,
    ethernet,
    ether_types,
    ipv4,
    icmp,
    tcp,
    udp,
) = _resolve_backend()


def _is_backend_stale() -> bool:
    """Return True if ``sys.modules`` stubs or ``SDN_IDS_OF_BACKEND`` changed since import."""
    mode = _selected_mode()
    if mode == "os_ken" and BACKEND_NAME != "os_ken":
        return True
    if mode == "ryu" and BACKEND_NAME != "ryu":
        return True
    if mode == "auto":
        if sys.modules.get("os_ken") is not None and BACKEND_NAME != "os_ken":
            return True
        if (
            sys.modules.get("os_ken") is None
            and sys.modules.get("ryu") is not None
            and BACKEND_NAME != "ryu"
        ):
            return True

    cur_base = sys.modules.get(f"{BACKEND_NAME}.base")
    cur_lib = sys.modules.get(f"{BACKEND_NAME}.lib")
    cur_icmp = sys.modules.get(f"{BACKEND_NAME}.lib.packet.icmp")
    if cur_base is not None and getattr(cur_base, "app_manager", app_manager) is not app_manager:
        return True
    if cur_lib is not None and getattr(cur_lib, "hub", hub) is not hub:
        return True
    if cur_icmp is not None and cur_icmp is not icmp:
        return True
    return False


__all__ = [
    "BACKEND_NAME",
    "CONFIG_DISPATCHER",
    "DEAD_DISPATCHER",
    "ENV_OF_BACKEND",
    "MAIN_DISPATCHER",
    "MANAGER_CLI_BIN",
    "OFControllerApp",
    "app_manager",
    "ether_types",
    "ethernet",
    "hub",
    "icmp",
    "ipv4",
    "ofp_event",
    "ofproto_v1_3",
    "packet",
    "set_ev_cls",
    "tcp",
    "udp",
]
