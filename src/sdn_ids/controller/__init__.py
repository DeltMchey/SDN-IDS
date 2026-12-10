"""SDN-IDS controller package.

Do not import ``sdn_ids.controller.app`` here so pure-Python submodules such as
``icmp_sessions``, ``heuristics``, ``flow_stats``, and ``icmp_dataplane`` can be
imported without requiring Ryu in ``sys.modules``.
"""

from __future__ import annotations

__all__ = []
