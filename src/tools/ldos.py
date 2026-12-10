"""Backward-compatible thin shim delegating to ``sdn_ids.tools.ldos_sim:main``."""

from __future__ import annotations

from sdn_ids.tools.ldos_sim import main, validate_lab_target

__all__ = ["main", "validate_lab_target"]

if __name__ == "__main__":
    raise SystemExit(main())
