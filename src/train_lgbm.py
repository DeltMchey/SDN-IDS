"""Backward-compatible thin shim delegating to ``sdn_ids.training.cli:main``."""

from __future__ import annotations

from sdn_ids.training.cli import main

__all__ = ["main"]

if __name__ == "__main__":
    raise SystemExit(main())
