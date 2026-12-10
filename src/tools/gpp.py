"""Backward-compatible thin shim delegating to ``sdn_ids.tools.evaluate_plots:main``."""

from __future__ import annotations

from sdn_ids.tools.evaluate_plots import evaluate_bundle_and_plot, main

__all__ = ["evaluate_bundle_and_plot", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
