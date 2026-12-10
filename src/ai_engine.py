"""Safe backward-compatible thin shim delegating to ``sdn_ids.inference.app``.

Does NOT load ``.pkl``/``.joblib`` artifacts and does NOT bind unauthenticated
``0.0.0.0:5000`` endpoints; all security, model SHA-256 verification, rate
limiting, and schema enforcement live in ``sdn_ids.inference``.
"""

from __future__ import annotations

from sdn_ids.inference.app import create_app, main

__all__ = ["create_app", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
