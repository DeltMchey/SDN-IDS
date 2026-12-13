"""SDN-IDS package root.

Intentionally keeps top-level imports dependency-free so importing common
utilities or pure policy modules never triggers Ryu, Flask, or ML imports.
"""

from __future__ import annotations

__version__ = "0.3.0"

__all__ = ["__version__"]
