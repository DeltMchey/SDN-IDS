"""SDN-IDS inference service package.

Does not import Flask at package import time so non-HTTP modules remain
dependency-light and test fixtures never experience sys.modules leakage.
"""

from __future__ import annotations

__all__ = []
