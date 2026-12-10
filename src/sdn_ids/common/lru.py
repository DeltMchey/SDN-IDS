"""Bounded LRU OrderedDict helper shared across common and controller packages."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any


def lru_upsert(cache: OrderedDict, key: Any, value: Any, max_size: int) -> None:
    """Insert or update ``key`` in a bounded LRU ``OrderedDict``."""
    if key not in cache and len(cache) >= max_size:
        cache.popitem(last=False)
    cache[key] = value
    cache.move_to_end(key)
