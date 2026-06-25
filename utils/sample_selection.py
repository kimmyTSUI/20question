"""Filter and randomly sample entities for experiment runs."""

from __future__ import annotations

import random
from typing import Any


def filter_samples(
    samples: list[dict[str, Any]],
    *,
    split: str = "all",
    category: str = "all",
) -> list[dict[str, Any]]:
    """Filter by split (dev/test/train) and category (person; celebs is an alias)."""
    filtered = samples
    if split != "all":
        filtered = [s for s in filtered if s.get("split") == split]
    if category != "all":
        category_aliases = {"celebs": "person"}
        target = category_aliases.get(category, category)
        filtered = [
            s
            for s in filtered
            if s.get("category") == target
            or (target == "person" and s.get("category") == "celebs")
        ]
    return filtered


def select_samples(
    samples: list[dict[str, Any]],
    *,
    split: str = "all",
    category: str = "all",
    offset: int = 0,
    limit: int | None = None,
    shuffle: bool = False,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """
    Build the run list: filter pool, optionally shuffle (random draw order),
    then apply offset/limit.
    """
    filtered = filter_samples(samples, split=split, category=category)
    if not filtered:
        return []

    if shuffle:
        rng = random.Random(seed)
        filtered = filtered.copy()
        rng.shuffle(filtered)

    if offset:
        filtered = filtered[offset:]
    if limit is not None:
        filtered = filtered[:limit]
    return filtered
