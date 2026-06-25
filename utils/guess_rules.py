"""Candidate alias merging for SingleAgent and MASDebate."""

from __future__ import annotations

from typing import Any

import config


def canonical_candidate_name(name: str) -> str:
    """Display name without a leading 'the '."""
    cleaned = name.strip()
    if cleaned.lower().startswith("the "):
        cleaned = cleaned[4:].strip()
    return cleaned


def question_for_low_confidence_guess(top1: dict[str, Any]) -> str:
    """
    When GUESS is blocked (top-1 below threshold), fall back to a QUESTION
    tied to the player's own top-1 candidate — not a generic template.
    """
    name = canonical_candidate_name(str(top1.get("name", "")).strip())
    if not name:
        return "Is the hidden person a public figure?"
    return f"Is the hidden person {name}?"


def normalize_candidate_key(name: str) -> str:
    return config.normalize_entity_name(canonical_candidate_name(name))


def merge_aliases_within_distribution(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Sum probabilities for alias names within one candidate distribution."""
    if not candidates:
        return []

    buckets: dict[str, float] = {}
    for candidate in candidates:
        raw_name = str(candidate.get("name", "")).strip()
        if not raw_name:
            continue
        key = normalize_candidate_key(raw_name)
        buckets[key] = buckets.get(key, 0.0) + float(candidate.get("probability", 0))

    merged = [
        {"name": key, "probability": probability}
        for key, probability in buckets.items()
    ]
    merged.sort(key=lambda item: item["probability"], reverse=True)
    return merged[:5]


def aggregate_agent_top5_lists(
    agent_top5_lists: list[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """
    Merge aliases within each agent by summation, then average across agents.
    """
    if not agent_top5_lists:
        return []

    per_agent_merged = [
        {item["name"]: item["probability"] for item in merge_aliases_within_distribution(top5)}
        for top5 in agent_top5_lists
    ]
    if not per_agent_merged:
        return []

    keys = set()
    for distribution in per_agent_merged:
        keys.update(distribution.keys())

    aggregated = [
        {
            "name": key,
            "probability": sum(dist.get(key, 0.0) for dist in per_agent_merged) / len(per_agent_merged),
        }
        for key in keys
    ]
    aggregated.sort(key=lambda item: item["probability"], reverse=True)
    return aggregated[:5]
