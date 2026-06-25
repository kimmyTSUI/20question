"""Candidate aggregation helpers for single-player and MAS debate runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import config


@dataclass(frozen=True)
class CandidateVote:
    name: str
    normalized_name: str
    rank_score: int
    top1_votes: int
    supporting_players: list[str]
    rank_positions: dict[str, int]


def canonical_candidate_name(name: str) -> str:
    """Normalize candidate names for aggregation only."""
    cleaned = str(name).strip()
    if cleaned.lower().startswith("the "):
        cleaned = cleaned[4:].strip()
    return cleaned


def normalize_candidate_key(name: str) -> str:
    """Lower-case merge key used for internal candidate equality checks."""
    return config.normalize_entity_name(canonical_candidate_name(name))


def _extract_top5_names(top5: list[Any]) -> list[str]:
    names: list[str] = []
    for item in top5:
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, dict):
            raw_name = item.get("name", "")
            names.append(str(raw_name))
        else:
            raise ValueError("Candidate item must be string or object with name")
    return [name for name in map(str.strip, names) if name]


def merge_aliases_within_distribution(
    candidates: list[dict[str, Any]] | list[str],
) -> list[dict[str, Any]]:
    """Backward-compatible alias merge returning ranked string-like candidate rows.

    This helper keeps the previous return shape but now supports plain name strings.
    """
    buckets: dict[str, dict[str, Any]] = {}
    for raw in candidates:
        if isinstance(raw, dict):
            name = str(raw.get("name", "")).strip()
        else:
            name = str(raw).strip()
        if not name:
            continue
        key = normalize_candidate_key(name)
        if key not in buckets:
            buckets[key] = {"name": canonical_candidate_name(name), "rank": 0}
        buckets[key]["rank"] += 1

    ordered = sorted(buckets.values(), key=lambda item: (-item["rank"], item["name"]))
    return [{"name": item["name"], "count": item["rank"]} for item in ordered]


def build_ranked_candidate_board(
    proposals: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate top-5 candidates into Borda-style ranked vote buckets."""
    if not proposals:
        return []

    buckets: dict[str, dict[str, Any]] = {}
    rank_points = [5, 4, 3, 2, 1]

    for proposal in proposals:
        player = str(proposal.get("player") or proposal.get("agent", "")).strip()
        if not player:
            continue
        top5 = proposal.get("top5_candidates", []) or []
        names = _extract_top5_names(top5)

        for rank, name in enumerate(names[:5]):
            normalized = normalize_candidate_key(name)
            if not normalized:
                continue
            bucket = buckets.setdefault(
                normalized,
                {
                    "candidate": canonical_candidate_name(name),
                    "rank_score": 0,
                    "top1_votes": 0,
                    "supporting_players": [],
                    "rank_positions": {},
                },
            )
            points = rank_points[min(rank, len(rank_points) - 1)]
            bucket["rank_score"] = bucket["rank_score"] + points
            if rank == 0:
                bucket["top1_votes"] = bucket.get("top1_votes", 0) + 1
            bucket["rank_positions"][player] = rank + 1
            if player not in bucket["supporting_players"]:
                bucket["supporting_players"].append(player)

    board = []
    for _, payload in buckets.items():
        payload_copy = dict(payload)
        payload_copy["supporting_players"] = list(payload_copy["supporting_players"])
        board.append(payload_copy)

    board.sort(
        key=lambda item: (
            -int(item.get("rank_score", 0)),
            -int(item.get("top1_votes", 0)),
            item.get("candidate", ""),
        )
    )
    return board[:5]


def top1_candidate(proposal: dict[str, Any]) -> str:
    """Return the player top-1 candidate name if available, else empty string."""
    top5 = proposal.get("top5_candidates", [])
    if not top5:
        return ""
    first = top5[0]
    if isinstance(first, str):
        return canonical_candidate_name(first)
    if isinstance(first, dict):
        return canonical_candidate_name(str(first.get("name", "").strip()))
    return ""

def action_majority(payload: list[dict[str, str]]) -> dict[str, Any] | None:
    """Return simple majority action record for 3-player consensus-like checks."""
    if not payload:
        return None
    votes: dict[str, list[str]] = {}
    for item in payload:
        action = str(item.get("type", "")).upper().strip()
        player = str(item.get("player", item.get("agent", ""))).strip()
        if action not in {"GUESS", "QUESTION"} or not player:
            continue
        votes.setdefault(action, []).append(player)

    if not votes:
        return None

    if "GUESS" in votes and len(votes["GUESS"]) >= 2:
        return {
            "type": "GUESS",
            "vote_count": len(votes["GUESS"]),
            "supporting_players": votes["GUESS"],
            "minority_players": [
                item.get("player")
                for item in payload
                if str(item.get("type", "")).upper().strip() == "QUESTION"
                and item.get("player") is not None
            ],
        }
    if "QUESTION" in votes and len(votes["QUESTION"]) >= 2:
        return {
            "type": "QUESTION",
            "vote_count": len(votes["QUESTION"]),
            "supporting_players": votes["QUESTION"],
            "minority_players": [
                item.get("player")
                for item in payload
                if str(item.get("type", "")).upper().strip() == "GUESS"
                and item.get("player") is not None
            ],
        }
    # tie or incomplete -> keep deterministic but no majority
    items = [(k, len(v)) for k, v in votes.items()]
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    action, count = items[0]
    return {
        "type": action,
        "vote_count": count,
        "supporting_players": votes[action],
        "minority_players": [
            item.get("player")
            for item in payload
            if str(item.get("type", "")).upper().strip() != action
            and item.get("player") is not None
        ],
    }


def top1_majority(board: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not board:
        return None
    top1_votes = [
        (str(item.get("candidate", "")), int(item.get("top1_votes", 0)), item.get("supporting_players", []))
        for item in board
    ]
    if not top1_votes:
        return None
    top1_votes.sort(key=lambda item: (-item[1], item[0]))
    winner, vote_count, supporters = top1_votes[0]
    if not winner:
        return None
    if vote_count < 2:
        return {
            "candidate": winner,
            "vote_count": vote_count,
            "supporting_players": list(supporters),
            "minority_players": [
                str(item.get("candidate", "")) for item in board if item.get("candidate") != winner
            ],
        }
    all_players = ["A", "B", "C"]
    supporting = set(str(p) for p in supporters)
    return {
        "candidate": winner,
        "vote_count": vote_count,
        "supporting_players": list(supporting),
        "minority_players": [p for p in all_players if p not in supporting],
    }


def is_full_top1_consensus(
    proposals: list[dict[str, Any]],
    expected_action: str,
) -> bool:
    if not proposals or not expected_action:
        return False
    expected = expected_action.strip().upper()
    for proposal in proposals:
        if str(proposal.get("proposal", {}).get("type", "")).upper().strip() != expected:
            return False
    top1 = normalize_candidate_key(top1_candidate(proposals[0]))
    if not top1:
        return False
    for proposal in proposals[1:]:
        if normalize_candidate_key(top1_candidate(proposal)) != top1:
            return False
    return True
