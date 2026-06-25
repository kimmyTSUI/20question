"""Question clustering helpers used by MAS debate vote boards."""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Any
import warnings

try:  # pragma: no cover - optional at runtime
    from bert_score import score as bert_score
except Exception:  # pragma: no cover
    bert_score = None


_BERTSCORE_INITIALIZATION_WARNING = (
    r"Some weights of .* were not initialized from the model checkpoint at .* and are newly initialized"
)

warnings.filterwarnings(
    "ignore",
    message=_BERTSCORE_INITIALIZATION_WARNING,
    category=UserWarning,
)
for _logger_name in ("transformers", "transformers.modeling_utils", "transformers.models"):
    logging.getLogger(_logger_name).setLevel(logging.ERROR)


def _normalize_question(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def _fallback_similarity(a: str, b: str) -> float:
    a_norm = _normalize_question(a)
    b_norm = _normalize_question(b)
    if not a_norm or not b_norm:
        return 0.0
    if a_norm == b_norm:
        return 1.0
    set_a = set(re.findall(r"[a-z0-9]+", a_norm))
    set_b = set(re.findall(r"[a-z0-9]+", b_norm))
    if not set_a or not set_b:
        return 0.0
    overlap = len(set_a & set_b)
    return overlap / max(len(set_a), len(set_b))


def _is_yes_no_question(text: str) -> bool:
    return str(text).strip().endswith("?")


def question_bertscore_f1(text_a: str, text_b: str) -> float:
    """Compute BERTScore F1 with deterministic fallback when unavailable."""
    if not text_a or not text_b:
        return 0.0
    if bert_score is None:
        return _fallback_similarity(text_a, text_b)

    # BERTScore expects batched input.
    # Use a stable default model and silence non-fatal pretrain checkpoint warnings.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Some weights of .* were not initialized from the model checkpoint at .* and are newly initialized",
            category=UserWarning,
        )
        _, _, f1 = bert_score(
            [text_a],
            [text_b],
            lang="en",
            model_type="roberta-base",
            verbose=False,
        )
    value = float(f1[0].item())
    return max(0.0, min(1.0, value))


@lru_cache(maxsize=4096)
def _cached_similarity(a: str, b: str, threshold: float) -> float:  # noqa: ARG001
    del threshold
    return question_bertscore_f1(a, b)


def build_question_clusters(
    questions: list[dict[str, Any]],
    *,
    threshold: float = 0.85,
    player_order: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Cluster questions by complete-linkage with pairwise BERTScore F1 threshold."""
    if not questions:
        return []

    if player_order is None:
        player_order = ["A", "B", "C"]

    clusters: list[dict[str, Any]] = []
    for item in questions:
        player = str(item.get("player", "")).strip()
        text = str(item.get("question", "")).strip()
        if not player or not text:
            continue

        placed = False
        for cluster in clusters:
            can_place = True
            for existing_question in cluster["variants"]:
                if _cached_similarity(existing_question, text, threshold) < threshold:
                    can_place = False
                    break
            if can_place:
                cluster["variants"].append(text)
                cluster["supporting_players"].append(player)
                cluster["votes"] += 1
                placed = True
                break

        if not placed:
            clusters.append(
                {
                    "variants": [text],
                    "supporting_players": [player],
                    "votes": 1,
                }
            )

    final_clusters: list[dict[str, Any]] = []
    for idx, cluster in enumerate(clusters, start=1):
        variants = cluster["variants"]
        players = cluster["supporting_players"]

        exact_counts: dict[str, int] = {}
        for variant in variants:
            exact_counts[_normalize_question(variant)] = exact_counts.get(
                _normalize_question(variant),
                0,
            ) + 1

        representative = variants[0]
        sorted_exact = sorted(
            exact_counts.items(),
            key=lambda item: (-item[1], len(item[0]), item[0]),
        )
        top_exact_count = sorted_exact[0][1]
        if top_exact_count > 1:
            duplicate_candidates = {
                key
                for key, count in sorted_exact
                if count == top_exact_count
            }
            candidate_variants = [
                v for v in variants if _normalize_question(v) in duplicate_candidates
            ]
            if candidate_variants:
                representative = sorted(
                    candidate_variants,
                    key=lambda v: (len(v), v),
                )[0]
        else:
            yes_no_variants = [v for v in variants if _is_yes_no_question(v)]
            if yes_no_variants:
                representative = sorted(yes_no_variants, key=len)[0]

        # deterministic tie break by player order for repeated variants
        # if several variants are equally common and legal, keep one from earliest player.
        player_rank = {name: idx for idx, name in enumerate(player_order)}
        if representative == variants[0]:
            candidate_variants = [
                variants[i]
                for i, p in enumerate(players)
                if _normalize_question(variants[i]) in {
                    _normalize_question(variant)
                    for variant in variants
                    if exact_counts[_normalize_question(variant)] == top_exact_count
                }
            ]
            if candidate_variants:
                sorted_candidates = sorted(
                    candidate_variants,
                    key=lambda v: (
                        player_rank.get(players[variants.index(v)], 999),
                        len(v),
                        v,
                    ),
                )
                representative = sorted_candidates[0]

        pairwise_scores: dict[str, float] = {}
        if len(variants) > 1:
            for i, left in enumerate(variants):
                for j in range(i + 1, len(variants)):
                    right = variants[j]
                    score = _cached_similarity(left, right, threshold)
                    left_player = players[i]
                    right_player = players[j]
                    key = f"{left_player}-{right_player}" if left_player <= right_player else f"{right_player}-{left_player}"
                    pairwise_scores[key] = score

        final_clusters.append(
            {
                "cluster_id": f"Q{idx}",
                "representative_question": representative,
                "votes": int(cluster["votes"]),
                "supporting_players": players,
                "variants": variants,
                "pairwise_bertscore_f1": pairwise_scores,
            }
        )

    final_clusters.sort(key=lambda item: (-item["votes"], item["cluster_id"]))
    return final_clusters
