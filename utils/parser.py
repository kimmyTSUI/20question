"""Parse LLM JSON outputs for proposals, debate updates, and judge replies."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from utils.guess_rules import top1_candidate


class ParseError(ValueError):
    """Raised when LLM output cannot be parsed into the expected structure."""


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from raw LLM text."""
    if not text or not text.strip():
        raise ParseError("Empty LLM response")

    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            cleaned = cleaned[start : end + 1]

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ParseError(f"Invalid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ParseError("Expected a JSON object")
    return data


_ACTION_TYPE_ALIASES: dict[str, str] = {
    "ASK": "QUESTION",
    "CLARIFY": "QUESTION",
    "NEUTRAL": "QUESTION",
    "NONE": "QUESTION",
    "UNDECIDED": "QUESTION",
    "WAIT": "QUESTION",
}


def _normalize_action_type(value: str, *, content: str = "") -> str:
    action = str(value).strip().upper()
    ambiguous = not action or action in {
        "GUESS OR QUESTION",
        "GUESS/QUESTION",
        "GUESS | QUESTION",
    }
    if ambiguous:
        trimmed = str(content).strip()
        if trimmed.endswith("?"):
            action = "QUESTION"
        elif trimmed:
            action = "GUESS"
        else:
            action = "QUESTION"
    action = _ACTION_TYPE_ALIASES.get(action, action)
    if action not in {"GUESS", "QUESTION"}:
        raise ParseError(f"Invalid action type: {value}")
    return action


def _normalize_candidate(item: Any) -> str:
    if isinstance(item, str):
        name = item
    elif isinstance(item, dict):
        name = item.get("name", "")
        if not name:
            name = item.get("candidate", "")
    else:
        raise ParseError("Each top5 candidate must be a string or an object")

    name = str(name).strip()
    if not name:
        raise ParseError("Candidate name is required")
    return name


def _normalize_candidates(candidates: Any) -> list[str]:
    if not isinstance(candidates, list) or not candidates:
        raise ParseError("top5_candidates must be a non-empty list")

    normalized: list[str] = []
    for item in candidates[:5]:
        normalized.append(_normalize_candidate(item))
    return normalized


def _normalize_top5_field(data: dict[str, Any], *, fallback_key: str | None = None) -> list[str]:
    if "top5_candidates" in data:
        return _normalize_candidates(data.get("top5_candidates"))
    if fallback_key and fallback_key in data:
        return _normalize_candidates(data.get(fallback_key))
    raise ParseError("top5_candidates is required")


def _normalize_player(data: dict[str, Any], *, player_name: str | None = None) -> str:
    player = str(data.get("player", data.get("agent", ""))).strip()
    if player_name is not None:
        if not player:
            player = player_name
        # Keep prompt field stable, but never trust a wrong agent/player id.
        elif player != player_name:
            player = player_name
    return player


def parse_agent_proposal(
    raw_text: str,
    *, 
    player_name: str | None = None,
) -> dict[str, Any]:
    """Parse one independent proposal JSON from a player."""
    data = extract_json_object(raw_text)

    player = _normalize_player(data, player_name=player_name)
    top5 = _normalize_top5_field(data)

    proposal_raw = data.get("proposal", data.get("action"))
    if not isinstance(proposal_raw, dict):
        raise ParseError("proposal must be an object")

    proposal_type = _normalize_action_type(
        proposal_raw.get("type", ""),
        content=str(proposal_raw.get("content", "")),
    )
    content = str(proposal_raw.get("content", "")).strip()
    if not content:
        raise ParseError("proposal content is required")

    result = {
        "player": player,
        "top5_candidates": top5,
        "top1": top5[0],
        "proposal": {
            "type": proposal_type,
            "content": content,
        },
    }
    return result


def parse_single_revision(
    raw_text: str,
    *, 
    previous: dict[str, Any],
) -> dict[str, Any]:
    """Parse single-agent self-refinement JSON."""
    data = extract_json_object(raw_text)
    submit = bool(data.get("submit", False))
    parsed = parse_agent_proposal(raw_text, player_name=str(previous.get("player", "")) or None)
    parsed["submit"] = submit
    # Keep compatibility with previous shape if callers need it.
    parsed["previous"] = dict(previous)
    return parsed


def parse_agent_revision(
    raw_text: str,
    *,
    player_name: str,
    previous: dict[str, Any],
) -> dict[str, Any]:
    """Parse post-debate revision JSON supporting decision or legacy updated fields."""
    data = extract_json_object(raw_text)

    decision = str(data.get("decision", "")).strip().upper()
    if not decision:
        # Backward-compatible legacy payload
        updated = bool(data.get("updated", True))
        decision = "ADJUST" if updated else "KEEP"
    elif decision not in {"KEEP", "ADJUST"}:
        raise ParseError(f"Invalid decision: {data.get('decision')}")

    if decision == "KEEP":
        return {
            "player": player_name,
            "top5_candidates": list(previous.get("top5_candidates", [])),
            "top1": previous.get("top1", ""),
            "proposal": dict(previous.get("proposal", {})),
            "decision": "KEEP",
        }

    proposal = dict(previous.get("proposal", {}))
    top5 = list(previous.get("top5_candidates", []))
    if "proposal" in data or "action" in data:
        updated = parse_agent_proposal(raw_text, player_name=player_name)
        proposal = updated.get("proposal", proposal)
        top5 = updated.get("top5_candidates", top5)

    changes = data.get("changes")
    parsed_changes: dict[str, Any] = {}
    if isinstance(changes, dict):
        if "question_id" in changes and str(changes.get("question_id")).strip():
            parsed_changes["question_id"] = str(changes.get("question_id")).strip()
        if "question" in changes and str(changes.get("question")).strip():
            parsed_changes["question"] = str(changes.get("question")).strip()

    return {
        "player": player_name,
        "top5_candidates": top5,
        "top1": top1_candidate({"top5_candidates": top5}),
        "proposal": proposal,
        "decision": "ADJUST",
        "changes": parsed_changes,
    }


def parse_debate_state(raw_text: str) -> dict[str, Any]:
    """Parse MAS shared-state payloads if they are used by tooling."""
    data = extract_json_object(raw_text)

    action_distribution = data.get("action_distribution")
    if not isinstance(action_distribution, dict):
        raise ParseError("action_distribution must be an object")

    candidate_distribution_raw = data.get("candidate_distribution")
    if not isinstance(candidate_distribution_raw, list):
        raise ParseError("candidate_distribution must be a list")
    candidate_distribution: list[dict[str, Any]] = []
    for item in candidate_distribution_raw[:5]:
        if isinstance(item, dict):
            candidate_name = _normalize_candidate(item)
        elif isinstance(item, str):
            candidate_name = str(item).strip()
        else:
            raise ParseError("candidate_distribution items must be objects or strings")
        candidate_distribution.append({"name": candidate_name})

    question_ranking_raw = data.get("question_ranking")
    if not isinstance(question_ranking_raw, list):
        raise ParseError("question_ranking must be a list")
    question_ranking: list[dict[str, Any]] = []
    for item in question_ranking_raw:
        if not isinstance(item, dict):
            raise ParseError("Each question ranking item must be an object")
        question = str(item.get("question", "")).strip()
        if not question:
            raise ParseError("question ranking requires question text")
        question_ranking.append({"question": question})

    final_action_raw = data.get("final_action")
    if not isinstance(final_action_raw, dict):
        raise ParseError("final_action must be an object")

    final_action = {
        "type": _normalize_action_type(
            final_action_raw.get("type", ""),
            content=str(final_action_raw.get("content", "")),
        ),
        "content": str(final_action_raw.get("content", "")).strip(),
    }
    if not final_action["content"]:
        raise ParseError("final_action content is required")

    discussion_raw = data.get("discussion")
    if discussion_raw is None:
        discussion: list[dict[str, str]] = []
    elif not isinstance(discussion_raw, list):
        raise ParseError("discussion must be a list")
    else:
        discussion = []
        for item in discussion_raw:
            if not isinstance(item, dict):
                raise ParseError("Each discussion item must be an object")
            agent = str(item.get("agent", item.get("player", ""))).strip()
            position_raw = str(item.get("position", item.get("type", ""))).strip()
            position = (
                _normalize_action_type(
                    position_raw,
                    content=str(item.get("content", "")),
                )
                if position_raw
                else "QUESTION"
            )
            content = str(item.get("content", "")).strip()
            if not content or not agent:
                raise ParseError("discussion requires agent/player and content")
            discussion.append({"agent": agent, "position": position, "content": content})

    checksum = hashlib.md5(
        json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    return {
        "action_distribution": {
            "GUESS": float(action_distribution.get("GUESS", 0)),
            "QUESTION": float(action_distribution.get("QUESTION", 0)),
        },
        "candidate_distribution": candidate_distribution,
        "question_ranking": question_ranking,
        "discussion": discussion,
        "consensus": bool(data.get("consensus", False)),
        "final_action": final_action,
        "checksum": checksum,
    }


def parse_judge_answer(raw_text: str) -> dict[str, str]:
    """Parse judge response to a yes/no question."""
    data = extract_json_object(raw_text)
    answer = str(data.get("answer", "")).strip().upper()
    if answer not in {"YES", "NO", "UNKNOWN"}:
        raise ParseError(f"Invalid judge answer: {answer}")
    return {"answer": answer}


def parse_guess_result(raw_text: str) -> dict[str, bool]:
    """Parse judge response to a guess."""
    data = extract_json_object(raw_text)
    if "correct" not in data:
        raise ParseError("Guess result must include 'correct'")
    return {"correct": bool(data["correct"])}
