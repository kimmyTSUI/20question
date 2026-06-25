"""Parse LLM JSON outputs for agent proposals, debate state, and judge responses."""

from __future__ import annotations

import json
import re
from typing import Any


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
        trimmed = content.strip()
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


def _normalize_candidates(candidates: Any) -> list[dict[str, Any]]:
    if not isinstance(candidates, list) or not candidates:
        raise ParseError("top5_candidates must be a non-empty list")

    normalized: list[dict[str, Any]] = []
    for item in candidates[:5]:
        if not isinstance(item, dict):
            raise ParseError("Each candidate must be an object")
        name = str(item.get("name", "")).strip()
        if not name:
            raise ParseError("Candidate name is required")
        try:
            probability = float(item.get("probability", 0))
        except (TypeError, ValueError) as exc:
            raise ParseError("Candidate probability must be numeric") from exc
        normalized.append({"name": name, "probability": probability})
    return normalized


def parse_agent_proposal(raw_text: str, *, agent_name: str | None = None) -> dict[str, Any]:
    """Parse single-agent or MAS agent proposal JSON."""
    data = extract_json_object(raw_text)
    if agent_name is not None:
        data_agent = str(data.get("agent", agent_name)).strip()
        if data_agent != agent_name:
            data["agent"] = agent_name
        else:
            data["agent"] = data_agent

    top5 = _normalize_candidates(data.get("top5_candidates"))
    proposal_raw = data.get("proposal")
    if not isinstance(proposal_raw, dict):
        raise ParseError("proposal must be an object")

    proposal = {
        "type": _normalize_action_type(
            proposal_raw.get("type", ""),
            content=str(proposal_raw.get("content", "")),
        ),
        "content": str(proposal_raw.get("content", "")).strip(),
    }
    if not proposal["content"]:
        raise ParseError("proposal content is required")

    top5_sorted = sorted(top5, key=lambda x: x["probability"], reverse=True)
    result = {
        "top5_candidates": top5,
        "top1": top5_sorted[0],
        "proposal": proposal,
    }
    if agent_name is not None:
        result["agent"] = agent_name
    return result


def parse_single_revision(
    raw_text: str,
    *,
    previous: dict[str, Any],
) -> dict[str, Any]:
    """Parse single-agent self-refinement JSON (includes ``submit`` flag)."""
    del previous  # reserved for future keep-unchanged semantics
    data = extract_json_object(raw_text)
    submit = bool(data.get("submit", False))
    result = parse_agent_proposal(raw_text)
    result["submit"] = submit
    return result


def parse_agent_revision(
    raw_text: str,
    *,
    agent_name: str,
    previous: dict[str, Any],
) -> dict[str, Any]:
    """Parse post-debate agent revision JSON (includes ``updated`` flag)."""
    data = extract_json_object(raw_text)
    updated = bool(data.get("updated", True))
    if not updated:
        result = {
            "agent": agent_name,
            "top5_candidates": list(previous["top5_candidates"]),
            "top1": dict(previous["top1"]),
            "proposal": dict(previous["proposal"]),
            "updated": False,
        }
        return result

    result = parse_agent_proposal(raw_text, agent_name=agent_name)
    result["updated"] = True
    return result


def truncate_words(text: str, max_words: int = 30) -> str:
    words = text.strip().split()
    if len(words) <= max_words:
        return text.strip()
    return " ".join(words[:max_words])


def parse_debate_state(raw_text: str) -> dict[str, Any]:
    """Parse MAS debate shared state and final action."""
    data = extract_json_object(raw_text)

    action_dist = data.get("action_distribution")
    if not isinstance(action_dist, dict):
        raise ParseError("action_distribution must be an object")

    candidate_distribution = _normalize_candidates(data.get("candidate_distribution"))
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
        try:
            score = float(item.get("score", 0))
        except (TypeError, ValueError) as exc:
            raise ParseError("question score must be numeric") from exc
        question_ranking.append({"question": question, "score": score})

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
            agent = str(item.get("agent", "")).strip()
            position_raw = str(item.get("position", "")).strip()
            position = _normalize_action_type(
                position_raw,
                content=str(item.get("content", "")),
            ) if position_raw else "QUESTION"
            content = truncate_words(str(item.get("content", "")).strip())
            if not agent or not content:
                raise ParseError("discussion requires agent and content")
            discussion.append({"agent": agent, "position": position, "content": content})

    return {
        "action_distribution": {
            "GUESS": float(action_dist.get("GUESS", 0)),
            "QUESTION": float(action_dist.get("QUESTION", 0)),
        },
        "candidate_distribution": candidate_distribution,
        "question_ranking": question_ranking,
        "discussion": discussion,
        "consensus": bool(data.get("consensus", False)),
        "final_action": final_action,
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
