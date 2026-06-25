"""Multi-agent debate (MASDebate) player for 20 Questions."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import config
from agents.judge import Judge
from agents.deepseek_client import create_llm_client
from agents.llm_client import LLMClient
from prompts.masPrompt_person import (
    agent_revision_system_prompt,
    agent_revision_user_prompt,
    agent_system_prompt,
    agent_user_prompt,
)
from utils.guess_rules import build_ranked_candidate_board, top1_majority, top1_candidate
from utils.history import GameHistory
from utils.parser import (
    ParseError,
    parse_agent_proposal,
    parse_agent_revision,
)


@dataclass(frozen=True)
class MASAgent:
    name: str
    llm_client: LLMClient


_PLAYER_ORDER = ["A", "B", "C"]

def _normalize_text(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def _seed_for_turn(sample_id: str, turn: int, suffix: str) -> int:
    material = f"{config.RANDOM_SEED}|{sample_id}|{turn}|{suffix}"
    digest = hashlib.md5(material.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _compact_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def _build_question_id(index: int) -> str:
    return f"Q{index}"


def _build_question_board(proposals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    board: list[dict[str, Any]] = []
    board_keys: dict[str, int] = {}

    for proposal in proposals:
        if str(proposal.get("proposal", {}).get("type", "")).upper().strip() != "QUESTION":
            continue
        player = str(proposal.get("player", "")).strip()
        question = str(proposal.get("proposal", {}).get("content", "")).strip()
        if not player or not question:
            continue

        norm_question = _normalize_text(question)
        if norm_question in board_keys:
            index = board_keys[norm_question]
            board[index]["votes"] = int(board[index].get("votes", 0)) + 1
            if player not in board[index]["supporting_players"]:
                board[index]["supporting_players"].append(player)
            continue

        board.append(
            {
                "question_id": _build_question_id(len(board) + 1),
                "question": question,
                "proposed_by": player,
                "votes": 1,
                "supporting_players": [player],
                "already_asked": False,
                "valid_yes_no": question.endswith("?"),
            }
        )
        board_keys[norm_question] = len(board) - 1

    return board


def _lookup_question_text_by_id(
    question_board: list[dict[str, Any]],
    question_id: str,
) -> str | None:
    target = str(question_id).strip().upper()
    for item in question_board:
        if str(item.get("question_id", "")).strip().upper() == target:
            return str(item.get("question"))
    return None


def _snapshot_proposals(proposals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "player": proposal.get("player"),
            "top5_candidates": list(proposal.get("top5_candidates") or []),
            "proposal": dict(proposal.get("proposal") or {}),
        }
        for proposal in proposals
    ]


def _action_board(proposals: list[dict[str, Any]]) -> dict[str, Any]:
    action_votes: dict[str, list[str]] = {}
    for proposal in proposals:
        action = str(proposal.get("proposal", {}).get("type", "")).upper().strip() or "QUESTION"
        player = str(proposal.get("player", ""))
        if action not in {"GUESS", "QUESTION"}:
            action = "QUESTION"
        action_votes.setdefault(action, []).append(player)

    board: dict[str, Any] = {}
    for action in ["QUESTION", "GUESS"]:
        players = action_votes.get(action, [])
        board[action] = {
            "votes": len(players),
            "supporting_players": players,
        }

    if action_votes:
        # deterministic majority tie: GUESS wins only with strict > tie support.
        sorted_actions = sorted(
            board.items(),
            key=lambda item: (-item[1]["votes"], item[0] == "QUESTION", item[0]),
        )
        board["majority_action"] = sorted_actions[0][0]
    else:
        board["majority_action"] = "QUESTION"

    return board


def _top1_action_consensus(proposals: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not proposals:
        return None
    counts: dict[str, list[str]] = {}
    for proposal in proposals:
        action = str(proposal.get("proposal", {}).get("type", "")).strip().upper()
        counts.setdefault(action, []).append(str(proposal.get("player", "")))

    for action, players in counts.items():
        if len(players) >= 2:
            minority = [
                p
                for p in _PLAYER_ORDER
                if p not in players
            ]
            return {
                "type": action,
                "vote_count": len(players),
                "supporting_players": players,
                "minority_players": [p for p in minority if p],
            }
    # no clear majority, but still keep a deterministic record
    sorted_votes = sorted(counts.items(), key=lambda item: (-len(item[1]), item[0]))
    if not sorted_votes:
        return None
    action, players = sorted_votes[0]
    minority = [p for p in _PLAYER_ORDER if p not in players]
    return {
        "type": action,
        "vote_count": len(players),
        "supporting_players": players,
        "minority_players": minority,
    }


def _majority_records_from_board(
    board: dict[str, Any],
    proposals: list[dict[str, Any]],
    round_id: int,
) -> dict[str, Any]:
    action_record = _top1_action_consensus(proposals)

    candidate_board = board["candidate_board"]
    question_board = board["question_board"]

    top1_record = top1_majority(candidate_board)
    if top1_record is not None and top1_record.get("vote_count", 0) >= 2:
        top1_record = {
            k: top1_record[k]
            for k in {"candidate", "vote_count", "supporting_players", "minority_players"}
            if k in top1_record
        }
    else:
        top1_record = None

    content_record: dict[str, Any] | None = None
    if action_record and action_record["type"] == "GUESS":
        content_record = top1_record
        if content_record is not None:
            content_record = {
                "type": "GUESS",
                "content": content_record.get("candidate"),
                **{
                    "vote_count": content_record.get("vote_count", 0),
                    "supporting_players": content_record.get("supporting_players", []),
                    "minority_players": content_record.get("minority_players", []),
                },
            }
        else:
            content_record = {
                "type": "GUESS",
                "content": None,
                "vote_count": 0,
                "supporting_players": [],
                "minority_players": list(_PLAYER_ORDER),
            }
    elif action_record and action_record["type"] == "QUESTION" and question_board:
        sorted_questions = sorted(
            question_board,
            key=lambda item: (-int(item.get("votes", 0)), item.get("question_id", "")),
        )
        top_question = sorted_questions[0]
        top_votes = int(top_question.get("votes", 0))
        if top_votes >= 2:
            content_record = {
                "type": "QUESTION",
                "question_id": top_question.get("question_id"),
                "content": top_question.get("question"),
                "vote_count": top_votes,
                "supporting_players": list(top_question.get("supporting_players", [])),
                "minority_players": [
                    p
                    for p in _PLAYER_ORDER
                    if p not in top_question.get("supporting_players", [])
                ],
            }

    unresolved_focus = None
    if (
        action_record
        and action_record.get("vote_count", 0) >= 2
        and action_record.get("type") == "QUESTION"
        and content_record is None
    ):
        unresolved_focus = "question_content"

    return {
        "round": round_id,
        "full_consensus": bool(
            bool(action_record and action_record["vote_count"] >= 2)
        ),
        "focus": unresolved_focus,
        "action_majority": action_record,
        "top1_majority": top1_record,
        "content_majority": content_record,
    }


def _build_shared_vote_board(
    proposals: list[dict[str, Any]],
    *,
    turn: int,
) -> dict[str, Any]:
    del turn
    board_action = _action_board(proposals)
    board_candidates = build_ranked_candidate_board(proposals)
    question_board = _build_question_board(proposals)

    return {
        "action_board": board_action,
        "candidate_board": board_candidates,
        "question_board": question_board,
    }


def _proposal_content_key(
    proposal: dict[str, Any],
    question_board: list[dict[str, Any]],
) -> str:
    action = str(proposal.get("proposal", {}).get("type", "")).upper().strip()
    if action == "GUESS":
        return _normalize_text(top1_candidate(proposal))

    content = str(proposal.get("proposal", {}).get("content", "")).strip()
    if not content:
        return ""
    norm_content = _normalize_text(content)
    for item in question_board:
        if _normalize_text(str(item.get("question", ""))) == norm_content:
            return str(item.get("question_id", ""))
    return norm_content


def _full_consensus(proposals: list[dict[str, Any]], shared_board: dict[str, Any]) -> bool:
    if len(proposals) < 2:
        return False

    actions = {
        str(proposal.get("proposal", {}).get("type", "")).upper().strip()
        for proposal in proposals
    }
    if len(actions) != 1:
        return False

    top1 = {config.normalize_entity_name(top1_candidate(proposal)) for proposal in proposals}
    if len(top1) != 1:
        return False

    content_keys = {
        _proposal_content_key(proposal, shared_board["question_board"]) for proposal in proposals
    }
    if len(content_keys) != 1:
        return False
    return True


def _build_team_preview(
    shared_board: dict[str, Any],
    *,
    force_guess: bool,
) -> dict[str, Any]:
    if force_guess or shared_board["action_board"].get("majority_action") == "GUESS":
        candidate_board = shared_board["candidate_board"]
        if candidate_board:
            return {
                "type": "GUESS",
                "content": candidate_board[0].get("candidate"),
            }
    question_board = shared_board["question_board"]
    if question_board:
        sorted_questions = sorted(
            question_board,
            key=lambda item: (-int(item.get("votes", 0)), item.get("question_id", "")),
        )
        return {
            "type": "QUESTION",
            "content": sorted_questions[0].get("question", ""),
        }
    if shared_board["candidate_board"]:
        return {
            "type": "GUESS",
            "content": shared_board["candidate_board"][0].get("candidate", ""),
        }
    return {"type": "QUESTION", "content": "Is the hidden person public figure?"}


def _runoff_vote(
    options: list[str],
    proposal_choice: dict[str, Any],
    is_question: bool,
    option_id_map: dict[str, str] | None = None,
) -> dict[str, list[str]]:
    if not options:
        return {}

    candidate_set = {_normalize_text(v) for v in options}
    votes: dict[str, list[str]] = {opt: [] for opt in options}
    normalized_option_id_map: dict[str, str] = {}
    if option_id_map:
        normalized_option_id_map = {
            _normalize_text(str(option_id)): str(question_text)
            for option_id, question_text in option_id_map.items()
        }

    for player in _PLAYER_ORDER:
        preferred = proposal_choice.get(player, "")
        key = _normalize_text(preferred)
        if is_question:
            if key in normalized_option_id_map:
                votes[normalized_option_id_map[key]].append(player)
            elif key in candidate_set:
                votes[next(opt for opt in options if _normalize_text(opt) == key)].append(
                    player
                )
            else:
                votes[options[0]].append(player)
            continue

        # candidate mode
        if key in candidate_set:
            for option in options:
                if _normalize_text(option) == key:
                    votes[option].append(player)
                    break
        else:
            votes[options[0]].append(player)

    return votes


def _pick_runoff_option(
    proposal_board: list[dict[str, Any]],
    proposals: list[dict[str, Any]],
    *,
    mode: str,
    is_forced: bool,
    sample_id: str,
    turn: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if mode == "GUESS":
        if not proposal_board:
            return {"type": "GUESS", "content": ""}, None

        max_score = max(int(item.get("rank_score", 0)) for item in proposal_board)
        runoff_options = [
            item.get("candidate", "") for item in proposal_board if int(item.get("rank_score", 0)) == max_score
        ]
        removed = [
            item.get("candidate")
            for item in proposal_board
            if int(item.get("rank_score", 0)) < max_score
        ]

        preference = {
            p: _normalize_text(top1_candidate(proposal))
            for p, proposal in ((str(pr.get("player", "")), pr) for pr in proposals)
        }
        runoff_votes = _runoff_vote(runoff_options, preference, is_question=False)
        sorted_votes = sorted(
            ((opt, len(voters)) for opt, voters in runoff_votes.items()),
            key=lambda item: (-item[1], item[0]),
        )
        top_score = sorted_votes[0][1]
        tied = [opt for opt, count in sorted_votes if count == top_score]

        final_seed = _seed_for_turn(sample_id, turn, "guess_runoff")
        rng = random.Random(final_seed)
        if len(tied) == 1:
            chosen = tied[0]
            tie_info = None
        else:
            chosen = rng.choice(tied)
            tie_info = {
                "tie_breaker": "seeded_random",
                "random_seed": final_seed,
                "tie_options": tied,
                "chosen_option": chosen,
            }

        final_resolution = {
            "reason": "no_full_consensus_after_5_rounds",
            "runoff_options": runoff_options,
            "runoff_votes": runoff_votes,
            "removed_low_vote_options": removed,
            "runoff_mode": "candidate_board",
            "random_seed": final_seed if tie_info else None,
        }
        if tie_info:
            final_resolution.update(tie_info)
        if is_forced:
            final_resolution["forced_guess"] = True
        return {"type": "GUESS", "content": chosen}, final_resolution

    # QUESTION mode
    if not proposal_board:
        return {"type": "QUESTION", "content": "Is the hidden person well known?"}, None

    max_votes = max(int(item.get("votes", 0)) for item in proposal_board)
    runoff_options = [
        item.get("question", "")
        for item in proposal_board
        if int(item.get("votes", 0)) == max_votes
    ]
    removed = [
        item.get("question")
        for item in proposal_board
        if int(item.get("votes", 0)) < max_votes
    ]

    preference: dict[str, str] = {}
    for proposal in proposals:
        player = str(proposal.get("player", ""))
        if str(proposal.get("proposal", {}).get("type", "")).upper() != "QUESTION":
            continue
        preference[player] = str(proposal.get("proposal", {}).get("content", "")).strip()

    option_id_map = {
        str(item.get("question_id", "")): str(item.get("question", ""))
        for item in proposal_board
        if item.get("question_id")
    }
    runoff_votes = _runoff_vote(
        runoff_options,
        preference,
        is_question=True,
        option_id_map=option_id_map,
    )
    sorted_votes = sorted(
        ((opt, len(voters)) for opt, voters in runoff_votes.items()),
        key=lambda item: (-item[1], item[0]),
    )
    top_score = sorted_votes[0][1]
    tied = [opt for opt, count in sorted_votes if count == top_score]

    final_seed = _seed_for_turn(sample_id, turn, "question_runoff")
    rng = random.Random(final_seed)
    if len(tied) == 1:
        chosen = tied[0]
        tie_info = None
    else:
        chosen = rng.choice(tied)
        tie_info = {
            "tie_breaker": "seeded_random",
            "random_seed": final_seed,
            "tie_options": tied,
            "chosen_option": chosen,
        }

    final_resolution = {
        "reason": "no_full_consensus_after_5_rounds",
        "runoff_options": runoff_options,
        "runoff_votes": runoff_votes,
        "removed_low_vote_options": removed,
        "runoff_mode": "question_board",
        "random_seed": final_seed if tie_info else None,
    }
    if tie_info:
        final_resolution.update(tie_info)
    if is_forced:
        final_resolution["forced_guess"] = True
    return {"type": "QUESTION", "content": chosen}, final_resolution


def _resolve_final_action(
    board: dict[str, Any],
    proposals: list[dict[str, Any]],
    majority_history: list[dict[str, Any]],
    *,
    is_forced_guess: bool,
    sample_id: str,
    turn: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    action_majority = None
    for item in reversed(majority_history):
        if item.get("action_majority") and int(item["action_majority"].get("vote_count", 0)) >= 2:
            action_majority = item["action_majority"]
            break

    if is_forced_guess:
        final_action, final_resolution = _pick_runoff_option(
            board["candidate_board"],
            proposals,
            mode="GUESS",
            is_forced=True,
            sample_id=sample_id,
            turn=turn,
        )
        if action_majority is not None:
            final_round = action_majority.get("round")
        else:
            final_round = (
                majority_history[-1].get("round")
                if majority_history
                else turn
            )
        final_resolution["used_majority_record_round"] = final_round
        final_resolution["reason"] = "forced_guess_turn_limit"
        return final_action, final_resolution

    if action_majority is None:
        final_action, final_resolution = _pick_runoff_option(
            board["candidate_board"],
            proposals,
            mode="GUESS",
            is_forced=False,
            sample_id=sample_id,
            turn=turn,
        )
        final_resolution["used_majority_record_round"] = (
            majority_history[-1].get("round") if majority_history else turn
        )
        return final_action, final_resolution

    if action_majority["type"] == "GUESS":
        final_action, final_resolution = _pick_runoff_option(
            board["candidate_board"],
            proposals,
            mode="GUESS",
            is_forced=False,
            sample_id=sample_id,
            turn=turn,
        )
        final_round = (
            action_majority.get("round")
            if action_majority.get("round") is not None
            else None
        )
        if final_round is None:
            final_round = (
                majority_history[-1].get("round") if majority_history else turn
            )
        final_resolution["used_majority_record_round"] = final_round
        final_resolution["reason"] = "no_full_consensus_after_5_rounds"
        return final_action, final_resolution

    final_action, final_resolution = _pick_runoff_option(
        board["question_board"],
        proposals,
        mode="QUESTION",
        is_forced=False,
        sample_id=sample_id,
        turn=turn,
    )
    final_resolution["used_majority_record_round"] = (
        action_majority.get("round")
        if action_majority is not None
        else (majority_history[-1].get("round") if majority_history else turn)
    )
    final_resolution["reason"] = "no_full_consensus_after_5_rounds"
    return final_action, final_resolution


def _parse_debate_round_context(
    shared_vote_board: dict[str, Any],
    proposals: list[dict[str, Any]],
    majority_record: dict[str, Any],
    team_preview: dict[str, Any],
) -> str:
    context = {
        "shared_vote_board": shared_vote_board,
        "current_majority_record": majority_record,
        "current_team_preview": team_preview,
        "other_players_current_proposals": _snapshot_proposals(proposals),
    }
    return _compact_json(context)


async def run_single_agent_async(
    debate: "MASDebate",
    agent: MASAgent,
    history: GameHistory,
    *,
    turn: int,
    sample_id: str,
) -> dict[str, Any]:
    history_snapshot = copy.deepcopy(history)
    try:
        response = await asyncio.to_thread(
            debate._agent_propose,
            agent,
            history_snapshot,
            turn=turn,
            sample_id=sample_id,
        )
        return {
            "agent_name": agent.name,
            "response": response,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "agent_name": agent.name,
            "response": None,
            "error": str(exc),
        }


async def run_agents_parallel(
    debate: "MASDebate",
    agents: list[MASAgent],
    history: GameHistory,
    *,
    turn: int,
    sample_id: str,
    max_concurrency: int | None = None,
) -> list[dict[str, Any]]:
    semaphore = asyncio.Semaphore(max_concurrency) if max_concurrency is not None else None

    async def run_with_limit(agent: MASAgent) -> dict[str, Any]:
        if semaphore is None:
            return await run_single_agent_async(
                debate,
                agent,
                history,
                turn=turn,
                sample_id=sample_id,
            )
        async with semaphore:
            return await run_single_agent_async(
                debate,
                agent,
                history,
                turn=turn,
                sample_id=sample_id,
            )

    return await asyncio.gather(*(run_with_limit(agent) for agent in agents))


async def run_single_agent_revision_async(
    debate: "MASDebate",
    agent: MASAgent,
    history: GameHistory,
    own_proposal: dict[str, Any],
    debate_context: str,
    *,
    debate_round_id: int,
    sample_id: str,
) -> dict[str, Any]:
    history_snapshot = copy.deepcopy(history)
    own_snapshot = copy.deepcopy(own_proposal)
    try:
        response = await asyncio.to_thread(
            debate._agent_revise,
            agent,
            history_snapshot,
            own_snapshot,
            debate_context,
            debate_round_id=debate_round_id,
            sample_id=sample_id,
        )
        return {
            "agent_name": agent.name,
            "response": response,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "agent_name": agent.name,
            "response": None,
            "error": str(exc),
        }


async def run_agents_revision_parallel(
    debate: "MASDebate",
    agents: list[MASAgent],
    history: GameHistory,
    proposals: list[dict[str, Any]],
    *,
    debate_context: str,
    debate_round_id: int,
    sample_id: str,
    max_concurrency: int | None = None,
) -> list[dict[str, Any]]:
    proposals_by_agent = {proposal["player"]: proposal for proposal in proposals}
    semaphore = asyncio.Semaphore(max_concurrency) if max_concurrency is not None else None

    async def run_with_limit(agent: MASAgent) -> dict[str, Any]:
        own_proposal = proposals_by_agent.get(agent.name)
        if own_proposal is None:
            return {
                "agent_name": agent.name,
                "response": None,
                "error": f"No proposal found for agent {agent.name}",
            }

        if semaphore is None:
            return await run_single_agent_revision_async(
                debate,
                agent,
                history,
                own_proposal,
                debate_context,
                debate_round_id=debate_round_id,
                sample_id=sample_id,
            )
        async with semaphore:
            return await run_single_agent_revision_async(
                debate,
                agent,
                history,
                own_proposal,
                debate_context,
                debate_round_id=debate_round_id,
                sample_id=sample_id,
            )

    return await asyncio.gather(*(run_with_limit(agent) for agent in agents))


def _merge_revision_outputs(
    proposals: list[dict[str, Any]],
    revision_outputs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    proposals_by_agent = {proposal["player"]: proposal for proposal in proposals}
    merged: list[dict[str, Any]] = []
    for output in revision_outputs:
        agent_name = output["agent_name"]
        response = output.get("response")
        if response is None:
            previous = proposals_by_agent.get(agent_name)
            if previous is not None:
                merged.append(previous)
            continue
        merged.append(response)
    if len(merged) != len(proposals):
        existing = {proposal["player"] for proposal in merged}
        for proposal in proposals:
            if proposal["player"] not in existing:
                merged.append(proposal)
    return merged


def _apply_revised_output(
    proposal: dict[str, Any],
    revision: dict[str, Any],
    shared_vote_board: dict[str, Any] | None,
) -> dict[str, Any]:
    if revision.get("decision") != "ADJUST":
        return proposal

    current = copy.deepcopy(proposal)
    if revision.get("top5_candidates") is not None:
        current["top5_candidates"] = list(revision.get("top5_candidates", []))
        current["top1"] = top1_candidate(current)

    next_proposal = dict(revision.get("proposal", current.get("proposal", {})))
    changes = revision.get("changes")
    if isinstance(changes, dict):
        if "question_id" in changes:
            board = []
            if isinstance(shared_vote_board, dict):
                board = list(shared_vote_board.get("question_board", []))
            question_text = _lookup_question_text_by_id(
                board,
                str(changes.get("question_id")),
            )
            if question_text is not None:
                next_proposal = {"type": "QUESTION", "content": question_text}
        elif "question" in changes:
            question_text = str(changes.get("question", "")).strip()
            if question_text:
                next_proposal = {"type": "QUESTION", "content": question_text}

    if next_proposal:
        current["proposal"] = next_proposal
    return current


def _format_revision_logs(
    revision_outputs: list[dict[str, Any]],
    *,
    proposals_before: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    before_by_agent = {proposal["player"]: proposal for proposal in proposals_before}
    logs: list[dict[str, Any]] = []
    for output in revision_outputs:
        agent_name = output["agent_name"]
        entry: dict[str, Any] = {"player": agent_name}
        if output.get("error"):
            entry["error"] = output["error"]
            previous = before_by_agent.get(agent_name)
            if previous is not None:
                entry["decision"] = "KEEP"
                entry["top5_candidates"] = previous.get("top5_candidates")
                entry["action"] = previous.get("proposal")
            logs.append(entry)
            continue

        response = output.get("response")
        if response is None:
            continue
        entry["decision"] = response.get("decision", "ADJUST")
        entry["top5_candidates"] = response.get("top5_candidates")
        entry["action"] = response.get("proposal")
        logs.append(entry)
    return logs


class MASDebate:
    """Multi-agent debate logic for one game sample."""

    def __init__(
        self,
        *,
        agents: list[MASAgent] | None = None,
        judge_llm_client: LLMClient | None = None,
        max_concurrency: int | None = None,
    ) -> None:
        if agents is None:
            agents = [
                MASAgent(
                    name=name,
                    llm_client=create_llm_client(
                        model=config.LLM_MODEL,
                        temperature=config.LLM_TEMPERATURE,
                        top_p=config.LLM_TOP_P,
                    ),
                )
                for name in config.MAS_AGENT_NAMES[: config.NUM_MAS_AGENTS]
            ]
        if not agents:
            raise ValueError("MASDebate requires at least one agent")

        self.agents = agents
        self.max_concurrency = max_concurrency
        self.judge_llm_client = judge_llm_client or create_llm_client(
            model=config.JUDGE_MODEL,
            temperature=config.JUDGE_TEMPERATURE,
            top_p=config.JUDGE_TOP_P,
        )

    @staticmethod
    def _agent_propose(
        agent: MASAgent,
        history: GameHistory,
        *,
        sample_id: str,
        turn: int,
    ) -> dict[str, Any] | None:
        user_prompt = agent_user_prompt.format(
            history_text=history.format_history_text(),
            player_name=agent.name,
            turn=turn,
            max_turns=config.MAX_TURNS,
        )
        raw = agent.llm_client.chat(
            system_prompt=agent_system_prompt.strip(),
            user_prompt=user_prompt.strip(),
        )
        try:
            parsed = parse_agent_proposal(raw, player_name=agent.name)
            if turn == config.MAX_TURNS and parsed["proposal"].get("type") == "QUESTION":
                original_action = dict(parsed.get("proposal", {}))
                parsed["proposal"] = {
                    "type": "GUESS",
                    "content": top1_candidate(parsed),
                }
                parsed["forced_guess_from_top1"] = True
                parsed["original_action"] = original_action
                parsed["forced_action"] = parsed["proposal"]
            return parsed
        except ParseError as exc:
            raise RuntimeError(
                f"Agent {agent.name} returned unparseable JSON: {exc}"
            ) from exc

    @staticmethod
    def _agent_revise(
        agent: MASAgent,
        history: GameHistory,
        own_proposal: dict[str, Any],
        debate_context: str,
        *,
        debate_round_id: int,
        sample_id: str,
    ) -> dict[str, Any]:
        del sample_id  # placeholder for future hook
        try:
            parsed_context = json.loads(debate_context)
        except (TypeError, json.JSONDecodeError):
            parsed_context = {}
        shared_vote_board = parsed_context.get("shared_vote_board")

        user_prompt = agent_revision_user_prompt.format(
            history_text=history.format_history_compact(),
            player_name=agent.name,
            debate_round_id=debate_round_id,
            max_debate_rounds=config.MAX_DEBATE_ROUNDS,
            shared_vote_board=debate_context,
        )
        raw = agent.llm_client.chat(
            system_prompt=agent_revision_system_prompt.strip(),
            user_prompt=user_prompt.strip(),
        )
        try:
            parsed = parse_agent_revision(
                raw,
                player_name=agent.name,
                previous=own_proposal,
            )
            revised = _apply_revised_output(
                proposal=own_proposal,
                revision=parsed,
                shared_vote_board=shared_vote_board if isinstance(shared_vote_board, dict) else None,
            )
            if debate_round_id > config.MAX_DEBATE_ROUNDS:
                revised["proposal"] = {
                    "type": "GUESS",
                    "content": top1_candidate(revised),
                }
            return revised
        except ParseError as exc:
            raise RuntimeError(
                f"Agent {agent.name} returned unparseable revision JSON: {exc}"
            ) from exc

    def _run_debate(
        self,
        *,
        history: GameHistory,
        proposals: list[dict[str, Any]],
        sample_id: str,
        turn: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], bool]:
        proposals = copy.deepcopy(proposals)
        debate_rounds: list[dict[str, Any]] = []
        majority_history: list[dict[str, Any]] = []
        is_forced_guess = turn == config.MAX_TURNS

        final_resolution: dict[str, Any] | None = None

        for round_id in range(1, config.MAX_DEBATE_ROUNDS + 1):
            shared_board = _build_shared_vote_board(proposals, turn=turn)
            majority_record = _majority_records_from_board(
                shared_board,
                proposals=proposals,
                round_id=round_id,
            )
            majority_record["round"] = round_id
            majority_history.append(majority_record)

            team_preview = _build_team_preview(
                shared_board,
                force_guess=is_forced_guess,
            )

            current_log: dict[str, Any] = {
                "round": round_id,
                "shared_vote_board": shared_board,
                "majority_record": majority_record,
                "full_consensus": _full_consensus(proposals, shared_board),
            }
            if current_log["full_consensus"]:
                final_action = {
                    "type": str(team_preview.get("type", "QUESTION")).upper(),
                    "content": team_preview.get("content", ""),
                }
                final_resolution = {
                    "reason": "full_consensus",
                    "used_majority_record_round": round_id,
                }
                current_log["final_action"] = final_action
                debate_rounds.append(current_log)
                return debate_rounds, final_action, final_resolution, False

            debate_context = _parse_debate_round_context(
                shared_vote_board=shared_board,
                proposals=_snapshot_proposals(proposals),
                majority_record=majority_record,
                team_preview=team_preview,
            )

            revision_outputs = asyncio.run(
                run_agents_revision_parallel(
                    self,
                    self.agents,
                    history,
                    proposals,
                    debate_context=debate_context,
                    debate_round_id=round_id,
                    sample_id=sample_id,
                    max_concurrency=self.max_concurrency,
                )
            )
            current_log["player_revisions"] = _format_revision_logs(
                revision_outputs,
                proposals_before=proposals,
            )
            proposals = _merge_revision_outputs(proposals, revision_outputs)
            current_log["proposals_after_revision"] = _snapshot_proposals(proposals)

            shared_board_after = _build_shared_vote_board(proposals, turn=turn)
            majority_record_after = _majority_records_from_board(
                shared_board_after,
                proposals=proposals,
                round_id=round_id,
            )
            majority_record_after["round"] = round_id
            majority_history[-1] = majority_record_after
            current_log["shared_vote_board_after"] = shared_board_after
            if _full_consensus(proposals, shared_board_after):
                final_action = _build_team_preview(
                    shared_board_after,
                    force_guess=is_forced_guess,
                )
                final_resolution = {
                    "reason": "full_consensus",
                    "used_majority_record_round": round_id,
                }
                current_log["final_action"] = final_action
                debate_rounds.append(current_log)
                return debate_rounds, final_action, final_resolution, False

            debate_rounds.append(current_log)

        final_action, final_resolution = _resolve_final_action(
            _build_shared_vote_board(proposals, turn=turn),
            proposals,
            majority_history,
            is_forced_guess=is_forced_guess,
            sample_id=sample_id,
            turn=turn,
        )
        if is_forced_guess and final_action["type"] != "GUESS":
            final_action = {
                "type": "GUESS",
                "content": top1_candidate(proposals[0]) if proposals else "",
            }
        return debate_rounds, final_action, final_resolution, True

    def play(
        self,
        sample_id: str,
        hidden_entity: str,
        *,
        on_turn_complete: Callable[[int, dict[str, Any], dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        judge = Judge(hidden_entity=hidden_entity, llm_client=self.judge_llm_client)
        history = GameHistory()
        turn_logs: list[dict[str, Any]] = []
        wrong_guess_count = 0
        success = False
        stopped_reason = "max_turns"
        final_answer: str | None = None

        for turn in range(1, config.MAX_TURNS + 1):
            is_forced_guess = turn == config.MAX_TURNS
            agent_outputs = asyncio.run(
                run_agents_parallel(
                    self,
                    self.agents,
                    history,
                    turn=turn,
                    sample_id=sample_id,
                    max_concurrency=self.max_concurrency,
                )
            )
            raw_proposals: list[dict[str, Any] | None] = [
                output["response"] for output in agent_outputs
            ]
            proposals = [proposal for proposal in raw_proposals if proposal is not None]
            if not proposals:
                details = [
                    f"{output['agent_name']}: {output['error']}"
                    for output in agent_outputs
                    if output.get("error")
                ]
                message = "No valid agent proposals to debate"
                if details:
                    message += f" ({'; '.join(details)})"
                raise RuntimeError(message)

            debate_rounds, final_action, final_resolution, fallback_used = self._run_debate(
                history=history,
                proposals=proposals,
                sample_id=sample_id,
                turn=turn,
            )

            if final_action["type"] == "GUESS":
                judge_response = judge.check_guess(final_action["content"])
                history.add_turn("GUESS", final_action["content"], judge_response)
                if judge_response.get("correct"):
                    success = True
                    stopped_reason = "correct_guess"
                    final_answer = config.normalize_entity_name(final_action["content"])
                else:
                    wrong_guess_count += 1
                    if is_forced_guess:
                        stopped_reason = "final_guess_incorrect"
                        final_answer = config.normalize_entity_name(final_action["content"])
                    else:
                        stopped_reason = "max_turns"
            else:
                judge_response = judge.answer_question(final_action["content"])
                history.add_turn("QUESTION", final_action["content"], judge_response)

            turn_log = {
                "turn": turn,
                "internal_outputs": {
                    "agent_proposals": [
                        {
                            "player": (
                                proposal.get("player")
                                if proposal is not None
                                else self.agents[index].name
                            ),
                            "top5_candidates": proposal.get("top5_candidates") if proposal is not None else None,
                            "proposal": proposal.get("proposal") if proposal is not None else None,
                            **(
                                {"error": agent_outputs[index]["error"]}
                                if agent_outputs[index].get("error")
                                else {}
                            ),
                        }
                        for index, proposal in enumerate(raw_proposals)
                    ],
                    "debate_rounds": debate_rounds,
                    "final_resolution": final_resolution,
                    "fallback_used": fallback_used,
                },
                "final_action": final_action,
                "judge_response": judge_response,
            }
            turn_logs.append(turn_log)
            if on_turn_complete:
                on_turn_complete(turn, final_action, judge_response)

            if success:
                break
            if is_forced_guess:
                break
            if judge_response.get("type") == "QUESTION":
                continue

        return {
            "sample_id": sample_id,
            "method": config.METHOD_MAS_DEBATE,
            "hidden_entity": config.normalize_entity_name(hidden_entity),
            "turn_logs": turn_logs,
            "final_result": {
                "success": success,
                "turns_used": len(turn_logs),
                "wrong_guess_count": wrong_guess_count,
                "final_answer": final_answer,
                "stopped_reason": stopped_reason,
            },
        }
