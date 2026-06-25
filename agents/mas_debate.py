"""Multi-agent debate (MASDebate) player for 20 Questions."""

from __future__ import annotations

import asyncio
import copy
import json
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
from utils.guess_rules import (
    aggregate_agent_top5_lists,
    merge_aliases_within_distribution,
    question_for_low_confidence_guess,
)
from utils.history import GameHistory
from utils.parser import ParseError, parse_agent_proposal, parse_agent_revision

DEBATE_MODE_QUESTION = "QUESTION_DEBATE"
DEBATE_MODE_GUESS = "GUESS_DEBATE"


@dataclass(frozen=True)
class MASAgent:
    name: str
    llm_client: LLMClient


def _normalize_question_text(question: str) -> str:
    return " ".join(question.strip().lower().split())


def _compact_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def _slim_player_view(
    proposal: dict[str, Any],
    *,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Compact player view for debate revision prompts."""
    top5 = list(proposal.get("top5_candidates") or [])
    if top_k is not None:
        top5 = top5[:top_k]
    compact_top = [
        [str(item.get("name", "")), round(float(item.get("probability", 0)), 3)]
        for item in top5
    ]
    action = dict(proposal.get("proposal") or {})
    return {
        "agent": proposal.get("agent"),
        "top": compact_top,
        "action": [action.get("type"), action.get("content")],
    }


def _build_debate_revision_context(
    *,
    shared_debate_state: dict[str, Any],
    team_action_preview: dict[str, Any],
    proposals: list[dict[str, Any]],
    peer_top_k: int,
) -> dict[str, Any]:
    """Single compact blob passed into revision prompts."""
    return {
        "shared": {
            "action": shared_debate_state.get("action_distribution"),
            "candidates": shared_debate_state.get("candidate_distribution"),
            "questions": shared_debate_state.get("question_ranking"),
        },
        "team_preview": team_action_preview,
        "players": [
            _slim_player_view(proposal, top_k=peer_top_k) for proposal in proposals
        ],
    }




def _snapshot_proposals(proposals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Public view of proposals for logging (top-5 + action only)."""
    snapshots: list[dict[str, Any]] = []
    for proposal in proposals:
        snapshots.append(
            {
                "agent": proposal.get("agent"),
                "top5_candidates": list(proposal.get("top5_candidates") or []),
                "top1": dict(proposal.get("top1") or {}),
                "proposal": dict(proposal.get("proposal") or {}),
            }
        )
    return snapshots


def _top1_probability(proposal: dict[str, Any]) -> float:
    try:
        return max(0.0, float(proposal.get("top1", {}).get("probability", 0)))
    except (TypeError, ValueError):
        return 0.0


def _compute_action_distribution(proposals: list[dict[str, Any]]) -> dict[str, float]:
    """
    Probability-weighted GUESS vs QUESTION mass from each agent's top-1 belief.

    - GUESS proposal: contributes top-1 probability to GUESS.
    - QUESTION proposal: contributes (1 - top-1 probability) to QUESTION.
    """
    guess_mass = 0.0
    question_mass = 0.0
    for proposal in proposals:
        top1_prob = _top1_probability(proposal)
        if proposal["proposal"]["type"] == "GUESS":
            guess_mass += top1_prob
        else:
            question_mass += max(0.0, 1.0 - top1_prob)

    total = guess_mass + question_mass
    if total <= 0:
        guess_count = sum(1 for p in proposals if p["proposal"]["type"] == "GUESS")
        question_count = len(proposals) - guess_count
        total = max(len(proposals), 1)
        return {
            "GUESS": guess_count / total,
            "QUESTION": question_count / total,
        }
    return {
        "GUESS": guess_mass / total,
        "QUESTION": question_mass / total,
    }


def _compute_question_ranking(proposals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Rank proposed questions by summed agent weights: (1 - top-1 probability).
    Each QUESTION proposal always contributes at least a small positive weight so
    every proposed question appears in the shared ranking.
    """
    question_weights: dict[str, float] = {}
    question_text_by_norm: dict[str, str] = {}
    for proposal in proposals:
        if proposal["proposal"]["type"] != "QUESTION":
            continue
        question = proposal["proposal"]["content"].strip()
        if not question:
            continue
        norm = _normalize_question_text(question)
        question_text_by_norm.setdefault(norm, question)
        # Floor ensures top1≈1.0 QUESTION proposals still enter shared ranking.
        weight = max(1e-6, 1.0 - _top1_probability(proposal))
        question_weights[norm] = question_weights.get(norm, 0.0) + weight

    if not question_weights:
        return []

    weight_total = sum(question_weights.values())
    return [
        {
            "question": question_text_by_norm[norm],
            "score": weight / weight_total,
        }
        for norm, weight in sorted(
            question_weights.items(),
            key=lambda item: (-item[1], item[0]),
        )
    ]


def _ensure_shared_question_ranking(
    proposals: list[dict[str, Any]],
    question_ranking: list[dict[str, Any]],
    candidate_distribution: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Ensure shared question_ranking is non-empty when a QUESTION action is needed."""
    if question_ranking:
        return question_ranking

    # Fallback: derive a single shared question from the top team candidate.
    if candidate_distribution:
        top_name = str(candidate_distribution[0]["name"]).strip()
        if top_name:
            return [
                {
                    "question": f"Is the hidden person {top_name}?",
                    "score": 1.0,
                }
            ]
    return question_ranking


def _label_debate_mode(proposals: list[dict[str, Any]]) -> str:
    """Analytics label only; debate prompts no longer route on this."""
    if any(proposal["proposal"]["type"] == "GUESS" for proposal in proposals):
        return DEBATE_MODE_GUESS
    return DEBATE_MODE_QUESTION


def _any_agent_proposed_guess(proposals: list[dict[str, Any]]) -> bool:
    return any(proposal["proposal"]["type"] == "GUESS" for proposal in proposals)


def _sorted_questions(question_ranking: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(question_ranking, key=lambda item: item["score"], reverse=True)


async def run_single_agent_async(
    debate: MASDebate,
    agent: MASAgent,
    history: GameHistory,
    *,
    sample_id: str,
) -> dict[str, Any]:
    """Run one agent proposal call against an isolated history snapshot."""
    history_snapshot = copy.deepcopy(history)
    try:
        response = await asyncio.to_thread(
            debate._agent_propose,
            agent,
            history_snapshot,
            sample_id=sample_id,
        )
        return {
            "agent_name": getattr(agent, "name", str(agent)),
            "role": getattr(agent, "role", None),
            "response": response,
        }
    except Exception as exc:  # noqa: BLE001 - record per-agent failures
        return {
            "agent_name": getattr(agent, "name", str(agent)),
            "role": getattr(agent, "role", None),
            "response": None,
            "error": str(exc),
        }


async def run_agents_parallel(
    debate: MASDebate,
    agents: list[MASAgent],
    history: GameHistory,
    *,
    sample_id: str,
    max_concurrency: int | None = None,
) -> list[dict[str, Any]]:
    """Run independent initial agent proposals concurrently."""
    semaphore = asyncio.Semaphore(max_concurrency) if max_concurrency is not None else None

    async def run_with_limit(agent: MASAgent) -> dict[str, Any]:
        if semaphore is None:
            return await run_single_agent_async(
                debate,
                agent,
                history,
                sample_id=sample_id,
            )
        async with semaphore:
            return await run_single_agent_async(
                debate,
                agent,
                history,
                sample_id=sample_id,
            )

    return await asyncio.gather(*(run_with_limit(agent) for agent in agents))


async def run_single_agent_revision_async(
    debate: MASDebate,
    agent: MASAgent,
    history: GameHistory,
    *,
    sample_id: str,
    own_proposal: dict[str, Any],
    debate_context: dict[str, Any],
    debate_round_id: int,
) -> dict[str, Any]:
    """Run one agent revision after a debate round."""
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
    except Exception as exc:  # noqa: BLE001 - record per-agent failures
        return {
            "agent_name": agent.name,
            "response": None,
            "error": str(exc),
        }


async def run_agents_revision_parallel(
    debate: MASDebate,
    agents: list[MASAgent],
    history: GameHistory,
    proposals: list[dict[str, Any]],
    *,
    debate_context: dict[str, Any],
    debate_round_id: int,
    sample_id: str,
    max_concurrency: int | None = None,
) -> list[dict[str, Any]]:
    """Revise all agent proposals in parallel after one debate round."""
    proposals_by_agent = {proposal["agent"]: proposal for proposal in proposals}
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
                sample_id=sample_id,
                own_proposal=own_proposal,
                debate_context=debate_context,
                debate_round_id=debate_round_id,
            )
        async with semaphore:
            return await run_single_agent_revision_async(
                debate,
                agent,
                history,
                sample_id=sample_id,
                own_proposal=own_proposal,
                debate_context=debate_context,
                debate_round_id=debate_round_id,
            )

    return await asyncio.gather(*(run_with_limit(agent) for agent in agents))


def _merge_revision_outputs(
    proposals: list[dict[str, Any]],
    revision_outputs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Apply parallel revision results, keeping previous proposals on failure."""
    proposals_by_agent = {proposal["agent"]: proposal for proposal in proposals}
    merged: list[dict[str, Any]] = []

    for output in revision_outputs:
        agent_name = output["agent_name"]
        previous = proposals_by_agent.get(agent_name)
        response = output.get("response")
        if response is None:
            if previous is not None:
                merged.append(previous)
            continue
        merged.append(response)

    if len(merged) != len(proposals):
        seen = {proposal["agent"] for proposal in merged}
        for proposal in proposals:
            if proposal["agent"] not in seen:
                merged.append(proposal)
    return merged


def _format_revision_logs(
    revision_outputs: list[dict[str, Any]],
    *,
    proposals_before: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    before_by_agent = {proposal["agent"]: proposal for proposal in proposals_before}
    logs: list[dict[str, Any]] = []
    for output in revision_outputs:
        agent_name = output["agent_name"]
        entry: dict[str, Any] = {"agent": agent_name}
        if output.get("error"):
            entry["error"] = output["error"]
            previous = before_by_agent.get(agent_name)
            if previous is not None:
                entry["updated"] = False
                entry["top5_candidates"] = previous.get("top5_candidates")
                entry["proposal"] = previous.get("proposal")
            logs.append(entry)
            continue

        response = output.get("response")
        if response is None:
            continue
        entry["updated"] = bool(response.get("updated", True))
        entry["top5_candidates"] = response.get("top5_candidates")
        entry["proposal"] = response.get("proposal")
        logs.append(entry)
    return logs


def _broadcast_shared_state(proposals: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate latest agent proposals into shared probability distributions."""
    agent_top5_lists = [proposal["top5_candidates"] for proposal in proposals]
    candidate_distribution = merge_aliases_within_distribution(
        aggregate_agent_top5_lists(agent_top5_lists)
    )
    question_ranking = _compute_question_ranking(proposals)
    question_ranking = _ensure_shared_question_ranking(
        proposals,
        question_ranking,
        candidate_distribution,
    )

    return {
        "action_distribution": _compute_action_distribution(proposals),
        "candidate_distribution": candidate_distribution[:5],
        "question_ranking": question_ranking,
    }


def _agents_reached_consensus(proposals: list[dict[str, Any]]) -> bool:
    """True when all agents propose the same action type and content."""
    if not proposals:
        return False

    keys: set[tuple[str, str]] = set()
    for proposal in proposals:
        action = proposal["proposal"]
        action_type = str(action["type"]).strip().upper()
        content = str(action["content"]).strip()
        if action_type == "GUESS":
            keys.add((action_type, config.normalize_entity_name(content)))
        else:
            keys.add((action_type, _normalize_question_text(content)))
    return len(keys) == 1


class MASDebate:
    """
    Multi-agent debate player.

    Each turn:
    1. A/B/C players propose independently (no peer visibility yet).
    2. Run up to MAX_DEBATE_ROUNDS visible debate rounds: aggregate shared
       distributions, show all players' full top-5/proposals plus team action
       preview, then every player may revise (updated true/false).
    3. Consensus is checked after each revision; shared state is recomputed
       whenever any player updates.
    4. Team action is chosen from probability-weighted shared distributions only.
    5. Send only the turn-level final_action to the Judge.
    """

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
    def _apply_agent_action_rules(parsed: dict[str, Any]) -> dict[str, Any]:
        """Block GUESS when merged top1 is below threshold; never force GUESS."""
        merged_top5 = merge_aliases_within_distribution(parsed["top5_candidates"])
        top1 = merged_top5[0] if merged_top5 else parsed["top1"]
        proposal = dict(parsed["proposal"])

        if (
            proposal["type"] == "GUESS"
            and top1["probability"] < config.GUESS_CONFIDENCE_THRESHOLD
        ):
            proposal = {
                "type": "QUESTION",
                "content": question_for_low_confidence_guess(top1),
            }

        return {
            **parsed,
            "top5_candidates": merged_top5,
            "top1": top1,
            "proposal": proposal,
        }

    def _agent_propose(
        self,
        agent: MASAgent,
        history: GameHistory,
        *,
        sample_id: str,
    ) -> dict[str, Any] | None:
        agent_system, agent_user_template = agent_system_prompt, agent_user_prompt
        user_prompt = agent_user_template.format(
            history_text=history.format_history_text(),
            agent_name=agent.name,
        )
        raw = agent.llm_client.chat(
            system_prompt=agent_system.strip(),
            user_prompt=user_prompt.strip(),
        )
        try:
            parsed = parse_agent_proposal(raw, agent_name=agent.name)
            return self._apply_agent_action_rules(parsed)
        except ParseError as exc:
            raise RuntimeError(
                f"Agent {agent.name} returned unparseable JSON: {exc}"
            ) from exc

    def _agent_revise(
        self,
        agent: MASAgent,
        history: GameHistory,
        own_proposal: dict[str, Any],
        debate_context: dict[str, Any],
        *,
        debate_round_id: int,
        sample_id: str,
    ) -> dict[str, Any]:
        del sample_id  # reserved for future tracing hooks
        user_prompt = agent_revision_user_prompt.format(
            history_text=history.format_history_compact(),
            agent_name=agent.name,
            debate_round_id=debate_round_id,
            max_debate_rounds=config.MAX_DEBATE_ROUNDS,
            debate_context=_compact_json(debate_context),
        )
        raw = agent.llm_client.chat(
            system_prompt=agent_revision_system_prompt.strip(),
            user_prompt=user_prompt.strip(),
        )
        try:
            parsed = parse_agent_revision(
                raw,
                agent_name=agent.name,
                previous=own_proposal,
            )
            return self._apply_agent_action_rules(parsed)
        except ParseError as exc:
            raise RuntimeError(
                f"Agent {agent.name} returned unparseable revision JSON: {exc}"
            ) from exc

    @staticmethod
    def _pick_question_from_shared(
        *,
        history: GameHistory,
        question_ranking: list[dict[str, Any]],
    ) -> str:
        """Pick QUESTION content only from shared question_ranking."""
        ranked = _sorted_questions(question_ranking)
        if not ranked:
            raise RuntimeError(
                "Cannot pick QUESTION: shared question_ranking is empty. "
                "Aggregation should populate it before team action selection."
            )

        for item in ranked:
            question = str(item["question"]).strip()
            if question and not history.has_asked(question):
                return question

        # All shared questions were asked; still pick from shared ranking (top score).
        return str(ranked[0]["question"]).strip()

    @staticmethod
    def _determine_team_action(
        shared_state: dict[str, Any],
        *,
        history: GameHistory,
    ) -> dict[str, Any]:
        """Pick GUESS vs QUESTION and content only from shared distributions."""
        action_distribution = shared_state["action_distribution"]
        candidate_distribution = merge_aliases_within_distribution(
            shared_state["candidate_distribution"]
        )
        question_ranking = _sorted_questions(shared_state["question_ranking"])

        guess_prob = float(action_distribution.get("GUESS", 0))
        question_prob = float(action_distribution.get("QUESTION", 0))

        # No GUESS mass in shared action distribution → QUESTION from shared ranking.
        if guess_prob <= 0:
            return {
                "type": "QUESTION",
                "content": MASDebate._pick_question_from_shared(
                    history=history,
                    question_ranking=question_ranking,
                ),
            }

        pick_guess = False
        if guess_prob > question_prob and candidate_distribution:
            pick_guess = True
        elif (
            guess_prob == question_prob
            and candidate_distribution
            and float(candidate_distribution[0].get("probability", 0))
            >= config.GUESS_CONFIDENCE_THRESHOLD
        ):
            pick_guess = True

        if pick_guess:
            return {
                "type": "GUESS",
                "content": str(candidate_distribution[0]["name"]).strip(),
            }

        return {
            "type": "QUESTION",
            "content": MASDebate._pick_question_from_shared(
                history=history,
                question_ranking=question_ranking,
            ),
        }

    def _run_debate(
        self,
        *,
        history: GameHistory,
        proposals: list[dict[str, Any]],
        sample_id: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], bool]:
        if not proposals:
            raise RuntimeError("No valid agent proposals to debate")

        proposals = copy.deepcopy(proposals)
        debate_logs: list[dict[str, Any]] = []

        for round_id in range(1, config.MAX_DEBATE_ROUNDS + 1):
            proposals_before_round = _snapshot_proposals(proposals)
            shared_state = _broadcast_shared_state(proposals)
            consensus_before_revision = _agents_reached_consensus(proposals)
            current_action_before_revision = self._determine_team_action(
                shared_state,
                history=history,
            )

            debate_log_entry: dict[str, Any] = {
                "round": round_id,
                "agent_proposals": proposals_before_round,
                "state_update": {
                    "action_distribution": shared_state["action_distribution"],
                    "candidate_distribution": shared_state["candidate_distribution"],
                    "question_ranking": shared_state["question_ranking"],
                    "consensus": consensus_before_revision,
                    "current_action": current_action_before_revision,
                },
            }

            if consensus_before_revision and config.DEBATE_SKIP_REVISION_WHEN_CONSENSUS:
                debate_logs.append(debate_log_entry)
                return debate_logs, current_action_before_revision, False

            debate_context = _build_debate_revision_context(
                shared_debate_state=shared_state,
                team_action_preview=current_action_before_revision,
                proposals=proposals,
                peer_top_k=config.DEBATE_PEER_TOP_K,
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
            debate_log_entry["agent_revisions"] = _format_revision_logs(
                revision_outputs,
                proposals_before=proposals,
            )
            proposals = _merge_revision_outputs(proposals, revision_outputs)
            debate_log_entry["agent_proposals_after"] = _snapshot_proposals(proposals)

            shared_state_after = _broadcast_shared_state(proposals)
            consensus_after_revision = _agents_reached_consensus(proposals)
            current_action = self._determine_team_action(
                shared_state_after,
                history=history,
            )
            debate_log_entry["state_update_after_revision"] = {
                "action_distribution": shared_state_after["action_distribution"],
                "candidate_distribution": shared_state_after["candidate_distribution"],
                "question_ranking": shared_state_after["question_ranking"],
                "consensus": consensus_after_revision,
                "current_action": current_action,
            }
            debate_logs.append(debate_log_entry)

            if consensus_after_revision:
                return debate_logs, current_action, False

            if round_id >= config.MAX_DEBATE_ROUNDS:
                return debate_logs, current_action, True

        raise RuntimeError("Debate loop exited unexpectedly")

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
            agent_outputs = asyncio.run(
                run_agents_parallel(
                    self,
                    self.agents,
                    history,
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

            debate_mode = _label_debate_mode(proposals)
            debate_logs, final_action, fallback_used = self._run_debate(
                history=history,
                proposals=proposals,
                sample_id=sample_id,
            )

            judge_response: dict[str, Any]
            if final_action["type"] == "GUESS":
                judge_response = judge.check_guess(final_action["content"])
                history.add_turn("GUESS", final_action["content"], judge_response)
                if judge_response.get("correct"):
                    success = True
                    stopped_reason = "correct_guess"
                    final_answer = config.normalize_entity_name(final_action["content"])
            else:
                judge_response = judge.answer_question(final_action["content"])
                history.add_turn("QUESTION", final_action["content"], judge_response)

            turn_log = {
                "turn": turn,
                "internal_outputs": {
                    "agent_proposals": [
                        {
                            "agent": (
                                proposal.get("agent")
                                if proposal is not None
                                else self.agents[index].name
                            ),
                            "top5_candidates": (
                                proposal.get("top5_candidates") if proposal is not None else None
                            ),
                            "proposal": (
                                proposal.get("proposal") if proposal is not None else None
                            ),
                            **(
                                {"error": agent_outputs[index]["error"]}
                                if agent_outputs[index].get("error")
                                else {}
                            ),
                        }
                        for index, proposal in enumerate(raw_proposals)
                    ],
                    "debate_type": debate_mode,
                    "debate_logs": debate_logs,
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

            if final_action["type"] == "GUESS" and not judge_response.get("correct", False):
                wrong_guess_count += 1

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
