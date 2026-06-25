"""Single-agent 20 Questions player (one proposal per turn, no self-loop)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import config
from agents.judge import Judge
from agents.deepseek_client import create_llm_client
from agents.llm_client import LLMClient
from prompts.singlePrompt_person import single_system_prompt, single_user_prompt
from utils.guess_rules import merge_aliases_within_distribution, question_for_low_confidence_guess
from utils.history import GameHistory
from utils.parser import ParseError, parse_agent_proposal


class SingleAgent:
    """
    Internal output each turn: top5, top1, action (type + content).
    External output to Judge: final action only.

    Each turn uses a single initial proposal (no internal self-refinement loop).
    """

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        judge_llm_client: LLMClient | None = None,
    ) -> None:
        self.llm_client = llm_client or create_llm_client(
            model=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
            top_p=config.LLM_TOP_P,
        )
        self.judge_llm_client = judge_llm_client or create_llm_client(
            model=config.JUDGE_MODEL,
            temperature=config.JUDGE_TEMPERATURE,
            top_p=config.JUDGE_TOP_P,
        )

    def _build_state(self, parsed: dict[str, Any]) -> dict[str, Any]:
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
            "top5_candidates": merged_top5,
            "top1": top1,
            "proposal": proposal,
        }

    def propose(
        self,
        history: GameHistory,
        *,
        sample_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return (internal_outputs, final_action) for one turn."""
        del sample_id  # reserved for future tracing hooks
        user_prompt = single_user_prompt.format(history_text=history.format_history_text())
        raw = self.llm_client.chat(
            system_prompt=single_system_prompt.strip(),
            user_prompt=user_prompt.strip(),
        )
        try:
            parsed = parse_agent_proposal(raw)
            current = self._build_state(parsed)
        except ParseError as exc:
            raise RuntimeError(f"Single agent returned unparseable JSON: {exc}") from exc

        internal_outputs = {"top5_candidates": current["top5_candidates"]}
        return internal_outputs, dict(current["proposal"])

    def play(
        self,
        sample_id: str,
        hidden_entity: str,
        *,
        on_turn_complete: Callable[[int, dict[str, Any], dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Run one sample; stops early on correct guess (MAX_TURNS is only a cap)."""
        judge = Judge(hidden_entity=hidden_entity, llm_client=self.judge_llm_client)
        history = GameHistory()
        turn_logs: list[dict[str, Any]] = []
        wrong_guess_count = 0
        success = False
        stopped_reason = "max_turns"
        final_answer: str | None = None

        for turn in range(1, config.MAX_TURNS + 1):
            internal_outputs, final_action = self.propose(history, sample_id=sample_id)
            action_type = final_action["type"]
            content = final_action["content"]

            if action_type == "QUESTION" and history.has_asked(content):
                # Model repeated a question; still send to judge for traceability.
                pass

            judge_response: dict[str, Any]
            if action_type == "GUESS":
                judge_response = judge.check_guess(content)
                history.add_turn("GUESS", content, judge_response)
                turn_log = {
                    "turn": turn,
                    "internal_outputs": internal_outputs,
                    "final_action": final_action,
                    "judge_response": judge_response,
                }
                turn_logs.append(turn_log)
                if on_turn_complete:
                    on_turn_complete(turn, final_action, judge_response)

                if judge_response["correct"]:
                    success = True
                    stopped_reason = "correct_guess"
                    final_answer = config.normalize_entity_name(content)
                    break

                wrong_guess_count += 1
                continue

            if action_type == "QUESTION":
                judge_response = judge.answer_question(content)
                history.add_turn("QUESTION", content, judge_response)
                turn_log = {
                    "turn": turn,
                    "internal_outputs": internal_outputs,
                    "final_action": final_action,
                    "judge_response": judge_response,
                }
                turn_logs.append(turn_log)
                if on_turn_complete:
                    on_turn_complete(turn, final_action, judge_response)
                continue

        return {
            "sample_id": sample_id,
            "method": config.METHOD_SINGLE_AGENT,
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
