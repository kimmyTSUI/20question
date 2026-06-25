"""Single-agent 20 Questions player."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import config
from agents.judge import Judge
from agents.deepseek_client import create_llm_client
from agents.llm_client import LLMClient
from prompts.singlePrompt_person import (
    single_system_prompt,
    single_user_prompt,
)
from utils.guess_rules import top1_candidate
from utils.history import GameHistory
from utils.parser import ParseError, parse_agent_proposal


class SingleAgent:
    """Single-player loop with optional forced GUESS on the final turn."""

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

    @staticmethod
    def _force_final_guess_if_needed(
        parsed: dict[str, Any],
        *,
        turn: int,
        is_final_turn: bool,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        parsed = dict(parsed)
        final_action = dict(parsed.get("proposal", {}))
        top5 = list(parsed.get("top5_candidates", []))
        forced_info: dict[str, Any] = {}
        if is_final_turn and final_action.get("type") == "QUESTION":
            forced_candidate = top1_candidate(parsed)
            final_action = {
                "type": "GUESS",
                "content": forced_candidate,
            }
            forced_info = {
                "forced_guess_from_top1": True,
                "original_action": parsed.get("proposal", {}),
                "forced_action": final_action,
            }
            parsed["proposal"] = final_action
        return parsed, forced_info

    def propose(
        self,
        history: GameHistory,
        *,
        sample_id: str,
        turn: int,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        del sample_id  # reserved for future tracing hooks
        user_prompt = single_user_prompt.format(
            history_text=history.format_history_text(),
            turn=turn,
            max_turns=config.MAX_TURNS,
        )
        raw = self.llm_client.chat(
            system_prompt=single_system_prompt.strip(),
            user_prompt=user_prompt.strip(),
        )
        try:
            parsed = parse_agent_proposal(raw)
            parsed, forced_info = self._force_final_guess_if_needed(
                parsed,
                turn=turn,
                is_final_turn=turn == config.MAX_TURNS,
            )
            return {
                "top5_candidates": parsed["top5_candidates"],
            }, dict(parsed["proposal"]), forced_info
        except ParseError as exc:
            raise RuntimeError(f"Single agent returned unparseable JSON: {exc}") from exc

    def play(
        self,
        sample_id: str,
        hidden_entity: str,
        *,
        on_turn_complete: Callable[[int, dict[str, Any], dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Run one sample; allows wrong guesses before final turn."""
        judge = Judge(hidden_entity=hidden_entity, llm_client=self.judge_llm_client)
        history = GameHistory()
        turn_logs: list[dict[str, Any]] = []
        wrong_guess_count = 0
        success = False
        stopped_reason = "max_turns"
        final_answer: str | None = None

        for turn in range(1, config.MAX_TURNS + 1):
            internal_outputs, final_action, forced_info = self.propose(
                history,
                sample_id=sample_id,
                turn=turn,
            )
            action_type = str(final_action["type"]).strip().upper()
            content = final_action["content"]

            if action_type == "GUESS":
                judge_response = judge.check_guess(content)
                history.add_turn("GUESS", content, judge_response)
            else:
                judge_response = judge.answer_question(content)
                history.add_turn("QUESTION", content, judge_response)

            turn_log = {
                "turn": turn,
                "internal_outputs": {
                    "top5_candidates": internal_outputs["top5_candidates"],
                },
                "final_action": final_action,
                "judge_response": judge_response,
            }
            if forced_info:
                turn_log["forced_guess"] = forced_info
            turn_logs.append(turn_log)
            if on_turn_complete:
                on_turn_complete(turn, final_action, judge_response)

            if action_type == "GUESS":
                if judge_response.get("correct"):
                    success = True
                    stopped_reason = "correct_guess"
                    final_answer = config.normalize_entity_name(content)
                    break
                wrong_guess_count += 1
                if turn == config.MAX_TURNS:
                    stopped_reason = "final_guess_incorrect"
                    final_answer = config.normalize_entity_name(content)
                    break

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
