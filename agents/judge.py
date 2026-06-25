"""Judge agent: answers questions and evaluates guesses."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import config
from agents.deepseek_client import create_llm_client
from agents.llm_client import LLMClient
from utils.parser import parse_guess_result, parse_judge_answer

_JUDGE_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "JudgePrompt.py.py"
_spec = importlib.util.spec_from_file_location("judge_prompt_module", _JUDGE_PROMPT_PATH)
_judge_prompts = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_judge_prompts)

JUDGE_SYSTEM_PROMPT = _judge_prompts.JUDGE_SYSTEM_PROMPT
JUDGE_QUESTION_USER_PROMPT = _judge_prompts.JUDGE_QUESTION_USER_PROMPT
JUDGE_GUESS_USER_PROMPT = _judge_prompts.JUDGE_GUESS_USER_PROMPT


class Judge:
    """Knows the hidden entity; only sees final player actions."""

    def __init__(self, hidden_entity: str, llm_client: LLMClient | None = None) -> None:
        self.hidden_entity = hidden_entity.strip()
        self.llm_client = llm_client or create_llm_client(
            model=config.JUDGE_MODEL,
            temperature=config.JUDGE_TEMPERATURE,
            top_p=config.JUDGE_TOP_P,
        )

    def answer_question(self, question: str) -> dict[str, str]:
        user_prompt = JUDGE_QUESTION_USER_PROMPT.format(
            hidden_entity=self.hidden_entity,
            question=question.strip(),
        )
        raw = self.llm_client.chat(
            system_prompt=JUDGE_SYSTEM_PROMPT.strip(),
            user_prompt=user_prompt.strip(),
        )
        return parse_judge_answer(raw)

    def check_guess(self, guess: str) -> dict[str, bool]:
        user_prompt = JUDGE_GUESS_USER_PROMPT.format(
            hidden_entity=self.hidden_entity,
            guess=guess.strip(),
        )
        raw = self.llm_client.chat(
            system_prompt=JUDGE_SYSTEM_PROMPT.strip(),
            user_prompt=user_prompt.strip(),
        )
        return parse_guess_result(raw)
