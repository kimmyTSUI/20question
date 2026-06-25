"""LLM API client with JSON-oriented chat calls and retries."""

from __future__ import annotations

import json
import re
import time
from typing import Any

import config
from utils.parser import ParseError, extract_json_object

JSON_INSTRUCTION = (
    "\n\nRespond with a single valid JSON object only. "
    "No markdown fences, no comments, no trailing commas. "
    "Escape double quotes inside string values with backslashes."
)

JSON_RETRY_SUFFIX = (
    "\n\nYour previous reply was not valid JSON. "
    "Return ONLY a corrected JSON object. "
    "Keep string values short; escape any internal double quotes."
)

_THINKING_BLOCK_RE = re.compile(
    r"(?:<\s*think\s*>.*?</\s*think\s*>|<\s*redacted_reasoning\s*>.*?</\s*redacted_reasoning\s*>)",
    re.DOTALL | re.IGNORECASE,
)
_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")


def strip_model_artifacts(text: str) -> str:
    cleaned = _THINKING_BLOCK_RE.sub("", text).strip()
    fence_match = re.search(
        r"```(?:json)?\s*(\{.*\})\s*```",
        cleaned,
        re.DOTALL | re.IGNORECASE,
    )
    if fence_match:
        return fence_match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def repair_json_text(text: str) -> str:
    """Best-effort repair for common LLM JSON formatting issues."""
    cleaned = strip_model_artifacts(text)
    previous = None
    while cleaned != previous:
        previous = cleaned
        cleaned = _TRAILING_COMMA_RE.sub(r"\1", cleaned)
    return cleaned


def completion_token_limit_kw(model: str, limit: int) -> dict[str, int]:
    """Newer OpenAI models reject max_tokens; use max_completion_tokens instead."""
    normalized = model.lower().rsplit("/", 1)[-1]
    if normalized.startswith(("gpt-5", "o1", "o3", "o4")):
        return {"max_completion_tokens": limit}
    return {"max_tokens": limit}


def validate_or_repair_json(raw: str) -> str:
    try:
        extract_json_object(raw)
        return raw.strip()
    except ParseError:
        repaired = repair_json_text(raw)
        try:
            data = json.loads(repaired)
        except json.JSONDecodeError as exc:
            raise ParseError(f"Invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ParseError("Expected a JSON object")
        return json.dumps(data, ensure_ascii=False)


class LLMClient:
    """OpenAI-compatible chat client."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_retries: int | None = None,
        retry_delay_sec: float | None = None,
        mock: bool = False,
    ) -> None:
        self.model = model or config.LLM_MODEL
        self.api_key = api_key if api_key is not None else config.LLM_API_KEY
        self.base_url = base_url or config.OPENAI_API_BASE
        self.temperature = config.LLM_TEMPERATURE if temperature is None else temperature
        self.top_p = top_p
        self.max_retries = config.LLM_MAX_RETRIES if max_retries is None else max_retries
        self.retry_delay_sec = (
            config.LLM_RETRY_DELAY_SEC if retry_delay_sec is None else retry_delay_sec
        )
        self.mock = mock
        self._client = None
        self.usage_stats = config.TokenUsageStats(model=self.model)

    def _get_client(self):
        if self._client is None:
            import httpx
            from openai import OpenAI

            default_headers: dict[str, str] = {}
            if config.OPENROUTER_HTTP_REFERER:
                default_headers["HTTP-Referer"] = config.OPENROUTER_HTTP_REFERER
            if config.OPENROUTER_APP_TITLE:
                default_headers["X-Title"] = config.OPENROUTER_APP_TITLE

            timeout = httpx.Timeout(
                config.LLM_REQUEST_TIMEOUT_SEC,
                connect=30.0,
            )
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                default_headers=default_headers or None,
                timeout=timeout,
            )
        return self._client

    def _openrouter_extra_body(self) -> dict[str, Any] | None:
        effort = config.OPENROUTER_REASONING_EFFORT
        if not effort and "qwen" in self.model.lower():
            effort = "none"
        if not effort:
            return None
        return {"reasoning": {"effort": effort}}

    def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_format_json: bool = True,
    ) -> str:
        """Call the chat API and return raw assistant text."""
        if self.mock:
            return self._mock_response(system_prompt=system_prompt, user_prompt=user_prompt)

        if not self.api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set in .env. "
                "Add your OpenRouter key or run with --mock for dry-run."
            )

        user_content = user_prompt
        if response_format_json:
            user_content = user_prompt + JSON_INSTRUCTION

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                raw = self._request_chat(messages, response_format_json=response_format_json)
                if not response_format_json:
                    return raw
                return validate_or_repair_json(raw)
            except ParseError as exc:
                last_error = exc
                if attempt < self.max_retries:
                    messages[1]["content"] = user_content + JSON_RETRY_SUFFIX
                    time.sleep(self.retry_delay_sec * attempt)
            except Exception as exc:  # noqa: BLE001 - retry on any API failure
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay_sec * attempt)
        raise RuntimeError(
            f"LLM request failed after {self.max_retries} retries "
            f"(model={self.model}, timeout={config.LLM_REQUEST_TIMEOUT_SEC}s): {last_error}"
        )

    def _request_chat(
        self,
        messages: list[dict[str, str]],
        *,
        response_format_json: bool,
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if self.top_p is not None:
            kwargs["top_p"] = self.top_p
        if config.LLM_MAX_COMPLETION_TOKENS > 0:
            kwargs.update(
                completion_token_limit_kw(self.model, config.LLM_MAX_COMPLETION_TOKENS)
            )
        if response_format_json:
            kwargs["response_format"] = {"type": "json_object"}
        extra_body = self._openrouter_extra_body()
        if extra_body is not None:
            kwargs["extra_body"] = extra_body

        response = self._get_client().chat.completions.create(**kwargs)
        choice = response.choices[0]
        content = choice.message.content
        if not content:
            reasoning = getattr(choice.message, "reasoning", None) or ""
            if reasoning:
                raise ParseError(
                    "LLM returned reasoning only (empty content); "
                    "set OPENROUTER_REASONING_EFFORT=none for thinking models"
                )
            raise RuntimeError("Empty response from LLM")
        finish_reason = getattr(choice, "finish_reason", None)
        if finish_reason == "length":
            raise ParseError(
                f"LLM response truncated (finish_reason=length, len={len(content)})"
            )
        self._record_usage(response)
        return content.strip()

    def _record_usage(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = getattr(usage, "total_tokens", None)
        if total_tokens is not None:
            total_tokens = int(total_tokens or 0)
        self.usage_stats.record(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

    def _mock_response(self, *, system_prompt: str, user_prompt: str) -> str:
        """Deterministic mock responses for dry-run without API key."""
        self.usage_stats.record(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        if "You are the Judge" in system_prompt:
            if "Player's guess:" in user_prompt:
                hidden = _extract_field(user_prompt, "Hidden entity:")
                guess = _extract_field(user_prompt, "Player's guess:")
                correct = hidden.lower() == guess.lower()
                return json.dumps({"correct": correct})
            return json.dumps({"answer": "NO"})

        if "participating in a multi-agent debate" in system_prompt.lower():
            return self._mock_debate_response(user_prompt=user_prompt)

        if "After a debate round, you may revise" in system_prompt:
            return self._mock_mas_agent_revision_response(user_prompt=user_prompt)

        if "make your own independent proposal" in user_prompt:
            return self._mock_mas_agent_response(user_prompt=user_prompt)

        turn_count = user_prompt.count("Turn ")
        if turn_count >= 2:
            return json.dumps(
                {
                    "top5_candidates": [
                        {"name": "Deer", "probability": 0.55},
                        {"name": "Dog", "probability": 0.15},
                        {"name": "Cat", "probability": 0.1},
                        {"name": "Horse", "probability": 0.1},
                        {"name": "Bird", "probability": 0.1},
                    ],
                    "proposal": {"type": "GUESS", "content": "Deer"},
                }
            )

        return json.dumps(
            {
                "top5_candidates": [
                    {"name": "Deer", "probability": 0.2},
                    {"name": "Dog", "probability": 0.2},
                    {"name": "Cat", "probability": 0.2},
                    {"name": "Horse", "probability": 0.2},
                    {"name": "Bird", "probability": 0.2},
                ],
                "proposal": {
                    "type": "QUESTION",
                    "content": "Is it an animal?",
                },
            }
        )

    def _mock_mas_agent_response(self, *, user_prompt: str) -> str:
        agent_name = (
            _extract_field(user_prompt, "You are Player ")
            or _extract_field(user_prompt, "You are Agent ")
            or "A"
        )
        turn_count = user_prompt.count("Turn ")
        if turn_count >= 2:
            return json.dumps(
                {
                    "agent": agent_name,
                    "top5_candidates": [
                        {"name": "Deer", "probability": 0.55},
                        {"name": "Dog", "probability": 0.15},
                        {"name": "Cat", "probability": 0.1},
                        {"name": "Horse", "probability": 0.1},
                        {"name": "Bird", "probability": 0.1},
                    ],
                    "proposal": {"type": "GUESS", "content": "Deer"},
                }
            )

        return json.dumps(
            {
                "agent": agent_name,
                "top5_candidates": [
                    {"name": "Deer", "probability": 0.2},
                    {"name": "Dog", "probability": 0.2},
                    {"name": "Cat", "probability": 0.2},
                    {"name": "Horse", "probability": 0.2},
                    {"name": "Bird", "probability": 0.2},
                ],
                "proposal": {
                    "type": "QUESTION",
                    "content": "Is it an animal?",
                },
            }
        )

    def _mock_mas_agent_revision_response(self, *, user_prompt: str) -> str:
        agent_name = _extract_field(user_prompt, "You are Player ") or "A"
        debate_round = _extract_field(user_prompt, "Debate round just completed:")
        round_id = int(debate_round.split("/")[0]) if "/" in debate_round else 1
        updated = round_id >= 1
        return json.dumps(
            {
                "agent": agent_name,
                "updated": updated,
                "top5_candidates": [
                    {"name": "Deer", "probability": 0.35},
                    {"name": "Dog", "probability": 0.2},
                    {"name": "Cat", "probability": 0.2},
                    {"name": "Horse", "probability": 0.15},
                    {"name": "Bird", "probability": 0.1},
                ],
                "proposal": {
                    "type": "QUESTION",
                    "content": "Is it an animal?",
                },
            }
        )

    def _mock_debate_response(self, *, user_prompt: str) -> str:
        round_line = _extract_field(user_prompt, "Debate round:")
        round_id = int(round_line.split("/")[0]) if "/" in round_line else 1
        if round_id >= 2:
            return json.dumps(
                {
                    "action_distribution": {"GUESS": 0.8, "QUESTION": 0.2},
                    "candidate_distribution": [
                        {"name": "Deer", "probability": 0.55},
                        {"name": "Dog", "probability": 0.15},
                        {"name": "Cat", "probability": 0.1},
                        {"name": "Horse", "probability": 0.1},
                        {"name": "Bird", "probability": 0.1},
                    ],
                    "question_ranking": [
                        {"question": "Is it an animal?", "score": 0.2},
                    ],
                    "consensus": True,
                    "final_action": {"type": "GUESS", "content": "Deer"},
                }
            )

        return json.dumps(
            {
                "action_distribution": {"GUESS": 0.1, "QUESTION": 0.9},
                "candidate_distribution": [
                    {"name": "Deer", "probability": 0.2},
                    {"name": "Dog", "probability": 0.2},
                    {"name": "Cat", "probability": 0.2},
                    {"name": "Horse", "probability": 0.2},
                    {"name": "Bird", "probability": 0.2},
                ],
                "question_ranking": [
                    {"question": "Is it an animal?", "score": 0.9},
                    {"question": "Is it alive?", "score": 0.1},
                ],
                "consensus": False,
                "final_action": {"type": "QUESTION", "content": "Is it an animal?"},
            }
        )


def _extract_field(text: str, label: str) -> str:
    if label not in text:
        return ""
    part = text.split(label, 1)[1]
    return part.strip().splitlines()[0].strip()
