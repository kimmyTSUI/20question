"""DeepSeek official API client with JSON compatibility fixes.

Uses https://api.deepseek.com (OpenAI-compatible). DeepSeek models often
mis-handle ``response_format: json_object``; this client uses prompt-based JSON
constraints, local repair, and parse-validation retries instead.
"""

from __future__ import annotations

import time
from typing import Any

import config
from agents.llm_client import (
    JSON_INSTRUCTION,
    JSON_RETRY_SUFFIX,
    LLMClient,
    validate_or_repair_json,
)
from utils.parser import ParseError

# Legacy aliases (see https://api-docs.deepseek.com/)
# deepseek-chat / deepseek-reasoner are deprecated and route to v4-flash.
_OFFICIAL_MODEL_ALIASES: dict[str, str] = {
    "deepseek-chat": "deepseek-v4-flash",
    "deepseek-reasoner": "deepseek-v4-flash",
    "deepseek-v3": "deepseek-v4-flash",
    "deepseek-v3.2": "deepseek-v4-flash",
    "deepseek-r1": "deepseek-v4-flash",
}


def normalize_deepseek_model(model: str) -> str:
    """Normalize model IDs for DeepSeek official API."""
    name = model.strip()
    if "/" in name:
        name = name.rsplit("/", 1)[-1]
    return _OFFICIAL_MODEL_ALIASES.get(name.lower(), name)


def is_deepseek_model(model: str | None = None) -> bool:
    """Return True when the configured model should use DeepSeekClient."""
    name = (model or config.LLM_MODEL).lower()
    return "deepseek" in name


def should_use_deepseek_client(model: str | None = None) -> bool:
    """Decide whether to route through DeepSeekClient (api.deepseek.com)."""
    if not is_deepseek_model(model):
        return False
    provider = config.LLM_PROVIDER.lower()
    if provider in {"default", "openai", "openrouter"}:
        return False
    # deepseek or auto: only DeepSeek-named models hit the official API.
    return True


def create_llm_client(**kwargs: Any) -> LLMClient:
    """Factory: DeepSeekClient for DeepSeek models, otherwise LLMClient."""
    model = kwargs.get("model") or config.LLM_MODEL
    if should_use_deepseek_client(model):
        return DeepSeekClient(**kwargs)
    return LLMClient(**kwargs)


class DeepSeekClient(LLMClient):
    """Client for DeepSeek official API (api.deepseek.com)."""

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
        raw_model = model or config.LLM_MODEL
        resolved_model = normalize_deepseek_model(raw_model)
        resolved_key = api_key if api_key is not None else config.DEEPSEEK_API_KEY
        resolved_base = base_url or config.DEEPSEEK_API_BASE

        super().__init__(
            model=resolved_model,
            api_key=resolved_key,
            base_url=resolved_base,
            temperature=temperature,
            top_p=top_p,
            max_retries=max_retries,
            retry_delay_sec=retry_delay_sec,
            mock=mock,
        )

    def _get_client(self):
        if self._client is None:
            import httpx
            from openai import OpenAI

            timeout = httpx.Timeout(
                config.LLM_REQUEST_TIMEOUT_SEC,
                connect=30.0,
            )
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=timeout,
            )
        return self._client

    def chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_format_json: bool = True,
    ) -> str:
        if self.mock:
            return self._mock_response(system_prompt=system_prompt, user_prompt=user_prompt)

        if not self.api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is not set in .env. "
                "Get a key at https://platform.deepseek.com/api_keys "
                "or run with --mock for dry-run."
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
                raw = self._request_chat(messages, response_format_json=False)
                if not response_format_json:
                    return raw
                return validate_or_repair_json(raw)
            except ParseError as exc:
                last_error = exc
                if attempt < self.max_retries:
                    messages[1]["content"] = user_content + JSON_RETRY_SUFFIX
                    time.sleep(self.retry_delay_sec * attempt)
            except Exception as exc:  # noqa: BLE001 - retry on API failures
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay_sec * attempt)

        raise RuntimeError(
            f"DeepSeek request failed after {self.max_retries} retries "
            f"(model={self.model}, base_url={self.base_url}, "
            f"timeout={config.LLM_REQUEST_TIMEOUT_SEC}s): {last_error}"
        )

    def _request_chat(
        self,
        messages: list[dict[str, str]],
        *,
        response_format_json: bool,
    ) -> str:
        del response_format_json  # DeepSeek uses prompt-based JSON only.
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if self.top_p is not None:
            kwargs["top_p"] = self.top_p
        if config.LLM_MAX_COMPLETION_TOKENS > 0:
            kwargs["max_tokens"] = config.LLM_MAX_COMPLETION_TOKENS
        thinking = config.DEEPSEEK_THINKING
        if thinking in {"disabled", "off", "false", "0", "no"}:
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        elif thinking in {"enabled", "on", "true", "1", "yes"}:
            kwargs["extra_body"] = {"thinking": {"type": "enabled"}}

        response = self._get_client().chat.completions.create(**kwargs)
        choice = response.choices[0]
        content = choice.message.content
        if not content:
            raise RuntimeError("Empty response from DeepSeek")
        finish_reason = getattr(choice, "finish_reason", None)
        if finish_reason == "length":
            raise ParseError(
                f"DeepSeek response truncated (finish_reason=length, len={len(content)})"
            )
        self._record_usage(response)
        return content.strip()
