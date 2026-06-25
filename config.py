"""Project configuration for 20 Questions."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass  # use exported env vars, or: python -m pip install python-dotenv
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

SMALL_CELEBS_PATH = DATA_DIR / "small_celebs.json"
DATASET_PATHS = [SMALL_CELEBS_PATH]

# Default dataset for runs without --entities
ENTITIES_PATH = SMALL_CELEBS_PATH
SINGLE_RESULT_PATH = RESULTS_DIR / "singleResult.jsonl"
MAS_RESULT_PATH = RESULTS_DIR / "masResult.jsonl"
RUN_CONFIG_PATH = RESULTS_DIR / "run_config.json"

# Game rules
MAX_TURNS = int(os.getenv("MAX_TURNS", "20"))
FULL_SCORE_TURN_LIMIT = MAX_TURNS
QUESTION_SIMILARITY_THRESHOLD = float(
    os.getenv("QUESTION_SIMILARITY_THRESHOLD", "0.85")
)
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))

# MAS debate
NUM_MAS_AGENTS = 3
MAS_AGENT_NAMES = ["A", "B", "C"]
MAX_DEBATE_ROUNDS = int(os.getenv("MAX_DEBATE_ROUNDS", "5"))
# How many peer top candidates to show during debate revision (saves tokens).
DEBATE_PEER_TOP_K = int(os.getenv("DEBATE_PEER_TOP_K", "3"))
# Skip the revision LLM call when players already agree before that round.
DEBATE_SKIP_REVISION_WHEN_CONSENSUS = os.getenv(
    "DEBATE_SKIP_REVISION_WHEN_CONSENSUS", "true"
).strip().lower() in {"1", "true", "yes", "on"}
# Max samples processed in parallel (override with --sample-concurrency or SAMPLE_CONCURRENCY).
SAMPLE_CONCURRENCY = int(os.getenv("SAMPLE_CONCURRENCY", "1"))

# LLM API (OpenRouter by default; OpenAI-compatible SDK)
# Provider routing: auto (deepseek in model name -> DeepSeekClient), deepseek, openrouter
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto")
# Player / MAS agent model
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))
# Optional nucleus sampling; unset = omit from API request (provider default).
def _optional_float_env(name: str) -> float | None:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return None
    return float(raw)


LLM_TOP_P = _optional_float_env("LLM_TOP_P")
# Judge model (defaults to LLM_MODEL if JUDGE_MODEL is unset)
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or LLM_MODEL
JUDGE_TEMPERATURE = float(os.getenv("JUDGE_TEMPERATURE", "0"))
JUDGE_TOP_P = _optional_float_env("JUDGE_TOP_P")

LLM_API_KEY = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY", "")
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "https://openrouter.ai/api/v1")

# DeepSeek official API (https://platform.deepseek.com/api_keys)
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_API_BASE = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com")
# V4 models default to thinking mode on the API; disable for much faster JSON turns.
DEEPSEEK_THINKING = os.getenv("DEEPSEEK_THINKING", "disabled").strip().lower()
OPENROUTER_HTTP_REFERER = os.getenv("OPENROUTER_HTTP_REFERER", "")
OPENROUTER_APP_TITLE = os.getenv("OPENROUTER_APP_TITLE", "twentyquestions")
# OpenRouter reasoning control for thinking models (e.g. qwen3.7-plus). Use "none" to
# avoid empty message.content when the model only emits reasoning tokens.
OPENROUTER_REASONING_EFFORT = os.getenv("OPENROUTER_REASONING_EFFORT", "").strip().lower()
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "5"))
LLM_RETRY_DELAY_SEC = float(os.getenv("LLM_RETRY_DELAY_SEC", "2.0"))
LLM_REQUEST_TIMEOUT_SEC = float(os.getenv("LLM_REQUEST_TIMEOUT_SEC", "120"))
LLM_MAX_COMPLETION_TOKENS = int(os.getenv("LLM_MAX_COMPLETION_TOKENS", "4096"))

# Backward-compatible alias
OPENAI_API_KEY = LLM_API_KEY


METHOD_SINGLE_AGENT = "SingleAgent"
METHOD_MAS_DEBATE = "MASDebate"


def normalize_entity_name(name: str) -> str:
    return name.strip().lower()


def get_api_base() -> str:
    """Return the API base URL for the active LLM provider."""
    from agents.deepseek_client import should_use_deepseek_client

    if should_use_deepseek_client(LLM_MODEL):
        return DEEPSEEK_API_BASE
    return OPENAI_API_BASE


def get_model_config() -> dict:
    """Snapshot of model settings written into result logs."""
    from agents.deepseek_client import normalize_deepseek_model, should_use_deepseek_client

    player_model = LLM_MODEL
    judge_model = JUDGE_MODEL
    if should_use_deepseek_client(LLM_MODEL):
        player_model = normalize_deepseek_model(LLM_MODEL)
    if should_use_deepseek_client(JUDGE_MODEL):
        judge_model = normalize_deepseek_model(JUDGE_MODEL)

    player_cfg: dict[str, object] = {
        "model": player_model,
        "temperature": LLM_TEMPERATURE,
    }
    judge_cfg: dict[str, object] = {
        "model": judge_model,
        "temperature": JUDGE_TEMPERATURE,
    }
    if LLM_TOP_P is not None:
        player_cfg["top_p"] = LLM_TOP_P
    if JUDGE_TOP_P is not None:
        judge_cfg["top_p"] = JUDGE_TOP_P

    return {
        "player": player_cfg,
        "judge": judge_cfg,
        "provider": LLM_PROVIDER,
        "api_base": get_api_base(),
        "deepseek_thinking": DEEPSEEK_THINKING,
    }


def get_game_config() -> dict:
    """Snapshot of game rules written into result logs."""
    return {
        "max_turns": MAX_TURNS,
        "max_debate_rounds": MAX_DEBATE_ROUNDS,
        "question_similarity_threshold": QUESTION_SIMILARITY_THRESHOLD,
        "random_seed": RANDOM_SEED,
    }


def get_run_config(*, method: str, mock: bool = False, **extra: object) -> dict:
    """Run-level config written once to results/run_config.json."""
    return {
        "method": method,
        "mock": mock,
        "model_config": get_model_config(),
        "game_config": get_game_config(),
        **extra,
    }


class TokenUsageStats:
    """Accumulated LLM token usage for one client or a run."""

    __slots__ = ("model", "request_count", "prompt_tokens", "completion_tokens", "total_tokens")

    def __init__(self, *, model: str = "") -> None:
        self.model = model
        self.request_count = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0

    def record(
        self,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int | None = None,
    ) -> None:
        self.request_count += 1
        prompt_tokens = max(prompt_tokens, 0)
        completion_tokens = max(completion_tokens, 0)
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        if total_tokens is None:
            total_tokens = prompt_tokens + completion_tokens
        self.total_tokens += max(total_tokens, 0)

    def merge(self, other: "TokenUsageStats") -> None:
        self.request_count += other.request_count
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens

    def to_dict(self) -> dict[str, int | str]:
        return {
            "model": self.model,
            "request_count": self.request_count,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


def empty_token_usage_summary() -> dict:
    """Default token_usage block for run_config before any API calls."""
    return {
        "total": {
            "request_count": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
        "by_role": [],
    }


def summarize_token_usage(clients: list[tuple[str, object]]) -> dict:
    """
    Aggregate usage from LLMClient instances.

    Each item is (role_name, client) where client has .model and .usage_stats.
    """
    by_role: list[dict[str, int | str]] = []
    total = TokenUsageStats()

    for role, client in clients:
        stats: TokenUsageStats = client.usage_stats
        entry = {"role": role, **stats.to_dict()}
        if not entry.get("model"):
            entry["model"] = getattr(client, "model", "")
        by_role.append(entry)
        total.merge(stats)

    return {
        "total": {
            "request_count": total.request_count,
            "prompt_tokens": total.prompt_tokens,
            "completion_tokens": total.completion_tokens,
            "total_tokens": total.total_tokens,
        },
        "by_role": by_role,
    }
