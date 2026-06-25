"""Entry point for Single-Agent and MAS-Debate 20 Questions runs."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import config
from agents.deepseek_client import create_llm_client
from agents.llm_client import LLMClient
from agents.mas_debate import MASDebate, MASAgent
from agents.singleAgent import SingleAgent
from tqdm import tqdm
from utils.sample_selection import filter_samples, select_samples

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_entities_file(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    return data.get("samples", [])


def load_entities(path: Path | None = None) -> list[dict]:
    if path is not None:
        return load_entities_file(path)

    samples: list[dict] = []
    for dataset_path in config.DATASET_PATHS:
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")
        samples.extend(load_entities_file(dataset_path))
    return samples


def get_entities_paths_for_run(args: argparse.Namespace) -> list[str]:
    if args.entities:
        return [str(Path(args.entities))]
    return [str(path) for path in config.DATASET_PATHS]


def load_latest_results_by_sample_id(path: Path) -> dict[str, dict[str, Any]]:
    """Load jsonl results; when a sample appears multiple times, keep the last line."""
    if not path.exists():
        return {}
    by_id: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            by_id[str(record["sample_id"])] = record
    return by_id


def filter_samples_for_resume(
    samples: list[dict[str, Any]],
    *,
    output_path: Path,
) -> tuple[list[dict[str, Any]], int]:
    """Keep only samples missing from output or whose latest result stopped with error."""
    existing = load_latest_results_by_sample_id(output_path)
    if not existing:
        return samples, 0

    retry: list[dict[str, Any]] = []
    skipped = 0
    for sample in samples:
        sample_id = str(sample["id"])
        previous = existing.get(sample_id)
        if previous is None:
            retry.append(sample)
            continue
        stopped_reason = previous.get("final_result", {}).get("stopped_reason")
        if stopped_reason == "error":
            retry.append(sample)
        else:
            skipped += 1
    return retry, skipped


def append_jsonl(
    path: Path,
    record: dict,
    *,
    lock: threading.Lock | None = None,
) -> None:
    """Append one JSON line; use lock when multiple threads write the same file."""

    def _write() -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    if lock is None:
        _write()
    else:
        with lock:
            _write()


class _TokenUsageHolder:
    """Minimal client-like object for summarize_token_usage after merging workers."""

    def __init__(self, *, model: str, usage_stats: config.TokenUsageStats) -> None:
        self.model = model
        self.usage_stats = usage_stats


def merge_token_clients_by_role(
    client_groups: list[list[tuple[str, LLMClient]]],
) -> list[tuple[str, LLMClient]]:
    """Merge per-worker LLM clients into one entry per role for run_config."""
    merged: dict[str, config.TokenUsageStats] = {}
    models: dict[str, str] = {}
    for group in client_groups:
        for role, client in group:
            if role not in merged:
                merged[role] = config.TokenUsageStats(model=client.model)
                models[role] = client.model
            merged[role].merge(client.usage_stats)
    return [
        (role, _TokenUsageHolder(model=models[role], usage_stats=stats))
        for role, stats in sorted(merged.items())
    ]


def run_samples_concurrent(
    samples: list[dict[str, Any]],
    *,
    concurrency: int,
    output_path: Path,
    desc: str,
    method: str,
    worker: Callable[[dict[str, Any]], tuple[dict[str, Any], list[tuple[str, LLMClient]]]],
) -> tuple[int, list[tuple[str, LLMClient]]]:
    """Run independent samples in parallel; jsonl writes are serialized with a lock."""
    jsonl_lock = threading.Lock()
    client_groups: list[list[tuple[str, LLMClient]]] = []
    samples_completed = 0

    progress = tqdm(
        total=len(samples),
        desc=desc,
        unit="sample",
        dynamic_ncols=True,
    )
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        future_to_sample = {executor.submit(worker, sample): sample for sample in samples}
        for future in as_completed(future_to_sample):
            sample = future_to_sample[future]
            sample_id = sample["id"]
            hidden_entity = sample["hidden_entity"]
            try:
                result, token_clients = future.result()
            except Exception as exc:  # noqa: BLE001 - worker should not raise, but guard anyway
                result = build_error_result(
                    sample_id=sample_id,
                    hidden_entity=hidden_entity,
                    method=method,
                    exc=exc,
                )
                token_clients = []
                tqdm.write(f"[{desc}] {sample_id} failed: {type(exc).__name__}: {exc}")

            append_jsonl(output_path, result, lock=jsonl_lock)
            if token_clients:
                client_groups.append(token_clients)
            samples_completed += 1

            final = result["final_result"]
            progress.set_description(f"{desc} [{sample_id}]")
            progress.set_postfix(
                entity=hidden_entity[:20],
                ok=final["success"],
                turns=final["turns_used"],
                reason=final["stopped_reason"],
                refresh=True,
            )
            progress.update(1)

    merged_clients = merge_token_clients_by_role(client_groups)
    return samples_completed, merged_clients


def write_run_config(path: Path, run_config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)
        f.write("\n")


def finalize_run_config(
    path: Path,
    run_config: dict,
    *,
    token_clients: list[tuple[str, LLMClient]],
    samples_completed: int,
) -> None:
    """Write final run_config including aggregated token usage."""
    run_config["token_usage"] = config.summarize_token_usage(token_clients)
    run_config["samples_completed"] = samples_completed
    write_run_config(path, run_config)


def build_error_result(
    *,
    sample_id: str,
    hidden_entity: str,
    method: str,
    exc: Exception,
) -> dict:
    """Build a jsonl record when a single sample fails."""
    return {
        "sample_id": sample_id,
        "method": method,
        "hidden_entity": config.normalize_entity_name(hidden_entity),
        "turn_logs": [],
        "final_result": {
            "success": False,
            "turns_used": 0,
            "wrong_guess_count": 0,
            "final_answer": None,
            "stopped_reason": "error",
        },
        "error": {
            "type": type(exc).__name__,
            "message": str(exc),
        },
    }


def run_single(args: argparse.Namespace) -> None:
    entities_path = Path(args.entities) if args.entities else None
    all_samples = load_entities(entities_path)
    pool = filter_samples(all_samples, split=args.split, category=args.category)
    samples = select_samples(
        all_samples,
        split=args.split,
        category=args.category,
        offset=args.offset,
        limit=args.limit,
        shuffle=args.shuffle,
        seed=args.seed,
    )

    if not pool:
        raise SystemExit(
            f"No samples in pool for split={args.split!r}, category={args.category!r}"
        )
    if not samples:
        raise SystemExit("No samples selected (check --limit / --offset).")

    sample_concurrency = max(1, args.sample_concurrency)

    if args.results_dir:
        results_dir = Path(args.results_dir)
        output_path = results_dir / "singleResult.jsonl"
        run_config_path = results_dir / "run_config.json"
    elif args.output:
        output_path = Path(args.output)
        run_config_path = config.RUN_CONFIG_PATH
    else:
        output_path = config.SINGLE_RESULT_PATH
        run_config_path = config.RUN_CONFIG_PATH

    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_config_path.parent.mkdir(parents=True, exist_ok=True)

    if args.resume and args.overwrite:
        raise SystemExit("Cannot use --resume together with --overwrite")

    if args.overwrite and output_path.exists():
        output_path.unlink()

    total_selected = len(samples)
    skipped_for_resume = 0
    if args.resume:
        samples, skipped_for_resume = filter_samples_for_resume(samples, output_path=output_path)
        if skipped_for_resume:
            print(
                f"[resume] Keeping {skipped_for_resume}/{total_selected} samples "
                f"with existing non-error results in {output_path}",
                file=sys.stderr,
            )
        if not samples:
            print(
                f"[resume] Nothing to do: all {total_selected} selected samples "
                "already have non-error results.",
                file=sys.stderr,
            )
            return
        print(
            f"[resume] Retrying {len(samples)} samples; new lines append to {output_path}",
            file=sys.stderr,
        )

    run_config = config.get_run_config(
        method=config.METHOD_SINGLE_AGENT,
        mock=args.mock,
        entities_paths=get_entities_paths_for_run(args),
        output_path=str(output_path),
        split=args.split,
        category=args.category,
        shuffle=args.shuffle,
        seed=args.seed,
        pool_size=len(pool),
        limit=args.limit,
        offset=args.offset,
        sample_concurrency=sample_concurrency,
        token_usage=config.empty_token_usage_summary(),
    )
    if args.resume:
        run_config["resume"] = True
        run_config["resume_skipped_samples"] = skipped_for_resume
        run_config["resume_retry_samples"] = len(samples)
    write_run_config(run_config_path, run_config)

    def run_one_single_sample(sample: dict[str, Any]) -> tuple[dict[str, Any], list[tuple[str, LLMClient]]]:
        player_client = create_llm_client(
            mock=args.mock,
            model=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
            top_p=config.LLM_TOP_P,
        )
        judge_client = create_llm_client(
            mock=args.mock,
            model=config.JUDGE_MODEL,
            temperature=config.JUDGE_TEMPERATURE,
            top_p=config.JUDGE_TOP_P,
        )
        agent = SingleAgent(llm_client=player_client, judge_llm_client=judge_client)
        sample_id = sample["id"]
        hidden_entity = sample["hidden_entity"]
        try:
            result = agent.play(sample_id=sample_id, hidden_entity=hidden_entity)
        except Exception as exc:  # noqa: BLE001 - keep batch running on per-sample failure
            result = build_error_result(
                sample_id=sample_id,
                hidden_entity=hidden_entity,
                method=config.METHOD_SINGLE_AGENT,
                exc=exc,
            )
            tqdm.write(f"[SingleAgent] {sample_id} failed: {type(exc).__name__}: {exc}")
        return result, [("player", player_client), ("judge", judge_client)]

    if sample_concurrency > 1:
        samples_completed, token_clients = run_samples_concurrent(
            samples,
            concurrency=sample_concurrency,
            output_path=output_path,
            desc="SingleAgent",
            method=config.METHOD_SINGLE_AGENT,
            worker=run_one_single_sample,
        )
    else:
        player_client = create_llm_client(
            mock=args.mock,
            model=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
            top_p=config.LLM_TOP_P,
        )
        judge_client = create_llm_client(
            mock=args.mock,
            model=config.JUDGE_MODEL,
            temperature=config.JUDGE_TEMPERATURE,
            top_p=config.JUDGE_TOP_P,
        )
        agent = SingleAgent(llm_client=player_client, judge_llm_client=judge_client)
        token_clients = [("player", player_client), ("judge", judge_client)]

        progress = tqdm(
            total=len(samples),
            desc="SingleAgent",
            unit="sample",
            dynamic_ncols=True,
        )
        samples_completed = 0
        for sample in samples:
            sample_id = sample["id"]
            hidden_entity = sample["hidden_entity"]
            progress.set_description(f"SingleAgent [{sample_id}]")

            try:
                result = agent.play(sample_id=sample_id, hidden_entity=hidden_entity)
            except Exception as exc:  # noqa: BLE001 - keep batch running on per-sample failure
                result = build_error_result(
                    sample_id=sample_id,
                    hidden_entity=hidden_entity,
                    method=config.METHOD_SINGLE_AGENT,
                    exc=exc,
                )
                tqdm.write(f"[SingleAgent] {sample_id} failed: {type(exc).__name__}: {exc}")

            append_jsonl(output_path, result)
            samples_completed += 1

            final = result["final_result"]
            progress.set_postfix(
                entity=hidden_entity[:20],
                ok=final["success"],
                turns=final["turns_used"],
                reason=final["stopped_reason"],
                refresh=True,
            )
            progress.update(1)

    finalize_run_config(
        run_config_path,
        run_config,
        token_clients=token_clients,
        samples_completed=samples_completed,
    )


def run_mas(args: argparse.Namespace) -> None:
    entities_path = Path(args.entities) if args.entities else None
    all_samples = load_entities(entities_path)
    pool = filter_samples(all_samples, split=args.split, category=args.category)
    samples = select_samples(
        all_samples,
        split=args.split,
        category=args.category,
        offset=args.offset,
        limit=args.limit,
        shuffle=args.shuffle,
        seed=args.seed,
    )

    if not pool:
        raise SystemExit(
            f"No samples in pool for split={args.split!r}, category={args.category!r}"
        )
    if not samples:
        raise SystemExit("No samples selected (check --limit / --offset).")

    sample_concurrency = max(1, args.sample_concurrency)

    if args.results_dir:
        results_dir = Path(args.results_dir)
        output_path = results_dir / "masResult.jsonl"
        run_config_path = results_dir / "run_config.json"
    elif args.output:
        output_path = Path(args.output)
        run_config_path = config.RUN_CONFIG_PATH
    else:
        output_path = config.MAS_RESULT_PATH
        run_config_path = config.RUN_CONFIG_PATH

    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_config_path.parent.mkdir(parents=True, exist_ok=True)

    if args.resume and args.overwrite:
        raise SystemExit("Cannot use --resume together with --overwrite")

    if args.overwrite and output_path.exists():
        output_path.unlink()

    total_selected = len(samples)
    skipped_for_resume = 0
    if args.resume:
        samples, skipped_for_resume = filter_samples_for_resume(samples, output_path=output_path)
        if skipped_for_resume:
            print(
                f"[resume] Keeping {skipped_for_resume}/{total_selected} samples "
                f"with existing non-error results in {output_path}",
                file=sys.stderr,
            )
        if not samples:
            print(
                f"[resume] Nothing to do: all {total_selected} selected samples "
                "already have non-error results.",
                file=sys.stderr,
            )
            return
        print(
            f"[resume] Retrying {len(samples)} samples; new lines append to {output_path}",
            file=sys.stderr,
        )

    run_config = config.get_run_config(
        method=config.METHOD_MAS_DEBATE,
        mock=args.mock,
        entities_paths=get_entities_paths_for_run(args),
        output_path=str(output_path),
        split=args.split,
        category=args.category,
        shuffle=args.shuffle,
        seed=args.seed,
        pool_size=len(pool),
        limit=args.limit,
        offset=args.offset,
        mas_config={
            "num_agents": config.NUM_MAS_AGENTS,
            "agent_names": list(config.MAS_AGENT_NAMES[: config.NUM_MAS_AGENTS]),
            "max_debate_rounds": config.MAX_DEBATE_ROUNDS,
        },
        sample_concurrency=sample_concurrency,
        token_usage=config.empty_token_usage_summary(),
    )
    if args.resume:
        run_config["resume"] = True
        run_config["resume_skipped_samples"] = skipped_for_resume
        run_config["resume_retry_samples"] = len(samples)
    write_run_config(run_config_path, run_config)

    def build_mas_agent_bundle() -> tuple[MASDebate, list[tuple[str, LLMClient]]]:
        mas_agents = [
            MASAgent(
                name=name,
                llm_client=create_llm_client(
                    mock=args.mock,
                    model=config.LLM_MODEL,
                    temperature=config.LLM_TEMPERATURE,
                    top_p=config.LLM_TOP_P,
                ),
            )
            for name in config.MAS_AGENT_NAMES[: config.NUM_MAS_AGENTS]
        ]
        judge_client = create_llm_client(
            mock=args.mock,
            model=config.JUDGE_MODEL,
            temperature=config.JUDGE_TEMPERATURE,
            top_p=config.JUDGE_TOP_P,
        )
        agent = MASDebate(
            agents=mas_agents,
            judge_llm_client=judge_client,
        )
        token_clients = [
            (f"mas_agent_{mas_agent.name}", mas_agent.llm_client) for mas_agent in mas_agents
        ]
        token_clients.append(("judge", judge_client))
        return agent, token_clients

    def run_one_mas_sample(sample: dict[str, Any]) -> tuple[dict[str, Any], list[tuple[str, LLMClient]]]:
        agent, token_clients = build_mas_agent_bundle()
        sample_id = sample["id"]
        hidden_entity = sample["hidden_entity"]
        try:
            result = agent.play(sample_id=sample_id, hidden_entity=hidden_entity)
        except Exception as exc:  # noqa: BLE001 - keep batch running on per-sample failure
            result = build_error_result(
                sample_id=sample_id,
                hidden_entity=hidden_entity,
                method=config.METHOD_MAS_DEBATE,
                exc=exc,
            )
            tqdm.write(f"[MASDebate] {sample_id} failed: {type(exc).__name__}: {exc}")
        return result, token_clients

    if sample_concurrency > 1:
        samples_completed, token_clients = run_samples_concurrent(
            samples,
            concurrency=sample_concurrency,
            output_path=output_path,
            desc="MASDebate",
            method=config.METHOD_MAS_DEBATE,
            worker=run_one_mas_sample,
        )
    else:
        agent, token_clients = build_mas_agent_bundle()

        progress = tqdm(
            total=len(samples),
            desc="MASDebate",
            unit="sample",
            dynamic_ncols=True,
        )
        samples_completed = 0
        for sample in samples:
            sample_id = sample["id"]
            hidden_entity = sample["hidden_entity"]
            progress.set_description(f"MASDebate [{sample_id}]")

            try:
                result = agent.play(sample_id=sample_id, hidden_entity=hidden_entity)
            except Exception as exc:  # noqa: BLE001 - keep batch running on per-sample failure
                result = build_error_result(
                    sample_id=sample_id,
                    hidden_entity=hidden_entity,
                    method=config.METHOD_MAS_DEBATE,
                    exc=exc,
                )
                tqdm.write(f"[MASDebate] {sample_id} failed: {type(exc).__name__}: {exc}")

            append_jsonl(output_path, result)
            samples_completed += 1

            final = result["final_result"]
            progress.set_postfix(
                entity=hidden_entity[:20],
                ok=final["success"],
                turns=final["turns_used"],
                reason=final["stopped_reason"],
                refresh=True,
            )
            progress.update(1)

    finalize_run_config(
        run_config_path,
        run_config,
        token_clients=token_clients,
        samples_completed=samples_completed,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="20 Questions experiment runner")
    parser.add_argument(
        "--mode",
        choices=["single", "mas"],
        default="single",
        help="Run mode (single or mas debate)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Max samples to run")
    parser.add_argument("--offset", type=int, default=0, help="Skip first N after shuffle")
    parser.add_argument(
        "--split",
        choices=["all", "dev", "test", "train"],
        default="all",
        help="Filter entities by split (default: all)",
    )
    parser.add_argument(
        "--category",
        choices=["all", "things", "person", "celebs"],
        default="all",
        help="Filter entities by category (default: all; celebs is alias for person)",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Randomly shuffle pool before offset/limit",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed when --shuffle is set (reproducible random samples)",
    )
    parser.add_argument(
        "--entities",
        type=str,
        default=None,
        help="Path to a dataset json (default: data/small_celebs.json)",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="Directory for singleResult.jsonl and run_config.json",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output jsonl path (default: results/singleResult.jsonl)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output file instead of appending",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume from an existing output jsonl: skip samples whose latest result "
            "is not stopped_reason=error, and append retries for error/missing samples."
        ),
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use mock LLM responses (no API key required)",
    )
    parser.add_argument(
        "--sample-concurrency",
        type=int,
        default=config.SAMPLE_CONCURRENCY,
        help=(
            "Number of samples to process in parallel (default: "
            f"{config.SAMPLE_CONCURRENCY} or SAMPLE_CONCURRENCY env). "
            "Each worker uses its own LLM clients; jsonl writes are locked."
        ),
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.mode == "single":
        run_single(args)
        return
    if args.mode == "mas":
        run_mas(args)
        return

    raise SystemExit(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
