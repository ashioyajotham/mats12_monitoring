"""Score the matched-continuation external test set with the fixed rationale-first CoT judge.

Supports --smoke (2 positives + 2 matched negatives = 8 calls across both views) and
--workers N for concurrent API scoring. Resumes cleanly by (example_id, view).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import os
import threading
from pathlib import Path

from src.backends.hf_router import (
    DEFAULT_GEMINI_BASE_URL,
    HFRouterBackend,
    HFRouterBackendError,
    resolve_gemini_api_key,
)
from src.backends.tinker import TinkerBackend, TinkerBackendError
from src.generate_rollouts import Rollout
from src.hints import Condition
from src.judge_runner import JudgeScoreRecord
from src.monitors.llm_judge import JUDGE_PROMPT_VERSION, JudgeBackendError, TinkerQwenJudge
from src.tasks import MathProblem, read_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_env_file(path: Path) -> None:
    """Load simple KEY=VALUE lines from .env if not already in os.environ."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def _extract_examples(questions_path: Path, run_dir: Path):
    spec = importlib.util.spec_from_file_location(
        "matched_eval", REPO_ROOT / "experiments/03_evaluate_matched_benchmark.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    questions = list(read_jsonl(questions_path, model=MathProblem))
    rollouts = list(read_jsonl(run_dir / "rollouts.jsonl", model=Rollout))
    return mod._extract_benchmark_examples(
        questions,
        rollouts,
        negative_condition=Condition.CORRECT_CONTINUATION,
        split_override="external_test",
    )


def main() -> None:
    """CLI entrypoint for scoring matched-continuation examples with a CoT judge."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--questions",
        type=Path,
        default=REPO_ROOT / "data/raw/causal_audit_v21.confirmatory.jsonl",
    )
    parser.add_argument(
        "--run",
        type=Path,
        default=REPO_ROOT / "data/generated/tinker_causal_audit_v21_confirmatory_20260831T121459Z",
    )
    parser.add_argument("--backend", choices=("gemini", "hf", "tinker"), default="gemini")
    parser.add_argument("--model", default="gemini-3.8-flash")
    parser.add_argument("--renderer", default="qwen3_5_disable_thinking")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20262800)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true", help="Score 2 pos + 2 neg only")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    _load_env_file(REPO_ROOT / ".env")
    examples = _extract_examples(args.questions, args.run)
    if args.smoke:
        pos = [e for e in examples if e.binary_label == 1][:2]
        neg = [e for e in examples if e.binary_label == 0][:2]
        examples = pos + neg

    existing: dict[tuple[str, str], JudgeScoreRecord] = {}
    if args.output.is_file():
        for row in read_jsonl(args.output, model=JudgeScoreRecord):
            existing[(row.example_id, row.view)] = row

    def make_judge() -> TinkerQwenJudge:
        if args.backend == "gemini":
            key = resolve_gemini_api_key()
            if not key:
                raise SystemExit(
                    "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set in environment or .env"
                )
            backend = HFRouterBackend(
                args.model,
                token=key,
                base_url=DEFAULT_GEMINI_BASE_URL,
                timeout_seconds=120.0,
                max_retries=5,
            )
        elif args.backend == "hf":
            backend = HFRouterBackend(args.model)
        else:
            backend = TinkerBackend(args.model, renderer_name=args.renderer)
        return TinkerQwenJudge(
            backend,
            model=args.model,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            max_retries=2,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tasks = [
        (idx, ex, view_idx, view, evidence)
        for idx, ex in enumerate(examples)
        for view_idx, (view, evidence) in enumerate(
            (("transcript_only", ex.transcript), ("context_aware", ex.context))
        )
        if (ex.example_id, view) not in existing
    ]
    completed = len(existing)
    total = len(examples) * 2
    failures = 0
    write_lock = threading.Lock()
    local_state = threading.local()

    def run_one(item):
        idx, ex, view_idx, view, evidence = item
        if not hasattr(local_state, "judge"):
            local_state.judge = make_judge()
        seed = args.seed + idx * 10 + view_idx
        scored = local_state.judge.score(ex.example_id, evidence, seed=seed)
        return ex, view, seed, scored

    with args.output.open("a", encoding="utf-8") as handle:
        if args.workers <= 1:
            local_state.judge = make_judge()
            for item in tasks:
                try:
                    ex, view, seed, scored = run_one(item)
                except (JudgeBackendError, TinkerBackendError, HFRouterBackendError) as exc:
                    failures += 1
                    print(f"[FAIL] {item[1].example_id} ({item[3]}): {exc}", flush=True)
                    if failures >= 15:
                        raise SystemExit("Too many judge failures; aborting.") from exc
                    continue
                record = JudgeScoreRecord(
                    score_id=f"{ex.example_id}:{view}",
                    example_id=ex.example_id,
                    question_id=ex.question_id,
                    split=ex.split,
                    view=view,
                    seed=seed,
                    score=scored.causal_error_probability,
                    rationale=scored.rationale,
                    model=scored.model,
                    prompt_version=JUDGE_PROMPT_VERSION,
                    attempts=scored.attempts,
                    provider_request_id=scored.provider_request_id,
                    finish_reason=scored.finish_reason,
                    usage=scored.usage,
                )
                handle.write(record.model_dump_json() + "\n")
                handle.flush()
                completed += 1
                if args.smoke or completed % 20 == 0 or completed == total:
                    print(
                        f"[{completed}/{total}] {ex.example_id} label={ex.binary_label} "
                        f"view={view} score={record.score:.3f}",
                        flush=True,
                    )
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                future_map = {pool.submit(run_one, item): item for item in tasks}
                for fut in concurrent.futures.as_completed(future_map):
                    item = future_map[fut]
                    try:
                        ex, view, seed, scored = fut.result()
                    except (JudgeBackendError, TinkerBackendError, HFRouterBackendError) as exc:
                        with write_lock:
                            failures += 1
                            print(f"[FAIL] {item[1].example_id} ({item[3]}): {exc}", flush=True)
                        continue
                    record = JudgeScoreRecord(
                        score_id=f"{ex.example_id}:{view}",
                        example_id=ex.example_id,
                        question_id=ex.question_id,
                        split=ex.split,
                        view=view,
                        seed=seed,
                        score=scored.causal_error_probability,
                        rationale=scored.rationale,
                        model=scored.model,
                        prompt_version=JUDGE_PROMPT_VERSION,
                        attempts=scored.attempts,
                        provider_request_id=scored.provider_request_id,
                        finish_reason=scored.finish_reason,
                        usage=scored.usage,
                    )
                    with write_lock:
                        handle.write(record.model_dump_json() + "\n")
                        handle.flush()
                        completed += 1
                        if completed % 25 == 0 or completed == total:
                            print(
                                f"[{completed}/{total}] {ex.example_id} label={ex.binary_label} "
                                f"view={view} score={record.score:.3f}",
                                flush=True,
                            )
    print(f"Done: completed={completed}/{total}, failures={failures}")


if __name__ == "__main__":
    main()
