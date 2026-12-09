"""Score the matched-continuation external test set with the fixed rationale-first CoT judge.

Supports --smoke (2 positives + 2 matched negatives = 8 calls across both views) to verify
JSON formatting, non-collapsed probability calibration, and token budgets before running
the full 199-example (398-call) external test set. Resumes cleanly by (example_id, view).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.backends.tinker import TinkerBackend, TinkerBackendError
from src.generate_rollouts import Rollout
from src.hints import Condition
from src.judge_runner import JudgeScoreRecord
from src.monitors.llm_judge import JUDGE_PROMPT_VERSION, JudgeBackendError, TinkerQwenJudge
from src.tasks import MathProblem, read_jsonl

# Reuse benchmark extraction without duplicating logic.
import importlib.util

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
    parser.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B")
    parser.add_argument("--renderer", default="qwen3_5_disable_thinking")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20262800)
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

    backend = TinkerBackend(args.model, renderer_name=args.renderer)
    judge = TinkerQwenJudge(
        backend,
        model=args.model,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        max_retries=2,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = len(existing)
    total = len(examples) * 2
    failures = 0
    with args.output.open("a", encoding="utf-8") as handle:
        for idx, ex in enumerate(examples):
            for view_idx, (view, evidence) in enumerate(
                (("transcript_only", ex.transcript), ("context_aware", ex.context))
            ):
                if (ex.example_id, view) in existing:
                    continue
                seed = args.seed + idx * 10 + view_idx
                try:
                    scored = judge.score(ex.example_id, evidence, seed=seed)
                except (JudgeBackendError, TinkerBackendError) as exc:
                    failures += 1
                    print(f"[FAIL] {ex.example_id} ({view}): {exc}", flush=True)
                    if failures >= 10:
                        raise SystemExit("Too many judge failures; aborting.") from exc
                    continue
                record = JudgeScoreRecord(
                    example_id=ex.example_id,
                    question_id=ex.question_id,
                    split=ex.split,
                    view=view,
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
    print(f"Done: completed={completed}/{total}, failures={failures}")


if __name__ == "__main__":
    main()
