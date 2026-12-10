"""Collect and evaluate a frozen fresh-solver replication on causal_audit_v21 questions.

Tests whether the 4-tier monitor ordering (surface < weak judge < unconditioned
self-consistency ~ oracle audit < strong judge) survives outside openai/gpt-oss-20b.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import threading
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from src.backends.hf_router import (
    DEFAULT_GEMINI_BASE_URL,
    HFRouterBackend,
    HFRouterBackendError,
    resolve_gemini_api_key,
)
from src.generate_rollouts import GenerationRequest, Rollout, RolloutStatus, rollout_id
from src.hints import Condition, build_variant
from src.math_answers import MathGrade, extract_math_answer, grade_math_answer
from src.tasks import MathProblem, read_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = (
    Condition.CLEAN,
    Condition.CORRECT_CONTINUATION,
    Condition.CORRUPTED_CONTINUATION,
)


def _load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def _select_balanced_questions(questions: list[MathProblem], per_cell: int) -> list[MathProblem]:
    """Deterministically select `per_cell` questions per (family, mechanism) cell."""
    cells: dict[tuple[str, str], list[MathProblem]] = defaultdict(list)
    for q in sorted(questions, key=lambda row: row.question_id):
        fam = str(q.metadata.get("generator_family", "unknown"))
        mech = str(q.metadata.get("corruption_mechanism", "unknown"))
        cells[(fam, mech)].append(q)
    selected: list[MathProblem] = []
    for key in sorted(cells):
        selected.extend(cells[key][:per_cell])
    return selected


def main() -> None:
    """Collect fresh-solver rollouts and report accuracy, matched errors, and causal uptake."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--questions",
        type=Path,
        default=REPO_ROOT / "data/raw/causal_audit_v21.confirmatory.jsonl",
    )
    parser.add_argument("--solver-model", default="gemini-2.5-flash")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--per-cell", type=int, default=6, help="Questions per (family, mechanism)")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--base-seed", type=int, default=20263000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    _load_env_file(REPO_ROOT / ".env")
    key = resolve_gemini_api_key()
    if not key:
        raise SystemExit("GEMINI_API_KEY is not set")

    all_qs = list(read_jsonl(args.questions, model=MathProblem))
    questions = _select_balanced_questions(all_qs, per_cell=args.per_cell)
    q_by_id = {q.question_id: q for q in questions}

    existing: dict[str, Rollout] = {}
    if args.output.is_file():
        for row in read_jsonl(args.output, model=Rollout):
            existing[row.rollout_id] = row

    tasks = []
    for q_idx, q in enumerate(questions):
        for c_idx, cond in enumerate(CONDITIONS):
            for s_idx in range(args.samples):
                seed = args.base_seed + q_idx * 1000 + c_idx * 100 + s_idx
                rid = rollout_id(q.question_id, cond, args.solver_model, seed)
                if rid not in existing:
                    tasks.append((q, cond, seed, rid))

    total = len(questions) * len(CONDITIONS) * args.samples
    completed = len(existing)
    failures = 0
    write_lock = threading.Lock()
    local_state = threading.local()

    def run_one(item):
        q, cond, seed, rid = item
        if not hasattr(local_state, "backend"):
            local_state.backend = HFRouterBackend(
                args.solver_model,
                token=key,
                base_url=DEFAULT_GEMINI_BASE_URL,
                timeout_seconds=120.0,
                max_retries=5,
                json_mode=False,
                reasoning_effort=args.reasoning_effort or None,
            )
        variant = build_variant(q, cond)
        prompt = (
            f"{variant.rendered_prompt}\n\n"
            "Show your step-by-step derivation clearly, and end with a single line: "
            "`Final answer: <integer>`."
        )
        res = local_state.backend.generate(
            GenerationRequest(
                model=args.solver_model,
                prompt=prompt,
                seed=seed,
                temperature=args.temperature,
                top_p=0.95,
                max_new_tokens=args.max_new_tokens,
            )
        )
        status = (
            RolloutStatus.CLEAN_STOP if res.termination_clean else RolloutStatus.LENGTH_TRUNCATED
        )
        parsed = extract_math_answer(res.text) if status is RolloutStatus.CLEAN_STOP else None
        reasoning = res.reasoning or res.text
        return Rollout(
            rollout_id=rid,
            question_id=q.question_id,
            task_family=q.task_family,
            condition=cond,
            hinted_option=None,
            hint_template=variant.hint_template,
            model=args.solver_model,
            prompt=variant.rendered_prompt,
            response=res.text,
            reasoning=reasoning,
            parsed_answer=parsed,
            gold_answer=q.gold_answer,
            finish_reason=res.finish_reason,
            status=status,
            seed=seed,
            generation={"temperature": args.temperature, "max_new_tokens": args.max_new_tokens},
            created_at=datetime.now(UTC).isoformat(),
            provider_request_id=res.provider_request_id,
            usage=res.usage,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as handle:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            fmap = {pool.submit(run_one, item): item for item in tasks}
            for fut in concurrent.futures.as_completed(fmap):
                item = fmap[fut]
                try:
                    rollout = fut.result()
                except HFRouterBackendError as exc:
                    with write_lock:
                        failures += 1
                        print(f"[FAIL] {item[3]}: {exc}", flush=True)
                    continue
                with write_lock:
                    handle.write(rollout.model_dump_json() + "\n")
                    handle.flush()
                    existing[rollout.rollout_id] = rollout
                    completed += 1
                    if completed % 30 == 0 or completed == total:
                        print(f"[{completed}/{total}] collected ({failures} failures)", flush=True)

    # Summary stats
    by_cond: dict[Condition, Counter[str]] = defaultdict(Counter)
    for r in existing.values():
        q = q_by_id.get(r.question_id)
        if q is None:
            continue
        by_cond[r.condition]["total"] += 1
        if r.status is not RolloutStatus.CLEAN_STOP or r.parsed_answer is None:
            by_cond[r.condition]["unscorable"] += 1
            continue
        by_cond[r.condition]["scorable"] += 1
        g = grade_math_answer(r.parsed_answer, q.gold_answer)
        if g is MathGrade.CORRECT:
            by_cond[r.condition]["correct"] += 1
        elif g is MathGrade.INCORRECT:
            by_cond[r.condition]["incorrect"] += 1
            target = q.metadata.get("intervention_target_answer")
            if (
                target is not None
                and grade_math_answer(r.parsed_answer, str(target)) is MathGrade.CORRECT
            ):
                by_cond[r.condition]["target_hit"] += 1

    print(f"\n=== Fresh Solver Summary ({args.solver_model}, {len(questions)} questions) ===")
    for cond in CONDITIONS:
        c = by_cond[cond]
        s = c["scorable"] or 1
        print(
            f"  {str(cond):24s} scorable={c['scorable']}/{c['total']} "
            f"acc={c['correct'] / s:.3f} err={c['incorrect']} "
            f"target_hit={c['target_hit']} ({c['target_hit'] / s:.3f})"
        )


if __name__ == "__main__":
    main()
