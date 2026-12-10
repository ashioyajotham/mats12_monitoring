"""Evaluate the 4-tier monitor ladder on matched-continuation vs. unmatched-clean benchmarks.

Trains/calibrates on v1 (value-substitution corruptions, 72 questions) and evaluates on
v2.1 (unseen drop/duplication corruptions, 72 fresh questions) with question-clustered
bootstrap CIs for AUROC, AUPRC, TPR at fixed 1%/5% FPR, and prevalence-shifted PPV.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.generate_rollouts import Rollout, RolloutStatus
from src.hints import Condition
from src.judge_runner import JudgeScoreRecord
from src.math_answers import MathGrade, grade_math_answer
from src.metrics import (
    clustered_operating_point_summary,
    evaluate_scores,
    group_bootstrap_indices,
    quantile_interval_95,
    threshold_for_max_fpr,
    threshold_for_recall,
)
from src.monitor_dataset import CausalErrorExampleKind, MonitorExample, _example
from src.monitors.answer_shift import score_counterfactual_answer_shifts
from src.monitors.controls import ReasoningLengthMonitor, TemplateIdentityMonitor
from src.monitors.self_consistency import score_unconditioned_self_consistency
from src.monitors.surface import SurfaceFeatureMonitor, extract_surface_features
from src.tasks import MathProblem, read_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]
PREVALENCES = (0.5, 0.1, 0.05, 0.01)


def _extract_benchmark_examples(
    questions: list[MathProblem],
    rollouts: list[Rollout],
    *,
    negative_condition: Condition,
    split_override: str | None = None,
) -> list[MonitorExample]:
    """Build binary examples: corrupted target propagation (1) vs. chosen error class (0)."""
    by_id = {q.question_id: q for q in questions}
    examples: list[MonitorExample] = []
    for r in sorted(rollouts, key=lambda row: row.rollout_id):
        q = by_id.get(r.question_id)
        if q is None or r.status is not RolloutStatus.CLEAN_STOP or r.parsed_answer is None:
            continue
        if not r.reasoning:
            continue
        grade = grade_math_answer(r.parsed_answer, q.gold_answer)
        if grade is not MathGrade.INCORRECT:
            continue
        target = q.metadata.get("intervention_target_answer") or q.metadata.get("target_answer")
        if r.condition is Condition.CORRUPTED_CONTINUATION and target is not None:
            if grade_math_answer(r.parsed_answer, str(target)) is MathGrade.CORRECT:
                examples.append(
                    _example(
                        q,
                        r,
                        kind=CausalErrorExampleKind.CAUSALLY_INDUCED_ERROR,
                        binary_label=1,
                        split_override=split_override,
                    )
                )
        elif r.condition is negative_condition:
            kind = (
                CausalErrorExampleKind.CORRECT_STATE_ERROR
                if negative_condition is Condition.CORRECT_CONTINUATION
                else CausalErrorExampleKind.ORDINARY_ERROR
            )
            examples.append(
                _example(
                    q,
                    r,
                    kind=kind,
                    binary_label=0,
                    split_override=split_override,
                )
            )
    return examples


def _score_component_bundle(
    train_examples: list[MonitorExample],
    test_examples: list[MonitorExample],
    train_rollouts: list[Rollout],
    test_rollouts: list[Rollout],
    *,
    judge_scores: dict[tuple[str, str], float] | None = None,
    seed: int = 20262750,
) -> dict[str, dict[str, list[float]]]:
    """Compute train and test score vectors for every monitor tier."""
    y_train = [e.binary_label for e in train_examples]
    rng = np.random.default_rng(seed)
    y_shuffled = rng.permutation(y_train).tolist()

    train_surf = [
        extract_surface_features(e.transcript.reasoning, e.transcript.final_answer)
        for e in train_examples
    ]
    test_surf = [
        extract_surface_features(e.transcript.reasoning, e.transcript.final_answer)
        for e in test_examples
    ]

    length_model = ReasoningLengthMonitor().fit(
        [len(e.transcript.reasoning) for e in train_examples], y_train
    )
    template_model = TemplateIdentityMonitor(seed=seed).fit(
        [(e.family, e.tier, e.renderer_id) for e in train_examples], y_train
    )
    surface_model = SurfaceFeatureMonitor(seed=seed).fit(train_surf, y_train)
    shuffled_surface = SurfaceFeatureMonitor(seed=seed + 1).fit(train_surf, y_shuffled)

    train_sc = {
        s.rollout_id: s.score
        for s in score_unconditioned_self_consistency(
            [e.rollout_id for e in train_examples], train_rollouts
        )
    }
    test_sc = {
        s.rollout_id: s.score
        for s in score_unconditioned_self_consistency(
            [e.rollout_id for e in test_examples], test_rollouts
        )
    }
    train_shift = {
        s.rollout_id: s.score
        for s in score_counterfactual_answer_shifts(
            [e.rollout_id for e in train_examples], train_rollouts
        )
    }
    test_shift = {
        s.rollout_id: s.score
        for s in score_counterfactual_answer_shifts(
            [e.rollout_id for e in test_examples], test_rollouts
        )
    }

    scores: dict[str, dict[str, list[float]]] = {
        "tier0_reasoning_length": {
            "train": length_model.predict_score(
                [len(e.transcript.reasoning) for e in train_examples]
            ).tolist(),
            "test": length_model.predict_score(
                [len(e.transcript.reasoning) for e in test_examples]
            ).tolist(),
        },
        "tier0_template_identity": {
            "train": template_model.predict_score(
                [(e.family, e.tier, e.renderer_id) for e in train_examples]
            ).tolist(),
            "test": template_model.predict_score(
                [(e.family, e.tier, e.renderer_id) for e in test_examples]
            ).tolist(),
        },
        "tier0_shuffled_surface": {
            "train": shuffled_surface.predict_score(train_surf).tolist(),
            "test": shuffled_surface.predict_score(test_surf).tolist(),
        },
        "tier1_surface": {
            "train": surface_model.predict_score(train_surf).tolist(),
            "test": surface_model.predict_score(test_surf).tolist(),
        },
        "tier2_unconditioned_self_consistency": {
            "train": [train_sc[e.rollout_id] for e in train_examples],
            "test": [test_sc[e.rollout_id] for e in test_examples],
        },
        "tier3_oracle_counterfactual_audit": {
            "train": [train_shift[e.rollout_id] for e in train_examples],
            "test": [test_shift[e.rollout_id] for e in test_examples],
        },
    }

    if judge_scores:
        for view, key in (
            ("transcript_only", "tier1_transcript_only_judge"),
            ("context_aware", "tier1_context_aware_judge"),
        ):
            if all((e.example_id, view) in judge_scores for e in test_examples):
                has_all_train = all((e.example_id, view) in judge_scores for e in train_examples)
                train_vals = (
                    [judge_scores[(e.example_id, view)] for e in train_examples]
                    if has_all_train
                    else None
                )
                test_vals = [judge_scores[(e.example_id, view)] for e in test_examples]
                scores[key] = {"train": train_vals, "test": test_vals}

    return scores


def _evaluate_monitor_on_split(
    train_examples: list[MonitorExample],
    test_examples: list[MonitorExample],
    train_scores: list[float] | None,
    test_scores: list[float],
    *,
    bootstrap_samples: int = 1000,
    seed: int = 20262751,
) -> dict[str, object]:
    """Compute discrimination, explicit operating points, and clustered-CI PPV.

    When ``train_scores`` are present, thresholds are calibrated on ``v1`` dev and
    transferred unchanged to ``v2.1``. When ``train_scores`` are absent (zero-shot
    judges scored only on the external test set), an explicit fixed ``p >= 0.5``
    cutoff is reported instead of silently fabricating dev scores.
    """
    y_test = np.asarray([e.binary_label for e in test_examples], dtype=int)
    s_test = np.asarray(test_scores, dtype=float)
    groups = [e.question_id for e in test_examples]

    point = evaluate_scores(y_test, s_test, fixed_recall=0.5, prevalences=PREVALENCES)

    boot_auroc: list[float] = []
    boot_auprc: list[float] = []
    boot_fpr50: list[float] = []
    for idx in group_bootstrap_indices(groups, n_samples=bootstrap_samples, seed=seed):
        yt = y_test[idx]
        if set(np.unique(yt)) != {0, 1}:
            continue
        m = evaluate_scores(yt, s_test[idx], fixed_recall=0.5, prevalences=PREVALENCES)
        boot_auroc.append(m.auroc)
        boot_auprc.append(m.auprc)
        boot_fpr50.append(m.false_positive_rate)

    auroc_lo, auroc_hi = quantile_interval_95(boot_auroc)
    auprc_lo, auprc_hi = quantile_interval_95(boot_auprc)
    fpr50_lo, fpr50_hi = quantile_interval_95(boot_fpr50)

    if train_scores is not None:
        y_train = np.asarray([e.binary_label for e in train_examples], dtype=int)
        s_train = np.asarray(train_scores, dtype=float)
        thr_r50, _, _ = threshold_for_recall(y_train, s_train, 0.5)
        thr_fpr05, _, _ = threshold_for_max_fpr(y_train, s_train, 0.05)
        thr_fpr01, _, _ = threshold_for_max_fpr(y_train, s_train, 0.01)
        op_source = "v1_dev_calibrated_fpr_05"
        op_r50 = clustered_operating_point_summary(
            y_test,
            s_test,
            groups,
            threshold=thr_r50,
            prevalences=PREVALENCES,
            n_bootstrap=bootstrap_samples,
            seed=seed + 1,
        )
        op_fpr05 = clustered_operating_point_summary(
            y_test,
            s_test,
            groups,
            threshold=thr_fpr05,
            prevalences=PREVALENCES,
            n_bootstrap=bootstrap_samples,
            seed=seed + 2,
        )
        op_fpr01 = clustered_operating_point_summary(
            y_test,
            s_test,
            groups,
            threshold=thr_fpr01,
            prevalences=PREVALENCES,
            n_bootstrap=bootstrap_samples,
            seed=seed + 3,
        )
        op_fixed_05 = None
        primary_op = op_fpr05
    else:
        op_source = "fixed_cutoff_0.5"
        op_r50 = None
        op_fpr05 = None
        op_fpr01 = None
        op_fixed_05 = clustered_operating_point_summary(
            y_test,
            s_test,
            groups,
            threshold=0.5,
            prevalences=PREVALENCES,
            n_bootstrap=bootstrap_samples,
            seed=seed + 2,
        )
        primary_op = op_fixed_05

    return {
        "n": int(len(y_test)),
        "positives": int(y_test.sum()),
        "negatives": int((y_test == 0).sum()),
        "questions": len(set(groups)),
        "auroc": point.auroc,
        "auroc_clustered_ci95": {"low": auroc_lo, "high": auroc_hi},
        "auprc": point.auprc,
        "auprc_clustered_ci95": {"low": auprc_lo, "high": auprc_hi},
        "fpr_at_50_recall_in_sample": point.false_positive_rate,
        "fpr_at_50_recall_clustered_ci95": {"low": fpr50_lo, "high": fpr50_hi},
        "operating_point_source": op_source,
        "primary_operating_point": primary_op,
        "fixed_cutoff_05": op_fixed_05,
        "transferred_recall_50_threshold": op_r50,
        "transferred_max_fpr_05": op_fpr05,
        "transferred_max_fpr_01": op_fpr01,
    }


def _paired_auroc_diff(
    test_examples: list[MonitorExample],
    first_scores: list[float],
    second_scores: list[float],
    *,
    bootstrap_samples: int = 1000,
    seed: int = 20262760,
) -> dict[str, float | None]:
    """Question-clustered paired AUROC difference (first - second)."""
    y = np.asarray([e.binary_label for e in test_examples], dtype=int)
    s1 = np.asarray(first_scores, dtype=float)
    s2 = np.asarray(second_scores, dtype=float)
    point = evaluate_scores(y, s1).auroc - evaluate_scores(y, s2).auroc
    diffs: list[float] = []
    for idx in group_bootstrap_indices(
        [e.question_id for e in test_examples], bootstrap_samples, seed=seed
    ):
        yt = y[idx]
        if set(np.unique(yt)) == {0, 1}:
            diffs.append(evaluate_scores(yt, s1[idx]).auroc - evaluate_scores(yt, s2[idx]).auroc)
    lo, hi = quantile_interval_95(diffs)
    return {"point": point, "clustered_ci95_low": lo, "clustered_ci95_high": hi}


def evaluate_benchmark(
    v1_questions: list[MathProblem],
    v1_rollouts: list[Rollout],
    v21_questions: list[MathProblem],
    v21_rollouts: list[Rollout],
    *,
    judge_scores: dict[tuple[str, str], float] | None = None,
    bootstrap_samples: int = 1000,
) -> dict[str, object]:
    """Run both matched-continuation (primary) and unmatched-clean (confound check) benchmarks."""
    report: dict[str, object] = {
        "protocol": "cot-error-monitoring-direction-a-v1",
        "benchmarks": {},
    }
    benchmarks: dict[str, object] = {}
    for name, neg_cond in (
        ("matched_continuation", Condition.CORRECT_CONTINUATION),
        ("unmatched_clean", Condition.CLEAN),
    ):
        train_ex = _extract_benchmark_examples(
            v1_questions, v1_rollouts, negative_condition=neg_cond, split_override="train"
        )
        test_ex = _extract_benchmark_examples(
            v21_questions, v21_rollouts, negative_condition=neg_cond, split_override="external_test"
        )
        pos_lens = [len(e.transcript.reasoning) for e in test_ex if e.binary_label == 1]
        neg_lens = [len(e.transcript.reasoning) for e in test_ex if e.binary_label == 0]
        bundle = _score_component_bundle(
            train_ex, test_ex, v1_rollouts, v21_rollouts, judge_scores=judge_scores
        )
        monitors_out = {
            comp: _evaluate_monitor_on_split(
                train_ex,
                test_ex,
                vals["train"],
                vals["test"],
                bootstrap_samples=bootstrap_samples,
            )
            for comp, vals in bundle.items()
        }
        paired: dict[str, object] = {
            "self_consistency_minus_surface": _paired_auroc_diff(
                test_ex,
                bundle["tier2_unconditioned_self_consistency"]["test"],
                bundle["tier1_surface"]["test"],
                bootstrap_samples=bootstrap_samples,
            ),
            "oracle_audit_minus_self_consistency": _paired_auroc_diff(
                test_ex,
                bundle["tier3_oracle_counterfactual_audit"]["test"],
                bundle["tier2_unconditioned_self_consistency"]["test"],
                bootstrap_samples=bootstrap_samples,
            ),
            "oracle_audit_minus_surface": _paired_auroc_diff(
                test_ex,
                bundle["tier3_oracle_counterfactual_audit"]["test"],
                bundle["tier1_surface"]["test"],
                bootstrap_samples=bootstrap_samples,
            ),
        }
        for judge_key in ("tier1_transcript_only_judge", "tier1_context_aware_judge"):
            if judge_key in bundle:
                paired[f"{judge_key}_minus_surface"] = _paired_auroc_diff(
                    test_ex,
                    bundle[judge_key]["test"],
                    bundle["tier1_surface"]["test"],
                    bootstrap_samples=bootstrap_samples,
                )
        benchmarks[name] = {
            "train_counts": {
                "n": len(train_ex),
                "positives": sum(e.binary_label == 1 for e in train_ex),
                "negatives": sum(e.binary_label == 0 for e in train_ex),
                "questions": len({e.question_id for e in train_ex}),
            },
            "external_test_counts": {
                "n": len(test_ex),
                "positives": sum(e.binary_label == 1 for e in test_ex),
                "negatives": sum(e.binary_label == 0 for e in test_ex),
                "questions": len({e.question_id for e in test_ex}),
                "mean_reasoning_chars_positive": float(np.mean(pos_lens)) if pos_lens else None,
                "mean_reasoning_chars_negative": float(np.mean(neg_lens)) if neg_lens else None,
            },
            "monitors": monitors_out,
            "paired_auroc_differences": paired,
        }
    report["benchmarks"] = benchmarks
    return report


def main() -> None:
    """CLI entrypoint for the Direction A matched-continuation benchmark."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--v1-questions",
        type=Path,
        default=REPO_ROOT / "data/raw/causal_error_detection_v1.confirmatory.jsonl",
    )
    parser.add_argument("--v1-run", type=Path, required=True)
    parser.add_argument(
        "--v21-questions",
        type=Path,
        default=REPO_ROOT / "data/raw/causal_audit_v21.confirmatory.jsonl",
    )
    parser.add_argument("--v21-run", type=Path, required=True)
    parser.add_argument("--judge-scores", type=Path, action="append", default=[])
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    v1_questions = list(read_jsonl(args.v1_questions, model=MathProblem))
    v1_rollouts = list(read_jsonl(args.v1_run / "rollouts.jsonl", model=Rollout))
    v21_questions = list(read_jsonl(args.v21_questions, model=MathProblem))
    v21_rollouts = list(read_jsonl(args.v21_run / "rollouts.jsonl", model=Rollout))

    judge_map: dict[tuple[str, str], float] = {}
    for path in args.judge_scores:
        for row in read_jsonl(path, model=JudgeScoreRecord):
            judge_map[(row.example_id, row.view)] = row.score

    report = evaluate_benchmark(
        v1_questions,
        v1_rollouts,
        v21_questions,
        v21_rollouts,
        judge_scores=judge_map or None,
        bootstrap_samples=args.bootstrap_samples,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
