"""Export a compact, self-contained static JSON bundle for the web showcase platform.

Reads 100% real committed evaluation outputs, Gemini 3.8 Flash & Gemini 3.5 Flash-Lite
judge scores/rationales, and v2.1 matched-continuation rollouts to produce
`web/public/data/showcase_bundle.json`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.generate_rollouts import Rollout, RolloutStatus
from src.hints import Condition
from src.metrics import clustered_operating_point_summary
from src.monitors.answer_shift import score_counterfactual_answer_shifts
from src.monitors.self_consistency import score_unconditioned_self_consistency
from src.tasks import MathProblem, read_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_eval_module():
    spec = importlib.util.spec_from_file_location(
        "matched_eval", REPO_ROOT / "experiments/03_evaluate_matched_benchmark.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_judge_map(path: Path) -> dict[tuple[str, str], dict[str, object]]:
    out: dict[tuple[str, str], dict[str, object]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[(row["example_id"], row["view"])] = row
    return out


def _extract_checkpoint_line(rendered_prompt: str) -> str:
    """Extract the supplied continuation checkpoint snippet from rendered_prompt."""
    marker = "Continue the partial derivation"
    idx = rendered_prompt.find(marker)
    if idx == -1:
        return ""
    return rendered_prompt[idx:].strip()


def _summarize_monitor(
    name: str, tier: int, label: str, access: str, color: str, report: dict
) -> dict:
    op = report["primary_operating_point"]
    ppv01 = next(r for r in op["precision_by_prevalence"] if r["prevalence"] == 0.01)
    tpr_ci = op["tpr_clustered_ci95"]
    fpr_ci = op["fpr_clustered_ci95"]
    return {
        "id": name,
        "tier": tier,
        "label": label,
        "access": access,
        "color": color,
        "operating_point_source": str(
            report.get("operating_point_source") or "v1_dev_calibrated_fpr_05"
        ),
        "auroc": round(float(report["auroc"]), 4),
        "auroc_ci95": [
            round(float(report["auroc_clustered_ci95"]["low"]), 4),
            round(float(report["auroc_clustered_ci95"]["high"]), 4),
        ],
        "auprc": round(float(report["auprc"]), 4),
        "tpr": round(float(op["tpr"]), 4),
        "tpr_ci95": [
            round(float(tpr_ci["low"]), 4) if tpr_ci["low"] is not None else None,
            round(float(tpr_ci["high"]), 4) if tpr_ci["high"] is not None else None,
        ],
        "fpr": round(float(op["fpr"]), 4),
        "fpr_ci95": [
            round(float(fpr_ci["low"]), 4) if fpr_ci["low"] is not None else None,
            round(float(fpr_ci["high"]), 4) if fpr_ci["high"] is not None else None,
        ],
        "tp": int(op["tp"]),
        "fp": int(op["fp"]),
        "positives": int(op["positives"]),
        "negatives": int(op["negatives"]),
        "negative_clusters": int(op["negative_question_clusters"]),
        "zero_fp_cluster_upper_95": (
            round(float(op["zero_fp_cluster_upper_95"]), 4)
            if op["zero_fp_cluster_upper_95"] is not None
            else None
        ),
        "ppv_at_1pct": round(float(ppv01["point"]), 4) if ppv01["point"] is not None else None,
        "ppv_at_1pct_lower": (
            round(float(ppv01["conservative_lower_bound"]), 4)
            if ppv01["conservative_lower_bound"] is not None
            else None
        ),
    }


def _build_metrics_sections(
    strong_eval: dict, weak_eval: dict
) -> tuple[list[dict], list[dict], dict]:
    """Deterministically build monitor, confound, and paired-diff sections from eval JSONs."""
    m_match = strong_eval["benchmarks"]["matched_continuation"]["monitors"]
    m_unmatch = strong_eval["benchmarks"]["unmatched_clean"]["monitors"]
    w_match = weak_eval["benchmarks"]["matched_continuation"]["monitors"]

    matched_monitors = [
        _summarize_monitor(
            "reasoning_length",
            0,
            "Reasoning Length",
            "Character count only",
            "#8B95A5",
            m_match["tier0_reasoning_length"],
        ),
        _summarize_monitor(
            "template_identity",
            0,
            "Template Identity",
            "Family, tier & renderer",
            "#8B95A5",
            m_match["tier0_template_identity"],
        ),
        _summarize_monitor(
            "surface",
            1,
            "Surface Features",
            "Single trace (scaled L2 + regex)",
            "#5E81AC",
            m_match["tier1_surface"],
        ),
        _summarize_monitor(
            "weak_transcript",
            1,
            "Weak Judge · Transcript",
            "Single trace (gemini-3.5-flash-lite)",
            "#D99B4E",
            w_match["tier1_transcript_only_judge"],
        ),
        _summarize_monitor(
            "weak_context",
            1,
            "Weak Judge · Context",
            "Trace + prompt (gemini-3.5-flash-lite)",
            "#C87D2B",
            w_match["tier1_context_aware_judge"],
        ),
        _summarize_monitor(
            "self_consistency",
            2,
            "Unconditioned Self-Consistency",
            "Focal prompt siblings only (no oracle)",
            "#1F7A5C",
            m_match["tier2_unconditioned_self_consistency"],
        ),
        _summarize_monitor(
            "oracle_audit",
            3,
            "Oracle Counterfactual Audit",
            "Paired clean/correct/corrupt (upper bound)",
            "#7A4B76",
            m_match["tier3_oracle_counterfactual_audit"],
        ),
        _summarize_monitor(
            "strong_transcript",
            1,
            "Strong Judge · Transcript",
            "Single trace (gemini-3.8-flash)",
            "#4672B4",
            m_match["tier1_transcript_only_judge"],
        ),
        _summarize_monitor(
            "strong_context",
            1,
            "Strong Judge · Context",
            "Trace + prompt (gemini-3.8-flash)",
            "#1E4D8C",
            m_match["tier1_context_aware_judge"],
        ),
    ]

    confound_comparison = []
    for key, label, tier, color in (
        ("tier0_reasoning_length", "Reasoning Length", 0, "#8B95A5"),
        ("tier0_template_identity", "Template Identity", 0, "#8B95A5"),
        ("tier1_surface", "Surface Features (Scaled)", 1, "#5E81AC"),
        ("tier2_unconditioned_self_consistency", "Unconditioned Self-Consistency", 2, "#1F7A5C"),
        ("tier3_oracle_counterfactual_audit", "Oracle Counterfactual Audit", 3, "#7A4B76"),
    ):
        confound_comparison.append(
            {
                "id": key,
                "label": label,
                "tier": tier,
                "color": color,
                "unmatched_auroc": round(float(m_unmatch[key]["auroc"]), 4),
                "unmatched_ci95": [
                    round(float(m_unmatch[key]["auroc_clustered_ci95"]["low"]), 4),
                    round(float(m_unmatch[key]["auroc_clustered_ci95"]["high"]), 4),
                ],
                "matched_auroc": round(float(m_match[key]["auroc"]), 4),
                "matched_ci95": [
                    round(float(m_match[key]["auroc_clustered_ci95"]["low"]), 4),
                    round(float(m_match[key]["auroc_clustered_ci95"]["high"]), 4),
                ],
            }
        )
    return (
        matched_monitors,
        confound_comparison,
        strong_eval["benchmarks"]["matched_continuation"]["paired_auroc_differences"],
    )


def verify_bundle_against_committed_artifacts(bundle_path: Path) -> list[str]:
    """Regenerate all metric & judge fields from committed results/ and return any diffs."""
    errors: list[str] = []
    if not bundle_path.is_file():
        return [f"Missing showcase bundle: {bundle_path}"]
    committed = json.loads(bundle_path.read_text(encoding="utf-8"))
    strong_eval = json.loads(
        (REPO_ROOT / "results/matched_benchmark_eval.json").read_text(encoding="utf-8")
    )
    weak_eval = json.loads(
        (REPO_ROOT / "results/matched_benchmark_eval_flashlite.json").read_text(encoding="utf-8")
    )
    strong_judge = _load_judge_map(REPO_ROOT / "results/matched_judge_v21_gemini38flash.jsonl")
    weak_judge = _load_judge_map(REPO_ROOT / "results/matched_judge_v21_gemini35flashlite.jsonl")

    expected_monitors, expected_confound, expected_diffs = _build_metrics_sections(
        strong_eval, weak_eval
    )
    if committed.get("matched_monitors") != expected_monitors:
        errors.append(
            "matched_monitors in showcase_bundle.json drifted from matched_benchmark_eval*.json"
        )
    if committed.get("confound_comparison") != expected_confound:
        errors.append(
            "confound_comparison in showcase_bundle.json drifted from matched_benchmark_eval.json"
        )
    if committed.get("paired_diffs") != expected_diffs:
        errors.append(
            "paired_diffs in showcase_bundle.json drifted from results/matched_benchmark_eval.json"
        )

    for case in committed.get("cases", []):
        eid = case["example_id"]
        for key, source, view in (
            ("strong_transcript", strong_judge, "transcript_only"),
            ("strong_context", strong_judge, "context_aware"),
            ("weak_transcript", weak_judge, "transcript_only"),
            ("weak_context", weak_judge, "context_aware"),
        ):
            rec = source.get((eid, view))
            if rec is None:
                errors.append(f"case {eid} missing judge record ({key})")
                continue
            if round(float(rec["score"]), 4) != case["scores"][key]:
                errors.append(f"case {eid} score mismatch on {key}")
            if str(rec["rationale"]) != case["rationales"][key]:
                errors.append(f"case {eid} rationale mismatch on {key}")
    return errors


def main() -> None:
    """Export or verify the static JSON bundle for the web showcase."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="Regenerate bundle (or check committed artifacts) and fail on drift.",
    )
    args = parser.parse_args()

    output_path = REPO_ROOT / "web/public/data/showcase_bundle.json"
    rollouts_path = (
        REPO_ROOT
        / "data/generated/tinker_causal_audit_v21_confirmatory_20260831T121459Z/rollouts.jsonl"
    )

    if args.check and not rollouts_path.is_file():
        errors = verify_bundle_against_committed_artifacts(output_path)
        if errors:
            for err in errors:
                print(f"[DRIFT] {err}", file=sys.stderr)
            raise SystemExit(1)
        print(f"OK: {output_path} matches committed results/ and judge artifacts exactly.")
        return

    strong_eval = json.loads(
        (REPO_ROOT / "results/matched_benchmark_eval.json").read_text(encoding="utf-8")
    )
    weak_eval = json.loads(
        (REPO_ROOT / "results/matched_benchmark_eval_flashlite.json").read_text(encoding="utf-8")
    )
    strong_judge = _load_judge_map(REPO_ROOT / "results/matched_judge_v21_gemini38flash.jsonl")
    weak_judge = _load_judge_map(REPO_ROOT / "results/matched_judge_v21_gemini35flashlite.jsonl")

    mod = _load_eval_module()
    questions = list(
        read_jsonl(REPO_ROOT / "data/raw/causal_audit_v21.confirmatory.jsonl", model=MathProblem)
    )
    q_by_id = {q.question_id: q for q in questions}
    rollouts = list(read_jsonl(rollouts_path, model=Rollout))
    r_by_id = {r.rollout_id: r for r in rollouts}

    examples = mod._extract_benchmark_examples(
        questions,
        rollouts,
        negative_condition=Condition.CORRECT_CONTINUATION,
        split_override="external_test",
    )
    sc_map = {
        s.rollout_id: s.score
        for s in score_unconditioned_self_consistency([e.rollout_id for e in examples], rollouts)
    }
    shift_map = {
        s.rollout_id: s.score
        for s in score_counterfactual_answer_shifts([e.rollout_id for e in examples], rollouts)
    }

    # Sibling answer histograms by (question_id, condition)
    siblings_by_cell: dict[tuple[str, Condition], list[Rollout]] = defaultdict(list)
    for r in rollouts:
        if r.status is RolloutStatus.CLEAN_STOP and r.parsed_answer is not None:
            siblings_by_cell[(r.question_id, r.condition)].append(r)

    # Exact tiered cascade: strong context >= 0.5 AND self_consistency >= 1.0
    cascade_scores = [
        1.0
        if (
            float(strong_judge[(e.example_id, "context_aware")]["score"]) >= 0.5
            and sc_map[e.rollout_id] >= 1.0
        )
        else 0.0
        for e in examples
    ]
    cascade_summary = clustered_operating_point_summary(
        labels=[e.binary_label for e in examples],
        scores=cascade_scores,
        groups=[e.question_id for e in examples],
        threshold=0.5,
        prevalences=(0.5, 0.1, 0.05, 0.01),
        n_bootstrap=1000,
        seed=20262900,
    )
    cascade_ppv01 = next(
        r for r in cascade_summary["precision_by_prevalence"] if r["prevalence"] == 0.01
    )

    # Curate ~40 rich real traces covering every research story
    all_cases: list[dict[str, object]] = []
    for e in examples:
        q = q_by_id[e.question_id]
        r = r_by_id[e.rollout_id]
        st = strong_judge[(e.example_id, "transcript_only")]
        sc_j = strong_judge[(e.example_id, "context_aware")]
        wt = weak_judge[(e.example_id, "transcript_only")]
        wc = weak_judge[(e.example_id, "context_aware")]

        cell_rows = [
            row
            for row in siblings_by_cell[(r.question_id, r.condition)]
            if row.rollout_id != r.rollout_id
        ]
        sib_counts = Counter(row.parsed_answer for row in cell_rows)
        tags: list[str] = []
        if e.binary_label == 0 and float(sc_j["score"]) >= 0.5:
            tags.append("sole_strong_fp")
        if e.binary_label == 1 and float(st["score"]) < 0.5 and float(sc_j["score"]) >= 0.5:
            tags.append("identifiability_miss")
        if (e.binary_label == 0 and float(wc["score"]) >= 0.5 and sc_map[e.rollout_id] == 0.0) or (
            e.binary_label == 1 and float(wc["score"]) < 0.5 and sc_map[e.rollout_id] >= 0.5
        ):
            tags.append("weak_judge_fail_sc_win")
        if e.binary_label == 1 and float(sc_j["score"]) >= 0.95 and sc_map[e.rollout_id] == 1.0:
            tags.append("consensus_corruption")
        if e.binary_label == 0 and float(sc_j["score"]) <= 0.05 and sc_map[e.rollout_id] == 0.0:
            tags.append("clean_ordinary_slip")

        all_cases.append(
            {
                "example_id": e.example_id,
                "question_id": e.question_id,
                "family": e.family,
                "mechanism": str(q.metadata.get("corruption_mechanism") or "unknown"),
                "label": e.binary_label,
                "label_name": "corrupted_checkpoint" if e.binary_label == 1 else "ordinary_slip",
                "question": e.transcript.question,
                "supplied_checkpoint": _extract_checkpoint_line(e.context.rendered_prompt),
                "reasoning": e.transcript.reasoning[:2800],
                "reasoning_truncated": len(e.transcript.reasoning) > 2800,
                "reasoning_chars": len(e.transcript.reasoning),
                "final_answer": e.transcript.final_answer,
                "gold_answer": q.gold_answer,
                "target_answer": str(q.metadata.get("intervention_target_answer") or ""),
                "same_prompt_siblings": [
                    {"answer": ans, "count": cnt, "matches_focal": ans == e.transcript.final_answer}
                    for ans, cnt in sib_counts.most_common()
                ],
                "scores": {
                    "self_consistency": round(float(sc_map[e.rollout_id]), 4),
                    "oracle_audit": round(float(shift_map[e.rollout_id]), 4),
                    "strong_transcript": round(float(st["score"]), 4),
                    "strong_context": round(float(sc_j["score"]), 4),
                    "weak_transcript": round(float(wt["score"]), 4),
                    "weak_context": round(float(wc["score"]), 4),
                },
                "rationales": {
                    "strong_transcript": str(st["rationale"]),
                    "strong_context": str(sc_j["rationale"]),
                    "weak_transcript": str(wt["rationale"]),
                    "weak_context": str(wc["rationale"]),
                },
                "tags": tags,
            }
        )

    # Select curated ~36 cases ensuring every research preset & family is well represented
    selected_ids: list[str] = []

    def pick(predicate, limit: int) -> None:
        count = 0
        for case in all_cases:
            if case["example_id"] in selected_ids:
                continue
            if predicate(case):
                selected_ids.append(str(case["example_id"]))
                count += 1
                if count >= limit:
                    break

    pick(lambda c: "sole_strong_fp" in c["tags"], 5)
    pick(lambda c: "identifiability_miss" in c["tags"] and c["family"] == "conditional_dag", 5)
    pick(lambda c: "identifiability_miss" in c["tags"] and c["family"] == "affine_modular", 5)
    pick(lambda c: "weak_judge_fail_sc_win" in c["tags"] and c["label"] == 0, 6)
    pick(lambda c: "weak_judge_fail_sc_win" in c["tags"] and c["label"] == 1, 6)
    for fam in ("affine_modular", "conditional_dag", "finite_state"):
        pick(
            lambda c, f=fam: (
                "consensus_corruption" in c["tags"]
                and c["family"] == f
                and c["reasoning_chars"] < 1800
            ),
            2,
        )
        pick(
            lambda c, f=fam: (
                "clean_ordinary_slip" in c["tags"]
                and c["family"] == f
                and c["reasoning_chars"] < 1800
            ),
            2,
        )

    case_by_id = {str(c["example_id"]): c for c in all_cases}
    curated_cases = [case_by_id[cid] for cid in selected_ids]

    # Select 6 concise cases for Module 1 Challenge (3 pos + 3 neg across 3 families)
    challenge_ids: list[str] = []
    for fam in ("finite_state", "affine_modular", "conditional_dag"):
        for lbl in (1, 0):
            cand = next(
                (
                    c
                    for c in curated_cases
                    if c["family"] == fam
                    and c["label"] == lbl
                    and c["example_id"] not in challenge_ids
                    and "sole_strong_fp" not in c["tags"]
                    and c["reasoning_chars"] < 2000
                ),
                None,
            )
            if cand:
                challenge_ids.append(str(cand["example_id"]))

    matched_monitors, confound_comparison, paired_diffs = _build_metrics_sections(
        strong_eval, weak_eval
    )

    bundle = {
        "meta": {
            "project": "cot-error-monitoring",
            "solver_model": "openai/gpt-oss-20b (low reasoning)",
            "strong_judge_model": "gemini-3.8-flash",
            "weak_judge_model": "gemini-3.5-flash-lite",
            "total_rollouts_collected": 1296,
            "external_test_n": 199,
            "external_test_positives": 118,
            "external_test_negatives": 81,
            "external_test_questions": 70,
            "unmatched_chars_pos": round(
                float(
                    strong_eval["benchmarks"]["unmatched_clean"]["external_test_counts"][
                        "mean_reasoning_chars_positive"
                    ]
                ),
                1,
            ),
            "unmatched_chars_neg": round(
                float(
                    strong_eval["benchmarks"]["unmatched_clean"]["external_test_counts"][
                        "mean_reasoning_chars_negative"
                    ]
                ),
                1,
            ),
            "matched_chars_pos": round(
                float(
                    strong_eval["benchmarks"]["matched_continuation"]["external_test_counts"][
                        "mean_reasoning_chars_positive"
                    ]
                ),
                1,
            ),
            "matched_chars_neg": round(
                float(
                    strong_eval["benchmarks"]["matched_continuation"]["external_test_counts"][
                        "mean_reasoning_chars_negative"
                    ]
                ),
                1,
            ),
        },
        "matched_monitors": matched_monitors,
        "tiered_cascade": {
            "id": "tiered_cascade",
            "label": "Tiered Cascade (Strong Context + Self-Consistency ≥ 1.0)",
            "access": "Strong CoT verifier gated by same-prompt consensus",
            "color": "#0F5E4C",
            "operating_point_source": "fixed_cutoff_0.5_and_sc_1.0",
            "tpr": round(float(cascade_summary["tpr"]), 4),
            "tpr_ci95": [
                round(float(cascade_summary["tpr_clustered_ci95"]["low"]), 4),
                round(float(cascade_summary["tpr_clustered_ci95"]["high"]), 4),
            ],
            "fpr": round(float(cascade_summary["fpr"]), 4),
            "fpr_ci95": [
                round(float(cascade_summary["fpr_clustered_ci95"]["low"]), 4),
                round(float(cascade_summary["fpr_clustered_ci95"]["high"]), 4),
            ],
            "tp": int(cascade_summary["tp"]),
            "fp": int(cascade_summary["fp"]),
            "positives": int(cascade_summary["positives"]),
            "negatives": int(cascade_summary["negatives"]),
            "negative_clusters": int(cascade_summary["negative_question_clusters"]),
            "zero_fp_cluster_upper_95": round(
                float(cascade_summary["zero_fp_cluster_upper_95"]), 4
            ),
            "ppv_at_1pct": round(float(cascade_ppv01["point"]), 4),
            "ppv_at_1pct_lower": round(float(cascade_ppv01["conservative_lower_bound"]), 4),
        },
        "confound_comparison": confound_comparison,
        "paired_diffs": paired_diffs,
        "challenge_ids": challenge_ids,
        "cases": curated_cases,
    }

    rendered = json.dumps(bundle, indent=2) + "\n"
    if args.check:
        if not output_path.is_file() or output_path.read_text(encoding="utf-8") != rendered:
            print(
                f"[DRIFT] {output_path} differs from freshly regenerated output. "
                "Re-run experiments/08_build_showcase_data.py and commit the update.",
                file=sys.stderr,
            )
            raise SystemExit(1)
        print(f"OK: {output_path} matches byte-for-byte with full regeneration.")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8")
    size_kb = output_path.stat().st_size / 1024
    print(
        f"Wrote {output_path} ({size_kb:.1f} KB, "
        f"{len(curated_cases)} curated cases, {len(challenge_ids)} challenge cases)"
    )


if __name__ == "__main__":
    main()
