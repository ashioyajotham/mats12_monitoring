"""Provenance and headline-consistency integrity gate for the web showcase & claim ledger."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_exporter():
    spec = importlib.util.spec_from_file_location(
        "showcase_exporter", REPO_ROOT / "experiments/08_build_showcase_data.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_showcase_bundle_matches_committed_results_and_judge_artifacts() -> None:
    """Fail if showcase_bundle.json drifts from results/matched_benchmark_eval* or judge JSONLs."""
    exporter = _load_exporter()
    bundle_path = REPO_ROOT / "web/public/data/showcase_bundle.json"
    errors = exporter.verify_bundle_against_committed_artifacts(bundle_path)
    assert errors == [], f"Showcase provenance drift detected: {errors}"


def test_every_displayed_headline_matches_claim_ledger_and_results() -> None:
    """Cross-check headline metrics across results/, showcase bundle, README, and claim_ledger."""
    strong = json.loads((REPO_ROOT / "results/matched_benchmark_eval.json").read_text("utf-8"))
    weak = json.loads(
        (REPO_ROOT / "results/matched_benchmark_eval_flashlite.json").read_text("utf-8")
    )
    bundle = json.loads((REPO_ROOT / "web/public/data/showcase_bundle.json").read_text("utf-8"))
    ledger = (REPO_ROOT / "results/claim_ledger.md").read_text("utf-8")
    readme = (REPO_ROOT / "README.md").read_text("utf-8")

    m_match = strong["benchmarks"]["matched_continuation"]["monitors"]
    m_unmatch = strong["benchmarks"]["unmatched_clean"]["monitors"]
    w_match = weak["benchmarks"]["matched_continuation"]["monitors"]

    # Ground-truth formatted headlines derived directly from result JSONs
    expected = {
        "surface_unmatched": f"{m_unmatch['tier1_surface']['auroc']:.3f}",
        "surface_matched": f"{m_match['tier1_surface']['auroc']:.3f}",
        "length_unmatched": f"{m_unmatch['tier0_reasoning_length']['auroc']:.3f}",
        "length_matched": f"{m_match['tier0_reasoning_length']['auroc']:.3f}",
        "weak_transcript": f"{w_match['tier1_transcript_only_judge']['auroc']:.3f}",
        "weak_context": f"{w_match['tier1_context_aware_judge']['auroc']:.3f}",
        "self_consistency": f"{m_match['tier2_unconditioned_self_consistency']['auroc']:.3f}",
        "oracle_audit": f"{m_match['tier3_oracle_counterfactual_audit']['auroc']:.3f}",
        "strong_transcript": f"{m_match['tier1_transcript_only_judge']['auroc']:.3f}",
        "strong_context": f"{m_match['tier1_context_aware_judge']['auroc']:.3f}",
    }
    # Zero-shot judges without v1 dev scores must report an explicit fixed p >= 0.5 cutoff
    assert m_match["tier1_context_aware_judge"]["operating_point_source"] == "fixed_cutoff_0.5"
    assert m_match["tier1_context_aware_judge"]["transferred_max_fpr_05"] is None
    assert w_match["tier1_context_aware_judge"]["operating_point_source"] == "fixed_cutoff_0.5"
    assert (
        m_match["tier2_unconditioned_self_consistency"]["operating_point_source"]
        == "v1_dev_calibrated_fpr_05"
    )

    strong_ctx_ppv = next(
        r["point"]
        for r in m_match["tier1_context_aware_judge"]["primary_operating_point"][
            "precision_by_prevalence"
        ]
        if r["prevalence"] == 0.01
    )
    strong_ctx_ppv_str = f"{strong_ctx_ppv * 100:.1f}%"

    # 1. Claim ledger and README must match every ground-truth headline
    for key, val in expected.items():
        assert val in ledger, f"claim_ledger.md missing {key}={val}"
        assert val in readme, f"README.md missing {key}={val}"
    assert strong_ctx_ppv_str in ledger
    assert strong_ctx_ppv_str in readme

    # 2. Showcase bundle structure invariants (App.tsx reads metrics directly from bundle)
    assert len(bundle["challenge_ids"]) == 6
    case_ids = {c["example_id"] for c in bundle["cases"]}
    assert set(bundle["challenge_ids"]).issubset(case_ids)
    tags = {t for c in bundle["cases"] for t in c["tags"]}
    assert {"sole_strong_fp", "identifiability_miss", "weak_judge_fail_sc_win"}.issubset(tags)
