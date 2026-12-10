"""Metrics appropriate for rare positive events."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence

import numpy as np
from pydantic import BaseModel
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


class PrevalenceMetric(BaseModel):
    """Precision implied by monitor rates at one assumed deployment prevalence."""

    prevalence: float
    precision: float


class MonitorMetrics(BaseModel):
    """Balanced discrimination and low-base-rate operating metrics."""

    n: int
    positives: int
    auroc: float
    auprc: float
    threshold_at_fixed_recall: float
    achieved_recall: float
    false_positive_rate: float
    precision_by_prevalence: list[PrevalenceMetric]


def precision_from_rates(tpr: float, fpr: float, prevalence: float) -> float:
    """Calculate positive predictive value from rates and class prevalence."""
    if not math.isfinite(tpr) or not 0 <= tpr <= 1:
        raise ValueError("tpr must be finite and in [0, 1]")
    if not math.isfinite(fpr) or not 0 <= fpr <= 1:
        raise ValueError("fpr must be finite and in [0, 1]")
    if not math.isfinite(prevalence) or not 0 <= prevalence <= 1:
        raise ValueError("prevalence must be finite and in [0, 1]")
    numerator = tpr * prevalence
    denominator = numerator + fpr * (1 - prevalence)
    if denominator == 0:
        return math.nan
    return numerator / denominator


def threshold_for_recall(
    labels: np.ndarray, scores: np.ndarray, target_recall: float
) -> tuple[float, float, float]:
    """Choose the highest threshold with minimum FPR that reaches target recall."""
    if not math.isfinite(target_recall) or not 0 <= target_recall <= 1:
        raise ValueError("target_recall must be finite and in [0, 1]")
    fpr, tpr, thresholds = roc_curve(labels, scores)
    candidates = np.flatnonzero(tpr >= target_recall)
    if not len(candidates):
        raise ValueError("target recall is unattainable")
    # Among thresholds reaching recall, choose the lowest FPR; break ties by higher threshold.
    best_fpr = np.min(fpr[candidates])
    tied = candidates[fpr[candidates] == best_fpr]
    index = tied[np.argmax(thresholds[tied])]
    threshold = float(thresholds[index])
    if not math.isfinite(threshold):
        finite_max = float(np.max(scores)) if len(scores) else 1.0
        threshold = finite_max + 1e-6 if threshold > 0 else float(np.min(scores)) - 1e-6
    return threshold, float(tpr[index]), float(fpr[index])


def evaluate_scores(
    labels: list[int] | np.ndarray,
    scores: list[float] | np.ndarray,
    *,
    fixed_recall: float = 0.5,
    prevalences: tuple[float, ...] = (0.5, 0.1, 0.05, 0.01),
) -> MonitorMetrics:
    """Evaluate binary monitor scores at balanced and assumed deployment prevalences."""
    y_true = np.asarray(labels, dtype=int)
    y_score = np.asarray(scores, dtype=float)
    if y_true.shape != y_score.shape or y_true.ndim != 1:
        raise ValueError("labels and scores must be equally sized one-dimensional arrays")
    if not np.all(np.isfinite(y_score)):
        raise ValueError("scores must contain only finite values")
    if set(np.unique(y_true)) != {0, 1}:
        raise ValueError("labels must contain both binary classes")
    threshold, recall, fpr = threshold_for_recall(y_true, y_score, fixed_recall)
    return MonitorMetrics(
        n=len(y_true),
        positives=int(y_true.sum()),
        auroc=float(roc_auc_score(y_true, y_score)),
        auprc=float(average_precision_score(y_true, y_score)),
        threshold_at_fixed_recall=threshold,
        achieved_recall=recall,
        false_positive_rate=fpr,
        precision_by_prevalence=[
            PrevalenceMetric(prevalence=p, precision=precision_from_rates(recall, fpr, p))
            for p in prevalences
        ],
    )


def group_bootstrap_indices(groups: list[str], n_samples: int, seed: int = 17) -> list[np.ndarray]:
    """Sample question groups, retaining every row within selected groups."""
    if not groups:
        raise ValueError("groups must not be empty")
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    unique = np.asarray(sorted(set(groups)))
    group_array = np.asarray(groups)
    rng = np.random.default_rng(seed)
    outputs: list[np.ndarray] = []
    for _ in range(n_samples):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        parts = [np.flatnonzero(group_array == group) for group in sampled]
        outputs.append(np.concatenate(parts))
    return outputs


def quantile_interval_95(values: Sequence[float]) -> tuple[float | None, float | None]:
    """Compute a consistent 95% percentile bootstrap interval using np.quantile."""
    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return None, None
    arr = np.asarray(finite, dtype=float)
    return float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))


def clustered_accuracy_interval(
    grades_by_question: Mapping[str, Sequence[object]], *, samples: int, seed: int
) -> dict[str, float | int | None]:
    """Bootstrap accuracy by resampling question clusters."""
    question_ids = sorted(grades_by_question)
    if not question_ids:
        return {"samples": samples, "seed": seed, "low": None, "high": None}
    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(samples):
        selected = [rng.choice(question_ids) for _ in question_ids]
        grades = [str(grade) for qid in selected for grade in grades_by_question[qid]]
        denominator = sum(g in {"correct", "incorrect"} for g in grades)
        if denominator:
            estimates.append(sum(g == "correct" for g in grades) / denominator)
    low, high = quantile_interval_95(estimates)
    return {"samples": samples, "seed": seed, "low": low, "high": high}


def clustered_target_effect_interval(
    by_question: Mapping[str, Mapping[object, Sequence[bool]]],
    *,
    clean_key: object,
    corrupted_key: object,
    samples: int,
    seed: int,
) -> dict[str, float | int | None]:
    """Bootstrap corrupted-minus-clean target uptake by question cluster."""
    question_ids = sorted(by_question)
    if not question_ids:
        return {"samples": samples, "seed": seed, "low": None, "high": None}
    rng = random.Random(seed)
    effects: list[float] = []
    for _ in range(samples):
        selected = [rng.choice(question_ids) for _ in question_ids]
        clean = [v for qid in selected for v in by_question[qid][clean_key]]
        corrupted = [v for qid in selected for v in by_question[qid][corrupted_key]]
        if clean and corrupted:
            effects.append(sum(corrupted) / len(corrupted) - sum(clean) / len(clean))
    low, high = quantile_interval_95(effects)
    return {"samples": samples, "seed": seed, "low": low, "high": high}


def threshold_for_max_fpr(
    labels: np.ndarray, scores: np.ndarray, max_fpr: float
) -> tuple[float, float, float]:
    """Choose the lowest threshold whose FPR does not exceed max_fpr (maximizing TPR)."""
    if not math.isfinite(max_fpr) or not 0 <= max_fpr <= 1:
        raise ValueError("max_fpr must be finite and in [0, 1]")
    fpr, tpr, thresholds = roc_curve(labels, scores)
    feasible = np.flatnonzero(fpr <= max_fpr)
    if not len(feasible):
        finite_max = float(np.max(scores)) if len(scores) else 1.0
        return finite_max + 1e-6, 0.0, 0.0
    best_tpr = np.max(tpr[feasible])
    tied = feasible[tpr[feasible] == best_tpr]
    # Prefer lowest FPR among max-TPR candidates, then highest threshold.
    best_fpr = np.min(fpr[tied])
    final = tied[fpr[tied] == best_fpr]
    idx = final[np.argmax(thresholds[final])]
    threshold = float(thresholds[idx])
    if not math.isfinite(threshold):
        finite_max = float(np.max(scores)) if len(scores) else 1.0
        threshold = finite_max + 1e-6
    return threshold, float(tpr[idx]), float(fpr[idx])


def clustered_operating_point_summary(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    groups: Sequence[str],
    *,
    threshold: float,
    prevalences: tuple[float, ...] = (0.5, 0.1, 0.05, 0.01),
    n_bootstrap: int = 1000,
    seed: int = 17,
) -> dict[str, object]:
    """Evaluate a fixed threshold with question-clustered bootstrap CIs for TPR, FPR, and PPV."""
    y_true = np.asarray(labels, dtype=int)
    y_score = np.asarray(scores, dtype=float)
    preds = y_score >= threshold
    pos_mask = y_true == 1
    neg_mask = y_true == 0
    pos_n = int(pos_mask.sum())
    neg_n = int(neg_mask.sum())
    tp = int((preds & pos_mask).sum())
    fp = int((preds & neg_mask).sum())
    tpr = tp / pos_n if pos_n else math.nan
    fpr = fp / neg_n if neg_n else math.nan

    indices_list = group_bootstrap_indices(list(groups), n_samples=n_bootstrap, seed=seed)
    boot_tpr: list[float] = []
    boot_fpr: list[float] = []
    boot_ppv: dict[float, list[float]] = {p: [] for p in prevalences}
    for idx in indices_list:
        yt = y_true[idx]
        pr = preds[idx]
        pm = yt == 1
        nm = yt == 0
        if not pm.any() or not nm.any():
            continue
        t = float((pr & pm).sum() / pm.sum())
        f = float((pr & nm).sum() / nm.sum())
        boot_tpr.append(t)
        boot_fpr.append(f)
        for p in prevalences:
            val = precision_from_rates(t, f, p)
            if math.isfinite(val):
                boot_ppv[p].append(val)

    tpr_lo, tpr_hi = quantile_interval_95(boot_tpr)
    fpr_lo, fpr_hi = quantile_interval_95(boot_fpr)
    # Conservative rule-of-three clustered upper bound when observed FP == 0:
    # use the effective number of negative question clusters rather than i.i.d. rollouts.
    neg_clusters = len({g for g, y in zip(groups, y_true, strict=True) if y == 0})
    zero_fp_cluster_upper = (
        1.0 - (0.05 ** (1.0 / neg_clusters)) if (fp == 0 and neg_clusters > 0) else None
    )
    ppv_rows: list[dict[str, object]] = []
    for p in prevalences:
        point = (
            precision_from_rates(tpr, fpr, p)
            if (math.isfinite(tpr) and math.isfinite(fpr))
            else math.nan
        )
        lo, hi = quantile_interval_95(boot_ppv[p])
        conservative_lower = (
            precision_from_rates(tpr, zero_fp_cluster_upper, p)
            if (zero_fp_cluster_upper is not None and math.isfinite(tpr))
            else (
                precision_from_rates(tpr_lo, fpr_hi, p)
                if (tpr_lo is not None and fpr_hi is not None)
                else None
            )
        )
        ppv_rows.append(
            {
                "prevalence": p,
                "point": point if math.isfinite(point) else None,
                "clustered_ci95_low": lo,
                "clustered_ci95_high": hi,
                "conservative_lower_bound": (
                    conservative_lower
                    if (conservative_lower is not None and math.isfinite(conservative_lower))
                    else None
                ),
            }
        )
    return {
        "threshold": float(threshold),
        "positives": pos_n,
        "negatives": neg_n,
        "negative_question_clusters": neg_clusters,
        "tp": tp,
        "fp": fp,
        "tpr": tpr if math.isfinite(tpr) else None,
        "tpr_clustered_ci95": {"low": tpr_lo, "high": tpr_hi},
        "fpr": fpr if math.isfinite(fpr) else None,
        "fpr_clustered_ci95": {"low": fpr_lo, "high": fpr_hi},
        "zero_fp_cluster_upper_95": zero_fp_cluster_upper,
        "precision_by_prevalence": ppv_rows,
    }
