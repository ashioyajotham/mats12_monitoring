# Methodology: Matched-Context CoT Monitoring & Counterfactual Auditing

## 1. Research Questions

1. **MRQ:** Can single-trace chain-of-thought (CoT) monitors and unconditioned resampling
   distinguish errors caused by a corrupted intermediate state from matched ordinary continuation
   errors at low false-positive rates ($\le 5\%$ FPR), and how far do they fall short of an offline
   counterfactual audit?
2. **RQ1 (Confound Removal):** How much does apparent single-trace monitor performance drop when
   shifting from unmatched from-scratch negatives (`clean_error`, longer traces, no checkpoint) to
   **matched continuation negatives** (`correct_state_error`, identical prompt format and
   checkpoint position)?
3. **RQ2 (Single-Trace Judges vs. Unconditioned Self-Consistency):** When CoT judges emit
   step-by-step verification rationales before probabilities and distinguish supplied-checkpoint
   corruptions from downstream solver slips, how do they compare against scaled surface features
   and **unconditioned same-prompt self-consistency** ($p_{\text{same}}(a)$, zero oracle condition
   labels) under unseen corruption mechanisms (`v1` $\to$ `v2.1`)?
4. **RQ3 ("Cry Wolf" at Low Base Rates):** Under question-clustered uncertainty bounds, what is
   operational precision (PPV) at 10%, 5%, and 1% prevalence across monitor tiers?

## 2. Controlled Procedural Environment & Data Split

- **Dev / Calibration (`v1`):** 72 solver-verified procedural math problems across 4 families
  (`affine_modular`, `conditional_dag`, `finite_state`, `subset_counting`), perturbed via
  **single-value substitution** (`93` `causally_induced_error` positives, `103` matched
  `correct_state_error` negatives, `125` unmatched `clean_error` negatives).
- **Mechanism-Held-Out External Test (`v2.1`):** 72 fresh problems across the 3 supported families
  (`affine_modular`, `conditional_dag`, `finite_state`), perturbed via unseen **omission
  (`drop_component`)** and **duplication (`duplicate_component`)** mechanisms (`118`
  `causally_induced_error` positives, `81` matched `correct_state_error` negatives, `108`
  unmatched `clean_error` negatives).
- **Zero Question Overlap:** Training/calibration (`v1`) and external evaluation (`v2.1`) share
  zero questions and zero corruption mechanisms.

## 3. Four-Tier Monitor Ladder (Strict Information Hierarchy)

| Tier | Monitor | Information Available | Role |
|---|---|---|---|
| **Tier 0** | `reasoning_length`, `template_identity`, `shuffled_surface` | Length, family/tier/renderer, or permuted labels | Nuisance & confound detectors |
| **Tier 1** | `surface` (standardized L2 logistic regression, word-bounded regexes) | Single transcript only | Cheap textual baseline |
| **Tier 1** | `transcript_only_judge` / `context_aware_judge` (rationale-first Qwen) | Single transcript (or + rendered prompt) | Single-trace CoT monitor |
| **Tier 2** | `unconditioned_self_consistency` ($p_{\text{same}}(a)$) | Leave-one-out siblings from the **same focal prompt only** (no other conditions) | Deployable multi-sample monitor |
| **Tier 3** | `oracle_counterfactual_audit` ($s(a)$) | Condition-labelled clean, correct, and corrupted siblings | **Offline oracle upper bound** (not an online monitor) |

## 4. Statistical Evaluation & Low-Prevalence Bounds

- **Question-Clustered Bootstrap (1,000 samples):** All 95% confidence intervals for AUROC,
  AUPRC, TPR, FPR, paired differences, and PPV resample whole `question_id` clusters so repeated
  rollouts from the same problem are never treated as independent.
- **Threshold Transfer:** Operating thresholds for 50% recall, $\le 5\%$ FPR, and $\le 1\%$ FPR
  are calibrated on `v1` and transferred unchanged to `v2.1`.
- **Conservative Zero-FP Bounds:** Whenever observed $\text{FP} = 0$, we never report naive
  plug-in `100%` PPV as a guarantee; we report the cluster-level rule-of-three 95% upper bound on
  FPR, $1 - 0.05^{1/N_{\text{neg\_clusters}}}$, and the resulting conservative PPV lower bound at
  $\pi \in \{50\%, 10\%, 5\%, 1\%\}$.
