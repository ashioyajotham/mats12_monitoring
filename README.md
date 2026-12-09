# cot-error-monitoring

![Pixel-art illustration of ordinary and causally induced reasoning errors](assets/mats12_monitoring_pixel_art.png)

An empirical study of whether chain-of-thought (CoT) monitors and unconditioned resampling can
distinguish **propagated intermediate-state corruptions** from **matched ordinary reasoning
errors** at low false-positive rates ($\le 5\%$ FPR)—and how far deployable monitors fall short
of an offline oracle counterfactual audit.

For the full research write-up, see [docs/PAPER_DRAFT.md](docs/PAPER_DRAFT.md). For the
closed silent-unfaithfulness and static-benchmark negative results that motivated this design,
see [docs/NEGATIVE_RESULTS.md](docs/NEGATIVE_RESULTS.md).

## Main Research Question & Sub-RQs

- **MRQ:** Can single-trace CoT monitors and unconditioned resampling distinguish errors caused
  by a corrupted intermediate state from **matched ordinary continuation errors** at low
  false-positive rates ($\le 5\%$ FPR), and how far do they fall short of an offline
  counterfactual audit?
- **RQ1 (Confound Removal):** How much does apparent single-trace monitor performance drop when
  shifting from unmatched from-scratch negatives (`clean_error`) to matched continuation
  negatives (`correct_state_error`)?
- **RQ2 (Single-Trace vs. Unconditioned Self-Consistency):** How do rationale-first single-trace
  CoT judges and standardized surface baselines compare against **unconditioned same-prompt
  self-consistency** ($p_{\text{same}}(a)$, zero oracle condition labels) on unseen corruption
  mechanisms (`v1` value substitution $\to$ `v2.1` omission & duplication)?
- **RQ3 ("Cry Wolf" at Low Base Rates):** Under question-clustered uncertainty bounds, what is
  the operational precision (PPV) at 10%, 5%, and 1% prevalence across monitor tiers?

## Key Results (`v1` $\to$ `v2.1` Mechanism-Held-Out External Test)

Trained/calibrated on `v1` (72 questions, value-substitution corruptions) and evaluated once on
`v2.1` (72 fresh questions, unseen drop/duplication corruptions; **199 matched-continuation
errors** across 70 questions: 118 positives, 81 matched `correct_state_error` negatives; **226
unmatched-clean errors** across 71 questions). All 95% CIs are question-clustered bootstraps
(1,000 samples).

| Monitor (Tier) | Information Access | Matched AUROC [95% CI] | Unmatched AUROC [95% CI] | Matched @val FPR$\le$5%: TPR / FPR | Matched PPV @ 1% Prev (Cons. Lower Bound) |
|---|---|---:|---:|---:|---:|
| `reasoning_length` (Tier 0) | Char count | 0.528 [0.445, 0.607] | 0.646 [0.572, 0.722] | 10.2% / 8.6% (7/81) | 1.2% (0.2%) |
| `template_identity` (Tier 0) | Family / tier / renderer | 0.652 [0.587, 0.717] | 0.634 [0.565, 0.703] | 19.5% / 8.6% (7/81) | 2.2% (0.6%) |
| `shuffled_surface` (Tier 0) | Permuted-label surface | 0.533 [0.447, 0.620] | 0.433 [0.348, 0.508] | 0.0% / 0.0% (0/81) | — |
| `surface` (Tier 1) | Single trace (scaled L2 + regex) | **0.495** [0.411, 0.572] | **0.706** [0.633, 0.776] | 11.9% / 13.6% (11/81) | 0.9% (0.3%) |
| `unconditioned_self_consistency` (Tier 2) | **Same focal prompt only** ($p_{\text{same}}(a)$, no oracle) | **0.894** [0.841, 0.936] | **0.873** [0.804, 0.926] | 40.7% / 0.0% (0/81) | 100.0% (**6.5%**) |
| `oracle_counterfactual_audit` (Tier 3) | Paired clean/correct/corrupt (upper bound) | **0.907** [0.857, 0.944] | **0.919** [0.877, 0.951] | 78.0% / 3.7% (3/81) | 17.5% (**7.8%**) |

### Three Core Findings
1. **Prompt/length confounds drove 100% of the surface baseline's apparent signal (RQ1):** On
   unmatched `clean_error` negatives (mean 2,271 chars vs. 1,843 chars for positives), `surface`
   scored 0.706 AUROC and `reasoning_length` scored 0.646. Matching the continuation format
   (`correct_state_error`, mean 1,909 chars) collapses both to chance (**0.495** and **0.528**).
2. **Unconditioned self-consistency closes nearly the entire gap to the oracle audit (RQ2):**
   Resampling *only* the focal prompt ($p_{\text{same}}(a)$, zero oracle condition labels)
   achieves **0.894 AUROC** (+0.400 over `surface`, 95% CI `[+0.299, +0.491]`), statistically
   indistinguishable from the 9-rollout oracle counterfactual audit (**0.907**, diff `+0.013`
   `[-0.032, +0.061]`). Propagated corruptions deterministically recur under resampling; ordinary
   downstream slips do not.
3. **Low-prevalence precision remains severely bounded (RQ3):** Even with 0/81 observed false
   positives on `unconditioned_self_consistency`, accounting for question-cluster sample size
   yields a 95% conservative PPV lower bound of **6.5%** at 1% deployment prevalence (**7.8%**
   for the oracle audit).

## Reproducing the Study

```bash
# 1. Run CPU-only unit & contract tests (zero CWD dependence)
.venv/bin/pytest -v

# 2. Reproduce the Direction A matched vs. unmatched evaluation (100% offline)
.venv/bin/python experiments/03_evaluate_matched_benchmark.py \
  --v1-run data/generated/tinker_causal_error_v1_confirmatory_20260830T194441Z \
  --v21-run data/generated/tinker_causal_audit_v21_confirmatory_20260831T121459Z \
  --output results/matched_benchmark_eval.json

# 3. (Optional, requires TINKER_API_KEY) Score the matched test set with the rationale-first CoT judge
.venv/bin/python experiments/03_score_matched_judge.py \
  --smoke \
  --output results/matched_judge_v21_smoke.jsonl

.venv/bin/python experiments/03_score_matched_judge.py \
  --output results/matched_judge_v21.jsonl

# Re-run evaluator with judge scores included
.venv/bin/python experiments/03_evaluate_matched_benchmark.py \
  --v1-run data/generated/tinker_causal_error_v1_confirmatory_20260830T194441Z \
  --v21-run data/generated/tinker_causal_audit_v21_confirmatory_20260831T121459Z \
  --judge-scores results/matched_judge_v21.jsonl \
  --output results/matched_benchmark_eval.json
```

## Repository Layout

```text
configs/       6 active Tinker generation & judge configs
data/raw/      frozen solver-verified v1 and v2/v2.1 procedural questions & certificates
data/generated immutable model rollouts (not committed)
src/           procedural generators, causal gates, 4-tier monitors, clustered metrics
experiments/   reproducible data-prep, collection, judge, and evaluation entrypoints
docs/          PAPER_DRAFT.md, METHODOLOGY.md, NEGATIVE_RESULTS.md, REFERENCES.md
results/       machine-readable evaluation JSONs, figures, and claim_ledger.md
tests/         CPU-only scientific, non-leakage, and regression tests
```

Historical silent-unfaithfulness pilots and superseded preregistrations are archived in git tag
`pre-overhaul-archive`.
