# cot-error-monitoring

![Pixel-art illustration of ordinary and causally induced reasoning errors](assets/mats12_monitoring_pixel_art.png)

An empirical study of whether chain-of-thought (CoT) monitors and unconditioned resampling can
distinguish **propagated intermediate-state corruptions** from **matched ordinary reasoning
errors** at low false-positive rates ($\le 5\%$ FPR)—and how far deployable monitors compare
against an offline oracle counterfactual audit.

For the full research write-up, see [docs/PAPER_DRAFT.md](docs/PAPER_DRAFT.md). For the
closed silent-unfaithfulness and static-benchmark negative results that motivated this design,
see [docs/NEGATIVE_RESULTS.md](docs/NEGATIVE_RESULTS.md).

## Main Research Question & Sub-RQs

- **MRQ:** Can single-trace CoT monitors and unconditioned resampling distinguish errors caused
  by a corrupted intermediate state from **matched ordinary continuation errors** at low
  false-positive rates ($\le 5\%$ FPR), and how do they compare against an offline counterfactual
  audit?
- **RQ1 (Confound Removal):** How much does apparent single-trace monitor performance drop when
  shifting from unmatched from-scratch negatives (`clean_error`) to matched continuation
  negatives (`correct_state_error`)?
- **RQ2 (Single-Trace CoT Judges vs. Unconditioned Self-Consistency):** When CoT judges emit
  step-by-step verification rationales before probabilities and distinguish supplied-checkpoint
  corruptions from downstream solver slips (`causal_error_judge_v2`), how do they compare against
  standardized surface features, **unconditioned same-prompt self-consistency** ($p_{\text{same}}(a)$,
  zero oracle condition labels), and the offline oracle counterfactual audit on unseen corruption
  mechanisms (`v1` value substitution $\to$ `v2.1` omission & duplication)?
- **RQ3 ("Cry Wolf" at Low Base Rates):** Under question-clustered uncertainty bounds, what is
  the operational precision (PPV) at 1% deployment prevalence across monitor tiers?

## Key Results (`v1` $\to$ `v2.1` Mechanism-Held-Out External Test)

Evaluated on `v2.1` (72 fresh questions, unseen drop/duplication corruptions; **199
matched-continuation errors** across 70 questions: 118 `causally_induced_error` positives, 81
matched `correct_state_error` negatives). All 95% CIs are question-clustered bootstraps
(1,000 samples).

| Monitor (Tier) | Information Access | Matched AUROC [95% CI] | AUPRC | TPR / FPR (FP/81) | Matched PPV @ 1% Prev (Cons. Lower Bound) |
|---|---|---:|---:|---:|---:|
| `reasoning_length` (Tier 0) | Char count | 0.528 [0.445, 0.607] | 0.623 | 10.2% / 8.6% (7/81) | 1.2% (0.2%) |
| `template_identity` (Tier 0) | Family / tier / renderer | 0.652 [0.587, 0.717] | 0.709 | 19.5% / 8.6% (7/81) | 2.2% (0.6%) |
| `shuffled_surface` (Tier 0) | Permuted-label surface | 0.533 [0.447, 0.620] | 0.613 | 0.0% / 0.0% (0/81) | — |
| `surface` (Tier 1) | Single trace (scaled L2 + regex) | **0.495** [0.411, 0.572] | 0.596 | 11.9% / 13.6% (11/81) | 0.9% (0.3%) |
| `transcript_only_judge` (Tier 1) | Single trace (`gemini-3.8-flash`, rationale-first) | **0.883** [0.837, 0.923] | **0.900** | **78.0% / 1.2%** (1/81) | **38.9%** (**14.1%**) |
| `context_aware_judge` (Tier 1) | Trace + rendered prompt (`gemini-3.8-flash`) | **0.993** [0.978, 1.000] | **0.991** | **100.0% / 1.2%** (1/81) | **45.0%** (**19.9%**) |
| `unconditioned_self_consistency` (Tier 2) | **Same focal prompt only** ($p_{\text{same}}(a)$, no oracle) | **0.894** [0.841, 0.936] | **0.905** | 40.7% / 0.0% (0/81) | 100.0%* (**6.5%**) |
| `oracle_counterfactual_audit` (Tier 3) | Paired clean/correct/corrupt (upper bound) | **0.907** [0.857, 0.944] | **0.920** | 78.0% / 3.7% (3/81) | 17.5% (**7.8%**) |

*\*With 0/81 observed FP across 60 negative question clusters, the cluster-level rule-of-three 95% FPR upper bound is 4.87%, lowering 1% PPV to 6.5%.*

### Four Core Findings
1. **Prompt/length confounds drove 100% of the surface baseline's apparent signal (RQ1):** On
   unmatched `clean_error` negatives (mean 2,271 chars vs. 1,843 chars for positives), `surface`
   scored 0.706 AUROC and `reasoning_length` scored 0.646. Matching the continuation format
   (`correct_state_error`, mean 1,909 chars) collapses both to chance (**0.495** and **0.528**).
2. **A properly designed CoT judge outperforms the 9-rollout oracle counterfactual audit (RQ2):**
   Fixing our earlier disabled-thinking/score-first judge failure with rationale-first verification
   on `gemini-3.8-flash` jumps `context_aware_judge` from `0.512` $\to$ **`0.993` AUROC**
   (100% TPR at 1.2% FPR, 1/81 FP) and `transcript_only_judge` from `0.586` $\to$ **`0.883` AUROC**
   (78.0% TPR at 1.2% FPR). The `+0.110` AUROC gap between them cleanly isolates the value of
   giving a monitor access to the input prompt/checkpoint.
3. **Unconditioned self-consistency matches the oracle audit without condition labels (RQ2):**
   Resampling *only* the focal prompt ($p_{\text{same}}(a)$) achieves **0.894 AUROC**
   (+0.400 over `surface`), statistically indistinguishable from the 9-rollout oracle audit
   (**0.907**, diff `+0.013 [-0.032, +0.061]`).
4. **Even at 0.993 AUROC, 1% prevalence precision stays below 50% (RQ3):** With just `1/81`
   false positive (`1.2%` FPR), `context_aware_judge` reaches **45.0% point PPV** (`19.9%`
   conservative lower bound) at 1% deployment prevalence — confirming that low-base-rate
   monitoring demands sub-1% FPR or cheap secondary escalation.

## Reproducing the Study

```bash
# 1. Run CPU-only unit & contract tests (zero CWD dependence)
.venv/bin/pytest -v

# 2. Reproduce the full 4-tier evaluation with committed Gemini 3.8 Flash judge scores
.venv/bin/python experiments/03_evaluate_matched_benchmark.py \
  --v1-run data/generated/tinker_causal_error_v1_confirmatory_20260830T194441Z \
  --v21-run data/generated/tinker_causal_audit_v21_confirmatory_20260831T121459Z \
  --judge-scores results/matched_judge_v21_gemini38flash.jsonl \
  --output results/matched_benchmark_eval.json

# 3. (Optional, requires GEMINI_API_KEY) Re-score the 199 matched test examples
.venv/bin/python -u experiments/03_score_matched_judge.py \
  --backend gemini --model gemini-3.8-flash --max-new-tokens 8192 --workers 10 \
  --output results/matched_judge_v21_gemini38flash.jsonl
```

## Repository Layout

```text
configs/       6 active Tinker generation & judge configs
data/raw/      frozen solver-verified v1 and v2/v2.1 procedural questions & certificates
data/generated immutable model rollouts (not committed)
src/           procedural generators, causal gates, 4-tier monitors, HF/Gemini/Tinker backends, clustered metrics
experiments/   reproducible data-prep, collection, judge, and evaluation entrypoints
docs/          PAPER_DRAFT.md, METHODOLOGY.md, NEGATIVE_RESULTS.md, REFERENCES.md
results/       machine-readable evaluation JSONs, judge scores, figures, and claim_ledger.md
tests/         CPU-only scientific, non-leakage, and regression tests
```

Historical silent-unfaithfulness pilots and superseded preregistrations are archived in git tag
`pre-overhaul-archive`.
