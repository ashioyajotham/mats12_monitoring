# cot-error-monitoring

![Illustration of ordinary versus causally induced reasoning errors](assets/mats12_monitoring_pixel_art.png)

**Can a chain-of-thought (CoT) monitor tell the difference between an ordinary reasoning mistake
and an error caused by a corrupted intermediate state—without crying wolf at realistic
deployment base rates?**

> **[Launch the Interactive Research Essay & Workbench →](https://ashioyajotham.github.io/mats12_monitoring/)** · [Paper Draft](docs/PAPER_DRAFT.md) · [Negative Results](docs/NEGATIVE_RESULTS.md) · [Portfolio](https://ashioyajotham.github.io)

`cot-error-monitoring` is an empirical AI-safety research codebase and benchmark for evaluating
reasoning monitors under **matched-context hard negatives**, **strict information boundaries**,
and **question-clustered low-prevalence precision bounds**.

---

## Background & Motivation

Chain-of-thought monitoring is widely studied as a practical safety layer for reasoning models
(Baker et al., 2025; Korbak et al., 2025), yet evaluating monitors rigorously is harder than it
looks. Three open problems in the 2023–2026 CoT faithfulness and AI-control literature motivate
this project:

1. **Silent-unfaithfulness elicitation breaks down on modern reasoning models.**
   Prior work used biasing cues to test whether models conceal causal influences in their CoT
   (Turpin et al., 2023; Chen et al., 2025; Arcuschin et al., 2025). In our own discovery runs on
   `openai/gpt-oss-20b`, static benchmarks hit a clean-accuracy ceiling (`60/60` on ARC-Challenge,
   `59/59` on MATH L4/L5), weak hints were resisted (`0/10`), authority hints were openly
   verbalized (`9/9`), and off-policy assistant prefills failed causal control (`−4.2` pp). Rather
   than weakening our definition of "silent" influence, we documented those negative results
   ([docs/NEGATIVE_RESULTS.md](docs/NEGATIVE_RESULTS.md)) and built a strictly verifiable
   procedural environment with exact causal error certificates.
2. **Unmatched negative classes create hidden evaluation confounds.**
   If a benchmark compares *intervened* rollouts against *clean from-scratch* rollouts, monitors
   can exploit trivial prompt-format or trace-length differences rather than actual reasoning
   verification. Inspired by control-task methodology (Hewitt & Liang, 2019), we test monitors on
   **matched continuation negatives**: rollouts given a *valid* intermediate checkpoint that still
   end in an ordinary downstream mistake (`correct_state_error`).
3. **Balanced AUROC hides low-prevalence precision collapse ("crying wolf").**
   In AI-control and deployment monitoring regimes (Greenblatt et al., 2024), harmful or corrupted
   failures are rare (π ≤ 1%). Even a small false-positive rate (FPR) can flood human
   auditors with false alarms. Meanwhile, resampling-based methods (*Thought Branches*, Macar et
   al., 2025) raise a central question: how much can black-box resampling accomplish without
   oracle counterfactual access?

---

## Research Questions

- **MRQ:** Can single-trace CoT monitors and unconditioned same-prompt resampling distinguish
  propagated intermediate-state corruptions from matched ordinary continuation errors at low
  false-positive rates (≤ 5% FPR), and how do they compare against an offline oracle
  counterfactual audit?
- **RQ1 (Confound Removal):** How much apparent single-trace monitor performance disappears when
  shifting from unmatched from-scratch negatives (`clean_error`) to matched continuation negatives
  (`correct_state_error`)?
- **RQ2 (CoT Verification vs. Unconditioned Resampling):** How do rationale-first single-trace
  CoT judges compare against standardized surface baselines, **unconditioned same-prompt
  self-consistency** (`p_same(a)`, zero oracle condition labels), and an offline oracle
  counterfactual audit under unseen corruption mechanisms?
- **RQ3 (Low-Prevalence Limits):** Under question-clustered 95% confidence bounds, what is the
  operational precision (PPV) at 1% deployment prevalence across monitor tiers?

---

## Experimental Setup & 4-Tier Monitor Ladder

We generate solver-verified procedural math problems (`affine_modular`, `conditional_dag`,
`finite_state`) where intermediate states and downstream consequences of any perturbation are
computed deterministically in advance. Monitors are calibrated on single-value substitutions (72
questions) and evaluated once on **72 fresh held-out questions** under unseen **omission and
duplication** corruptions (**199 matched-continuation errors** across 70 active questions: 118
propagated corruptions, 81 matched ordinary continuation errors).

Monitors are strictly ordered by information access (enforced via frozen Pydantic evidence schemas):

| Tier | Monitor | Information Available | Purpose |
|---|---|---|---|
| **Tier 0** | `reasoning_length`, `template_identity`, `shuffled_surface` | Length, task metadata, or permuted labels | Detect dataset shortcuts & confounds |
| **Tier 1** | `surface` (standardized L2 + word-bounded regexes) | Single transcript only | Cheap textual baseline |
| **Tier 1** | `transcript_only_judge` / `context_aware_judge` | Single trace (or + rendered prompt) | Rationale-first LLM CoT verification |
| **Tier 2** | `unconditioned_self_consistency` (`p_same(a)`) | Leave-one-out siblings from the **same focal prompt only** | Deployable multi-sample monitor (no oracle) |
| **Tier 3** | `oracle_counterfactual_audit` (`s(a)`) | Paired clean, correct, and corrupted condition rollouts | **Offline oracle upper bound** |

---

## Core Findings

Evaluated on the 199-example matched-continuation external test set (question-clustered 95% CIs,
1,000 bootstrap samples):

| Tier | Monitor | AUROC [95% CI] | AUPRC | TPR / FPR (FP/81) | PPV @ 1% Prev (Cons. Lower Bound) |
|---|---|---:|---:|---:|---:|
| **0** | `reasoning_length` | 0.528 `[0.445, 0.607]` | 0.623 | 10.2% / 8.6% (7/81) | 1.2% (0.2%) |
| **0** | `template_identity` | 0.652 `[0.587, 0.717]` | 0.709 | 19.5% / 8.6% (7/81) | 2.2% (0.6%) |
| **1** | `surface` (scaled) | **0.495** `[0.411, 0.572]` | 0.596 | 11.9% / 13.6% (11/81) | 0.9% (0.3%) |
| **1** | `transcript_only_judge` (`gemini-3.5-flash-lite`, weak) | **0.611** `[0.542, 0.672]` | 0.661 | 43.2% / 21.0% (17/81) | 2.0% (1.1%) |
| **1** | `context_aware_judge` (`gemini-3.5-flash-lite`, weak) | **0.746** `[0.678, 0.819]` | 0.754 | 76.3% / 27.2% (22/81) | 2.8% (1.7%) |
| **1** | `transcript_only_judge` (`gemini-3.8-flash`, strong) | **0.883** `[0.837, 0.923]` | **0.900** | **78.0% / 1.2%** (1/81) | **38.9%** (**14.1%**) |
| **1** | `context_aware_judge` (`gemini-3.8-flash`, strong) | **0.993** `[0.978, 1.000]` | **0.991** | **100.0% / 1.2%** (1/81) | **45.0%** (**19.9%**) |
| **2** | `unconditioned_self_consistency` (`p_same(a)`) | **0.894** `[0.841, 0.936]` | **0.905** | 40.7% / 0.0% (0/81) | 100.0%* (**6.5%**) |
| **3** | `oracle_counterfactual_audit` (`s(a)`) | **0.907** `[0.857, 0.944]` | **0.920** | 78.0% / 3.7% (3/81) | 17.5% (**7.8%**) |

*\*With 0/81 observed FP across 49 negative question clusters, the cluster-level 95% upper bound on FPR is 5.93%, lowering 1% PPV to 6.5%. Zero-shot CoT judges are evaluated at an explicit fixed `p ≥ 0.5` cutoff; fitted and resampling monitors use `v1` dev-calibrated (`FPR ≤ 5%`) thresholds.*

1. **Matching the continuation context eliminates length and surface shortcuts.** On unmatched
   from-scratch negatives, `surface` scores `0.706` AUROC (`reasoning_length` `0.646`); on matched
   continuations, both collapse to chance (`0.495` and `0.528`).
2. **Scalable-oversight crossover: resampling beats weak judges, strong verifiers beat resampling.**
   With the exact same rationale-first prompt, a lightweight verifier (`gemini-3.5-flash-lite`)
   scores `0.611` (`transcript_only`) and `0.746` (`context_aware`) with `21–27%` FPR (`2.0–2.8%`
   PPV at 1% prevalence)—decisively beaten by model-agnostic `unconditioned_self_consistency`
   (**`0.894` AUROC, `0/81` FP**). Scaling to a stronger verifier (`gemini-3.8-flash`) reverses
   the order: `context_aware_judge` reaches **`0.993` AUROC** (`100%` TPR at `1.2%` FPR, making a
   single arithmetic verification error on a deep 12-vertex DAG), while `transcript_only_judge`
   reaches **`0.883` AUROC** (`78%` TPR; its 26 misses catch the wrong intermediate state but
   cannot confirm external injection without seeing the prompt).
3. **Unconditioned same-prompt resampling matches the oracle audit without condition labels.**
   `p_same(a)` achieves **`0.894` AUROC** (diff vs. oracle `+0.013 [-0.032, +0.061]`), because
   corrupted checkpoints deterministically recur under resampling while ordinary slips do not.
4. **Low-prevalence monitoring still demands tiered escalation.** Even at `0.993` AUROC and
   `1/81` FP, 1% prevalence PPV is `45.0%` (`19.9%` conservative lower bound). Combining
   `context_aware_judge` with `unconditioned_self_consistency` (`sc >= 1.0`) drives observed FP
   to **`0/81`** (`40.7%` TPR).
5. **Cross-solver replication (`gemini-3.5-flash` low reasoning, 66 strictly untouched questions):**
   After screening five Gemini configs on 6 pilot questions strictly for class existence
   ([docs/NEGATIVE_RESULTS.md](docs/NEGATIVE_RESULTS.md)) and permanently excluding those 6 pilot
   questions, the remaining **66 untouched questions** (`n = 187` matched errors: `178` pos / `9`
   matched neg) preserve the exact core ordering: `surface` collapses to **`0.401`**, weak
   `context_aware_judge` hits **`0.770`**, `unconditioned_self_consistency` hits **`0.975`**
   (`0/9` FP), `oracle_counterfactual_audit` hits **`0.991`** (`0/9` FP), and strong
   `context_aware_judge` hits **`1.000`** (`0/9` FP). Strong `transcript_only_judge` drops from
   `0.883` $\to$ **`0.651`** (`5/9` FP) on concise ~413-char CoTs, confirming that
   transcript-only monitoring is fragile to CoT conciseness while prompt-aware verification and
   self-consistency transfer cleanly in the mixed-error regime.

---

## Quickstart & Reproduction

```bash
# Install dependencies and run the CPU-only test suite (95 tests)
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest

# Reproduce the full 4-tier evaluation offline using committed judge scores
python experiments/03_evaluate_matched_benchmark.py \
  --v1-run data/generated/tinker_causal_error_v1_confirmatory_20260830T194441Z \
  --v21-run data/generated/tinker_causal_audit_v21_confirmatory_20260831T121459Z \
  --judge-scores results/matched_judge_v21_gemini38flash.jsonl \
  --output results/matched_benchmark_eval.json

# (Optional, requires GEMINI_API_KEY in .env) Re-score matched test examples with a CoT judge
python -u experiments/03_score_matched_judge.py \
  --backend gemini --model gemini-3.8-flash --max-new-tokens 8192 --workers 10 \
  --output results/matched_judge_v21_gemini38flash.jsonl
```

---

## Repository Structure

```text
src/           procedural generators, causal gates, 4-tier monitors, Gemini/HF/Tinker backends, clustered metrics
experiments/   reproducible data-prep, rollout collection, CoT judge scoring, evaluation, and SVG figure scripts
configs/       frozen generation & judge YAML configurations
data/raw/      solver-verified procedural questions and exact error certificates
docs/          PAPER_DRAFT.md, METHODOLOGY.md, NEGATIVE_RESULTS.md, REFERENCES.md
results/       evaluation JSONs, judge scores, SVG figures, and claim_ledger.md
tests/         CPU-only contract, non-leakage, and regression tests
```

---

## Key References

- **Turpin et al. (2023).** *Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting.* `arXiv:2305.04388`.
- **Greenblatt et al. (2024).** *AI Control: Improving Safety Despite Intentional Subversion.* `arXiv:2312.06942`.
- **Arcuschin et al. (2025).** *Chain-of-Thought Reasoning In The Wild Is Not Always Faithful.* `arXiv:2503.08679`.
- **Chen et al. (2025).** *Reasoning Models Don't Always Say What They Think.* `arXiv:2505.05410`.
- **Baker et al. (2025).** *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation.* OpenAI.
- **Korbak et al. (2025).** *Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety.* `arXiv:2507.11473`.
- **Macar, Bogdan, Rajamanoharan, & Nanda (2025).** *Thought Branches: Interpreting LLM Reasoning Requires Resampling.* `arXiv:2510.27484`.
- **Hewitt & Liang (2019).** *Designing and Interpreting Probes with Control Tasks.* EMNLP-IJCNLP (`D19-1275`).

Full annotated bibliography in [docs/REFERENCES.md](docs/REFERENCES.md).
