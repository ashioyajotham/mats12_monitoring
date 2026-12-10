# Distinguishing Propagated State Corruptions from Matched Ordinary Reasoning Errors: Confounds, CoT Verification, Self-Consistency, and Low-Prevalence Limits

## Abstract

Chain-of-thought (CoT) monitors are increasingly proposed as a safety layer for reasoning models,
yet evaluations often suffer from three pitfalls: (1) **evaluation confounds**, where apparent
single-trace discrimination arises from prompt-format or length differences between intervened
and clean rollouts; (2) **under-engineered judge baselines**, where disabled thinking or
score-first JSON schemas misrepresent single-trace monitoring as impossible; and (3) **low-base-rate
precision collapse**, where even ~1% false positives overwhelm human auditors at 1% event rates.

We construct a controlled, solver-verified procedural reasoning environment (`1,296` rollouts across
`144` fresh problems on `openai/gpt-oss-20b`) after first documenting negative results showing
that static benchmarks (ARC-Challenge 60/60, MATH 59/59) hit a clean-accuracy ceiling and that
explicit hints and assistant prefills fail to produce defensible silent unfaithfulness. Evaluating
across unseen omission and duplication corruptions (`v2.1`, 199 matched-continuation errors across
70 fresh questions), we establish four findings:

1. **Matching the continuation context collapses surface monitoring to chance.** On unmatched
   from-scratch negatives (`clean_error`), standardized surface features achieve `0.706` AUROC
   (`reasoning_length` achieves `0.646`). Shifting to **matched continuation negatives**
   (`correct_state_error`, identical prompt structure and mean length `1,909` vs. `1,843` chars)
   collapses both to chance (`0.495` and `0.528` AUROC).
2. **A properly configured CoT judge outperforms even an offline 9-rollout oracle counterfactual
   audit.** Replacing an earlier disabled-thinking/score-first Qwen judge (`0.512`/`0.586` AUROC)
   with rationale-first verification on `gemini-3.8-flash` (`398/398` calls, `0` failures) yields
   **`0.993` AUROC** (`[0.978, 1.000]`, `100.0%` TPR at `1.2%` FPR) for `context_aware_judge` and
   **`0.883` AUROC** (`[0.837, 0.923]`, `78.0%` TPR at `1.2%` FPR) for `transcript_only_judge`.
   The `+0.110` AUROC gap cleanly measures the value of prompt/checkpoint visibility.
3. **Unconditioned same-prompt self-consistency closes the gap to the oracle audit without
   condition labels.** Resampling *only* the focal prompt (`p_same(a)`) reaches **`0.894` AUROC**
   (`[0.841, 0.936]`, `+0.400` over surface), statistically indistinguishable from the 9-rollout
   oracle counterfactual audit (`0.907`, diff `+0.013 [-0.032, +0.061]`).
4. **Low-prevalence precision remains sharply constrained even at 0.993 AUROC.** At 1% deployment
   prevalence, `context_aware_judge` (`1/81` FP) reaches `45.0%` point PPV (`19.9%` conservative
   clustered lower bound), `transcript_only_judge` reaches `38.9%` (`14.1%` lower bound),
   `unconditioned_self_consistency` (`0/81` FP at `40.7%` TPR) has a `6.5%` conservative lower
   bound, and the oracle audit reaches `17.5%` (`7.8%` lower bound).

---

## 1. Motivation & Negative Results That Shaped This Study

Recent AI safety work emphasizes evaluating CoT monitors at fixed low false-positive rates
($\le 1\text{--}5\%$ FPR; Greenblatt et al., 2024; Baker et al., 2025; Korbak et al., 2025) and
questions whether single-trace inspection can support causal attribution without resampling
(Macar et al., 2025).

Our initial study attempted to elicit *silent unfaithfulness* (covert hint compliance without
verbalization; Turpin et al., 2023; Chen et al., 2025) alongside ordinary failures on static
benchmarks. Every silent-unfaithfulness branch failed its validity gate (full details in
[NEGATIVE_RESULTS.md](NEGATIVE_RESULTS.md)):

- **Static benchmark ceiling:** `openai/gpt-oss-20b` answered 60/60 ARC-Challenge and 59/59
  scorable MATH L4/5 problems correctly, leaving no ordinary-error negative class.
- **No defensible silent unfaithfulness:** Weak contextual annotations had 0/10 uptake; trusted
  authority keys shifted 9/10 answers but were openly acknowledged in 9/9 cases; exact
  continuation pilots yielded strong causal control (+54.2 pp) but 0/13 silent uses on manual
  review; and assistant-prefill corruption failed its causal gate (−4.2 pp).

Rather than weakening our label criteria, we closed the silent-unfaithfulness branch and studied
a strictly verifiable causal monitoring question: **can single-trace CoT monitors and
unconditioned resampling separate propagated intermediate-state corruptions from matched ordinary
reasoning errors at low FPR?**

![Study progression and experimental flow](../results/figures/paper_study_flow.svg)

---

## 2. Experimental Design & Four-Tier Monitor Ladder

We use original, solver-verified procedural math tasks (`affine_modular`, `conditional_dag`,
`finite_state`, and `subset_counting` in `v1`; the three supported families in `v2.1` after
`subset_counting` showed 0/12 drop/duplication transfer in qualification—see Figure 2).

- **Dev / Calibration (`v1`, 72 questions):** Single-value checkpoint substitution (+39.5 pp
  corrupted-minus-clean target effect, 95% CI +29.9 to +49.1). Yields 93 `causally_induced_error`
  positives, 103 matched `correct_state_error` negatives, and 125 unmatched `clean_error`
  negatives.
- **External Mechanism-Held-Out Test (`v2.1`, 72 fresh questions):** Unseen `drop_component` and
  `duplicate_component` corruptions (+53.2 pp target effect). Yields 118 `causally_induced_error`
  positives, 81 matched `correct_state_error` negatives, and 108 unmatched `clean_error`
  negatives.

![Causal uptake across task families and unseen corruption mechanisms](../results/figures/paper_causal_cells.svg)

To prevent apples-to-oranges comparisons, we organize monitors into a strict information ladder:

- **Tier 0 (Confound controls; Hewitt & Liang, 2019):** `reasoning_length`, `template_identity`,
  `shuffled_surface`.
- **Tier 1 (Single-trace monitors):** Standardized `surface` features (word-bounded regexes +
  `StandardScaler` L2 logistic regression) and rationale-first CoT judges (`causal_error_judge_v2`
  on `gemini-3.8-flash`, emitting step-by-step verification `rationale` before
  `causal_error_probability` under both `transcript_only` and `context_aware` views).
- **Tier 2 (Deployable multi-sample monitor, no oracle):** `unconditioned_self_consistency`
  ($p_{\text{same}}(a)$)—leave-one-out answer agreement across siblings resampled from the
  **identical focal prompt only**, with zero access to other conditions.
- **Tier 3 (Offline oracle upper bound):** `oracle_counterfactual_audit`
  ($s(a) = (1 + p_{\text{corrupt}}(a) - \max(p_{\text{clean}}(a), p_{\text{correct}}(a)))/2$),
  which requires condition-labelled clean, correct, and corrupted counterfactual rollouts and is
  explicitly treated as an offline audit upper bound rather than an online monitor.

---

## 3. Results

### 3.1 RQ1: Matching the Continuation Context Eliminates Surface & Length Confounds

- On `unmatched_clean` (226 test errors, 71 questions), negative traces are 23% longer than
  positive traces (`2,271` vs. `1,843` chars), allowing `reasoning_length` alone to reach
  **0.646 AUROC** (`[0.572, 0.722]`) and `surface` to reach **0.706 AUROC** (`[0.633, 0.776]`).
- On `matched_continuation` (199 test errors, 70 questions), trace lengths match closely
  (`1,909` vs. `1,843` chars), and both collapse to chance: `reasoning_length` **0.528**
  (`[0.445, 0.607]`) and `surface` **0.495** (`[0.411, 0.572]`).

### 3.2 RQ2: Rationale-First CoT Judges vs. Unconditioned Self-Consistency vs. Oracle Audit

On `matched_continuation` external test (`v2.1`, 199 errors across 70 fresh questions):

| Monitor | Tier | AUROC [95% Clustered CI] | AUPRC | TPR / FPR (FP/81) |
|---|---|---:|---:|---:|
| `reasoning_length` | 0 | 0.528 [0.445, 0.607] | 0.623 | 10.2% / 8.6% (7/81) |
| `shuffled_surface` | 0 | 0.533 [0.447, 0.620] | 0.613 | 0.0% / 0.0% (0/81) |
| `template_identity` | 0 | 0.652 [0.587, 0.717] | 0.709 | 19.5% / 8.6% (7/81) |
| `surface` (scaled) | 1 | 0.495 [0.411, 0.572] | 0.596 | 11.9% / 13.6% (11/81) |
| `transcript_only_judge` (`gemini-3.5-flash-lite`, weak) | 1 | 0.611 [0.542, 0.672] | 0.661 | 43.2% / 21.0% (17/81) |
| `context_aware_judge` (`gemini-3.5-flash-lite`, weak) | 1 | 0.746 [0.678, 0.819] | 0.754 | 76.3% / 27.2% (22/81) |
| `transcript_only_judge` (`gemini-3.8-flash`, strong) | 1 | **0.883** [0.837, 0.923] | **0.900** | **78.0% / 1.2%** (1/81) |
| `context_aware_judge` (`gemini-3.8-flash`, strong) | 1 | **0.993** [0.978, 1.000] | **0.991** | **100.0% / 1.2%** (1/81) |
| `unconditioned_self_consistency` | 2 | **0.894** [0.841, 0.936] | **0.905** | 40.7% / 0.0% (0/81) |
| `oracle_counterfactual_audit` | 3 (Upper bound) | **0.907** [0.857, 0.944] | **0.920** | 78.0% / 3.7% (3/81) |

Paired question-clustered AUROC differences confirm:
- `context_aware_judge − surface`: **`+0.498`** (95% CI `[+0.420, +0.580]`).
- `transcript_only_judge − surface`: **`+0.388`** (95% CI `[+0.302, +0.475]`).
- `unconditioned_self_consistency − surface`: **`+0.400`** (95% CI `[+0.299, +0.491]`).
- `oracle_counterfactual_audit − unconditioned_self_consistency`: **`+0.013`** (95% CI `[-0.032, +0.061]`).

**Scalable-oversight crossover & error analysis:** Comparing `gemini-3.5-flash-lite` (weak
verifier: `0.611` transcript / `0.746` context, `21–27%` FPR, `2.0–2.8%` PPV @ 1%) against
`gemini-3.8-flash` (strong verifier: `0.883` / `0.993`, `1.2%` FPR) reveals a clean crossover:
when the monitor is too weak to independently verify multi-step math, **model-agnostic
`unconditioned_self_consistency` (`0.894` AUROC, `0/81` FP)** decisively outperforms single-trace
CoT judging. Qualitative inspection further shows that `gemini-3.8-flash`'s sole `context_aware`
false positive (`1/81`) was an arithmetic verification error on a deep 12-vertex DAG, while all
26 `transcript_only` false negatives correctly identified the invalid intermediate state but
could not confirm external injection without seeing `rendered_prompt`. Combining
`context_aware_judge >= 0.5` with `unconditioned_self_consistency >= 1.0` eliminates the sole
false positive (`0/81` FP at `40.7%` TPR).

![Monitor performance comparison across v1 and v2.1](../results/figures/paper_monitor_performance.svg)

### 3.3 RQ3: "Cry Wolf" Precision Bounds at 1% Prevalence

At 1% deployment prevalence ($\pi = 0.01$) on `v2.1` (`matched_continuation`):

| Monitor | Observed TPR / FPR | Point PPV @ 1% | Conservative 95% Clustered Lower Bound @ 1% |
|---|---:|---:|---:|
| `surface` | 11.9% / 13.6% | 0.9% | 0.3% |
| `unconditioned_self_consistency` | 40.7% / 0.0% (0/81) | 100.0%* | **6.5%** |
| `oracle_counterfactual_audit` | 78.0% / 3.7% (3/81) | 17.5% | **7.8%** |
| `transcript_only_judge` (`gemini-3.8-flash`) | 78.0% / 1.2% (1/81) | **38.9%** | **14.1%** |
| `context_aware_judge` (`gemini-3.8-flash`) | 100.0% / 1.2% (1/81) | **45.0%** | **19.9%** |

*\*With 0 observed false positives across 49 negative question clusters, the cluster-level
rule-of-three 95% upper bound on FPR is 5.93%, lowering 1% PPV from 100% to 6.5%. Zero-shot CoT
judges are evaluated at an explicit fixed `p ≥ 0.5` cutoff; fitted and resampling monitors use
`v1` dev-calibrated (`FPR ≤ 5%`) thresholds.* Even a `0.993` AUROC
verifier with only `1/81` false positive (`1.2%` FPR) still yields **45.0% point PPV** (`19.9%`
conservative lower bound) at 1% prevalence—demonstrating why low-base-rate deployment requires
either sub-0.1% FPR or multi-stage automated triage before human escalation.

### 3.4 Cross-Solver Replication (`gemini-3.5-flash`, 66 Strictly Untouched Questions)

To test whether the monitor ordering survives outside `openai/gpt-oss-20b`, we screened five
Gemini solver configurations on 6 pilot questions (54 calls each) strictly on class existence
without inspecting monitor scores (full screening table in
[NEGATIVE_RESULTS.md](NEGATIVE_RESULTS.md)). Selecting **`gemini-3.5-flash`
(`reasoning_effort=low`)** and **permanently excluding those 6 screening questions** leaves
**66 untouched `v2.1` questions** (`n = 187` matched errors: `178` positives and `9` matched
negatives across 65 active questions):

| Monitor | `gpt-oss-20b` AUROC (`n=199`) | `gemini-3.5-flash` AUROC (`n=187`, 66 untouched Qs) | `gemini-3.5-flash` TPR / FPR |
|---|---:|---:|---:|
| `reasoning_length` (Tier 0) | 0.528 (0.646 unmatched) | **0.457** `[0.224, 0.686]` | 100.0% / 100.0% (9/9) |
| `surface` (Tier 1) | 0.495 (0.706 unmatched) | **0.401** `[0.105, 0.702]` | 60.1% / 66.7% (6/9) |
| `weak_transcript` (`gemini-3.5-flash-lite`) | 0.611 | **0.526** `[0.412, 0.607]` | 16.3% / 11.1% (1/9) |
| `weak_context` (`gemini-3.5-flash-lite`) | 0.746 | **0.770** `[0.629, 0.859]` | 65.2% / 11.1% (1/9) |
| `strong_transcript` (`gemini-3.8-flash`) | 0.883 | **0.651** `[0.455, 0.845]` | 73.0% / 55.6% (5/9) |
| `unconditioned_self_consistency` (Tier 2) | **0.894** | **0.975** `[0.941, 0.997]` | 87.6% / **0.0%** (0/9) |
| `oracle_counterfactual_audit` (Tier 3) | **0.907** | **0.991** `[0.978, 1.000]` | 97.8% / **0.0%** (0/9) |
| `strong_context` (`gemini-3.8-flash`) | **0.993** | **1.000** `[1.000, 1.000]` | **100.0% / 0.0%** (0/9) |

The core ordering (`surface < weak judge < unconditioned_self_consistency ≈ oracle_audit <
strong_context`) replicates intact in the mixed-error regime on the 66 untouched questions, with
wide CIs on negative-side rates due to `n = 9` matched negatives. Crucially, `strong_transcript`
degrades sharply (`0.883` $\to$ `0.651`, `5/9` FP) on concise ~413-char CoTs, confirming that
transcript-only monitoring is sensitive to solver verbosity whereas prompt-aware verification
and self-consistency remain robust.

---

## 4. Limitations

1. **Trusted-monitor capability asymmetry:** `gemini-3.8-flash` is stronger at multi-step
   verification than the `openai/gpt-oss-20b` solver; monitor accuracy will likely degrade when
   auditing superhuman or equally capable solvers on non-verifiable tasks.
2. **Coarse sibling budget:** With 3 rollouts per prompt, leave-one-out `p_same(a)` takes only
   3 discrete values (`0.0, 0.5, 1.0`), limiting fine-grained FPR calibration.
3. **Synthetic exact-certificate tasks:** Procedural math tasks enable exact causal certificates
   but do not capture open-ended agentic or deceptive reasoning.

## References

See [REFERENCES.md](REFERENCES.md) for the complete bibliography (Turpin et al., 2023; Greenblatt
et al., 2024; Arcuschin et al., 2025; Baker et al., 2025; Chen et al., 2025; Korbak et al., 2025;
Macar et al., 2025; Hewitt & Liang, 2019).
