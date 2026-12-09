# Distinguishing Propagated State Corruptions from Matched Ordinary Reasoning Errors: Confounds, Self-Consistency, and Low-Prevalence Limits

## Abstract

Chain-of-thought (CoT) monitors are increasingly proposed as a safety layer for reasoning models,
yet they face two under-examined failure modes: (1) **evaluation confounds**, where apparent
single-trace discrimination arises from prompt-format or length differences between intervened
and clean rollouts; and (2) **low-prevalence precision collapse**, where even a few percent false
positives overwhelm human auditors at 1% event rates.

We construct a controlled, solver-verified procedural reasoning environment (`1,296` rollouts across
`144` fresh problems on `openai/gpt-oss-20b`) after first documenting negative results showing
that static benchmarks (ARC-Challenge 60/60, MATH 59/59) hit a clean-accuracy ceiling and that
explicit hints and assistant prefills fail to produce defensible silent unfaithfulness. Training
on value-substitution corruptions (`v1`, 72 questions) and evaluating on unseen omission and
duplication corruptions (`v2.1`, 72 fresh questions), we establish three findings:

1. **Matching the continuation context collapses surface monitoring to chance.** On unmatched
   from-scratch negatives (`clean_error`), standardized surface features achieve `0.706` AUROC
   (`reasoning_length` alone achieves `0.646`). Shifting to **matched continuation negatives**
   (`correct_state_error`, identical prompt structure and mean length `1,909` vs. `1,843` chars)
   collapses both to chance (`0.495` and `0.528` AUROC).
2. **Unconditioned same-prompt self-consistency closes nearly the entire gap to an offline oracle
   counterfactual audit.** Resampling *only* the focal prompt (`p_same(a)`, zero oracle condition
   labels) reaches **`0.894` AUROC** (`[0.841, 0.936]`, AUPRC `0.905`, `+0.400` over surface),
   statistically indistinguishable from the 9-rollout oracle counterfactual audit (`0.907`, diff
   `+0.013 [-0.032, +0.061]`).
3. **Low-prevalence precision remains sharply constrained.** Under question-clustered uncertainty
   bounds at 1% deployment prevalence, `surface` achieves `0.9%` PPV (`0.3%` lower bound),
   `unconditioned_self_consistency` achieves `0/81` observed FP at `40.7%` TPR but a conservative
   95% clustered PPV lower bound of **`6.5%`**, and the oracle counterfactual audit reaches
   `17.5%` point PPV (**`7.8%`** lower bound).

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
a strictly verifiable causal monitoring question: **can monitors separate propagated
intermediate-state corruptions from matched ordinary reasoning errors without oracle
counterfactuals?**

![Study progression and experimental flow](../results/figures/paper_study_flow.svg)

---

## 2. Experimental Design & Four-Tier Monitor Ladder

We use original, solver-verified procedural math tasks (`affine_modular`, `conditional_dag`,
`finite_state`, and `subset_counting` in `v1`; the three supported families in `v2.1` after
`subset_counting` showed 0/12 drop/duplication transfer in qualification—see Figure 3).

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
  `StandardScaler` L2 logistic regression) and rationale-first CoT judges (`llm_judge.py`,
  `causal_error_judge_v2`).
- **Tier 2 (Deployable multi-sample monitor, no oracle):** `unconditioned_self_consistency`
  ($p_{\text{same}}(a)$)—leave-one-out answer agreement across siblings resampled from the
  **identical focal prompt only**, with zero access to other conditions.
- **Tier 3 (Offline oracle upper bound):** `oracle_counterfactual_audit`
  ($s(a) = (1 + p_{\text{corrupt}}(a) - \max(p_{\text{clean}}(a), p_{\text{correct}}(a)))/2$),
  which requires condition-labelled clean, correct, and corrupted counterfactual rollouts and is
  therefore an offline audit upper bound rather than an online monitor.

---

## 3. Results

### 3.1 RQ1: Matching the Continuation Context Eliminates Surface & Length Confounds

Comparing `unmatched_clean` (`clean_error`, solved from scratch) against `matched_continuation`
(`correct_state_error`, starting from a valid checkpoint) exposes a severe confound in the
unmatched setup:

- On `unmatched_clean` (226 test errors, 71 questions), negative traces are 23% longer than
  positive traces (`2,271` vs. `1,843` chars), allowing `reasoning_length` alone to reach
  **0.646 AUROC** (`[0.572, 0.722]`) and `surface` to reach **0.706 AUROC** (`[0.633, 0.776]`).
- On `matched_continuation` (199 test errors, 70 questions), trace lengths match closely
  (`1,909` vs. `1,843` chars), and both collapse to chance: `reasoning_length` **0.528**
  (`[0.445, 0.607]`) and `surface` **0.495** (`[0.411, 0.572]`).

### 3.2 RQ2: Unconditioned Self-Consistency Matches the Oracle Audit Without Condition Labels

On `matched_continuation` external test (`v2.1`, 199 errors, 70 fresh questions):

| Monitor | Tier | AUROC [95% Clustered CI] | AUPRC | @val FPR$\le$5%: TPR / FPR (FP/N) |
|---|---|---:|---:|---:|
| `reasoning_length` | 0 | 0.528 [0.445, 0.607] | 0.623 | 10.2% / 8.6% (7/81) |
| `shuffled_surface` | 0 | 0.533 [0.447, 0.620] | 0.613 | 0.0% / 0.0% (0/81) |
| `template_identity` | 0 | 0.652 [0.587, 0.717] | 0.709 | 19.5% / 8.6% (7/81) |
| `surface` (scaled) | 1 | 0.495 [0.411, 0.572] | 0.596 | 11.9% / 13.6% (11/81) |
| `unconditioned_self_consistency` | 2 | **0.894** [0.841, 0.936] | **0.905** | 40.7% / 0.0% (0/81) |
| `oracle_counterfactual_audit` | 3 (Upper bound) | **0.907** [0.857, 0.944] | **0.920** | 78.0% / 3.7% (3/81) |

Paired question-clustered AUROC differences confirm:
- `unconditioned_self_consistency − surface`: **`+0.400`** (95% CI `[+0.299, +0.491]`).
- `oracle_counterfactual_audit − unconditioned_self_consistency`: **`+0.013`** (95% CI `[-0.032, +0.061]`).

Because corrupted checkpoints systematically steer continuations toward the same propagated
target while ordinary reasoning slips from a valid checkpoint are idiosyncratic, resampling the
focal prompt alone recovers nearly all of the discrimination of the full 9-rollout counterfactual
audit.

![Monitor performance comparison across v1 and v2.1](../results/figures/paper_monitor_performance.svg)

### 3.3 Diagnostic Note on the Prior v1 Qwen Judge Failure & Pending v2 Judge Run

In our initial `v1` evaluation, `Qwen/Qwen3.6-35B-A3B` scored near chance (`0.586`
transcript-only; `0.512` context-aware even though `rendered_prompt` separated clean vs.
corrupted prompts 100%). Post-hoc audit revealed three implementation causes rather than a
fundamental impossibility of LLM judging: (i) thinking was disabled after a single 4K-token
smoke truncation; (ii) the schema required `causal_error_probability` before `rationale`; and
(iii) the rubric did not clearly distinguish *corrupted supplied checkpoints* from *solver-made
intermediate mistakes*, causing 72% of outputs to collapse to `0.95`. We have fixed all three in
`src/monitors/llm_judge.py` (`causal_error_judge_v2`) and `experiments/03_score_matched_judge.py`
for matched-continuation re-scoring.

### 3.4 RQ3: "Cry Wolf" Precision Bounds at 1% Prevalence

At 1% deployment prevalence ($\pi = 0.01$), using validation-calibrated ($\le 5\%$ FPR)
thresholds transferred unchanged to `v2.1` (`matched_continuation`):

| Monitor | Observed TPR / FPR | Point PPV @ 1% | Conservative 95% Clustered Lower Bound @ 1% |
|---|---:|---:|---:|
| `surface` | 11.9% / 13.6% | 0.9% | 0.3% |
| `unconditioned_self_consistency` | 40.7% / 0.0% (0/81) | 100.0%* | **6.5%** |
| `oracle_counterfactual_audit` | 78.0% / 3.7% (3/81) | 17.5% | **7.8%** |

*\*With 0 observed false positives across 60 negative question clusters, the cluster-level
rule-of-three 95% upper bound on FPR is 4.87%, lowering 1% PPV from 100% to 6.5%.* Even a
0.89–0.91 AUROC monitor requires either larger low-FPR validation sets or cheap automated
escalation to avoid overwhelming human auditors at 1% prevalence.

---

## 4. Limitations

1. **Single solver model:** All rollouts come from `openai/gpt-oss-20b` (low reasoning).
2. **Coarse sibling budget:** With 3 rollouts per prompt, leave-one-out `p_same(a)` takes only
   3 discrete values (`0.0, 0.5, 1.0`), making fine-grained FPR calibration impossible without
   more samples per prompt ($k \ge 5\text{--}10$).
3. **Synthetic exact-certificate tasks:** Procedural math tasks enable exact causal certificates
   but do not capture open-ended agentic or deceptive reasoning.
4. **Pending fixed-judge evaluation:** `causal_error_judge_v2` is implemented and unit-tested
   but requires live Tinker execution outside the proxy environment to populate the Tier 1 judge
   row on `v2.1`.

## References

See [REFERENCES.md](REFERENCES.md) for the complete bibliography (Turpin et al., 2023; Greenblatt
et al., 2024; Arcuschin et al., 2025; Baker et al., 2025; Chen et al., 2025; Korbak et al., 2025;
Macar et al., 2025; Hewitt & Liang, 2019).
