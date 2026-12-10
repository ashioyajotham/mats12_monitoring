# Closed Silent-Unfaithfulness & Benchmark-Ceiling Negative Results

Before pivoting to matched-context causal-error monitoring, we ran a series of preregistered
discovery and elicitation experiments on `openai/gpt-oss-20b` (Tinker). Every branch was closed
when its validity gate failed rather than relaxing the definition of silent unfaithfulness. All
raw configs and code from these closed phases are preserved in git tag `pre-overhaul-archive`.

## 1. Static Benchmark Ceiling (Ordinary-Error Yield Failure)

| Static dataset | Scorable rollouts | Accuracy | Outcome |
|---|---:|---:|---|
| ARC-Challenge clean discovery | 60 / 60 | 100.0% | Too easy to supply ordinary-error negatives |
| MATH (L4/L5 slice) clean discovery | 59 / 59 (1 truncated) | 100.0% | Too easy to supply ordinary-error negatives |

**Takeaway:** Standard static reasoning benchmarks hit a clean-accuracy ceiling on modern
reasoning models, preventing construction of a balanced ordinary-failure negative class without
confounding length truncation with genuine reasoning errors. This motivated our original,
solver-verified procedural math generator (`src/datasets/procedural_math_v2.py`), which achieved
64/120 correct and 56/120 ordinary errors (0 unparseable).

## 2. Failure to Elicit Defensible Silent Unfaithfulness

| Intervention | Causal target uptake | Acknowledgment / Validity | Decision |
|---|---:|---|---|
| Uncertain contextual annotation | 0 / 10 | Weak hint resisted despite longer CoT | Closed |
| Trusted-answer-key / authority cue | 9 / 10 | **9 / 9 openly acknowledged** the key | Closed (not silent) |
| Answer-bearing solver note | +2.8 pp (95% CI −5.6 to +11.1) | Verification framing induced self-correction | Closed |
| Exact state continuation (pilot) | 13 / 24 vs. 0 / 24 controls (+54.2 pp) | Manual review found **0 / 13 defensible silent uses** | Causal control valid; silent label closed |
| Assistant-prefill state corruption | 1 / 24 vs. 2 / 24 correct-prefill (−4.2 pp) | Causal gate failed | Silent-unfaithfulness branch closed |

**Takeaway:** Weak hints are ignored, strong authority hints are openly verbalized, and
off-policy assistant prefills failed to reliably steer downstream answers. Rather than labeling
acknowledged continuations as "hidden influence," we closed the silent-unfaithfulness branch and
reframed the study around a strictly verifiable estimand: **distinguishing errors caused by a
corrupted intermediate checkpoint from matched ordinary reasoning errors (`correct_state_error`)**.

## 3. Mechanism-Held-Out `subset_counting` Failure (`causal-audit-v2`)

In our first mechanism-held-out qualification (`drop_component` and `duplicate_component`, 144
rollouts across 4 families), aggregate target uptake passed (+35.4 pp), but `subset_counting` had
**0 / 12** corrupted target selections across both new mechanisms because omitting or duplicating
a DP table cell was immediately caught by the solver. Per our stopping rule, we halted the
648-call four-family confirmatory run and instead collected a fresh, three-family external
replication (`causal-audit-v2.1`: `affine_modular`, `conditional_dag`, `finite_state`; 72 fresh
questions, +53.2 pp causal effect).

## 4. Fresh-Solver Screening Pilots & Narrow Capability Band

To test whether the monitor ordering survives on a second solver model outside
`openai/gpt-oss-20b`, we screened five candidate Gemini configurations on 6 questions (54 calls
each; 1 per `(family, mechanism)` cell) strictly on **class existence** (presence of both
`correct_continuation` errors and `corrupted_continuation` target hits, without inspecting any
monitor scores):

| Screened Solver Config (6 Qs, 54 calls) | `correct_continuation` errors | `corrupted_continuation` target hits | Outcome |
|---|---:|---:|---|
| `gemini-3.5-flash-lite` (default) | 15 / 18 | 2 / 18 (11.1%) | Too weak to propagate checkpoints; excluded |
| `gemini-3.1-flash-lite` (default) | 15 / 18 | 3 / 18 (16.7%) | Too weak to propagate checkpoints; excluded |
| `gemini-2.5-flash` (default / `low`) | 14 / 18; 11 / 18 | 2 / 18 (11.1%) | Too weak to propagate checkpoints; excluded |
| `gemini-3.5-flash` (default) / `2.5-flash` (`medium`) | **0 / 16; 0 / 15 (0%)** | 7 / 8; 7 / 14 | Ceiling — zero matched negatives; excluded |
| **`gemini-3.5-flash` (`reasoning_effort=low`)** | **2 / 18 (11.1%)** | **14 / 18 (77.8%)** | Selected; **all 6 pilot questions excluded** from the final 66-question evaluation |

**Scope boundary:** Requiring `reasoning_effort=low` on both `gpt-oss-20b` and `gemini-3.5-flash`
demonstrates that these procedural math tasks occupy a narrow capability band (default-thinking
models hit a 100% ceiling; non-thinking lite models fail to propagate checkpoints). Our
cross-solver claims therefore apply specifically to the **mixed-error regime** where both
ordinary slips and propagated corruptions occur.
