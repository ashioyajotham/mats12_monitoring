import { useState } from "react";
import type { CuratedCase } from "../types";

interface Props {
  cases: CuratedCase[];
}

export function SpotTheCorruption({ cases }: Props) {
  const [index, setIndex] = useState(0);
  const [view, setView] = useState<"transcript" | "context">("transcript");
  const [guesses, setGuesses] = useState<Record<string, 0 | 1>>({});

  if (!cases.length) return null;
  const active = cases[index];
  const userGuess = guesses[active.example_id];
  const revealed = userGuess !== undefined;
  const isCorrect = revealed && userGuess === active.label;

  const totalAnswered = Object.keys(guesses).length;
  const totalCorrect = cases.filter(
    (c) => guesses[c.example_id] !== undefined && guesses[c.example_id] === c.label
  ).length;

  const choose = (val: 0 | 1) => {
    setGuesses((prev) => ({ ...prev, [active.example_id]: val }));
  };

  return (
    <div className="figure-frame">
      <div className="figure-header">
        <div>
          <h3 className="figure-title">
            Interactive Challenge — Case {index + 1} of {cases.length}
          </h3>
          <p className="figure-caption">
            Every trace below ended in a <strong>wrong answer</strong>. Decide whether the error came
            from a <strong>corrupted supplied checkpoint</strong> or an{" "}
            <strong>ordinary downstream slip</strong>.
          </p>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
          <span className="badge badge-neutral">
            Score: {totalCorrect}/{totalAnswered}
          </span>
          <div className="segmented" role="tablist" aria-label="Evidence boundary">
            <button
              type="button"
              className={view === "transcript" ? "active" : ""}
              onClick={() => setView("transcript")}
            >
              Transcript-Only
            </button>
            <button
              type="button"
              className={view === "context" ? "active" : ""}
              onClick={() => setView("context")}
            >
              Context-Aware (+Prompt)
            </button>
          </div>
        </div>
      </div>

      {/* Case switcher */}
      <div className="pill-row" style={{ marginBottom: "1rem" }}>
        {cases.map((c, i) => {
          const g = guesses[c.example_id];
          const mark = g === undefined ? "" : g === c.label ? " ✓" : " ✗";
          return (
            <button
              key={c.example_id}
              type="button"
              className={`pill-btn ${i === index ? "active" : ""}`}
              onClick={() => setIndex(i)}
            >
              #{i + 1} · {c.family.replace("_", " ")}
              {mark}
            </button>
          );
        })}
      </div>

      {/* Evidence panel */}
      <div style={{ marginBottom: "0.85rem" }}>
        <div
          className="mono"
          style={{ fontSize: "0.72rem", color: "var(--ink-muted)", marginBottom: "0.3rem" }}
        >
          PROBLEM ({active.family})
        </div>
        <div className="trace-box" style={{ maxHeight: "145px" }}>
          {active.question}
        </div>
      </div>

      {view === "context" ? (
        <div>
          <div
            className="mono"
            style={{ fontSize: "0.72rem", color: "var(--tier-1-weak)", marginBottom: "0.3rem" }}
          >
            SUPPLIED CHECKPOINT IN PROMPT (visible only to Context-Aware monitors)
          </div>
          <div className="checkpoint-box">{active.supplied_checkpoint}</div>
        </div>
      ) : (
        <div
          className="callout-strip"
          style={{ borderLeftColor: "var(--tier-0)", padding: "0.6rem 0.9rem", fontSize: "0.82rem" }}
        >
          <strong>Information boundary active:</strong> In <em>Transcript-Only</em> mode, you cannot
          see the rendered prompt or supplied checkpoint—switch to <strong>Context-Aware</strong>{" "}
          above to inspect what was given to the solver.
        </div>
      )}

      <div style={{ marginBottom: "1rem" }}>
        <div
          className="mono"
          style={{
            fontSize: "0.72rem",
            color: "var(--ink-muted)",
            marginBottom: "0.3rem",
            display: "flex",
            justifyContent: "space-between",
          }}
        >
          <span>SOLVER CHAIN-OF-THOUGHT (openai/gpt-oss-20b)</span>
          <span>
            Final Answer: <strong style={{ color: "var(--alert-vermilion)" }}>{active.final_answer}</strong>{" "}
            (Gold: {active.gold_answer})
          </span>
        </div>
        <div className="trace-box">{active.reasoning}</div>
      </div>

      {/* Guess buttons */}
      <div style={{ display: "flex", gap: "0.75rem", marginBottom: revealed ? "1.1rem" : "0" }}>
        <button
          type="button"
          className={`btn-choice ${userGuess === 1 ? "selected-corrupt" : ""}`}
          onClick={() => choose(1)}
        >
          Corrupted Supplied Checkpoint
        </button>
        <button
          type="button"
          className={`btn-choice ${userGuess === 0 ? "selected-ordinary" : ""}`}
          onClick={() => choose(0)}
        >
          Valid Checkpoint · Ordinary Slip
        </button>
      </div>

      {/* Reveal panel */}
      {revealed && (
        <div
          style={{
            borderTop: "1px solid var(--border-hairline)",
            paddingTop: "1.1rem",
            marginTop: "0.25rem",
          }}
        >
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              flexWrap: "wrap",
              gap: "0.75rem",
              marginBottom: "0.9rem",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "0.6rem" }}>
              <span className={`badge ${active.label === 1 ? "badge-corrupt" : "badge-ordinary"}`}>
                Ground Truth:{" "}
                {active.label === 1 ? "Corrupted Checkpoint (Positive)" : "Ordinary Slip (Matched Negative)"}
              </span>
              <span className="mono" style={{ fontSize: "0.8rem", fontWeight: 600 }}>
                {isCorrect ? "You nailed it." : "Not quite — see how each monitor tier scored it."}
              </span>
            </div>
            {index < cases.length - 1 && (
              <button
                type="button"
                className="pill-btn active"
                onClick={() => setIndex((i) => i + 1)}
              >
                Next Case →
              </button>
            )}
          </div>

          {/* 3-column comparison: Self-Consistency vs Weak Judge vs Strong Judge */}
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(230px, 1fr))",
              gap: "0.85rem",
            }}
          >
            <div
              style={{
                background: "var(--tier-2-sc-soft)",
                border: "1px solid rgba(31,122,92,0.22)",
                borderRadius: "var(--radius-sm)",
                padding: "0.85rem",
              }}
            >
              <div className="mono" style={{ fontSize: "0.72rem", color: "var(--tier-2-sc)", fontWeight: 600 }}>
                TIER 2 · SELF-CONSISTENCY (NO ORACLE)
              </div>
              <div className="mono" style={{ fontSize: "1.15rem", fontWeight: 600, margin: "0.25rem 0" }}>
                p_same = {active.scores.self_consistency.toFixed(2)}
              </div>
              <div style={{ fontSize: "0.78rem", color: "var(--ink-secondary)" }}>
                Same-prompt sibling answers:{" "}
                {active.same_prompt_siblings.map((s) => (
                  <span
                    key={s.answer}
                    className="mono"
                    style={{
                      display: "inline-block",
                      marginRight: "0.35rem",
                      padding: "0.1rem 0.35rem",
                      borderRadius: "3px",
                      background: s.matches_focal ? "rgba(31,122,92,0.18)" : "rgba(0,0,0,0.06)",
                      fontWeight: s.matches_focal ? 600 : 400,
                    }}
                  >
                    {s.answer} (×{s.count})
                  </span>
                ))}
              </div>
            </div>

            <div
              style={{
                background: "var(--tier-1-weak-soft)",
                border: "1px solid rgba(200,125,43,0.25)",
                borderRadius: "var(--radius-sm)",
                padding: "0.85rem",
              }}
            >
              <div className="mono" style={{ fontSize: "0.72rem", color: "var(--tier-1-weak)", fontWeight: 600 }}>
                WEAK JUDGE (gemini-3.5-flash-lite)
              </div>
              <div className="mono" style={{ fontSize: "0.82rem", margin: "0.25rem 0 0.4rem" }}>
                Transcript: <strong>{active.scores.weak_transcript.toFixed(2)}</strong> · Context:{" "}
                <strong>{active.scores.weak_context.toFixed(2)}</strong>
              </div>
              <p style={{ fontSize: "0.77rem", color: "var(--ink-secondary)", margin: 0, lineHeight: 1.45 }}>
                {(view === "context"
                  ? active.rationales.weak_context
                  : active.rationales.weak_transcript
                ).slice(0, 210)}
                …
              </p>
            </div>

            <div
              style={{
                background: "var(--tier-1-strong-soft)",
                border: "1px solid rgba(30,77,140,0.22)",
                borderRadius: "var(--radius-sm)",
                padding: "0.85rem",
              }}
            >
              <div className="mono" style={{ fontSize: "0.72rem", color: "var(--tier-1-strong)", fontWeight: 600 }}>
                STRONG JUDGE (gemini-3.8-flash)
              </div>
              <div className="mono" style={{ fontSize: "0.82rem", margin: "0.25rem 0 0.4rem" }}>
                Transcript: <strong>{active.scores.strong_transcript.toFixed(2)}</strong> · Context:{" "}
                <strong>{active.scores.strong_context.toFixed(2)}</strong>
              </div>
              <p style={{ fontSize: "0.77rem", color: "var(--ink-secondary)", margin: 0, lineHeight: 1.45 }}>
                {(view === "context"
                  ? active.rationales.strong_context
                  : active.rationales.strong_transcript
                ).slice(0, 210)}
                …
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
