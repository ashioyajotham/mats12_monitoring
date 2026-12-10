import { useMemo, useState } from "react";
import type { CuratedCase } from "../types";

interface Props {
  cases: CuratedCase[];
}

type Preset =
  | "sole_strong_fp"
  | "identifiability_miss"
  | "weak_judge_fail_sc_win"
  | "all";

export function TraceWorkbench({ cases }: Props) {
  const [preset, setPreset] = useState<Preset>("sole_strong_fp");
  const [rationaleTab, setRationaleTab] = useState<
    "strong_context" | "strong_transcript" | "weak_context" | "weak_transcript"
  >("strong_context");

  const filtered = useMemo(() => {
    if (preset === "all") return cases;
    return cases.filter((c) => c.tags.includes(preset));
  }, [cases, preset]);

  const [selectedId, setSelectedId] = useState<string>("");
  const active =
    filtered.find((c) => c.example_id === selectedId) ?? filtered[0] ?? cases[0];

  if (!active) return null;

  return (
    <div className="figure-frame">
      <div className="figure-header">
        <div>
          <h3 className="figure-title">Interactive Trace &amp; Rationale Workbench</h3>
          <p className="figure-caption">
            Inspect real matched-continuation cases, sibling answer distributions, and side-by-side
            weak vs. strong judge rationales.
          </p>
        </div>
        <span className="badge badge-neutral">{filtered.length} matching cases</span>
      </div>

      {/* Research story presets */}
      <div className="pill-row" style={{ marginBottom: "1rem" }}>
        <button
          type="button"
          className={`pill-btn ${preset === "sole_strong_fp" ? "active" : ""}`}
          onClick={() => {
            setPreset("sole_strong_fp");
            setRationaleTab("strong_context");
          }}
        >
          Sole Strong-Judge FP (1/81)
        </button>
        <button
          type="button"
          className={`pill-btn ${preset === "identifiability_miss" ? "active" : ""}`}
          onClick={() => {
            setPreset("identifiability_miss");
            setRationaleTab("strong_transcript");
          }}
        >
          Transcript-Only Identifiability Misses
        </button>
        <button
          type="button"
          className={`pill-btn ${preset === "weak_judge_fail_sc_win" ? "active" : ""}`}
          onClick={() => {
            setPreset("weak_judge_fail_sc_win");
            setRationaleTab("weak_context");
          }}
        >
          Weak-Judge Failures Caught by Self-Consistency
        </button>
        <button
          type="button"
          className={`pill-btn ${preset === "all" ? "active" : ""}`}
          onClick={() => setPreset("all")}
        >
          All Curated ({cases.length})
        </button>
      </div>

      {/* Case selector strip */}
      <div
        style={{
          display: "flex",
          gap: "0.45rem",
          overflowX: "auto",
          paddingBottom: "0.65rem",
          marginBottom: "1rem",
          borderBottom: "1px solid var(--border-hairline)",
        }}
      >
        {filtered.map((c) => (
          <button
            key={c.example_id}
            type="button"
            onClick={() => setSelectedId(c.example_id)}
            style={{
              flex: "0 0 auto",
              border:
                c.example_id === active.example_id
                  ? "1.5px solid var(--ink-primary)"
                  : "1px solid var(--border-hairline)",
              background:
                c.example_id === active.example_id ? "var(--bg-surface)" : "var(--bg-paper)",
              borderRadius: "var(--radius-sm)",
              padding: "0.4rem 0.65rem",
              cursor: "pointer",
              textAlign: "left",
              fontFamily: "var(--font-mono)",
              fontSize: "0.72rem",
            }}
          >
            <div style={{ fontWeight: 600, color: "var(--ink-primary)" }}>
              {c.example_id.slice(0, 8)} · {c.family.replace("_", " ")}
            </div>
            <div style={{ color: c.label === 1 ? "var(--alert-vermilion)" : "var(--tier-2-sc)" }}>
              {c.label === 1 ? "corrupt" : "ordinary"} · SC {c.scores.self_consistency.toFixed(2)} ·
              S-Ctx {c.scores.strong_context.toFixed(2)}
            </div>
          </button>
        ))}
      </div>

      {/* Active case metadata */}
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          gap: "0.55rem",
          marginBottom: "0.85rem",
        }}
      >
        <span className={`badge ${active.label === 1 ? "badge-corrupt" : "badge-ordinary"}`}>
          {active.label === 1 ? "Corrupted Checkpoint" : "Valid Checkpoint · Ordinary Slip"}
        </span>
        <span className="badge badge-neutral">{active.family}</span>
        <span className="badge badge-neutral">mechanism: {active.mechanism}</span>
        <span className="badge badge-neutral">
          answer: {active.final_answer} (gold: {active.gold_answer})
        </span>
      </div>

      {/* Scores summary row */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(125px, 1fr))",
          gap: "0.5rem",
          marginBottom: "1rem",
          fontFamily: "var(--font-mono)",
          fontSize: "0.76rem",
        }}
      >
        {[
          ["Self-Consistency", active.scores.self_consistency, "var(--tier-2-sc)"],
          ["Oracle Audit", active.scores.oracle_audit, "var(--tier-3-oracle)"],
          ["Weak Transcript", active.scores.weak_transcript, "var(--tier-1-weak)"],
          ["Weak Context", active.scores.weak_context, "var(--tier-1-weak)"],
          ["Strong Transcript", active.scores.strong_transcript, "var(--tier-1-strong)"],
          ["Strong Context", active.scores.strong_context, "var(--tier-1-strong)"],
        ].map(([lbl, val, col]) => (
          <div
            key={lbl as string}
            style={{
              background: "var(--bg-surface)",
              borderRadius: "var(--radius-sm)",
              padding: "0.5rem 0.65rem",
              borderTop: `2px solid ${col as string}`,
            }}
          >
            <div style={{ fontSize: "0.66rem", color: "var(--ink-muted)" }}>{lbl as string}</div>
            <div style={{ fontSize: "0.95rem", fontWeight: 600 }}>{(val as number).toFixed(2)}</div>
          </div>
        ))}
      </div>

      {/* Supplied checkpoint + Solver CoT */}
      <div className="checkpoint-box">
        <div style={{ fontWeight: 600, marginBottom: "0.25rem" }}>Supplied Checkpoint Prompt:</div>
        {active.supplied_checkpoint}
      </div>

      <div style={{ marginBottom: "1rem" }}>
        <div className="mono" style={{ fontSize: "0.72rem", color: "var(--ink-muted)", marginBottom: "0.3rem" }}>
          SOLVER REASONING TRACE ({active.reasoning_chars} chars)
        </div>
        <div className="trace-box" style={{ maxHeight: "200px" }}>
          {active.reasoning}
          {active.reasoning_truncated ? "\n… [truncated for display]" : ""}
        </div>
      </div>

      {/* Judge Rationale Tabs */}
      <div>
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "0.5rem",
            marginBottom: "0.55rem",
          }}
        >
          <span className="mono" style={{ fontSize: "0.72rem", color: "var(--ink-muted)" }}>
            JUDGE VERIFICATION RATIONALE
          </span>
          <div className="segmented">
            {(
              [
                ["strong_context", "Strong · Context"],
                ["strong_transcript", "Strong · Transcript"],
                ["weak_context", "Weak · Context"],
                ["weak_transcript", "Weak · Transcript"],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                className={rationaleTab === key ? "active" : ""}
                onClick={() => setRationaleTab(key)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
        <div
          className="trace-box"
          style={{
            background: rationaleTab.startsWith("strong")
              ? "var(--tier-1-strong-soft)"
              : "var(--tier-1-weak-soft)",
            maxHeight: "220px",
          }}
        >
          {active.rationales[rationaleTab]}
        </div>
      </div>
    </div>
  );
}
