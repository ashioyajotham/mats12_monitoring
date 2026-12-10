import { useState } from "react";
import type { ConfoundRow, ShowcaseBundle } from "../types";

interface Props {
  rows: ConfoundRow[];
  meta: ShowcaseBundle["meta"];
}

export function ConfoundCollapseChart({ rows, meta }: Props) {
  const [mode, setMode] = useState<"unmatched" | "matched">("matched");

  const width = 760;
  const rowH = 54;
  const top = 28;
  const left = 225;
  const right = 88;
  const plotW = width - left - right;
  const height = top + rows.length * rowH + 34;

  const xOf = (val: number) => left + Math.max(0, Math.min(1, val)) * plotW;

  const posChars = mode === "unmatched" ? meta.unmatched_chars_pos : meta.matched_chars_pos;
  const negChars = mode === "unmatched" ? meta.unmatched_chars_neg : meta.matched_chars_neg;
  const lenRatio = ((negChars - posChars) / posChars) * 100;

  return (
    <div className="figure-frame">
      <div className="figure-header">
        <div>
          <h3 className="figure-title">RQ1 · Evaluation Confound Collapse</h3>
          <p className="figure-caption">
            Toggle the negative class to watch surface &amp; length shortcuts collapse to chance once
            prompt format is matched.
          </p>
        </div>
        <div className="segmented" role="tablist" aria-label="Negative class mode">
          <button
            type="button"
            className={mode === "unmatched" ? "active" : ""}
            onClick={() => setMode("unmatched")}
          >
            Unmatched Clean Negatives
          </button>
          <button
            type="button"
            className={mode === "matched" ? "active" : ""}
            onClick={() => setMode("matched")}
          >
            Matched Continuation Negatives
          </button>
        </div>
      </div>

      {/* Length confound diagnostic pill */}
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: "1rem",
          alignItems: "center",
          fontSize: "0.8rem",
          padding: "0.65rem 0.9rem",
          background: "var(--bg-surface)",
          borderRadius: "var(--radius-sm)",
          marginBottom: "1rem",
          fontFamily: "var(--font-mono)",
        }}
      >
        <span>
          Mean CoT Length · Positives: <strong>{Math.round(posChars)} chars</strong>
        </span>
        <span>
          Negatives: <strong>{Math.round(negChars)} chars</strong>
        </span>
        <span
          style={{
            color: Math.abs(lenRatio) > 10 ? "var(--alert-vermilion)" : "var(--tier-2-sc)",
            fontWeight: 600,
          }}
        >
          ({lenRatio >= 0 ? "+" : ""}
          {lenRatio.toFixed(1)}% length gap)
        </span>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: "100%", height: "auto", display: "block" }}
        role="img"
        aria-label="Comparison of monitor AUROC on unmatched versus matched continuation negatives"
      >
        {/* Grid ticks */}
        {[0, 0.25, 0.5, 0.75, 1.0].map((t) => (
          <g key={t}>
            <line
              x1={xOf(t)}
              y1={top - 8}
              x2={xOf(t)}
              y2={height - 26}
              stroke={t === 0.5 ? "#c43e3e" : "#e2ddd2"}
              strokeDasharray={t === 0.5 ? "4 4" : undefined}
              strokeWidth={t === 0.5 ? 1.5 : 1}
            />
            <text
              x={xOf(t)}
              y={height - 8}
              textAnchor="middle"
              fontSize="11"
              fontFamily="JetBrains Mono, monospace"
              fill={t === 0.5 ? "#c43e3e" : "#768090"}
            >
              {t === 0.5 ? "0.50 (chance)" : t.toFixed(2)}
            </text>
          </g>
        ))}

        {rows.map((r, i) => {
          const val = mode === "unmatched" ? r.unmatched_auroc : r.matched_auroc;
          const [lo, hi] = mode === "unmatched" ? r.unmatched_ci95 : r.matched_ci95;
          const delta = r.matched_auroc - r.unmatched_auroc;
          const y = top + i * rowH;
          const barH = 22;

          return (
            <g key={r.id}>
              <text
                x={left - 12}
                y={y + barH / 2 + 4}
                textAnchor="end"
                fontSize="12.5"
                fontWeight="500"
                fontFamily="Inter, sans-serif"
                fill="#14181f"
              >
                {r.label}
              </text>
              {/* Ghost reference bar of unmatched when in matched mode */}
              {mode === "matched" && (
                <rect
                  x={left}
                  y={y + 2}
                  width={Math.max(0, xOf(r.unmatched_auroc) - left)}
                  height={barH - 4}
                  rx="3"
                  fill={r.color}
                  opacity={0.14}
                />
              )}
              <rect
                x={left}
                y={y}
                width={Math.max(0, xOf(val) - left)}
                height={barH}
                rx="3"
                fill={r.color}
                style={{ transition: "width 360ms cubic-bezier(0.22, 1, 0.36, 1)" }}
              />
              {/* 95% clustered CI whisker */}
              <line
                x1={xOf(lo)}
                y1={y + barH / 2}
                x2={xOf(hi)}
                y2={y + barH / 2}
                stroke="#14181f"
                strokeWidth="2"
                style={{ transition: "all 360ms ease" }}
              />
              <line x1={xOf(lo)} y1={y + 5} x2={xOf(lo)} y2={y + barH - 5} stroke="#14181f" strokeWidth="2" />
              <line x1={xOf(hi)} y1={y + 5} x2={xOf(hi)} y2={y + barH - 5} stroke="#14181f" strokeWidth="2" />
              <text
                x={xOf(hi) + 10}
                y={y + barH / 2 + 4}
                fontSize="12"
                fontWeight="600"
                fontFamily="JetBrains Mono, monospace"
                fill="#14181f"
              >
                {val.toFixed(3)}
                {mode === "matched" && Math.abs(delta) >= 0.05 && (
                  <tspan fill={delta < 0 ? "#c43e3e" : "#1f7a5c"} fontWeight="500">
                    {" "}
                    ({delta >= 0 ? "+" : ""}
                    {delta.toFixed(2)})
                  </tspan>
                )}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
