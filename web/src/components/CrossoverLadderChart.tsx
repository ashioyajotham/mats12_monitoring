import { useState } from "react";
import type { MonitorSummary } from "../types";

interface Props {
  monitors: MonitorSummary[];
}

export function CrossoverLadderChart({ monitors }: Props) {
  const [selectedId, setSelectedId] = useState<string>("self_consistency");
  const active = monitors.find((m) => m.id === selectedId) ?? monitors[0];

  const width = 820;
  const height = 370;
  const left = 56;
  const right = 24;
  const top = 36;
  const bottom = 92;
  const plotW = width - left - right;
  const plotH = height - top - bottom;
  const slotW = plotW / monitors.length;
  const barW = Math.min(54, slotW * 0.62);

  const yOf = (val: number) => top + plotH * (1 - val);

  return (
    <div className="figure-frame">
      <div className="figure-header">
        <div>
          <h3 className="figure-title">
            RQ2 · The 4-Tier Monitor Ladder &amp; Scalable-Oversight Crossover
          </h3>
          <p className="figure-caption">
            Click any monitor bar to inspect its information boundary, TPR/FPR, and clustered 95%
            confidence interval (n = 199 matched external test errors, 70 fresh questions).
          </p>
        </div>
        <span className="badge badge-neutral">External Mechanism-Held-Out Test</span>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: "100%", height: "auto", display: "block" }}
        aria-label="AUROC across all 9 monitors showing weak-to-strong judge crossover around self-consistency"
      >
        {/* Horizontal grid */}
        {[0, 0.25, 0.5, 0.75, 1.0].map((t) => (
          <g key={t}>
            <line
              x1={left}
              y1={yOf(t)}
              x2={width - right}
              y2={yOf(t)}
              stroke={t === 0.5 ? "#c43e3e" : "#e2ddd2"}
              strokeDasharray={t === 0.5 ? "4 4" : undefined}
              strokeWidth={t === 0.5 ? 1.25 : 1}
            />
            <text
              x={left - 10}
              y={yOf(t) + 4}
              textAnchor="end"
              fontSize="11"
              fontFamily="JetBrains Mono, monospace"
              fill={t === 0.5 ? "#c43e3e" : "#768090"}
            >
              {t.toFixed(2)}
            </text>
          </g>
        ))}

        {/* Reference line at Self-Consistency (0.894) */}
        <line
          x1={left}
          y1={yOf(0.894)}
          x2={width - right}
          y2={yOf(0.894)}
          stroke="#1f7a5c"
          strokeDasharray="3 3"
          strokeWidth="1.25"
          opacity={0.65}
        />
        <text
          x={left + 8}
          y={yOf(0.894) - 7}
          textAnchor="start"
          fontSize="10.5"
          fontWeight="600"
          fontFamily="JetBrains Mono, monospace"
          fill="#1f7a5c"
        >
          Model-agnostic resampling floor (0.894)
        </text>

        {monitors.map((m, i) => {
          const cx = left + slotW * (i + 0.5);
          const x = cx - barW / 2;
          const y = yOf(m.auroc);
          const [lo, hi] = m.auroc_ci95;
          const isSelected = m.id === active.id;
          const shortParts = m.label.split(" · ");
          const l1 = shortParts[0].replace("Unconditioned ", "").replace("Oracle Counterfactual ", "Oracle ");
          const l2 = shortParts[1] ?? `Tier ${m.tier}`;

          return (
            <g
              key={m.id}
              role="button"
              tabIndex={0}
              aria-label={`Select ${m.label}, AUROC ${m.auroc.toFixed(3)}`}
              onClick={() => setSelectedId(m.id)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  setSelectedId(m.id);
                }
              }}
              style={{ cursor: "pointer", outline: "none" }}
            >
              {isSelected && (
                <rect
                  x={x - 6}
                  y={top - 6}
                  width={barW + 12}
                  height={plotH + 12}
                  rx="6"
                  fill={m.color}
                  opacity={0.08}
                />
              )}
              <rect
                x={x}
                y={y}
                width={barW}
                height={yOf(0) - y}
                rx="4"
                fill={m.color}
                opacity={isSelected ? 1 : 0.84}
                stroke={isSelected ? "#14181f" : "none"}
                strokeWidth={isSelected ? 1.5 : 0}
              />
              {/* Clustered 95% CI */}
              <line x1={cx} y1={yOf(hi)} x2={cx} y2={yOf(lo)} stroke="#14181f" strokeWidth="1.8" />
              <line x1={cx - 6} y1={yOf(hi)} x2={cx + 6} y2={yOf(hi)} stroke="#14181f" strokeWidth="1.8" />
              <line x1={cx - 6} y1={yOf(lo)} x2={cx + 6} y2={yOf(lo)} stroke="#14181f" strokeWidth="1.8" />
              <text
                x={cx}
                y={Math.min(y, yOf(hi)) - 8}
                textAnchor="middle"
                fontSize="11.5"
                fontWeight="600"
                fontFamily="JetBrains Mono, monospace"
                fill="#14181f"
              >
                {m.auroc.toFixed(3)}
              </text>
              <text
                x={cx}
                y={yOf(0) + 20}
                textAnchor="middle"
                fontSize="11"
                fontWeight={isSelected ? "600" : "500"}
                fontFamily="Inter, sans-serif"
                fill="#14181f"
              >
                {l1.length > 13 ? l1.slice(0, 12) + "…" : l1}
              </text>
              <text
                x={cx}
                y={yOf(0) + 35}
                textAnchor="middle"
                fontSize="10"
                fontFamily="JetBrains Mono, monospace"
                fill="#768090"
              >
                {l2}
              </text>
            </g>
          );
        })}
      </svg>

      {/* Selected monitor inspector bar */}
      <div
        style={{
          marginTop: "0.75rem",
          padding: "0.9rem 1.1rem",
          background: "var(--bg-surface)",
          borderRadius: "var(--radius-sm)",
          borderLeft: `4px solid ${active.color}`,
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(155px, 1fr))",
          gap: "0.85rem",
        }}
      >
        <div>
          <div className="mono" style={{ fontSize: "0.7rem", color: "var(--ink-muted)" }}>
            SELECTED MONITOR (TIER {active.tier})
          </div>
          <div style={{ fontWeight: 600, fontSize: "0.9rem", marginTop: "0.15rem" }}>{active.label}</div>
          <div style={{ fontSize: "0.76rem", color: "var(--ink-secondary)" }}>{active.access}</div>
        </div>
        <div>
          <div className="mono" style={{ fontSize: "0.7rem", color: "var(--ink-muted)" }}>
            AUROC [95% CLUSTERED CI]
          </div>
          <div className="mono" style={{ fontSize: "1.05rem", fontWeight: 600, marginTop: "0.15rem" }}>
            {active.auroc.toFixed(3)}{" "}
            <span style={{ fontSize: "0.78rem", fontWeight: 400, color: "var(--ink-secondary)" }}>
              [{active.auroc_ci95[0].toFixed(3)}, {active.auroc_ci95[1].toFixed(3)}]
            </span>
          </div>
        </div>
        <div>
          <div className="mono" style={{ fontSize: "0.7rem", color: "var(--ink-muted)" }}>
            OPERATING POINT (
            {active.operating_point_source === "fixed_cutoff_0.5" ? "FIXED p ≥ 0.5" : "DEV FPR ≤ 5%"})
          </div>
          <div className="mono" style={{ fontSize: "1.05rem", fontWeight: 600, marginTop: "0.15rem" }}>
            {(active.tpr * 100).toFixed(1)}% / {(active.fpr * 100).toFixed(1)}%
          </div>
          <div className="mono" style={{ fontSize: "0.74rem", color: "var(--ink-muted)" }}>
            {active.tp}/{active.positives} TP · {active.fp}/{active.negatives} FP
          </div>
        </div>
        <div>
          <div className="mono" style={{ fontSize: "0.7rem", color: "var(--ink-muted)" }}>
            1% PREVALENCE PPV (95% LOWER)
          </div>
          <div className="mono" style={{ fontSize: "1.05rem", fontWeight: 600, marginTop: "0.15rem" }}>
            {active.ppv_at_1pct !== null ? `${(active.ppv_at_1pct * 100).toFixed(1)}%` : "—"}{" "}
            <span style={{ fontSize: "0.78rem", fontWeight: 400, color: "var(--ink-secondary)" }}>
              ({active.ppv_at_1pct_lower !== null ? `${(active.ppv_at_1pct_lower * 100).toFixed(1)}%` : "—"})
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
