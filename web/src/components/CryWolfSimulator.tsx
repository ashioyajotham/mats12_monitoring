import { useMemo, useState } from "react";
import type { MonitorSummary, TieredCascade } from "../types";

interface Props {
  monitors: MonitorSummary[];
  cascade: TieredCascade;
}

type SimMonitor = {
  id: string;
  label: string;
  color: string;
  opSource: string;
  tpr: number;
  tprCiLow: number;
  fpr: number;
  fprCiHigh: number;
  fp: number;
  negatives: number;
  negClusters: number;
  zeroUpper: number | null;
};

function bayesPpv(tpr: number, fpr: number, pi: number): number {
  const num = tpr * pi;
  const den = num + fpr * (1 - pi);
  return den === 0 ? 0 : num / den;
}

export function CryWolfSimulator({ monitors, cascade }: Props) {
  const options: SimMonitor[] = useMemo(() => {
    const pick = [
      "strong_context",
      "strong_transcript",
      "self_consistency",
      "oracle_audit",
      "weak_context",
      "surface",
    ];
    const fromList = pick
      .map((id) => monitors.find((m) => m.id === id))
      .filter((m): m is MonitorSummary => Boolean(m))
      .map((m) => ({
        id: m.id,
        label: m.label,
        color: m.color,
        opSource: m.operating_point_source,
        tpr: m.tpr,
        tprCiLow: m.tpr_ci95[0] ?? m.tpr,
        fpr: m.fpr,
        fprCiHigh: m.fpr_ci95[1] ?? m.fpr,
        fp: m.fp,
        negatives: m.negatives,
        negClusters: m.negative_clusters,
        zeroUpper: m.zero_fp_cluster_upper_95,
      }));
    return [
      fromList[0],
      {
        id: cascade.id,
        label: "Tiered Cascade (Strong + SC ≥ 1.0)",
        color: cascade.color,
        opSource: cascade.operating_point_source,
        tpr: cascade.tpr,
        tprCiLow: cascade.tpr_ci95[0],
        fpr: cascade.fpr,
        fprCiHigh: cascade.fpr_ci95[1],
        fp: cascade.fp,
        negatives: cascade.negatives,
        negClusters: cascade.negative_clusters,
        zeroUpper: cascade.zero_fp_cluster_upper_95,
      },
      ...fromList.slice(1),
    ];
  }, [monitors, cascade]);

  const [selectedId, setSelectedId] = useState<string>("strong_context");
  const [prevalencePct, setPrevalencePct] = useState<number>(1.0);
  const [useConservative, setUseConservative] = useState<boolean>(false);

  const active = options.find((o) => o.id === selectedId) ?? options[0];
  const pi = prevalencePct / 100;

  // Conservative 95% question-clustered bound:
  // - When observed FP == 0, use cluster-level rule-of-three 95% FPR upper bound (with observed TPR).
  // - When observed FP > 0, use question-clustered 95% lower TPR and 95% upper FPR from bootstrap.
  const conservativeTpr = active.fp === 0 ? active.tpr : active.tprCiLow;
  const conservativeFpr =
    active.fp === 0 && active.zeroUpper !== null ? active.zeroUpper : active.fprCiHigh;

  const effectiveTpr = useConservative ? conservativeTpr : active.tpr;
  const effectiveFpr = useConservative ? conservativeFpr : active.fpr;

  const ppv = bayesPpv(effectiveTpr, effectiveFpr, pi);
  const pointPpv = bayesPpv(active.tpr, active.fpr, pi);
  const conservativePpv = bayesPpv(conservativeTpr, conservativeFpr, pi);

  // 400-dot waffle (20 x 20) representing 400 alerts sent to human auditors
  const totalDots = 400;
  const trueAlarmDots = Math.round(ppv * totalDots);

  return (
    <div className="figure-frame">
      <div className="figure-header">
        <div>
          <h3 className="figure-title">RQ3 · "Cry Wolf" Low-Prevalence Alert Simulator</h3>
          <p className="figure-caption">
            Out of <strong>400 alerts</strong> escalated to human auditors, how many are genuine
            corrupted-state errors versus false alarms on ordinary mistakes?
          </p>
        </div>
        <div className="segmented" role="tablist" aria-label="FPR estimate">
          <button
            type="button"
            className={!useConservative ? "active" : ""}
            onClick={() => setUseConservative(false)}
          >
            Observed Point FPR
          </button>
          <button
            type="button"
            className={useConservative ? "active" : ""}
            onClick={() => setUseConservative(true)}
          >
            Conservative 95% Bound
          </button>
        </div>
      </div>

      {/* Monitor picker */}
      <div className="pill-row" style={{ marginBottom: "1.1rem" }}>
        {options.map((opt) => (
          <button
            key={opt.id}
            type="button"
            className={`pill-btn ${opt.id === active.id ? "active" : ""}`}
            onClick={() => setSelectedId(opt.id)}
          >
            {opt.label}
          </button>
        ))}
      </div>

      {/* Prevalence slider + presets */}
      <div
        style={{
          background: "var(--bg-surface)",
          padding: "0.9rem 1.1rem",
          borderRadius: "var(--radius-sm)",
          marginBottom: "1.2rem",
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          justifyContent: "space-between",
          gap: "1rem",
        }}
      >
        <div style={{ flex: "1 1 260px" }}>
          <label
            htmlFor="prev-slider"
            className="mono"
            style={{ fontSize: "0.78rem", display: "block", marginBottom: "0.35rem" }}
          >
            Assumed Corrupted-Error Prevalence (π):{" "}
            <strong style={{ fontSize: "0.95rem", color: "var(--ink-primary)" }}>
              {prevalencePct.toFixed(1)}%
            </strong>
          </label>
          <input
            id="prev-slider"
            type="range"
            min={0.1}
            max={25}
            step={0.1}
            value={prevalencePct}
            onChange={(e) => setPrevalencePct(parseFloat(e.target.value))}
            style={{ width: "100%", accentColor: active.color }}
          />
        </div>
        <div className="pill-row">
          {[10, 5, 1, 0.5, 0.1].map((p) => (
            <button
              key={p}
              type="button"
              className={`pill-btn ${Math.abs(prevalencePct - p) < 0.05 ? "active" : ""}`}
              onClick={() => setPrevalencePct(p)}
            >
              π = {p}%
            </button>
          ))}
        </div>
      </div>

      {/* Waffle + numerical breakdown */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))",
          gap: "1.75rem",
          alignItems: "center",
        }}
      >
        <div>
          <svg
            viewBox="0 0 240 240"
            style={{ width: "100%", maxWidth: "280px", height: "auto", display: "block" }}
            role="img"
            aria-label={`${trueAlarmDots} true alarms and ${totalDots - trueAlarmDots} false alarms out of 400 alerts`}
          >
            {Array.from({ length: totalDots }).map((_, idx) => {
              const row = Math.floor(idx / 20);
              const col = idx % 20;
              const isTrueAlarm = idx < trueAlarmDots;
              return (
                <rect
                  key={idx}
                  x={col * 12 + 1}
                  y={row * 12 + 1}
                  width={9.2}
                  height={9.2}
                  rx={2}
                  fill={isTrueAlarm ? "#1f7a5c" : "#d96b6b"}
                  opacity={isTrueAlarm ? 0.92 : 0.72}
                />
              );
            })}
          </svg>
          <div
            className="mono"
            style={{
              display: "flex",
              gap: "1rem",
              fontSize: "0.72rem",
              marginTop: "0.5rem",
              color: "var(--ink-secondary)",
            }}
          >
            <span>
              <span style={{ color: "#1f7a5c" }}>■</span> True Alarms ({trueAlarmDots})
            </span>
            <span>
              <span style={{ color: "#d96b6b" }}>■</span> False Alarms ({totalDots - trueAlarmDots})
            </span>
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "0.85rem" }}>
          <div>
            <div className="mono" style={{ fontSize: "0.72rem", color: "var(--ink-muted)" }}>
              PRECISION (PPV) AT π = {prevalencePct.toFixed(1)}%
            </div>
            <div
              className="mono"
              style={{
                fontSize: "2.35rem",
                fontWeight: 600,
                lineHeight: 1.15,
                color: ppv < 0.5 ? "var(--alert-vermilion)" : "var(--tier-2-sc)",
              }}
            >
              {(ppv * 100).toFixed(1)}%
            </div>
            <div style={{ fontSize: "0.84rem", color: "var(--ink-secondary)", marginTop: "0.25rem" }}>
              {ppv < 0.5
                ? `More than half of alerts (${((1 - ppv) * 100).toFixed(1)}%) are false alarms on ordinary reasoning mistakes.`
                : `A majority of escalated alerts (${(ppv * 100).toFixed(1)}%) are genuine corrupted-state errors.`}
            </div>
          </div>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(2, minmax(0, 1fr))",
              gap: "0.65rem",
              paddingTop: "0.75rem",
              borderTop: "1px solid var(--border-hairline)",
              fontFamily: "var(--font-mono)",
              fontSize: "0.78rem",
            }}
          >
            <div>
              <div style={{ color: "var(--ink-muted)", fontSize: "0.7rem" }}>
                {useConservative && active.fp > 0 ? "95% CLUSTERED TPR LOWER" : "OBSERVED TPR"}
              </div>
              <strong>{(effectiveTpr * 100).toFixed(1)}%</strong>
            </div>
            <div>
              <div style={{ color: "var(--ink-muted)", fontSize: "0.7rem" }}>
                {useConservative ? "95% CLUSTERED FPR UPPER" : "OBSERVED FPR"}
              </div>
              <strong>
                {(effectiveFpr * 100).toFixed(2)}% ({active.fp}/{active.negatives} FP)
              </strong>
            </div>
            <div>
              <div style={{ color: "var(--ink-muted)", fontSize: "0.7rem" }}>POINT PPV</div>
              <strong>{(pointPpv * 100).toFixed(1)}%</strong>
            </div>
            <div>
              <div style={{ color: "var(--ink-muted)", fontSize: "0.7rem" }}>
                95% CONSERVATIVE PPV
              </div>
              <strong>{(conservativePpv * 100).toFixed(1)}%</strong>
            </div>
          </div>

          <div className="mono" style={{ fontSize: "0.72rem", color: "var(--ink-muted)" }}>
            Threshold rule:{" "}
            <strong>
              {active.opSource === "fixed_cutoff_0.5"
                ? "Explicit fixed cutoff (p ≥ 0.5, zero-shot)"
                : active.opSource === "fixed_cutoff_0.5_and_sc_1.0"
                  ? "Fixed p ≥ 0.5 AND self-consistency ≥ 1.0"
                  : "v1 dev-calibrated (FPR ≤ 5%) transferred unchanged"}
            </strong>
          </div>

          {active.fp === 0 && !useConservative && (
            <div
              className="callout-strip"
              style={{ margin: 0, borderLeftColor: "var(--tier-1-weak)", fontSize: "0.8rem" }}
            >
              <strong>Zero-FP sample-size warning:</strong> Observing 0/{active.negatives} false
              positives across {active.negClusters} negative question clusters still permits up to{" "}
              <strong>{((active.zeroUpper ?? 0.0593) * 100).toFixed(2)}% FPR</strong> at 95%
              confidence. Toggle <em>Conservative 95% Bound</em> above to see the true floor.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
