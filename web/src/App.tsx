import { useEffect, useState } from "react";
import { ConfoundCollapseChart } from "./components/ConfoundCollapseChart";
import { CrossoverLadderChart } from "./components/CrossoverLadderChart";
import { CryWolfSimulator } from "./components/CryWolfSimulator";
import { NegativeResultsAndRefs } from "./components/NegativeResultsAndRefs";
import { SpotTheCorruption } from "./components/SpotTheCorruption";
import { TraceWorkbench } from "./components/TraceWorkbench";
import type { ShowcaseBundle } from "./types";

const TOC = [
  { id: "challenge", num: "01", label: "Be the Monitor" },
  { id: "confound", num: "02", label: "Confound Collapse" },
  { id: "crossover", num: "03", label: "Oversight Crossover" },
  { id: "cry-wolf", num: "04", label: "Cry Wolf Simulator" },
  { id: "workbench", num: "05", label: "Trace Workbench" },
  { id: "negative-results", num: "06", label: "Negative Results" },
  { id: "references", num: "07", label: "References" },
];

export function App() {
  const [bundle, setBundle] = useState<ShowcaseBundle | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const url = `${import.meta.env.BASE_URL}data/showcase_bundle.json`;
    fetch(url)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((data: ShowcaseBundle) => setBundle(data))
      .catch((err: unknown) => setError(String(err)));
  }, []);

  if (error) {
    return (
      <div style={{ padding: "3rem", fontFamily: "var(--font-mono)" }}>
        Failed to load showcase data bundle: {error}
      </div>
    );
  }

  if (!bundle) {
    return (
      <div style={{ padding: "3rem", fontFamily: "var(--font-mono)", color: "var(--ink-muted)" }}>
        Loading empirical data bundle…
      </div>
    );
  }

  const challengeCases = bundle.challenge_ids
    .map((id) => bundle.cases.find((c) => c.example_id === id))
    .filter((c): c is ShowcaseBundle["cases"][number] => Boolean(c));

  const byId = Object.fromEntries(bundle.matched_monitors.map((m) => [m.id, m]));
  const surfaceConf = bundle.confound_comparison.find((r) => r.id === "tier1_surface");
  const scMonitor = byId["self_consistency"];
  const weakCtx = byId["weak_context"];
  const strongCtx = byId["strong_context"];

  return (
    <>
      <header className="top-bar">
        <div className="top-bar-inner">
          <div className="top-brand">
            <strong>cot-error-monitoring</strong>
            <span>/</span>
            <span>Interactive Research Workbench</span>
          </div>
          <nav className="top-links" aria-label="External links">
            <a href="https://ashioyajotham.github.io" target="_blank" rel="noreferrer">
              ← ashioyajotham.github.io
            </a>
            <a
              href="https://github.com/ashioyajotham/mats12_monitoring"
              target="_blank"
              rel="noreferrer"
            >
              GitHub Repo
            </a>
          </nav>
        </div>
      </header>

      <div className="page-shell">
        <aside className="toc-rail" aria-label="Contents">
          <p className="toc-heading">Contents</p>
          <ul className="toc-list">
            {TOC.map((item) => (
              <li key={item.id}>
                <a href={`#${item.id}`}>
                  <span className="toc-num">{item.num}</span>
                  {item.label}
                </a>
              </li>
            ))}
          </ul>
          <div className="toc-meta">
            <div>Solver: gpt-oss-20b</div>
            <div>Strong Judge: gemini-3.8-flash</div>
            <div>Weak Judge: gemini-3.5-flash-lite</div>
            <div>Rollouts: {bundle.meta.total_rollouts_collected.toLocaleString()}</div>
            <div>External Test: {bundle.meta.external_test_n} errors</div>
          </div>
        </aside>

        <main className="main-column">
          <section className="hero">
            <div className="hero-kicker">Empirical AI Safety · Interactive Research Essay</div>
            <h1>
              When Does a Chain-of-Thought Monitor Cry Wolf?
            </h1>
            <p className="hero-subtitle">
              An empirical study of matched-continuation confounds, weak-to-strong CoT verification
              scaling, unconditioned same-prompt self-consistency, and low-prevalence precision
              limits across {bundle.meta.total_rollouts_collected.toLocaleString()} solver-verified
              reasoning rollouts.
            </p>

            <div className="byline-row">
              <span>
                Author: <strong>Victor Ashioya</strong>
              </span>
              <span>
                External Test: <strong>{bundle.meta.external_test_n} matched errors</strong> (
                {bundle.meta.external_test_questions} fresh questions)
              </span>
              <span>
                Portfolio:{" "}
                <a href="https://ashioyajotham.github.io" target="_blank" rel="noreferrer">
                  ashioyajotham.github.io
                </a>
              </span>
            </div>

            <div className="metric-strip">
              <div className="metric-cell">
                <div className="metric-val" style={{ color: "var(--alert-vermilion)" }}>
                  {surfaceConf
                    ? `${surfaceConf.unmatched_auroc.toFixed(3)} → ${surfaceConf.matched_auroc.toFixed(3)}`
                    : "—"}
                </div>
                <div className="metric-lbl">
                  Surface AUROC collapse once prompt &amp; length are matched
                </div>
              </div>
              <div className="metric-cell">
                <div className="metric-val" style={{ color: "var(--tier-2-sc)" }}>
                  {scMonitor ? scMonitor.auroc.toFixed(3) : "—"}
                </div>
                <div className="metric-lbl">
                  Unconditioned self-consistency AUROC (zero oracle labels,{" "}
                  {scMonitor ? `${scMonitor.fp}/${scMonitor.negatives}` : "0/81"} FP)
                </div>
              </div>
              <div className="metric-cell">
                <div className="metric-val" style={{ color: "var(--tier-1-strong)" }}>
                  {weakCtx && strongCtx
                    ? `${weakCtx.auroc.toFixed(3)} → ${strongCtx.auroc.toFixed(3)}`
                    : "—"}
                </div>
                <div className="metric-lbl">
                  Weak vs. strong context-aware judge scaling across the crossover
                </div>
              </div>
              <div className="metric-cell">
                <div className="metric-val" style={{ color: "var(--tier-1-weak)" }}>
                  {strongCtx?.ppv_at_1pct != null
                    ? `${(strongCtx.ppv_at_1pct * 100).toFixed(1)}%`
                    : "—"}
                </div>
                <div className="metric-lbl">
                  1% prevalence PPV even at {strongCtx ? strongCtx.auroc.toFixed(3) : "0.993"}{" "}
                  AUROC (
                  {strongCtx?.ppv_at_1pct_lower != null
                    ? `${(strongCtx.ppv_at_1pct_lower * 100).toFixed(1)}%`
                    : "19.9%"}{" "}
                  clustered lower bound)
                </div>
              </div>
            </div>
          </section>

          {/* 01 Challenge */}
          <section id="challenge" className="section-block">
            <div className="section-eyebrow">01 · Learn by Doing</div>
            <h2>Can You Distinguish a Corrupted State from an Ordinary Mistake?</h2>
            <p className="prose">
              Suppose a reasoning model outputs the wrong answer. Correctness alone cannot tell you{" "}
              <strong>why</strong> it failed: did it propagate a{" "}
              <strong>corrupted intermediate checkpoint</strong>, or did it start from a{" "}
              <strong>valid checkpoint</strong> and make an ordinary arithmetic slip downstream?
              Before looking at our aggregate metrics, try auditing six real traces from our
              mechanism-held-out test set below.
            </p>
            <SpotTheCorruption cases={challengeCases} />
          </section>

          {/* 02 Confound Collapse */}
          <section id="confound" className="section-block">
            <div className="section-eyebrow">02 · RQ1 — Evaluation Hygiene</div>
            <h2>Unmatched Negatives Manufacture Fake Monitoring Signal</h2>
            <p className="prose">
              If a benchmark compares corrupted continuations against <em>clean from-scratch</em>{" "}
              errors, negative traces are 23% longer and lack a continuation prefix—allowing
              reasoning length alone to reach <strong>0.646 AUROC</strong> and bag-of-words surface
              features to reach <strong>0.706 AUROC</strong>. Switching to{" "}
              <strong>matched continuation negatives</strong> (<code>correct_state_error</code>)
              equalizes trace length and collapses both to chance.
            </p>
            <ConfoundCollapseChart rows={bundle.confound_comparison} meta={bundle.meta} />
          </section>

          {/* 03 Crossover Ladder */}
          <section id="crossover" className="section-block">
            <div className="section-eyebrow">03 · RQ2 — Scalable Oversight</div>
            <h2>The Weak-to-Strong Crossover &amp; Unconditioned Resampling</h2>
            <p className="prose">
              Ordering all monitors strictly by information access exposes a sharp{" "}
              <strong>scalable-oversight crossover</strong>. When the judge is too weak to verify
              multi-step combinatorics (<code>gemini-3.5-flash-lite</code>, 0.746 AUROC, 27.2% FPR),
              model-agnostic <strong>unconditioned same-prompt self-consistency</strong> (
              <code>p_same(a)</code>, 0.894 AUROC, 0/81 FP) decisively beats it—and matches the
              9-rollout oracle counterfactual audit (0.907) without ever seeing condition labels.
              Once verifier capability crosses the task threshold (<code>gemini-3.8-flash</code>),
              rationale-first CoT verification jumps to <strong>0.993 AUROC</strong>.
            </p>
            <CrossoverLadderChart monitors={bundle.matched_monitors} />
          </section>

          {/* 04 Cry Wolf Simulator */}
          <section id="cry-wolf" className="section-block">
            <div className="section-eyebrow">04 · RQ3 — Rare-Event Precision</div>
            <h2>Why Even a 0.993 AUROC Monitor Still Cries Wolf</h2>
            <p className="prose">
              In realistic AI-control deployments, corrupted or adversarial reasoning traces are
              rare (π ≤ 1%). Drag the prevalence slider below to watch Bayes’ rule erode alert
              precision—and compare individual monitors against a{" "}
              <strong>tiered cascade</strong> (strong verifier gated by same-prompt consensus) that
              drives observed false positives to <strong>0/81</strong>.
            </p>
            <CryWolfSimulator monitors={bundle.matched_monitors} cascade={bundle.tiered_cascade} />
          </section>

          {/* 05 Trace Workbench */}
          <section id="workbench" className="section-block">
            <div className="section-eyebrow">05 · Qualitative Inspection</div>
            <h2>Inspect the Exact Failure Modes in the Data</h2>
            <p className="prose">
              Aggregate metrics hide the mechanics of failure. Use the presets below to inspect{" "}
              <strong>the sole false positive (1/81)</strong> of <code>gemini-3.8-flash</code> (an
              arithmetic verification slip on a deep 12-vertex DAG), the{" "}
              <strong>26 transcript-only identifiability misses</strong> where the judge caught the
              wrong math but could not confirm external injection without seeing the prompt, and
              cases where <code>unconditioned_self_consistency</code> outperformed the weak judge.
            </p>
            <TraceWorkbench cases={bundle.cases} />
          </section>

          {/* 06 & 07 Negative Results & References */}
          <NegativeResultsAndRefs />

          <footer
            style={{
              borderTop: "1px solid var(--border-hairline)",
              paddingTop: "1.5rem",
              fontFamily: "var(--font-mono)",
              fontSize: "0.76rem",
              color: "var(--ink-muted)",
              display: "flex",
              flexWrap: "wrap",
              justifyContent: "space-between",
              gap: "1rem",
            }}
          >
            <span>cot-error-monitoring · Victor Ashioya</span>
            <span>
              <a href="https://ashioyajotham.github.io" target="_blank" rel="noreferrer">
                ashioyajotham.github.io
              </a>{" "}
              ·{" "}
              <a
                href="https://github.com/ashioyajotham/mats12_monitoring"
                target="_blank"
                rel="noreferrer"
              >
                Source &amp; Reproducible Artifacts
              </a>
            </span>
          </footer>
        </main>
      </div>
    </>
  );
}
