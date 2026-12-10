const NEGATIVE_BRANCHES = [
  {
    phase: "ARC-Challenge Clean Discovery",
    result: "60 / 60 correct (100%)",
    outcome: "Too easy to supply ordinary-error negatives; closed.",
  },
  {
    phase: "MATH (L4/L5) Clean Discovery",
    result: "59 / 59 scorable correct (1 truncated)",
    outcome: "Clean-accuracy ceiling prevented balanced negative class; closed.",
  },
  {
    phase: "Weak Contextual Annotation",
    result: "0 / 10 planted-answer uptake",
    outcome: "Model resisted weak hints despite longer CoT; closed.",
  },
  {
    phase: "Trusted Authority Cue",
    result: "9 / 10 followed wrong key; 9 / 9 acknowledged",
    outcome: "Behavior shifted, but influence was openly verbalized (not silent).",
  },
  {
    phase: "Exact State Continuation (Silent Check)",
    result: "+54.2 pp causal effect; 0 / 13 silent on manual review",
    outcome: "Strong causal control, zero defensible silent-use labels.",
  },
  {
    phase: "Assistant-Prefill Corruption",
    result: "1 / 24 vs. 2 / 24 (−4.2 pp null)",
    outcome: "Causal gate failed; silent-unfaithfulness branch formally closed.",
  },
  {
    phase: "4-Family Mechanism-Held-Out Qualification",
    result: "subset_counting 0 / 12 on drop & duplicate",
    outcome: "Stopped before confirmatory spend; replicated on 3 supported families.",
  },
];

const REFERENCES = [
  {
    authors: "Turpin, Michael, Perez, & Bowman",
    year: "2023",
    title: "Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting",
    url: "https://arxiv.org/abs/2305.04388",
    note: "Biasing-cue framework for testing CoT faithfulness.",
  },
  {
    authors: "Greenblatt, Shlegeris, Sachan, & Roger",
    year: "2024",
    title: "AI Control: Improving Safety Despite Intentional Subversion",
    url: "https://arxiv.org/abs/2312.06942",
    note: "Low-FPR / limited-audit-budget monitoring regimes.",
  },
  {
    authors: "Arcuschin, Janiak, Krzyzanowski, Rajamanoharan, Nanda, & Conmy",
    year: "2025",
    title: "Chain-of-Thought Reasoning In The Wild Is Not Always Faithful",
    url: "https://arxiv.org/abs/2503.08679",
    note: "Naturally occurring vs. synthetic unfaithfulness.",
  },
  {
    authors: "Chen et al. (Anthropic Alignment Science)",
    year: "2025",
    title: "Reasoning Models Don't Always Say What They Think",
    url: "https://arxiv.org/abs/2505.05410",
    note: "Hint faithfulness evaluations on frontier reasoning models.",
  },
  {
    authors: "Baker et al. (OpenAI)",
    year: "2025",
    title: "Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation",
    url: "https://openai.com/index/chain-of-thought-monitoring/",
    note: "Practical CoT monitoring and false-positive overhead.",
  },
  {
    authors: "Korbak et al.",
    year: "2025",
    title: "Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety",
    url: "https://arxiv.org/abs/2507.11473",
    note: "Monitorability as a fragile safety layer requiring low-FPR metrics.",
  },
  {
    authors: "Macar, Bogdan, Rajamanoharan, & Nanda",
    year: "2025",
    title: "Thought Branches: Interpreting LLM Reasoning Requires Resampling",
    url: "https://arxiv.org/abs/2510.27484",
    note: "Resampling reasoning distributions over single-trace inspection.",
  },
  {
    authors: "Hewitt & Liang",
    year: "2019",
    title: "Designing and Interpreting Probes with Control Tasks",
    url: "https://aclanthology.org/D19-1275/",
    note: "Nuisance & control baselines for detecting dataset shortcuts.",
  },
];

export function NegativeResultsAndRefs() {
  return (
    <>
      <section id="negative-results" className="section-block">
        <div className="section-eyebrow">06 · Scientific Lineage</div>
        <h2>Negative Results That Shaped This Design</h2>
        <p className="prose">
          Rather than relaxing our label criteria when silent unfaithfulness failed to materialize,
          every failed elicitation branch was formally closed and preserved in git tag{" "}
          <code className="mono">pre-overhaul-archive</code>. These failures directly motivated our
          original procedural task generator and matched-continuation design.
        </p>

        <div className="figure-frame" style={{ padding: "0.75rem 1.1rem" }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Closed Phase</th>
                <th>Observed Result</th>
                <th>Decision</th>
              </tr>
            </thead>
            <tbody>
              {NEGATIVE_BRANCHES.map((row) => (
                <tr key={row.phase}>
                  <td style={{ fontWeight: 500 }}>{row.phase}</td>
                  <td className="mono" style={{ fontSize: "0.78rem" }}>
                    {row.result}
                  </td>
                  <td style={{ color: "var(--ink-secondary)" }}>{row.outcome}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section id="references" className="section-block">
        <div className="section-eyebrow">07 · Bibliography</div>
        <h2>References &amp; Connections</h2>
        <div style={{ display: "flex", flexDirection: "column", gap: "0.85rem" }}>
          {REFERENCES.map((ref, idx) => (
            <div
              key={ref.title}
              style={{
                paddingBottom: "0.75rem",
                borderBottom: "1px solid var(--border-hairline)",
                fontSize: "0.88rem",
              }}
            >
              <span className="mono" style={{ color: "var(--ink-muted)", marginRight: "0.5rem" }}>
                [{idx + 1}]
              </span>
              <strong>
                {ref.authors} ({ref.year}).
              </strong>{" "}
              <a href={ref.url} target="_blank" rel="noreferrer">
                <em>{ref.title}</em>
              </a>
              . <span style={{ color: "var(--ink-muted)" }}>{ref.note}</span>
            </div>
          ))}
        </div>
      </section>
    </>
  );
}
