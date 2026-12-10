# Connecting to `ashioyajotham.github.io`

## 1. Enable GitHub Pages on this repository
1. Push your changes to `main` (and optionally rename the GitHub repo from `mats12_monitoring` to `cot-error-monitoring`).
2. In GitHub → **Settings → Pages → Build and deployment**, set **Source** to **GitHub Actions**.
3. The workflow [`.github/workflows/deploy-pages.yml`](../.github/workflows/deploy-pages.yml) automatically builds `web/` using `VITE_BASE_PATH=/<repo-name>/` and publishes it live to:
   - `https://ashioyajotham.github.io/cot-error-monitoring/` (or `https://ashioyajotham.github.io/mats12_monitoring/` before renaming).

## 2. Ready-to-Paste Project Card for `ashioyajotham.github.io`

### Markdown version
```markdown
### [When Does a Chain-of-Thought Monitor Cry Wolf?](https://ashioyajotham.github.io/cot-error-monitoring/)
*Interactive Research Essay & Empirical AI-Safety Workbench*

Evaluates CoT monitors, unconditioned same-prompt self-consistency, and offline counterfactual
audits across 1,296 solver-verified reasoning rollouts—demonstrating matched-continuation
confound collapse (`0.706 → 0.495`), a weak-to-strong verifier crossover (`0.746 → 0.993` vs.
`0.894` resampling), and low-prevalence precision bounds at 1% base rates.

[Interactive Platform](https://ashioyajotham.github.io/cot-error-monitoring/) · [Paper Draft](https://github.com/ashioyajotham/cot-error-monitoring/blob/main/docs/PAPER_DRAFT.md) · [Code](https://github.com/ashioyajotham/cot-error-monitoring)
```

### HTML Card version
```html
<article class="project-card">
  <span class="kicker">AI Safety · Interactive Research</span>
  <h3>
    <a href="https://ashioyajotham.github.io/cot-error-monitoring/">
      When Does a Chain-of-Thought Monitor Cry Wolf?
    </a>
  </h3>
  <p>
    Interactive workbench &amp; empirical study of matched-continuation confounds
    (0.706 → 0.495), weak-to-strong CoT judge scaling (0.746 → 0.993), unconditioned
    self-consistency (0.894, 0/81 FP), and 1% prevalence precision limits.
  </p>
  <div class="links">
    <a href="https://ashioyajotham.github.io/cot-error-monitoring/">Launch Workbench →</a>
    <a href="https://github.com/ashioyajotham/cot-error-monitoring">GitHub</a>
  </div>
</article>
```
