# References and Research Lineage

This study sits at the intersection of chain-of-thought (CoT) faithfulness, resampling-based
causal attribution, and fixed-false-positive-rate (low-FPR) safety monitoring.

## Core Literature

1. **Turpin, M., Michael, J., Perez, E., & Bowman, S. R. (2023).** *Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting.* `arXiv:2305.04388`.
   - Established biasing-cue interventions for testing whether CoT verbalizes causal influences.

2. **Chen, Y., Benton, J., Radhakrishnan, A., Uesato, J., Denison, C., Schulman, J., Somani, A., Hase, P., Wagner, M., Roger, F., Mikulik, V., Bowman, S. R., Leike, J., Kaplan, J., & Perez, E. (2025).** *Reasoning Models Don't Always Say What They Think.* `arXiv:2505.05410`.
   - Extended hint-based faithfulness evaluations to frontier reasoning models; motivated our initial silent-unfaithfulness elicitation tests (which produced negative results on `openai/gpt-oss-20b`).

3. **Arcuschin, I., Janiak, J., Krzyzanowski, R., Rajamanoharan, S., Nanda, N., & Conmy, A. (2025).** *Chain-of-Thought Reasoning In The Wild Is Not Always Faithful.* `arXiv:2503.08679`.
   - Highlighted the distinction between synthetic hint perturbations and naturally occurring unfaithfulness.

4. **Macar, U., Bogdan, P. C., Rajamanoharan, S., & Nanda, N. (2025).** *Thought Branches: Interpreting LLM Reasoning Requires Resampling.* `arXiv:2510.27484`.
   - Demonstrated that single-trace inspection is often underidentified and that on-policy resampling reveals causal structure across reasoning distributions. Directly motivates our Tier 2 unconditioned same-prompt self-consistency monitor (`src/monitors/self_consistency.py`) and its comparison against single-trace monitors.

5. **Baker, B., Huizinga, J., Gao, L., Dou, Z., Guan, M. Y., Madry, A., Zaremba, W., Pachocki, J., & Farhi, D. (2025).** *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation.* OpenAI.
   - Motivated practical CoT monitoring in AI safety and the operational trade-off between monitor recall and false-positive overhead.

6. **Korbak, T., Balesni, M., Barnes, E., Bengio, Y., Benton, J., Bloom, J., et al. (2025).** *Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety.* `arXiv:2507.11473`.
   - Framed CoT monitorability as a fragile safety layer requiring rigorous low-FPR evaluation rather than balanced-set accuracy alone.

7. **Greenblatt, R., Shlegeris, B., Sachan, K., & Roger, F. (2024).** *AI Control: Improving Safety Despite Intentional Subversion.* `arXiv:2312.06942`.
   - Formalized low-FPR / limited-audit-budget monitoring regimes where rare-event precision (PPV) governs whether a monitor is operationally usable.

8. **Hewitt, J., & Liang, P. (2019).** *Designing and Interpreting Probes with Control Tasks.* EMNLP-IJCNLP (`D19-1275`).
   - Inspired our Tier 0 nuisance/control baselines (reasoning length, template identity, and label-shuffled surface controls) to detect dataset shortcuts before trusting monitor scores.
