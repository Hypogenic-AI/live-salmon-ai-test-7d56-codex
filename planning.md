# Live Salmon Test for AI Scientists - Planning

## Motivation & Novelty Assessment

### Why This Research Matters
AI scientist systems are increasingly used to generate hypotheses, implement experiments, and write papers, but current evaluations rarely test whether they can recover known ground-truth mechanisms. A "live salmon" setup with a controlled data-generating process (DGP) allows direct auditing of methodological correctness, not just benchmark score maximization. This matters for scientific reliability because false yet plausible narratives can propagate when systems are judged mainly on fluency.

### Gap in Existing Work
Based on `literature_review.md`, existing work emphasizes end-to-end automation and benchmark outcomes (AI-Scientist, AI-Researcher, BAISBench) but underuses controlled causal testbeds with known DGPs and explicit checks for analysis/paper-writing faithfulness. Prior audits identify leakage and metric misuse, but few studies test whether collective AI-written papers improve truth recovery over independent analyses.

### Our Novel Contribution
We test a controlled "Live Salmon" protocol combining: (1) known synthetic DGP recovery, (2) real benchmark sanity checks, and (3) paper-level synthesis quality. We evaluate whether a collective workflow (multiple AI scientists + meta-synthesis) improves insight quality versus single-agent analysis.

### Experiment Justification
- Experiment 1: DGP Recovery Benchmark. Needed to directly test whether AI analysis recovers true generative structure and accurate predictions.
- Experiment 2: Reasoning Sanity Baselines (GSM8K/ARC). Needed to decouple general reasoning skill from DGP-specific scientific inference.
- Experiment 3: Collective Paper Synthesis Audit. Needed to test the central claim that multiple AI-written analyses collectively provide better insights.

## Research Question
Does providing AI scientists with data from known generating mechanisms reveal strengths/limitations of their methods, and does collective analysis (including paper writing) improve true insight extraction versus single-agent analysis?

## Background and Motivation
Current autonomous science systems are evaluated mostly via task success and reviewer scores, leaving uncertainty about causal faithfulness and methodological soundness. A controlled DGP framework enables falsifiable checks: we know the ground truth, so we can quantify recovered mechanisms, predictive validity, and error modes. Adding a paper-writing stage tests if insights survive narrative compression.

## Hypothesis Decomposition
- H1: Single-agent AI scientist analyses achieve moderate predictive performance but incomplete DGP recovery.
- H2: Collective analysis (multiple independent scientists + synthesis) improves DGP term recovery and reduces major methodological errors.
- H3: Paper-writing introduces additional distortion, but collective synthesis papers retain more true insights than single papers.
- H4: Reasoning benchmark performance (GSM8K/ARC) is only partially predictive of DGP recovery quality.

Independent variables:
- Analysis mode: single-agent vs collective.
- Prompt protocol: baseline concise vs audit-structured.
- Task family: synthetic DGP tasks vs GSM8K vs ARC-Challenge.

Dependent variables:
- DGP recovery score (term-level precision/recall/F1).
- Predictive quality on holdout data (R2, MAE for regression; accuracy for classification-like tasks).
- Methodological error flags (leakage claims, unsupported causal claims, metric misuse).
- Paper insight coverage score (fraction of key true mechanisms represented).

## Proposed Methodology

### Approach
Use real LLM API calls (OpenAI `gpt-4.1`) to simulate AI scientists performing analysis and paper writing on datasets with known truth and benchmark tasks. Compare single-agent outputs against a collective workflow that aggregates multiple independent analyses before synthesis.

### Experimental Steps
1. Prepare environment and logging (seeded, versioned, GPU documented) to ensure reproducibility.
2. Generate synthetic "live salmon" datasets with known DGPs (linear interactions, nonlinear threshold, spurious confounders).
3. Run single-agent analyses on each DGP task: infer mechanism, provide equation, predict holdout summary, and write short paper abstract+findings.
4. Run collective analyses: 3 independent AI scientists per task; then one synthesizer agent merges findings into a consensus mechanism and paper summary.
5. Evaluate DGP recovery by matching inferred terms against true terms and checking predicted holdout values versus true holdout labels.
6. Run benchmark sanity checks on sampled GSM8K and ARC items using same agent settings.
7. Compute statistics, effect sizes, confidence intervals, and error taxonomy.
8. Produce plots/tables and final report with limitations.

### Baselines
- Baseline A: Single-agent concise prompt.
- Baseline B: Single-agent audit-structured prompt (forced assumptions/checks).
- Proposed: Collective (3 analysts + 1 synthesizer) with audit-structured prompts.

### Evaluation Metrics
- DGP term recovery: precision, recall, F1 against known true term set.
- Predictive quality: holdout MAE and R2 (regression-style generated targets).
- Narrative faithfulness: insight coverage score and contradiction count between analysis text and truth.
- Benchmark sanity: accuracy on GSM8K and ARC subsets.
- Reliability: variance across seeds/runs and reproducibility delta between reruns.

### Statistical Analysis Plan
- Significance level: alpha = 0.05.
- For paired comparisons (same tasks, different methods): Wilcoxon signed-rank test and paired t-test as sensitivity check.
- Effect sizes: Cohen's d for paired differences and Cliff's delta for nonparametric robustness.
- 95% bootstrap confidence intervals for main metrics.
- Benjamini-Hochberg correction for multiple metric comparisons.

## Expected Outcomes
- Support for H1/H2/H3 would appear as: collective > single on DGP-F1 and insight coverage, with smaller unsupported-claim rates.
- Partial support for H4 would appear as weak-to-moderate correlation between benchmark accuracy and DGP recovery.
- Refutation would occur if collective synthesis does not improve or harms truth recovery.

## Timeline and Milestones
- M1 (Planning complete): define tasks/metrics and preregister analysis in this file.
- M2 (Setup): validate environment, dependencies, GPU, dataset loading.
- M3 (Implementation): scripts for generation, API calls, evaluation, and plotting.
- M4 (Experiments): run single/collective pipelines + benchmark subsets.
- M5 (Analysis): statistical tests, error analysis, robustness rerun.
- M6 (Documentation): REPORT.md, README.md, validation checklist.

## Potential Challenges
- API variance and occasional formatting failures in structured outputs.
  - Mitigation: strict JSON schema prompts + retry parser.
- Cost/time from multiple agent runs.
  - Mitigation: controlled sample sizes and cached responses.
- Mapping free-text inferred equations to canonical term sets.
  - Mitigation: controlled answer format requiring explicit term list.

## Success Criteria
- End-to-end pipeline runs reproducibly with saved artifacts in `results/`.
- At least one statistically supported comparison between single and collective modes.
- Completed report includes real metrics, plots, error analysis, and limitations.
