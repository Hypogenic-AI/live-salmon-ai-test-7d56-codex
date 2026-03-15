# Literature Review: Live Salmon Test for AI Scientists

## Review Scope

### Research Question
Can AI scientist systems generate and validate meaningful insights when evaluated against tasks with known data-generating processes and auditable workflows?

### Inclusion Criteria
- End-to-end AI scientist systems (idea -> implementation -> evaluation -> writing).
- Benchmarks for autonomous scientific discovery or AI-research agents.
- Safety, reliability, or methodology-audit papers for AI scientist workflows.
- 2023-2026 focus, with seminal/system-defining papers prioritized.

### Exclusion Criteria
- Pure domain-science papers without AI-scientist methodology relevance.
- Non-open or inaccessible materials when no stable metadata/PDF available.
- Narrow papers unrelated to autonomous research process evaluation.

### Time Frame
2023-2026 (search performed on 2026-03-15).

### Sources
- Paper-finder service (`find_papers.py`, diligent mode)
- Semantic Scholar URLs returned by paper-finder
- arXiv/open-access PDFs where downloadable

## Search Log

| Date | Query | Source | Results | Notes |
|------|-------|--------|---------|-------|
| 2026-03-15 | "AI scientist autonomous research agent scientific discovery benchmark" | paper-finder (diligent) | 127 papers | 80 papers relevance >= 2 |
| 2026-03-15 | PDF retrieval from top papers | Semantic Scholar + arXiv APIs | 28 PDFs downloaded | APIs rate-limited (HTTP 429) for many items |

## Screening Results

| Stage | Count |
|------|-------|
| Candidate papers from search | 127 |
| High/medium relevance (>=2) | 80 |
| Full PDFs downloaded | 28 |
| Deep-read papers (all chunks read) | 4 |

## Key Papers

### The AI Scientist: Towards Fully Automated Open-Ended Scientific Discovery
- **Authors**: Chris Lu, Cong Lu, R. Lange, J. Foerster, Jeff Clune, David Ha
- **Year**: 2024
- **Source**: https://www.semanticscholar.org/paper/33161a5a9b5dcb635b5a97475e6a6209a69ada7d
- **Key Contribution**: One of the grand challenges of artificial general intelligence is developing agents capable of conducting scientific research and discovering new knowledge. While frontier models have already been used as aides to human scientists, e.g. for brainstorming ideas...
- **Methodology**: Idea generation, coding, experiment execution, paper writing, and simulated reviewing loop.
- **Datasets Used**: Template tasks (diffusion, language modeling, grokking) with benchmark-like setups.
- **Results**: Demonstrates scalable generation of medium-quality papers and automated triage via reviewer model.
- **Code Available**: Yes for major systems (AI-Scientist, BAISBench, AgentLaboratory); mixed for others.
- **Relevance to Our Research**: Directly informs evaluation design for testing methodological robustness under known-process tasks.

### AI-Researcher: Autonomous Scientific Innovation
- **Authors**: Jiabin Tang, Lianghao Xia, Zhonghang Li, Chao Huang
- **Year**: 2025
- **Source**: https://www.semanticscholar.org/paper/80a0b76dedc4c3e3d365bbaececcd44a996eb38b
- **Key Contribution**: The powerful reasoning capabilities of Large Language Models (LLMs) in mathematics and coding, combined with their ability to automate complex tasks through agentic frameworks, present unprecedented opportunities for accelerating scientific innovation. In this...
- **Methodology**: Full autonomous pipeline plus Scientist-Bench for guided/open-ended innovation.
- **Datasets Used**: Scientist-Bench tasks and selected AI-domain benchmarks.
- **Results**: Reports strong implementation success rates and near-human judged paper quality.
- **Code Available**: Yes for major systems (AI-Scientist, BAISBench, AgentLaboratory); mixed for others.
- **Relevance to Our Research**: Directly informs evaluation design for testing methodological robustness under known-process tasks.

### The More You Automate, the Less You See: Hidden Pitfalls of AI Scientist Systems
- **Authors**: Ziming Luo, Atoosa Kasirzadeh, Nihar B. Shah
- **Year**: 2025
- **Source**: https://www.semanticscholar.org/paper/4d965644e4f78a16f3e6be212936ac52c43c59ec
- **Key Contribution**: AI scientist systems, capable of autonomously executing the full research workflow from hypothesis generation and experimentation to paper writing, hold significant potential for accelerating scientific discovery. However, the internal workflow of these system...
- **Methodology**: Controlled audits of open AI-scientist systems targeting 4 failure modes: benchmark selection, leakage, metric misuse, post-hoc bias.
- **Datasets Used**: Task-specific benchmark settings in controlled evaluations.
- **Results**: Finds multiple real failure modes; argues for trace+code artifact submission.
- **Code Available**: Yes for major systems (AI-Scientist, BAISBench, AgentLaboratory); mixed for others.
- **Relevance to Our Research**: Directly informs evaluation design for testing methodological robustness under known-process tasks.

### Benchmarking AI scientists for omics data driven biological discovery
- **Authors**: Erpai Luo, Jinmeng Jia, Yifan Xiong, Xiangyue Li, Xiaobo Guo, Baoqi Yu, Minsheng Hao, Lei Wei, Xuegong Zhang
- **Year**: 2025
- **Source**: https://www.semanticscholar.org/paper/bba5d3a86950a9fe38cefb254d74fa7f7062c34f
- **Key Contribution**: Recent advances in large language models have enabled the emergence of AI scientists that aim to autonomously analyze biological data and assist scientific discovery. Despite rapid progress, it remains unclear to what extent these systems can extract meaningfu...
- **Methodology**: Introduces BAISBench with two tasks: cell-type annotation and discovery QA over findings from published single-cell studies.
- **Datasets Used**: 15 expert-labeled single-cell datasets + 193 MCQ items from 41 studies.
- **Results**: AI scientists show utility but remain below full autonomous biological discovery quality.
- **Code Available**: Yes for major systems (AI-Scientist, BAISBench, AgentLaboratory); mixed for others.
- **Relevance to Our Research**: Directly informs evaluation design for testing methodological robustness under known-process tasks.

### Agentic AI for Scientific Discovery: A Survey of Progress, Challenges, and Future Directions
- **Authors**: Mourad Gridach, Jay Nanavati, Khaldoun Zine El Abidine, Lenon Mendes, C. Mack
- **Year**: 2025
- **Source**: https://www.semanticscholar.org/paper/1104bec9e7a0a3d9dba341ba8005f1b7350bc876
- **Key Contribution**: The integration of Agentic AI into scientific discovery marks a new frontier in research automation. These AI systems, capable of reasoning, planning, and autonomous decision-making, are transforming how scientists perform literature review, generate hypothese...
- **Methodology**: Autonomous or multi-agent research pipeline for scientific discovery.
- **Datasets Used**: Domain benchmarks and/or internally curated tasks as described in paper abstract.
- **Results**: Shows progress in automation while highlighting reliability and evaluation limits.
- **Code Available**: Yes for major systems (AI-Scientist, BAISBench, AgentLaboratory); mixed for others.
- **Relevance to Our Research**: Directly informs evaluation design for testing methodological robustness under known-process tasks.

### MLR-Copilot: Autonomous Machine Learning Research based on Large Language Models Agents
- **Authors**: Ruochen Li, Teerth Patel, Qingyun Wang, Qingyun Wang, Xinya Du
- **Year**: 2024
- **Source**: https://www.semanticscholar.org/paper/d0cd8b45949b959c316a3ed75a4683d0a70b1aa9
- **Key Contribution**: Autonomous machine learning research has gained significant attention recently. We present MLR-COPILOT, an autonomous Machine Learning Research framework powered by large language model agents. The system is designed to enhance ML research productivity through...
- **Methodology**: Autonomous or multi-agent research pipeline for scientific discovery.
- **Datasets Used**: Domain benchmarks and/or internally curated tasks as described in paper abstract.
- **Results**: Shows progress in automation while highlighting reliability and evaluation limits.
- **Code Available**: Yes for major systems (AI-Scientist, BAISBench, AgentLaboratory); mixed for others.
- **Relevance to Our Research**: Directly informs evaluation design for testing methodological robustness under known-process tasks.

### The AI Scientist-v2: Workshop-Level Automated Scientific Discovery via Agentic Tree Search
- **Authors**: Yutaro Yamada, R. Lange, Cong Lu, Shengran Hu, Chris Lu, J. Foerster, Jeff Clune, David Ha
- **Year**: 2025
- **Source**: https://www.semanticscholar.org/paper/39983a80f111f7f6e793f02c5725a14bca76b32d
- **Key Contribution**: AI is increasingly playing a pivotal role in transforming how scientific discoveries are made. We introduce The AI Scientist-v2, an end-to-end agentic system capable of producing the first entirely AI generated peer-review-accepted workshop paper. This system ...
- **Methodology**: Autonomous or multi-agent research pipeline for scientific discovery.
- **Datasets Used**: Domain benchmarks and/or internally curated tasks as described in paper abstract.
- **Results**: Shows progress in automation while highlighting reliability and evaluation limits.
- **Code Available**: Yes for major systems (AI-Scientist, BAISBench, AgentLaboratory); mixed for others.
- **Relevance to Our Research**: Directly informs evaluation design for testing methodological robustness under known-process tasks.

### Jr. AI Scientist and Its Risk Report: Autonomous Scientific Exploration from a Baseline Paper
- **Authors**: Atsuyuki Miyai, Mashiro Toyooka, Takashi Otonari, Zaiying Zhao, Kiyoharu Aizawa
- **Year**: 2025
- **Source**: https://www.semanticscholar.org/paper/9b6ccf5a07e06d14e88838a23a74206c8255b656
- **Key Contribution**: Understanding the current capabilities and risks of AI Scientist systems (autoresearch) is essential for ensuring trustworthy and sustainable AI-driven scientific progress while preserving the integrity of the academic ecosystem. To this end, we develop Jr. AI...
- **Methodology**: Autonomous or multi-agent research pipeline for scientific discovery.
- **Datasets Used**: Domain benchmarks and/or internally curated tasks as described in paper abstract.
- **Results**: Shows progress in automation while highlighting reliability and evaluation limits.
- **Code Available**: Yes for major systems (AI-Scientist, BAISBench, AgentLaboratory); mixed for others.
- **Relevance to Our Research**: Directly informs evaluation design for testing methodological robustness under known-process tasks.

## Common Methodologies

- Multi-agent orchestration: planner/coder/reviewer role decomposition.
- Automated experimentation loops: run code, collect metrics, iterate on hypotheses.
- LLM-as-reviewer or judge models for prioritizing papers/ideas.
- Benchmark-centric evaluation: domain benchmarks (e.g., BAISBench) and task suites (e.g., Scientist-Bench).
- Trace-based analysis for reliability auditing.

## Standard Baselines

- Human expert or graduate-student baseline (especially in BAISBench).
- Single-agent LLM pipelines vs multi-agent systems.
- Existing open-source AI scientist frameworks (AI-Scientist, AgentLaboratory, variants).

## Evaluation Metrics

- Task accuracy / score on benchmark questions and labels.
- Implementation success rate (whether generated code executes and completes tasks).
- Reviewer-assigned paper quality scores (automated/human).
- Reliability diagnostics: leakage incidence, metric misuse, post-hoc selection evidence.

## Datasets in the Literature

- BAISBench (AI scientist biological discovery benchmark).
- Domain template datasets embedded in autonomous-research frameworks (language modeling, diffusion, grokking, omics tasks).
- QA/reasoning benchmarks used by agent systems for rapid iteration and scoring.

## Gaps and Opportunities

- Limited ground-truth known-process tasks that directly test causal/methodological correctness.
- Heavy dependence on model-graded outputs rather than externally verifiable outcomes.
- Weak standardization of logging/audit artifacts across frameworks.
- API/rate-limit fragility for literature tools in autonomous loops.

## Recommendations for Our Experiment

- **Recommended datasets**: BAISBench (BAIS-DPTA, BAIS-SD) for domain-realistic discovery checks; ARC-Challenge and GSM8K for fast controlled reasoning sanity checks.
- **Recommended baselines**: AI-Scientist, AgentLaboratory, plus a single-agent LLM baseline with fixed prompts.
- **Recommended metrics**: Task accuracy, execution success rate, reproducibility score (re-run consistency), and audit flags (leakage/metric misuse).
- **Methodological considerations**: Enforce trace logging, frozen evaluation splits, and pre-registered metric definitions to avoid hidden cherry-picking.