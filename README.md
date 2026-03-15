# Live Salmon Test for AI Scientists

A reproducible research workflow testing whether AI scientist analyses recover known data-generating mechanisms and whether collective AI-written synthesis improves insights.

## Key Findings
- Collective analysis improved mechanism insight metrics (DGP term F1: `0.398` vs `0.354` single-audit).
- Collective improved GSM8K sample accuracy (`0.75` vs `0.25`), while ARC remained tied at `1.0`.
- Single-audit outperformed collective on predictive fit (MAE and R2) in this run.
- No paired comparison reached FDR-corrected significance due small sample size (`n=6` synthetic tasks).

## Reproduce
```bash
# from repo root
source .venv/bin/activate
uv sync
python src/run_experiments.py
python src/analyze_results.py
```

## File Structure
- `planning.md`: preregistered motivation, novelty, and experimental plan
- `src/run_experiments.py`: experiment runner (real OpenAI API calls)
- `src/analyze_results.py`: statistical analysis + plotting
- `results/`: raw outputs, metrics, analysis tables, and plots
- `REPORT.md`: full research report with interpretation and limitations

## Report
See `REPORT.md` for full methodology, statistics, validation checklist, and conclusions.
