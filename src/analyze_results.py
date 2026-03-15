"""Statistical analysis and plotting for Live Salmon experiments."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests

RESULTS_DIR = Path("results")
RAW_DIR = RESULTS_DIR / "raw"
PLOTS_DIR = RESULTS_DIR / "plots"
TABLES_DIR = RESULTS_DIR / "tables"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def cohens_d_paired(x: np.ndarray, y: np.ndarray) -> float:
    d = x - y
    sd = np.std(d, ddof=1)
    if sd == 0:
        return 0.0
    return float(np.mean(d) / sd)


def bootstrap_ci(diff: np.ndarray, n_boot: int = 3000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_boot):
        draw = rng.choice(diff, size=len(diff), replace=True)
        samples.append(np.mean(draw))
    lo = np.percentile(samples, 100 * (alpha / 2))
    hi = np.percentile(samples, 100 * (1 - alpha / 2))
    return float(lo), float(hi)


def add_insight_coverage(df: pd.DataFrame) -> pd.DataFrame:
    def _cov(row: pd.Series) -> float:
        text = (str(row.get("abstract", "")) + " " + " ".join(map(str, row.get("key_findings", [])))).lower()
        terms = [str(t).lower() for t in row["true_terms"]]
        hit = sum(1 for t in terms if t in text)
        return hit / len(terms) if terms else 0.0

    out = df.copy()
    out["insight_coverage"] = out.apply(_cov, axis=1)
    return out


def run_stats(synth: pd.DataFrame) -> dict:
    pivot = synth.pivot(index="task_id", columns="mode", values=["term_f1", "mae", "r2", "insight_coverage"])

    comps = [
        ("collective_audit", "single_audit"),
        ("single_audit", "single_concise"),
    ]
    metrics = ["term_f1", "mae", "r2", "insight_coverage"]

    rows = []
    pvals = []
    for metric in metrics:
        for a, b in comps:
            x = pivot[(metric, a)].to_numpy()
            y = pivot[(metric, b)].to_numpy()
            diff = x - y
            t_stat, t_p = stats.ttest_rel(x, y)
            try:
                w_stat, w_p = stats.wilcoxon(x, y, zero_method="wilcox")
            except ValueError:
                w_stat, w_p = np.nan, 1.0
            d = cohens_d_paired(x, y)
            ci_lo, ci_hi = bootstrap_ci(diff)
            pvals.append(w_p)
            rows.append(
                {
                    "metric": metric,
                    "comparison": f"{a} - {b}",
                    "mean_diff": float(np.mean(diff)),
                    "ttest_p": float(t_p),
                    "wilcoxon_p": float(w_p),
                    "cohens_d": d,
                    "ci95_low": ci_lo,
                    "ci95_high": ci_hi,
                    "n": int(len(diff)),
                }
            )

    reject, p_corr, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
    for i, row in enumerate(rows):
        row["wilcoxon_p_fdr_bh"] = float(p_corr[i])
        row["significant_fdr"] = bool(reject[i])

    stats_df = pd.DataFrame(rows)
    stats_df.to_csv(TABLES_DIR / "paired_stats.csv", index=False)

    return {"paired_stats": rows}


def make_plots(synth: pd.DataFrame, bench: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.boxplot(data=synth, x="mode", y="term_f1", ax=ax)
    sns.stripplot(data=synth, x="mode", y="term_f1", color="black", alpha=0.5, ax=ax)
    ax.set_title("DGP Term Recovery (F1) by Method")
    ax.set_xlabel("Method")
    ax.set_ylabel("Term F1")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "term_f1_by_mode.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.boxplot(data=synth, x="mode", y="insight_coverage", ax=ax)
    sns.stripplot(data=synth, x="mode", y="insight_coverage", color="black", alpha=0.5, ax=ax)
    ax.set_title("Paper Insight Coverage by Method")
    ax.set_xlabel("Method")
    ax.set_ylabel("Coverage")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "insight_coverage_by_mode.png", dpi=200)
    plt.close(fig)

    bench_plot = bench.groupby(["dataset", "mode"], as_index=False)["correct"].mean()
    fig, ax = plt.subplots(figsize=(7, 4.8))
    sns.barplot(data=bench_plot, x="dataset", y="correct", hue="mode", ax=ax)
    ax.set_title("Benchmark Accuracy by Method")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.legend(title="Mode")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "benchmark_accuracy.png", dpi=200)
    plt.close(fig)


def main() -> None:
    synth = pd.read_json(RAW_DIR / "synthetic_results.jsonl", lines=True)
    bench = pd.read_json(RAW_DIR / "benchmark_results.jsonl", lines=True)

    synth = add_insight_coverage(synth)

    summary = synth.groupby("mode")[["term_f1", "mae", "r2", "insight_coverage"]].agg(["mean", "std", "min", "max"])
    summary.to_csv(TABLES_DIR / "synthetic_summary.csv")

    bench_summary = bench.groupby(["dataset", "mode"])["correct"].agg(["mean", "count"])
    bench_summary.to_csv(TABLES_DIR / "benchmark_summary.csv")

    stats_out = run_stats(synth)
    make_plots(synth, bench)

    with (RESULTS_DIR / "analysis.json").open("w") as f:
        json.dump(stats_out, f, indent=2)

    print("Saved analysis outputs to results/")


if __name__ == "__main__":
    main()
