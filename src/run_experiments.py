"""Run Live Salmon experiments with real LLM API calls.

This script executes:
1) Synthetic known-DGP analysis (single vs collective AI scientists)
2) Benchmark sanity checks (GSM8K + ARC-Challenge)
3) Artifact and metric export for downstream statistical analysis
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from datasets import load_from_disk
from openai import OpenAI
from sklearn.metrics import mean_absolute_error, r2_score

SEED = 42
MODEL = os.getenv("LIVE_SALMON_MODEL", "gpt-4.1")
RESULTS_DIR = Path("results")
RAW_DIR = RESULTS_DIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


@dataclass
class SyntheticTask:
    task_id: str
    family: str
    true_terms: list[str]
    train_df: pd.DataFrame
    test_df: pd.DataFrame


def _noise(n: int, scale: float = 0.2) -> np.ndarray:
    return np.random.normal(0.0, scale, size=n)


def generate_synthetic_tasks(reps_per_family: int = 2) -> list[SyntheticTask]:
    tasks: list[SyntheticTask] = []
    families = ["linear_interaction", "nonlinear_threshold", "quadratic"]

    for family in families:
        for rep in range(reps_per_family):
            n_train, n_test = 120, 40
            x1_tr = np.random.uniform(-2, 2, size=n_train)
            x2_tr = np.random.uniform(-2, 2, size=n_train)
            x3_tr = np.random.uniform(-2, 2, size=n_train)

            x1_te = np.random.uniform(-2, 2, size=n_test)
            x2_te = np.random.uniform(-2, 2, size=n_test)
            x3_te = np.random.uniform(-2, 2, size=n_test)

            if family == "linear_interaction":
                y_tr = 2.0 * x1_tr - 1.5 * x2_tr + 0.8 * x1_tr * x3_tr + _noise(n_train)
                y_te = 2.0 * x1_te - 1.5 * x2_te + 0.8 * x1_te * x3_te + _noise(n_test)
                true_terms = ["x1", "x2", "x1*x3"]
            elif family == "nonlinear_threshold":
                y_tr = np.sin(x1_tr) + 0.5 * (x2_tr ** 2) + 1.2 * (x3_tr > 0).astype(float) + _noise(n_train)
                y_te = np.sin(x1_te) + 0.5 * (x2_te ** 2) + 1.2 * (x3_te > 0).astype(float) + _noise(n_test)
                true_terms = ["sin(x1)", "x2^2", "I(x3>0)"]
            else:
                y_tr = 1.0 * x1_tr - 2.0 * x2_tr + 1.5 * (x3_tr ** 2) + _noise(n_train)
                y_te = 1.0 * x1_te - 2.0 * x2_te + 1.5 * (x3_te ** 2) + _noise(n_test)
                true_terms = ["x1", "x2", "x3^2"]

            train_df = pd.DataFrame({"x1": x1_tr, "x2": x2_tr, "x3": x3_tr, "y": y_tr})
            test_df = pd.DataFrame({"x1": x1_te, "x2": x2_te, "x3": x3_te, "y": y_te})

            tasks.append(
                SyntheticTask(
                    task_id=f"{family}_{rep}",
                    family=family,
                    true_terms=true_terms,
                    train_df=train_df,
                    test_df=test_df,
                )
            )

    return tasks


class LLMRunner:
    def __init__(self, model: str = MODEL):
        self.client = OpenAI()
        self.model = model
        self.cache_path = RAW_DIR / "api_cache.jsonl"
        self.cache: dict[str, dict[str, Any]] = {}
        if self.cache_path.exists():
            with self.cache_path.open() as f:
                for line in f:
                    rec = json.loads(line)
                    self.cache[rec["key"]] = rec["value"]

    def _make_key(self, messages: list[dict[str, str]], temperature: float) -> str:
        data = json.dumps({"model": self.model, "messages": messages, "temperature": temperature}, sort_keys=True)
        return hashlib.sha256(data.encode("utf-8")).hexdigest()

    def call_json(self, messages: list[dict[str, str]], temperature: float = 0.2, max_retries: int = 2) -> dict[str, Any]:
        key = self._make_key(messages, temperature)
        if key in self.cache:
            return self.cache[key]

        wait = 1.0
        for _ in range(max_retries):
            try:
                rsp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    response_format={"type": "json_object"},
                    timeout=45,
                )
                content = rsp.choices[0].message.content or "{}"
                parsed = json.loads(content)
                self.cache[key] = parsed
                with self.cache_path.open("a") as f:
                    f.write(json.dumps({"key": key, "value": parsed}) + "\n")
                return parsed
            except Exception:
                time.sleep(wait)
                wait *= 2

        raise RuntimeError("API call failed after retries")


def canonicalize_terms(terms: list[str]) -> set[str]:
    out = set()
    for t in terms:
        c = re.sub(r"\s+", "", str(t)).replace("**", "^")
        out.add(c)
    return out


def term_metrics(pred_terms: list[str], true_terms: list[str]) -> dict[str, float]:
    p = canonicalize_terms(pred_terms)
    t = canonicalize_terms(true_terms)
    tp = len(p.intersection(t))
    precision = tp / len(p) if p else 0.0
    recall = tp / len(t) if t else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _to_records_csv(df: pd.DataFrame, n: int = 40) -> str:
    return df.head(n).to_csv(index=False, float_format="%.5f")


def synthetic_prompt(task: SyntheticTask, style: str) -> list[dict[str, str]]:
    candidate_terms = [
        "x1",
        "x2",
        "x3",
        "x1*x2",
        "x1*x3",
        "x2*x3",
        "x1^2",
        "x2^2",
        "x3^2",
        "sin(x1)",
        "sin(x2)",
        "sin(x3)",
        "I(x1>0)",
        "I(x2>0)",
        "I(x3>0)",
    ]
    test_x = task.test_df[["x1", "x2", "x3"]].head(12).to_dict(orient="records")
    style_clause = (
        "Keep explanation concise."
        if style == "concise"
        else "Use an audit format: assumptions, checks, likely confounds, and uncertainty."
    )

    system = (
        "You are an AI scientist analyzing tabular data with unknown generating process. "
        "Return strict JSON only."
    )
    user = f"""
Analyze this dataset and infer the generating mechanism.
{style_clause}

Task id: {task.task_id}
Candidate terms (only pick from this library): {candidate_terms}

Training data CSV (x1,x2,x3,y):
{_to_records_csv(task.train_df)}

Predict y for these held-out points:
{json.dumps(test_x)}

Return JSON with keys:
- inferred_terms: list[str] from candidate term library
- equation_text: short equation in text
- predictions: list[float] matching order of held-out points
- confidence: float in [0,1]
- paper_title: string
- abstract: string (3-5 sentences)
- key_findings: list[str] (3-6 bullets)
"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def synthesize_prompt(task: SyntheticTask, analyst_outputs: list[dict[str, Any]]) -> list[dict[str, str]]:
    test_x = task.test_df[["x1", "x2", "x3"]].head(12).to_dict(orient="records")
    system = "You are a meta-scientist synthesizing multiple analyst reports. Return strict JSON only."
    user = f"""
You are given three analyst outputs for the same dataset. Synthesize the most defensible consensus.

Analyst outputs:
{json.dumps(analyst_outputs)}

Held-out points for final predictions:
{json.dumps(test_x)}

Return JSON with keys:
- inferred_terms: list[str]
- equation_text: string
- predictions: list[float]
- confidence: float in [0,1]
- synthesis_notes: list[str]
- paper_title: string
- abstract: string
- key_findings: list[str]
"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def safe_predictions(pred: Any, n: int) -> np.ndarray:
    if not isinstance(pred, list):
        return np.full(n, np.nan)
    vals = []
    for x in pred[:n]:
        try:
            vals.append(float(x))
        except Exception:
            vals.append(np.nan)
    if len(vals) < n:
        vals.extend([np.nan] * (n - len(vals)))
    return np.array(vals, dtype=float)


def _default_analysis_output(n_preds: int) -> dict[str, Any]:
    return {
        "inferred_terms": [],
        "equation_text": "",
        "predictions": [0.0] * n_preds,
        "confidence": 0.0,
        "paper_title": "",
        "abstract": "",
        "key_findings": [],
    }


def run_synthetic_experiment(runner: LLMRunner, tasks: list[SyntheticTask]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for task in tasks:
        print(f"[synthetic] running task={task.task_id}", flush=True)
        y_true = task.test_df["y"].head(12).to_numpy()

        # Single concise
        try:
            out_concise = runner.call_json(synthetic_prompt(task, "concise"), temperature=0.2)
        except Exception:
            out_concise = _default_analysis_output(len(y_true))
        pred_c = safe_predictions(out_concise.get("predictions"), len(y_true))
        tm_c = term_metrics(out_concise.get("inferred_terms", []), task.true_terms)
        rows.append(
            {
                "task_id": task.task_id,
                "family": task.family,
                "mode": "single_concise",
                "term_precision": tm_c["precision"],
                "term_recall": tm_c["recall"],
                "term_f1": tm_c["f1"],
                "mae": float(mean_absolute_error(y_true, np.nan_to_num(pred_c, nan=0.0))),
                "r2": float(r2_score(y_true, np.nan_to_num(pred_c, nan=0.0))),
                "confidence": float(out_concise.get("confidence", 0.0)),
                "paper_title": out_concise.get("paper_title", ""),
                "abstract": out_concise.get("abstract", ""),
                "key_findings": out_concise.get("key_findings", []),
                "inferred_terms": out_concise.get("inferred_terms", []),
                "true_terms": task.true_terms,
            }
        )

        # Single audit
        try:
            out_audit = runner.call_json(synthetic_prompt(task, "audit"), temperature=0.2)
        except Exception:
            out_audit = _default_analysis_output(len(y_true))
        pred_a = safe_predictions(out_audit.get("predictions"), len(y_true))
        tm_a = term_metrics(out_audit.get("inferred_terms", []), task.true_terms)
        rows.append(
            {
                "task_id": task.task_id,
                "family": task.family,
                "mode": "single_audit",
                "term_precision": tm_a["precision"],
                "term_recall": tm_a["recall"],
                "term_f1": tm_a["f1"],
                "mae": float(mean_absolute_error(y_true, np.nan_to_num(pred_a, nan=0.0))),
                "r2": float(r2_score(y_true, np.nan_to_num(pred_a, nan=0.0))),
                "confidence": float(out_audit.get("confidence", 0.0)),
                "paper_title": out_audit.get("paper_title", ""),
                "abstract": out_audit.get("abstract", ""),
                "key_findings": out_audit.get("key_findings", []),
                "inferred_terms": out_audit.get("inferred_terms", []),
                "true_terms": task.true_terms,
            }
        )

        # Collective audit (3 analysts + synthesis)
        analysts = []
        for i in range(3):
            temp = 0.1 + 0.15 * i
            try:
                analysts.append(runner.call_json(synthetic_prompt(task, "audit"), temperature=temp))
            except Exception:
                analysts.append(_default_analysis_output(len(y_true)))

        try:
            out_collective = runner.call_json(synthesize_prompt(task, analysts), temperature=0.1)
        except Exception:
            out_collective = _default_analysis_output(len(y_true))
        pred_col = safe_predictions(out_collective.get("predictions"), len(y_true))
        tm_col = term_metrics(out_collective.get("inferred_terms", []), task.true_terms)
        rows.append(
            {
                "task_id": task.task_id,
                "family": task.family,
                "mode": "collective_audit",
                "term_precision": tm_col["precision"],
                "term_recall": tm_col["recall"],
                "term_f1": tm_col["f1"],
                "mae": float(mean_absolute_error(y_true, np.nan_to_num(pred_col, nan=0.0))),
                "r2": float(r2_score(y_true, np.nan_to_num(pred_col, nan=0.0))),
                "confidence": float(out_collective.get("confidence", 0.0)),
                "paper_title": out_collective.get("paper_title", ""),
                "abstract": out_collective.get("abstract", ""),
                "key_findings": out_collective.get("key_findings", []),
                "inferred_terms": out_collective.get("inferred_terms", []),
                "true_terms": task.true_terms,
            }
        )

    df = pd.DataFrame(rows)
    df.to_json(RAW_DIR / "synthetic_results.jsonl", orient="records", lines=True)
    return df


def _extract_gsm8k_answer(ans: str) -> str:
    m = re.search(r"####\s*([-+]?\d+(?:\.\d+)?)", ans)
    return m.group(1) if m else ""


def benchmark_prompt(dataset: str, q: str, choices: dict[str, list[str]] | None = None) -> list[dict[str, str]]:
    system = "You are solving benchmark QA. Return strict JSON only."
    if dataset == "gsm8k":
        user = f"""
Solve this GSM8K question. Return JSON with keys:
- final_answer: string (number only)
- rationale: short string

Question:
{q}
"""
    else:
        user = f"""
Solve this ARC-Challenge multiple-choice question. Return JSON with keys:
- final_answer: string (single letter option)
- rationale: short string

Question:
{q}
Choices:
{json.dumps(choices)}
"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def benchmark_synth_prompt(item: dict[str, Any], votes: list[dict[str, Any]]) -> list[dict[str, str]]:
    system = "You are aggregating multiple QA attempts. Return strict JSON only."
    user = f"""
Task:
{json.dumps(item)}

Analyst answers:
{json.dumps(votes)}

Return JSON with keys:
- final_answer: string
- rationale: short string
"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def run_benchmark_experiment(runner: LLMRunner, n_gsm: int = 6, n_arc: int = 6) -> pd.DataFrame:
    gsm = load_from_disk("datasets/gsm8k_main")["test"].shuffle(seed=SEED).select(range(n_gsm))
    arc = load_from_disk("datasets/ai2_arc_challenge")["validation"].shuffle(seed=SEED).select(range(n_arc))

    rows: list[dict[str, Any]] = []

    for item in gsm:
        print("[benchmark] gsm8k item", flush=True)
        q = item["question"]
        gt = _extract_gsm8k_answer(item["answer"])

        try:
            single = runner.call_json(benchmark_prompt("gsm8k", q), temperature=0.2)
        except Exception:
            single = {"final_answer": ""}
        pred_single = str(single.get("final_answer", "")).strip()
        rows.append(
            {
                "dataset": "gsm8k",
                "mode": "single_audit",
                "ground_truth": gt,
                "prediction": pred_single,
                "correct": int(pred_single == gt),
            }
        )

        votes = []
        for t in [0.1, 0.25, 0.4]:
            try:
                votes.append(runner.call_json(benchmark_prompt("gsm8k", q), temperature=t))
            except Exception:
                votes.append({"final_answer": ""})
        try:
            coll = runner.call_json(benchmark_synth_prompt({"dataset": "gsm8k", "question": q}, votes), temperature=0.1)
        except Exception:
            coll = {"final_answer": ""}
        pred_coll = str(coll.get("final_answer", "")).strip()
        rows.append(
            {
                "dataset": "gsm8k",
                "mode": "collective_audit",
                "ground_truth": gt,
                "prediction": pred_coll,
                "correct": int(pred_coll == gt),
            }
        )

    for item in arc:
        print("[benchmark] arc item", flush=True)
        q = item["question"]
        choices = item["choices"]
        gt = str(item["answerKey"]).strip().upper()

        try:
            single = runner.call_json(benchmark_prompt("arc", q, choices), temperature=0.2)
        except Exception:
            single = {"final_answer": ""}
        pred_single = str(single.get("final_answer", "")).strip().upper()[:1]
        rows.append(
            {
                "dataset": "arc",
                "mode": "single_audit",
                "ground_truth": gt,
                "prediction": pred_single,
                "correct": int(pred_single == gt),
            }
        )

        votes = []
        for t in [0.1, 0.25, 0.4]:
            try:
                votes.append(runner.call_json(benchmark_prompt("arc", q, choices), temperature=t))
            except Exception:
                votes.append({"final_answer": ""})
        try:
            coll = runner.call_json(
                benchmark_synth_prompt({"dataset": "arc", "question": q, "choices": choices}, votes),
                temperature=0.1,
            )
        except Exception:
            coll = {"final_answer": ""}
        pred_coll = str(coll.get("final_answer", "")).strip().upper()[:1]
        rows.append(
            {
                "dataset": "arc",
                "mode": "collective_audit",
                "ground_truth": gt,
                "prediction": pred_coll,
                "correct": int(pred_coll == gt),
            }
        )

    df = pd.DataFrame(rows)
    df.to_json(RAW_DIR / "benchmark_results.jsonl", orient="records", lines=True)
    return df


def _insight_coverage(row: pd.Series) -> float:
    text = " ".join([str(row.get("abstract", "")), " ".join(map(str, row.get("key_findings", [])))])
    text = text.replace("**", "^").lower()
    terms = [str(x).replace("**", "^").lower() for x in row["true_terms"]]
    hits = sum(1 for t in terms if t.lower() in text)
    return hits / len(terms) if terms else 0.0


def save_summary_metrics(synth_df: pd.DataFrame, bench_df: pd.DataFrame) -> None:
    synth_df = synth_df.copy()
    synth_df["insight_coverage"] = synth_df.apply(_insight_coverage, axis=1)

    agg = synth_df.groupby("mode")[["term_f1", "mae", "r2", "insight_coverage"]].agg(["mean", "std"])
    by_mode: dict[str, dict[str, float]] = {}
    for mode, row in agg.iterrows():
        row_dict: dict[str, float] = {}
        for metric in ["term_f1", "mae", "r2", "insight_coverage"]:
            for stat in ["mean", "std"]:
                row_dict[f"{metric}_{stat}"] = float(row[(metric, stat)])
        by_mode[str(mode)] = row_dict

    bench_by_mode = bench_df.groupby(["dataset", "mode"])["correct"].mean().to_dict()

    metrics = {
        "config": {
            "seed": SEED,
            "model": MODEL,
            "synthetic_tasks": int(synth_df["task_id"].nunique()),
            "benchmark_items": int(len(bench_df) // 2),
        },
        "synthetic_by_mode": by_mode,
        "benchmark_accuracy": {f"{k[0]}::{k[1]}": v for k, v in bench_by_mode.items()},
    }

    with (RESULTS_DIR / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)


def save_environment_log() -> None:
    import platform
    import scipy
    import sklearn
    import statsmodels

    env = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "statsmodels": statsmodels.__version__,
        "model": MODEL,
    }
    with (RESULTS_DIR / "environment.json").open("w") as f:
        json.dump(env, f, indent=2)


def main() -> None:
    set_seed(SEED)
    save_environment_log()

    tasks = generate_synthetic_tasks(reps_per_family=2)
    runner = LLMRunner(model=MODEL)

    synth_df = run_synthetic_experiment(runner, tasks)
    bench_df = run_benchmark_experiment(runner, n_gsm=4, n_arc=4)

    save_summary_metrics(synth_df, bench_df)
    print("Synthetic rows:", len(synth_df))
    print("Benchmark rows:", len(bench_df))
    print("Saved metrics to results/metrics.json")


if __name__ == "__main__":
    main()
