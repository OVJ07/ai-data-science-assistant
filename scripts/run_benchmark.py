"""
scripts/run_benchmark.py
────────────────────────
Multi-seed benchmark comparing three arms across public classification and
regression datasets:
  1. Baseline       (dataset-agnostic BaselineStrategy)
  2. Strong Baseline (non-RAG heuristics: class_weight='balanced', balanced_accuracy,
                      expanded grid, top-15 OHE)
  3. RAG-Guided     (TF-IDF knowledge retrieval + dataset-aware RecommendationEngine)

Writes:
  - results/benchmark.csv
  - results/benchmark_summary.md
"""

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.benchmark_datasets import BenchmarkDataset, load_all_benchmark_datasets
from src.data.profiler import DatasetProfiler
from src.ml.baseline import BaselineStrategy, StrongBaselineStrategy
from src.ml.trainer import ModelTrainer
from src.rag.query_generator import QueryGenerator
from src.rag.recommendation import RecommendationEngine
from src.rag.retriever import KnowledgeRetriever

DEFAULT_SEEDS = [42, 0, 1, 2, 3]
RESULTS_DIR = ROOT / "results"


def _primary_metric_for(problem_type: str) -> str:
    if "classification" in (problem_type or ""):
        return "balanced_accuracy"
    return "rmse"


def evaluate_dataset(
    ds: BenchmarkDataset,
    seeds: List[int],
    retriever: KnowledgeRetriever,
) -> Dict[str, Any]:
    """Run 3 arms x len(seeds) on one BenchmarkDataset and aggregate mean ± std."""
    profiler = DatasetProfiler()
    profile = profiler.profile(ds.df, target_column=ds.target_column)
    problem_type = profile.problem_type or ds.problem_hint
    primary = _primary_metric_for(problem_type)

    baseline_strategy = BaselineStrategy()
    strong_strategy = StrongBaselineStrategy()

    # RAG setup (deterministic TF-IDF, independent of split seed)
    queries = QueryGenerator().generate_queries(
        profile, model_name=ds.default_model, use_llm=False
    ).queries
    rec_engine = RecommendationEngine(retriever)
    recs, docs = rec_engine.generate_recommendations(profile, queries)
    rag_cfg = rec_engine.generate_search_space(
        profile, ds.default_model, recs, docs, is_rag_guided=True
    )

    # Strong baseline config
    strong_cfg = strong_strategy.get_config(
        model_name=ds.default_model,
        problem_type=problem_type,
        is_imbalanced=profile.is_imbalanced,
        has_high_cardinality=bool(profile.high_cardinality_features),
    )

    # Baseline config (align primary CV scoring with strong/RAG only if needed?
    # Keep baseline scoring standard so the comparison reflects standard default vs strong/RAG)
    base_grid = baseline_strategy.get_param_grid(ds.default_model)
    base_scoring = baseline_strategy.get_cv_scoring(problem_type)

    arm_scores: Dict[str, List[float]] = {
        "baseline": [],
        "strong_baseline": [],
        "rag": [],
    }
    arm_aux: Dict[str, List[float]] = {
        "baseline": [],
        "strong_baseline": [],
        "rag": [],
    }
    aux_metric = "roc_auc" if "classification" in problem_type else "r2"

    for seed in seeds:
        # 1. Baseline
        b_res = ModelTrainer().train(
            df=ds.df,
            profile=profile,
            model_name=ds.default_model,
            param_grid=base_grid,
            cv_scoring=base_scoring,
            use_stratified=True,
            is_rag_guided=False,
            random_state=seed,
        )
        # 2. Strong Baseline
        s_res = ModelTrainer().train(
            df=ds.df,
            profile=profile,
            model_name=ds.default_model,
            param_grid=strong_cfg["param_grid"],
            cv_scoring=strong_cfg["cv_scoring"],
            use_stratified=True,
            max_ohe_categories=strong_cfg["max_ohe_categories"],
            is_rag_guided=False,
            random_state=seed,
        )
        # 3. RAG-Guided
        rag_prep = rag_cfg.preprocessing_config
        r_res = ModelTrainer().train(
            df=ds.df,
            profile=profile,
            model_name=ds.default_model,
            param_grid=rag_cfg.param_grid,
            cv_scoring=rag_cfg.cv_scoring,
            use_stratified=rag_cfg.use_stratified,
            numerical_imputer_strategy=rag_prep.get("numerical_imputer_strategy", "median"),
            categorical_imputer_strategy=rag_prep.get("categorical_imputer_strategy", "most_frequent"),
            max_ohe_categories=rag_prep.get("max_ohe_categories"),
            is_rag_guided=True,
            random_state=seed,
        )

        for key, res in (("baseline", b_res), ("strong_baseline", s_res), ("rag", r_res)):
            if res.is_successful() and primary in res.test_metrics and res.test_metrics[primary] is not None:
                arm_scores[key].append(float(res.test_metrics[primary]))
            if res.is_successful() and aux_metric in res.test_metrics and res.test_metrics[aux_metric] is not None:
                arm_aux[key].append(float(res.test_metrics[aux_metric]))

    def _agg(vals: List[float]) -> tuple[float, float]:
        if not vals:
            return float("nan"), float("nan")
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        return mean, std

    b_m, b_s = _agg(arm_scores["baseline"])
    sb_m, sb_s = _agg(arm_scores["strong_baseline"])
    r_m, r_s = _agg(arm_scores["rag"])

    ba_m, ba_s = _agg(arm_aux["baseline"])
    sba_m, sba_s = _agg(arm_aux["strong_baseline"])
    ra_m, ra_s = _agg(arm_aux["rag"])

    return {
        "dataset": ds.name,
        "source": ds.source,
        "rows": int(profile.n_rows),
        "cols": int(profile.n_cols),
        "problem_type": problem_type,
        "imbalanced": bool(profile.is_imbalanced),
        "model": ds.default_model,
        "primary_metric": primary,
        "aux_metric": aux_metric,
        "n_seeds": len(seeds),
        "baseline_mean": round(b_m, 4),
        "baseline_std": round(b_s, 4),
        "strong_baseline_mean": round(sb_m, 4),
        "strong_baseline_std": round(sb_s, 4),
        "rag_mean": round(r_m, 4),
        "rag_std": round(r_s, 4),
        "delta_vs_baseline": round(r_m - b_m, 4),
        "delta_vs_strong": round(r_m - sb_m, 4),
        "baseline_aux_mean": round(ba_m, 4),
        "strong_aux_mean": round(sba_m, 4),
        "rag_aux_mean": round(ra_m, 4),
    }


def format_markdown_table(df: pd.DataFrame) -> str:
    lines = [
        "| Dataset | Type | Rows | Model | Metric | Baseline (mean ± std) | Strong Baseline (mean ± std) | RAG-Guided (mean ± std) | Delta vs Baseline | Delta vs Strong |",
        "| :--- | :--- | ---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, row in df.iterrows():
        b_str = f"`{row['baseline_mean']:.4f} ± {row['baseline_std']:.4f}`"
        sb_str = f"`{row['strong_baseline_mean']:.4f} ± {row['strong_baseline_std']:.4f}`"
        r_str = f"`{row['rag_mean']:.4f} ± {row['rag_std']:.4f}`"
        d_b = f"`{row['delta_vs_baseline']:+.4f}`"
        d_s = f"`{row['delta_vs_strong']:+.4f}`"
        lines.append(
            f"| **{row['dataset']}** | {row['problem_type']} | {row['rows']:,} | {row['model']} | `{row['primary_metric']}` | {b_str} | {sb_str} | {r_str} | {d_b} | {d_s} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-seed benchmark across public datasets.")
    parser.add_argument("--offline-only", action="store_true", help="Skip OpenML/remote datasets.")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    args = parser.parse_args()

    retriever = KnowledgeRetriever()
    retriever.build_index()

    datasets = load_all_benchmark_datasets(
        include_local=True,
        include_remote=not args.offline_only,
    )
    print(f"Loaded {len(datasets)} datasets; running {len(args.seeds)} seeds each...")

    rows = []
    for ds in datasets:
        print(f"  Running {ds.name} ({ds.df.shape[0]}x{ds.df.shape[1]}, {ds.default_model})...", flush=True)
        row = evaluate_dataset(ds, args.seeds, retriever)
        rows.append(row)
        print(
            f"    {row['primary_metric']}: base={row['baseline_mean']:.4f}±{row['baseline_std']:.4f} | "
            f"strong={row['strong_baseline_mean']:.4f}±{row['strong_baseline_std']:.4f} | "
            f"rag={row['rag_mean']:.4f}±{row['rag_std']:.4f}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(rows)
    csv_path = RESULTS_DIR / "benchmark.csv"
    md_path = RESULTS_DIR / "benchmark_summary.md"
    out_df.to_csv(csv_path, index=False)
    md_table = format_markdown_table(out_df)
    md_path.write_text(md_table + "\n", encoding="utf-8")
    print(f"\nSaved {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
