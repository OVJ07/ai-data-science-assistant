"""
src/data/benchmark_datasets.py
──────────────────────────────
Registry and loaders for public benchmark datasets (classification and regression)
used in multi-seed evaluation of Baseline, Strong Baseline, and RAG-Guided pipelines.
"""

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Callable, List, Optional

import pandas as pd
from sklearn.datasets import (
    fetch_california_housing,
    fetch_openml,
    load_breast_cancer,
    load_diabetes,
    load_digits,
    load_iris,
    load_wine,
)

from src.data.loader import DataLoader

logger = logging.getLogger(__name__)

DATASETS_DIR = Path(__file__).resolve().parent.parent.parent / "datasets"


@dataclass
class BenchmarkDataset:
    """A loaded dataset ready for profiling and training."""

    name: str
    df: pd.DataFrame
    target_column: str
    problem_hint: str  # "classification" or "regression"
    default_model: str
    source: str


def _from_sklearn_bunch(
    name: str,
    loader_fn: Callable,
    target_name: str,
    problem_hint: str,
    default_model: str,
    source: str,
    max_rows: Optional[int] = None,
) -> BenchmarkDataset:
    bunch = loader_fn(as_frame=True)
    df = bunch.frame.copy()
    if target_name not in df.columns and hasattr(bunch, "target"):
        df[target_name] = bunch.target
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42).reset_index(drop=True)
    return BenchmarkDataset(
        name=name,
        df=df,
        target_column=target_name,
        problem_hint=problem_hint,
        default_model=default_model,
        source=source,
    )


def _from_openml(
    name: str,
    data_id: int,
    target_name: str,
    problem_hint: str,
    default_model: str,
    max_rows: Optional[int] = None,
) -> Optional[BenchmarkDataset]:
    try:
        bunch = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
        df = bunch.frame.copy()
        if target_name not in df.columns:
            # OpenML frames usually put target as last column or bunch.target
            if bunch.target is not None:
                df[target_name] = bunch.target
            else:
                target_name = str(df.columns[-1])
        if max_rows is not None and len(df) > max_rows:
            df = df.sample(n=max_rows, random_state=42).reset_index(drop=True)
        return BenchmarkDataset(
            name=name,
            df=df,
            target_column=target_name,
            problem_hint=problem_hint,
            default_model=default_model,
            source=f"OpenML:{data_id}",
        )
    except Exception as exc:
        logger.warning("Skipping OpenML dataset %s (id=%d): %s", name, data_id, exc)
        return None


def load_builtin_benchmark_datasets() -> List[BenchmarkDataset]:
    """Load fast, offline-safe scikit-learn datasets (mix of classification & regression)."""
    return [
        _from_sklearn_bunch(
            name="Breast Cancer",
            loader_fn=load_breast_cancer,
            target_name="target",
            problem_hint="classification",
            default_model="Decision Tree",
            source="sklearn:breast_cancer",
        ),
        _from_sklearn_bunch(
            name="Wine",
            loader_fn=load_wine,
            target_name="target",
            problem_hint="classification",
            default_model="Decision Tree",
            source="sklearn:wine",
        ),
        _from_sklearn_bunch(
            name="Iris",
            loader_fn=load_iris,
            target_name="target",
            problem_hint="classification",
            default_model="Decision Tree",
            source="sklearn:iris",
        ),
        _from_sklearn_bunch(
            name="Digits",
            loader_fn=load_digits,
            target_name="target",
            problem_hint="classification",
            default_model="Logistic Regression",
            source="sklearn:digits",
        ),
        _from_sklearn_bunch(
            name="Diabetes",
            loader_fn=load_diabetes,
            target_name="target",
            problem_hint="regression",
            default_model="Decision Tree Regressor",
            source="sklearn:diabetes",
        ),
    ]


def load_all_benchmark_datasets(
    include_local: bool = True,
    include_remote: bool = True,
) -> List[BenchmarkDataset]:
    """
    Load all benchmark datasets:
      - 5 built-in sklearn datasets (Breast Cancer, Wine, Iris, Digits, Diabetes)
      - California Housing (sklearn fetch, subsampled to 3,000 rows for fast multi-seed CV)
      - German Credit (OpenML 31, imbalanced binary + categoricals)
      - Pima Diabetes (OpenML 37, imbalanced binary)
      - Local CSVs in datasets/ if present (Titanic, Adult Census, Bank Marketing)
    """
    datasets = load_builtin_benchmark_datasets()

    if include_remote:
        try:
            datasets.append(
                _from_sklearn_bunch(
                    name="California Housing",
                    loader_fn=fetch_california_housing,
                    target_name="MedHouseVal",
                    problem_hint="regression",
                    default_model="Decision Tree Regressor",
                    source="sklearn:california_housing",
                    max_rows=3000,
                )
            )
        except Exception as exc:
            logger.warning("Skipping California Housing: %s", exc)

        for name, data_id, target, hint, model in [
            ("German Credit", 31, "class", "classification", "Decision Tree"),
            ("Pima Diabetes", 37, "class", "classification", "Decision Tree"),
        ]:
            ds = _from_openml(name, data_id, target, hint, model)
            if ds is not None:
                datasets.append(ds)

    if include_local and DATASETS_DIR.exists():
        loader = DataLoader()
        local_specs = [
            ("Titanic", "titanic.csv", "Survived", "classification", "Decision Tree"),
            ("Adult Census", "adult.csv", "income", "classification", "Decision Tree"),
            ("Bank Marketing", "marketing-data.csv", "is_success", "classification", "Decision Tree"),
        ]
        for name, fname, target, hint, model in local_specs:
            path = DATASETS_DIR / fname
            if path.exists():
                df = loader.load_from_path(path)
                if target in df.columns:
                    datasets.append(
                        BenchmarkDataset(
                            name=name,
                            df=df,
                            target_column=target,
                            problem_hint=hint,
                            default_model=model,
                            source=f"local:{fname}",
                        )
                    )

    return datasets
