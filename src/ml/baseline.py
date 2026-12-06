"""
src/ml/baseline.py
───────────────────
Conventional (non-RAG) baseline hyperparameter search strategy.
Used as the comparison benchmark in baseline-vs-RAG experiments.
"""

import logging
from typing import Any, Dict, List

from src.ml.model_factory import BASELINE_GRIDS, ModelFactory

logger = logging.getLogger(__name__)


class BaselineStrategy:
    """
    Provides conventional, dataset-agnostic hyperparameter search spaces.
    These are fixed search spaces that do NOT use dataset characteristics.
    Used as the baseline in baseline-vs-RAG comparison.
    """

    BASELINE_SCORING: Dict[str, str] = {
        "binary_classification": "f1_weighted",
        "multiclass_classification": "f1_weighted",
        "regression": "neg_root_mean_squared_error",
    }

    def get_param_grid(self, model_name: str) -> Dict[str, List[Any]]:
        """Return the conventional baseline param grid for a given model."""
        grid = BASELINE_GRIDS.get(model_name, {})
        return ModelFactory.validate_param_grid(model_name, grid)

    def get_cv_scoring(self, problem_type: str) -> str:
        """Return standard CV scoring for the problem type (no imbalance adjustment)."""
        return self.BASELINE_SCORING.get(problem_type, "accuracy")

    def describe(self, model_name: str) -> str:
        """Human-readable description of the baseline strategy."""
        grid = self.get_param_grid(model_name)
        if not grid:
            return (
                f"Baseline: train {model_name} with default hyperparameters. "
                "No dataset-aware adjustments."
            )
        param_str = "; ".join(f"{k}={v}" for k, v in grid.items())
        return (
            f"Baseline: conventional grid search for {model_name} "
            f"without dataset-aware adjustments. Grid: [{param_str}]"
        )


class StrongBaselineStrategy:
    """
    Strong non-RAG baseline that applies standard ML best practices
    (e.g., class_weight='balanced', balanced_accuracy for imbalanced targets,
    top-K one-hot encoding, and expanded hyperparameter grids) WITHOUT
    retrieving from the knowledge base.

    Used as a third comparison arm to isolate what RAG adds beyond
    standard textbook heuristics.
    """

    def get_config(
        self,
        model_name: str,
        problem_type: str,
        is_imbalanced: bool = False,
        has_high_cardinality: bool = False,
    ) -> Dict[str, Any]:
        """Return param_grid, cv_scoring, and max_ohe_categories for the strong baseline."""
        grid = {k: list(v) for k, v in BASELINE_GRIDS.get(model_name, {}).items()}
        norm = model_name.lower().replace("_", " ").replace("-", " ")
        is_class = "classification" in (problem_type or "")
        prefix = "classifier" if is_class else "regressor"

        if is_class:
            models_with_cw = ("logistic", "decision tree", "random forest", "extra trees", "hist gradient")
            if any(m in norm for m in models_with_cw):
                grid[f"{prefix}__class_weight"] = [None, "balanced"]

        if "decision tree" in norm:
            grid[f"{prefix}__criterion"] = ["gini", "entropy"] if is_class else ["squared_error", "absolute_error"]
            grid[f"{prefix}__max_depth"] = [5, 10, 15, None]
            grid[f"{prefix}__min_samples_split"] = [2, 5, 10]
            grid[f"{prefix}__min_samples_leaf"] = [1, 2, 5]
        elif any(m in norm for m in ("random forest", "extra trees")):
            grid[f"{prefix}__n_estimators"] = [50, 100, 200]
            grid[f"{prefix}__max_features"] = ["sqrt", "log2", None] if is_class else [1.0, "sqrt"]
            grid[f"{prefix}__min_samples_split"] = [2, 5, 10]
            grid[f"{prefix}__min_samples_leaf"] = [1, 2, 4]
        elif "logistic" in norm:
            grid["classifier__C"] = [0.01, 0.1, 1.0, 10.0, 100.0]

        if is_class:
            cv_scoring = "balanced_accuracy" if is_imbalanced else "f1_weighted"
        else:
            cv_scoring = "neg_root_mean_squared_error"

        return {
            "param_grid": ModelFactory.validate_param_grid(model_name, grid),
            "cv_scoring": cv_scoring,
            "max_ohe_categories": 15 if has_high_cardinality else None,
        }
