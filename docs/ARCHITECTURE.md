# Architecture & Design Choices

## 1. End-to-End Pipeline

```
Dataset (CSV/TSV)
  │
  ▼
DataLoader & DatasetProfiler (src/data/)
  │  ├─ Problem type (binary_classification, multiclass_classification, regression)
  │  ├─ Missingness rates, duplicate counts
  │  └─ Class imbalance ratio, high-cardinality & ID-like columns
  ▼
QueryGenerator (src/rag/query_generator.py)
  │  ├─ Deterministic profile-driven queries (always produced)
  │  └─ Optional LLM query enhancement (loopback Ollama, or remote with opt-in)
  ▼
RetrieverRegistry (src/rag/retriever_registry.py)
  │  ├─ "tfidf"  ─► KnowledgeRetriever (TF-IDF cosine similarity)
  │  ├─ "dense"  ─► OllamaDenseRetriever (qwen3-embedding:4b + disk cache)
  │  └─ "hybrid" ─► HybridRetriever (Reciprocal Rank Fusion, k=60)
  ▼
RecommendationEngine (src/rag/recommendation.py)
  │  ├─ Strict grounding: recommendations require supporting retrieved doc_id
  │  └─ SearchSpaceConfig: param_grid, cv_scoring, preprocessing_config
  ▼
ModelTrainer & ModelComparator (src/ml/)
  │  ├─ Leakage-free sklearn Pipeline (imputer + scaler + OHE inside CV folds)
  │  ├─ Independent Baseline vs Strong Baseline vs RAG-Guided runs
  │  └─ SHA-256 config & prediction hashing (src/ml/diagnostics.py)
  ▼
XAIExplainer & ExplanationGrounder (src/xai/, src/rag/explanation.py)
  │  ├─ SHAP (Tree / Linear / Kernel) with additivity verification + LIME
  │  └─ Grounded LLM prompt (with deterministic fallback if no LLM)
  ▼
ReportGenerator (src/reporting/report_generator.py) ─► HTML Audit Report
```

---

## 2. Retrieval Strategies & Design Choices

### Why Three Strategies?

| Strategy | Implementation | Strengths | Limitations | When to Use |
| :--- | :--- | :--- | :--- | :--- |
| **TF-IDF** | `KnowledgeRetriever` (`src/rag/retriever.py`) | Zero external dependencies, works 100% offline/air-gapped, exact match on hyperparameter names (`max_depth`, `gini`, `balanced_accuracy`). | Misses synonyms and conceptual phrasing when query wording differs from document wording. | Default offline / cloud deployment (Streamlit Community Cloud) and fast deterministic runs. |
| **Dense Semantic** | `OllamaDenseRetriever` (`src/rag/dense_retriever.py`) | Captures conceptual similarity (e.g. "skewed target classes" -> `class_imbalance.md`) via `qwen3-embedding:4b`. | Requires a running local Ollama server; slower first-time index build (mitigated by `.npy` disk caching). | Local workstation with Ollama running when exploring semantic recall. |
| **Hybrid RRF** | `HybridRetriever` (`src/rag/hybrid_retriever.py`) | Combines lexical precision of TF-IDF with semantic recall of dense embeddings without needing score normalization. | Depends on both TF-IDF and dense retrievers (falls back to TF-IDF with a warning if Ollama is unavailable). | Best overall retrieval robustness when Ollama is available. |

### Key Implementation Details
- **Inline Code Preservation (`_clean_text`)**: Standard markdown strippers remove backticked tokens (`` `max_depth` ``, `` `criterion` ``), which destroys exact hyperparameter matching in TF-IDF. `KnowledgeRetriever._clean_text` strips only the backticks while preserving the underlying technical identifiers.
- **Disk Embedding Cache**: `OllamaDenseRetriever` caches document embeddings as `.npy` files keyed by `(model_name, doc_id, content_hash)` in `.embedding_cache/` so Streamlit reruns do not recompute unchanged documents.
- **Reciprocal Rank Fusion (RRF)**: Instead of averaging TF-IDF cosine scores with dense cosine scores (whose distributions differ), `HybridRetriever` fuses 1-based ranks via:
  $$\text{RRF}(d) = \sum_{r \in \{\text{TF-IDF}, \text{Dense}\}} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60$$
  and preserves per-document `HybridRetrievalDiagnostics` (`tfidf_rank`, `dense_rank`, `tfidf_score`, `dense_score`).

---

## 3. Knowledge Base (`knowledge_base/`)

The curated corpus consists of 12 Markdown documents:

| Document ID | Topic Covered | Key Actionable Guidance |
| :--- | :--- | :--- |
| `categorical_encoding` | OHE, ordinal, infrequent category handling | `handle_unknown="infrequent_if_exist"` |
| `class_imbalance` | Skewed classification targets | `class_weight="balanced"`, `balanced_accuracy` scoring |
| `cross_validation` | Stratified K-Fold, small-sample regularization | Complexity reduction for `< 200` rows |
| `decision_tree` | Split criteria and depth/leaf regularization | `criterion` (`gini`, `entropy`), `max_depth`, `min_samples_leaf` |
| `evaluation_metrics` | Classification & regression metric selection | `balanced_accuracy`, `f1_weighted`, `roc_auc`, `pr_auc`, `rmse` |
| `explainable_ai` | SHAP & LIME interpretation | Additivity & association-vs-causation caveats |
| `high_cardinality` | High-cardinality categoricals & ID columns | Top-K OHE (`max_categories=15`), ID/text column flags |
| `hyperparameter_tuning` | Grid search & ensemble sizing | Extending `n_estimators` and learning-rate grids |
| `logistic_regression` | Linear classifiers & regularization | Logarithmic `C` sweep (`0.01` to `100.0`) |
| `missing_values` | Numerical & categorical imputation | `median` (>5% missing) vs `mean`, `most_frequent` |
| `random_forest` | Bagging & feature subsampling | `max_features` (`sqrt`, `log2`, `None`), `n_estimators` |
| `regression` | Continuous target modeling | `Ridge`, `DecisionTreeRegressor`, `RandomForestRegressor` |

---

## 4. Pipeline Integrity & Provenance

- **Strict Grounding**: `RecommendationEngine.generate_recommendations(..., strict_grounding=True)` only emits recommendations when their supporting `doc_id` is actually retrieved.
- **Leakage Prevention**: All imputation, scaling, and encoding live inside a `scikit-learn` `Pipeline` fitted solely on training folds; `safe_align` removes the target column from `X`.
- **Configuration & Prediction Hashing**: `src/ml/diagnostics.py` computes deterministic 12-character SHA-256 hashes of `(cv_scoring, param_grid, preprocessing_config)` and `y_pred` arrays so Baseline vs. RAG comparisons explicitly surface when configurations did or did not diverge.
