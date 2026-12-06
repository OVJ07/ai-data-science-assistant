# AI Data Science Assistant

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://github.com/OVJ07/ai-data-science-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/OVJ07/ai-data-science-assistant/actions/workflows/tests.yml)

> **An Intelligent RAG-Guided AutoML & Explainable AI (XAI) Assistant**  
> Bridges Machine Learning domain knowledge, automated dataset profiling, multi-strategy RAG, and rigorous model interpretability into a cohesive, interactive platform.

---

## Live Demo

- **Streamlit Community Cloud**: *Deployment pending — see [Deployment Guide](#quick-start-guide) or deploy `app.py` directly from `OVJ07/ai-data-science-assistant` (`main` branch). Runs out-of-the-box in offline TF-IDF + deterministic explanation mode without requiring Ollama.*

---

## Key Highlights

- **Dynamic RAG-Guided Search Spaces**: Instead of arbitrary hyperparameter tuning grids, the system extracts dataset characteristics (missingness, class imbalance, high-cardinality, sample size) and retrieves grounded algorithmic guidance to construct targeted search spaces.
- **Multi-Strategy Retrieval & Benchmarking**:
  - **Sparse TF-IDF Retrieval**: Exact token matching over curated machine learning documents.
  - **Dense Semantic Retrieval**: High-dimensional embeddings via local Ollama (`qwen3-embedding:4b` or `nomic-embed-text`) with disk caching.
  - **Hybrid RRF (Reciprocal Rank Fusion)**: Combines dense semantics with sparse lexical precision using standard RRF ($k=60$).
- **Controlled, Honest Comparison**: Side-by-side evaluation of Baseline vs. RAG-guided models under identical train/test splits, random seeds, and evaluation metrics, backed by **MD5 configuration hashing** to prove whether RAG actually modified the pipeline.
- **Explainable AI (XAI) with Grounded Mathematical Guardrails**: SHAP (TreeExplainer, LinearExplainer) with mathematical additivity verification ($\sum \phi_i \approx f(x) - E[f(x)]$) and LIME local surrogates.
- **Hallucination-Resistant LLM Synthesis**: Local LLMs (`qwen3.5-9b-fast:latest` via Ollama or OpenAI-compatible endpoints) are prompted with verified SHAP outputs and retrieved literature under strict grounding rules, with raw SHAP values displayed alongside for verification. Includes a **deterministic fallback** when no LLM is configured.
- **Interactive 16-Step Streamlit Interface**: Guided workflow from dataset upload to interactive EDA, benchmark comparisons, and exportable HTML audit reports.

---

## System Architecture

```mermaid
flowchart TD
    A["User Uploads CSV"] --> B["1. Data Profiling & Quality Audit"]
    B --> C["2. Dataset-Aware Query Generation"]
    C --> D["3. Multi-Strategy RAG Engine"]
    subgraph RAG_Engine ["Retrieval Engine"]
        D1["TF-IDF Keyword Retrieval"]
        D2["Dense Semantic (Ollama qwen3-embedding:4b)"]
        D3["Hybrid RRF Fusion (k=60)"]
    end
    D --> D1 & D2 & D3
    D1 & D2 & D3 --> E["4. Recommendation & Search-Space Engine"]
    E --> F["5. Dual-Track Model Training"]
    subgraph Training ["Controlled Training Pipeline"]
        F1["Baseline Pipeline (Static Grids)"]
        F2["RAG Pipeline (Grounded Grids & Preprocessing)"]
    end
    F --> F1 & F2
    F1 & F2 --> G["6. Empirical Benchmarking (Config Hashing)"]
    G --> H["7. Explainable AI (SHAP / LIME)"]
    H --> I["8. RAG-Grounded LLM Explanations & Audit Report"]
```

---

## Prerequisites

- **Operating System**: Linux, macOS, or Windows
- **Python**: Version `3.10`, `3.11`, `3.12`, or `3.14`
- *(Optional, for local LLM & dense embeddings)*: [Ollama](https://ollama.com/)

---

## Quick Start Guide

### 1. Clone the Repository

```bash
git clone https://github.com/OVJ07/ai-data-science-assistant.git
cd ai-data-science-assistant
```

### 2. Create and Activate a Virtual Environment

```bash
# Linux / macOS
python3 -m venv venv
source venv/bin/activate

# Windows (Command Prompt / PowerShell)
python -m venv venv
.\venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Copy the example configuration file:

```bash
cp .env.example .env
```

The application runs **100% offline out-of-the-box** using deterministic TF-IDF retrieval and rule-based explanations. You can configure any LLM provider depending on whether you want an offline or cloud-backed setup:

#### Option A: Offline Local Setup with Ollama (Default)
1. Install [Ollama](https://ollama.com/).
2. Pull the recommended lightweight models:
   ```bash
   ollama pull qwen3.5-9b-fast:latest
   ollama pull qwen3-embedding:4b
   ```
3. Keep the default settings in `.env`:
   ```ini
   LLM_PROVIDER=openai_compatible
   OPENAI_API_KEY=ollama
   OPENAI_BASE_URL=http://localhost:11434/v1
   OPENAI_MODEL=qwen3.5-9b-fast:latest
   EMBEDDING_MODEL=qwen3-embedding:4b
   LLM_ALLOW_REMOTE_DATA=false
   ```

#### Option B: Cloud OpenAI API (GPT-4o, GPT-4o-mini, etc.)
If you prefer not to run local models and have an OpenAI API key:
```ini
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-proj-your-openai-api-key-here
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
LLM_ALLOW_REMOTE_DATA=true
```

#### Option C: Google Gemini API (via OpenAI-Compatible Endpoint)
You can use any Google Gemini model with a free API key from [Google AI Studio](https://aistudio.google.com/):
```ini
LLM_PROVIDER=openai_compatible
OPENAI_API_KEY=AIzaSy-your-google-gemini-key-here
OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
OPENAI_MODEL=gemini-1.5-flash
# or gemini-2.0-flash, gemini-1.5-pro
LLM_ALLOW_REMOTE_DATA=true
```

#### Option D: Other OpenAI-Compatible Providers (Groq, Together AI, Mistral, vLLM)
Any provider supporting the OpenAI `/v1/chat/completions` schema works seamlessly:
```ini
LLM_PROVIDER=openai_compatible
OPENAI_API_KEY=your-api-key-here
OPENAI_BASE_URL=https://api.groq.com/openai/v1  # Example for Groq
OPENAI_MODEL=llama-3.3-70b-versatile
LLM_ALLOW_REMOTE_DATA=true
```

> **Note on Remote Data**: When using remote cloud providers (OpenAI, Google Gemini, Groq, etc.), set `LLM_ALLOW_REMOTE_DATA=true` so the query generator has permission to use dataset-derived metadata for retrieval enhancement.

### 5. (Optional) Download Sample Datasets

The `datasets/` folder is gitignored to keep the repository lightweight. To fetch the sample benchmark datasets (Titanic, Adult Census, Bank Marketing) locally:

```bash
python scripts/download_datasets.py
```

### 6. Launch the Streamlit App

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`.

---

## Running the Test Suite

The project includes 193 unit and integration tests covering data profiling, retrieval strategies, recommendation evaluation, and model training:

```bash
# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=src --cov-report=term-missing
```

*Note: All tests run deterministically against synthetic datasets without requiring an internet connection or running LLM.*

---

## Project Structure

```
ai-data-science-assistant/
├── app.py                          # 16-section interactive Streamlit dashboard
├── config/
│   └── settings.py                 # Central system configuration & defaults
├── scripts/
│   └── download_datasets.py        # Fetches sample public datasets into datasets/
├── knowledge_base/                 # Curated Markdown knowledge base on ML theory & techniques
│   ├── categorical_encoding.md     # Encoding strategies & cardinality management
│   ├── class_imbalance.md          # Loss reweighting, thresholding, resampling
│   ├── cross_validation.md         # Stratified K-Fold, fold sizing, leakage prevention
│   ├── decision_tree.md            # Criterion, tree depth, sample constraints
│   ├── evaluation_metrics.md       # Balanced accuracy, F1, ROC-AUC, PR-AUC
│   ├── explainable_ai.md           # SHAP vs LIME mathematical foundations
│   ├── high_cardinality.md         # Rare category grouping, target encoding
│   ├── hyperparameter_tuning.md    # Grid search, regularization spectrums
│   ├── logistic_regression.md      # Solvers, penalty norms, inverse regularization C
│   ├── missing_values.md           # Mean, median, mode imputation trade-offs
│   ├── random_forest.md            # Subsampling decorrelation, ensemble sizing
│   └── regression.md               # Linear, Ridge, Huber, evaluation metrics
├── src/
│   ├── data/                       # Ingestion, profiling, type inference, validation
│   ├── llm/                        # Local & OpenAI completion providers with fallback
│   ├── ml/                         # Training pipeline, baseline grids, comparison engine
│   ├── rag/                        # TF-IDF, dense embedding, and hybrid RRF retrievers
│   ├── reporting/                  # Session audit log and HTML/PDF report generators
│   ├── visualization/              # Interactive Plotly dark-themed visualizers
│   └── xai/                        # SHAP (Tree/Linear/Kernel) & LIME explanations
├── tests/                          # Comprehensive pytest test suite (193 tests)
├── .env.example                    # Sample environment configuration template
├── requirements.txt                # Production dependency list
└── README.md                       # Documentation
```

---

## End-to-End Workflow (The 16 Sections)

| Step | Module | Functionality |
| :---: | :--- | :--- |
| **1–4** | **Data Ingestion & EDA** | Upload any CSV/TSV, inspect shape, summary stats, distributions, missingness patterns, and cardinality. |
| **5** | **Problem Detection** | Automatic problem classification (Binary / Multi-class Classification, Regression). |
| **6** | **RAG Retrieval Benchmark** | Compare TF-IDF, Dense Semantic, and Hybrid RRF retrievers side-by-side with rank fusion diagnostics. |
| **7** | **Recommendations** | Traceable preprocessing and tuning recommendations linked directly to knowledge documents. |
| **8–9** | **Model & Search Space** | Select candidate models (Logistic, Ridge, Decision Tree, Random Forest, HistGradientBoosting) and inspect Baseline vs. RAG-guided search grids. |
| **10–11** | **Training & Evaluation** | Leakage-free `Pipeline` cross-validation with `GridSearchCV`, confusion matrices, ROC/PR curves. |
| **12** | **Baseline vs. RAG Audit** | Side-by-side comparison table, % delta improvements, and MD5 configuration hashes. |
| **13–14**| **Global & Local XAI** | Summary feature importance bar charts, observation-level SHAP waterfall / force plots. |
| **15** | **Grounded LLM Synthesis** | Hallucination-resistant natural language explanation connecting local SHAP contributions to retrieved ML literature (with raw SHAP values shown for verification). |
| **16** | **Download Audit Report** | Export a standalone HTML session report detailing all data characteristics, configurations, and results. |

---

## Screenshots

> Add the 3 PNG captures to `docs/screenshots/` (see `docs/screenshots/README.md` for capture instructions) and uncomment the image links below:
>
> `![RAG Retrieval Benchmark](docs/screenshots/01_rag_retrieval_benchmark.png)`  
> `![Baseline vs RAG Comparison](docs/screenshots/02_baseline_vs_rag_comparison.png)`  
> `![XAI Grounded Explanation](docs/screenshots/03_xai_grounded_explanation.png)`

---

## Measured Performance Gains

Results below are generated by `scripts/run_benchmark.py` (`results/benchmark.csv`) across **11 public datasets** and **5 random seeds** (`42, 0, 1, 2, 3`), comparing three independent arms on identical train/test splits:
- **Baseline**: dataset-agnostic `BaselineStrategy`
- **Strong Baseline**: non-RAG heuristics (`class_weight='balanced'`, `balanced_accuracy` for imbalanced targets, top-15 OHE, expanded grids)
- **RAG-Guided**: TF-IDF retrieval + `RecommendationEngine`

| Dataset | Type | Rows | Model | Metric | Baseline (mean ± std) | Strong Baseline (mean ± std) | RAG-Guided (mean ± std) | Delta vs Baseline | Delta vs Strong |
| :--- | :--- | ---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Breast Cancer** | binary_classification | 569 | Decision Tree | `balanced_accuracy` | `0.9355 ± 0.0171` | `0.9349 ± 0.0242` | `0.9359 ± 0.0198` | `+0.0004` | `+0.0010` |
| **Wine** | multiclass_classification | 178 | Decision Tree | `balanced_accuracy` | `0.9254 ± 0.0154` | `0.9443 ± 0.0377` | `0.9273 ± 0.0268` | `+0.0019` | `-0.0170` |
| **Iris** | multiclass_classification | 150 | Decision Tree | `balanced_accuracy` | `0.9467 ± 0.0298` | `0.9400 ± 0.0279` | `0.9400 ± 0.0279` | `-0.0067` | `+0.0000` |
| **Digits** | multiclass_classification | 1,797 | Logistic Regression | `balanced_accuracy` | `0.9682 ± 0.0050` | `0.9688 ± 0.0056` | `0.9682 ± 0.0050` | `+0.0000` | `-0.0006` |
| **Diabetes** | regression | 442 | Decision Tree Regressor | `rmse` | `65.8137 ± 5.4619` | `65.6262 ± 5.9384` | `65.6262 ± 5.9384` | `-0.1875` | `+0.0000` |
| **California Housing** | regression | 3,000 | Decision Tree Regressor | `rmse` | `0.7306 ± 0.0318` | `0.7078 ± 0.0217` | `0.7078 ± 0.0217` | `-0.0227` | `+0.0000` |
| **German Credit** | binary_classification | 1,000 | Decision Tree | `balanced_accuracy` | `0.6274 ± 0.0438` | `0.6181 ± 0.0359` | `0.6326 ± 0.0292` | `+0.0052` | `+0.0145` |
| **Pima Diabetes** | binary_classification | 768 | Decision Tree | `balanced_accuracy` | `0.7136 ± 0.0637` | `0.7185 ± 0.0736` | `0.7170 ± 0.0673` | `+0.0034` | `-0.0015` |
| **Titanic** | binary_classification | 887 | Decision Tree | `balanced_accuracy` | `0.7954 ± 0.0282` | `0.7799 ± 0.0469` | `0.7799 ± 0.0469` | `-0.0155` | `+0.0000` |
| **Adult Census** | binary_classification | 32,561 | Decision Tree | `balanced_accuracy` | `0.7658 ± 0.0090` | `0.7698 ± 0.0148` | `0.7698 ± 0.0148` | `+0.0040` | `+0.0000` |
| **Bank Marketing** | binary_classification | 45,211 | Decision Tree | `balanced_accuracy` | `0.6874 ± 0.0188` | `0.8339 ± 0.0041` | `0.8339 ± 0.0041` | `+0.1465` | `+0.0000` |

### Limitations and Findings

- **RAG automates domain-appropriate fixes rather than inventing beyond strong heuristics**: On imbalanced datasets like Bank Marketing, RAG improves balanced accuracy by `+0.1465` over the naive baseline (`0.6874` -> `0.8339`), but ties the Strong Baseline (`0.8339`) because both apply `class_weight='balanced'` and `balanced_accuracy` CV scoring.
- **Small or clean datasets show minimal or negative differences**: On Wine (`178` rows), Iris (`150` rows), and Titanic (`887` rows), expanding the hyperparameter grid or capping OHE categories does not beat—and can slightly trail—the baseline (`-0.0170` vs Strong Baseline on Wine; `-0.0155` vs Baseline on Titanic, where raw `Name` text features remain unless excluded by the user).
- **Pure-leaf ROC-AUC identity**: On Bank Marketing (single-seed `random_state=42` run), the baseline Decision Tree selected `max_depth=None, min_samples_leaf=1`, emitting crisp `{0.0, 1.0}` probabilities where `ROC-AUC == Balanced Accuracy == 0.7015` by mathematical identity.
- **Adult Census baseline clarification**: With the repository's `BaselineStrategy` grid (`max_depth=[5, 10, None]`), Adult Census achieves `0.8541` accuracy (`0.7658 ± 0.0090` balanced accuracy across 5 seeds), matching RAG (`0.7698 ± 0.0148`) within 0.4 pp.

---

## Privacy & Local Execution

- **Zero Cloud Leakage by Default**: When configured with Ollama, no data, metadata, or queries ever leave your machine.
- **Remote Data Guard**: Remote API endpoints will reject sending dataset metadata unless explicitly opted in via `LLM_ALLOW_REMOTE_DATA=true`.

---

## Contributing

Contributions are welcome! Please feel free to open an issue or submit a pull request:

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Run tests to ensure 100% pass rate (`pytest tests/`)
5. Push to the Branch (`git push origin feature/AmazingFeature`)
6. Open a Pull Request

---

## License

Distributed under the MIT License. See `LICENSE` for more information.
