# MAS-KG-SLM: Multi-Agent Knowledge-Graph Fault Diagnostic Reasoning for IIoT

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%204--bit%20NF4-ee4c2c.svg)](https://pytorch.org/)
[![MLflow](https://img.shields.io/badge/MLflow-Live%20DagsHub%20UI-0194e2.svg)](https://dagshub.com/Amirhosseinamjadian1382/agentic-kg-predictive-maintenance.mlflow/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit%20Live%20Monitor-ff4b4b.svg)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Container-Docker%20Ready-2496ed.svg)](Dockerfile)
[![Tests](https://img.shields.io/badge/Pytest-57%20Passed-2ea44f.svg)](tests/test_pipeline.py)

An end-to-end, **on-premise Industrial IoT (IIoT) predictive maintenance and root-cause analysis (RCA) pipeline** for rotating machinery. It combines physics-grounded **envelope-spectrum anomaly gating**, **semantically ranked Knowledge Graph (KG) subgraph retrieval**, **reportable subgraph pruning**, and a **4-bit quantized local Small Language Model (`Qwen2.5-3B-Instruct`)** orchestrated by a **Multi-Agent System (MAS)**—with full **MLOps** experiment tracking, artifact lineage, Docker containerization, and a live Streamlit monitoring dashboard.

---

## System Architecture

```text
Raw Sensor Window (Paderborn .mat / AI4I 2020 / Live Stream)
      │
      ▼  src/kg_builder.py :: TelemetryFeatureSummarizer
Band-Pass Filter (1–5 kHz) → Hilbert Envelope → Hann Window → Zero-Padded FFT
6203 Bearing Geometry Orders (BPFO 3.05x / BPFI 4.95x / BSF / FTF)
Robust z-score vs. Calibrated Healthy Baseline ──► Event-Driven Anomaly Gate
      │  (Nominal telemetry skipped; anomalous windows trigger MAS)
      ▼  src/agents.py :: OrchestratorAgent
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. DataRetrieverAgent                                                   │
│    ├─ In-Context NER & Intent Recognition (src/llm_engine.py)           │
│    ├─ Entity Linking via Cosine Similarity / Optional FAISS             │
│    ├─ Path, Neighbor & Fuzzy Subgraph Retrieval (src/retrieval.py)      │
│    └─ Index-Based Subgraph Pruning (preserves caused_by & resolved_by)  │
│ 2. RCAAnalyzerAgent      → Structured 4-line RCA with [P#] citations    │
│ 3. SolutionPlannerAgent  → ≤6-step Maintenance Plan with [P#] citations │
└─────────────────────────────────────────────────────────────────────────┘
      │
      ▼  src/tracking.py :: DiagnosticExperimentTracker
Entity-Level Precision/Recall/F1, Path Citation Rate, Latency & Lineage
→ DagsHub MLflow / Local SQLite + YAML & KG JSON Artifacts
      │
      ▼  src/dashboard.py & app.py
Static HTML Engineering Report + Live Streamlit Edge Dashboard (ngrok)
```

---

## Verified Benchmark Results (Kaggle GPU T4 — `Qwen2.5-3B-Instruct` 4-bit NF4)


Evaluated with real **Paderborn Bearing** vibration signals (2,560 `.mat` files discovered; baseline calibrated on 18 real healthy `K0xx` windows) and **AI4I 2020** failure records, logged directly to **[DagsHub MLflow Live UI](https://dagshub.com/Amirhosseinamjadian1382/agentic-kg-predictive-maintenance.mlflow/)**:
| Metric | Value | Notes |
|---|---|---|
| **Automated Test Suite (`pytest`)** | **57 / 57 Passed** | Unit, parser, signal-processing, and E2E integration tests |
| **Fault Mode Ground-Truth Accuracy** | **100.0%** (`1.0000`) | Verified across Paderborn BPFO, Pump Cavitation, and AI4I HDF/OSF |
| **Path Citation Rate (`[P#]`)** | **100.0%** (`1.0000`) | Every pruned KG reasoning path explicitly cited in outputs |
| **Subgraph Noise Reduction** | **81.97%** | Clean pruning ratio without fallback (e.g., 11 → 1 path on Paderborn) |
| **SLM Parse Fallback Rate** | **0.00%** (`0.0000`) | Zero NER or pruning JSON parse failures on 4-bit Qwen2.5-3B |
| **End-to-End Pipeline Latency** | **23.5s – 32.9s** | Full multi-agent inference per anomalous window on a single T4 GPU |

---

## MLOps & Engineering Capabilities

* **Centralized YAML Configuration (`configs/pipeline_config.yaml`):** Single source of truth for model hyperparameters, retrieval thresholds, anomaly gate limits, and tracking backends with environment-variable overrides.
* **Cloud Experiment Tracking & Lineage (`src/tracking.py`):** Native integration with **DagsHub MLflow** (with automatic fallback to local SQLite). Logs parameters, entity-level grounding F1, citation hallucination rates, step latencies, and versions `pipeline_config.yaml`, `industrial_fault_kg.json`, and JSON diagnostic reports per run.
* **Containerization (`Dockerfile`):** Production-ready `python:3.11-slim` container with healthcheck exposing the live Streamlit dashboard on port `8501`.
* **Automated CI (`.github/workflows/ci.yml`):** GitHub Actions workflow validating YAML configuration, running all 57 `pytest` checks, and executing an end-to-end mock CLI smoke test on every push.
* **Live Edge Demo (`app.py` & `scripts/run_kaggle_demo.py`):** Real-time waveform & kurtosis/crest monitoring, envelope-spectrum inspection, Paderborn `.mat` replay, and one-command public tunneling via `pyngrok` on Kaggle.

---

## Quick Start

### 1. Local / Docker Execution

```bash
# Clone the repository
git clone https://github.com/Amir6590hossein/agentic-kg-predictive-maintenance.git
cd agentic-kg-predictive-maintenance

# Install dependencies & run automated tests
pip install -r requirements.txt
python -m pytest -q

# Run CPU-safe mock benchmark (no GPU or weights required)
python main.py --mock --cases 3

# Launch live Streamlit dashboard
streamlit run app.py
```

**Run via Docker:**
```bash
docker build -t mas-kg-slm .
docker run -p 8501:8501 mas-kg-slm
```

### 2. Kaggle GPU T4 Execution (with DagsHub MLflow & Ngrok)

1. Attach the **Paderborn Bearing** and **AI4I 2020** datasets to your Kaggle notebook and enable **GPU T4** + **Internet**.
2. Add your secrets under **Add-ons → Secrets**: `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`, and `NGROK_AUTHTOKEN`.
3. Run the following cells:

```bash
# Install lightweight Kaggle-only extras (preserves Kaggle's pre-compiled CUDA PyTorch)
!pip install -q mlflow bitsandbytes accelerate streamlit pyngrok pyyaml

# Run real 4-bit Qwen2.5-3B benchmark and log to DagsHub MLflow
!python main.py --cases 3

# Launch public Streamlit dashboard via ngrok
!PYTHONPATH=. python scripts/run_kaggle_demo.py
```

---

## Implementation Transparency (Claim Audit)

| Component | Status |
|---|---|
| **NetworkX Knowledge Graph** | **Implemented** — runtime typed directed KG with 6203 bearing geometry metadata |
| **Semantic Path Ranking & FAISS** | **Implemented** — cosine ranking (`rank_paths`) + optional `IndexFlatIP` (`--use-faiss`) |
| **Qwen2.5-3B-Instruct (4-bit NF4)** | **Implemented** — local `bitsandbytes` inference + In-Context Learning (no SFT/RFT training) |
| **Paderborn Bearing Dataset** | **Implemented** — real `.mat` (`mat_struct`) vibration loader + healthy baseline calibration |
| **AI4I 2020 Dataset** | **Implemented** — real tabular failure-flag ground truth + explicitly labeled surrogate waveform |
| **MLflow / DagsHub / Docker / CI** | **Implemented** — remote tracking, artifact lineage, Dockerfile, and GitHub Actions |

---

## Repository Structure

```text
.
├── app.py                        # Live Streamlit IIoT anomaly monitor & MAS dashboard
├── main.py                       # CLI batch benchmark & hyperparameter sweep runner
├── Dockerfile                    # Production container definition
├── requirements.txt              # Full dependency specification
├── configs/
│   └── pipeline_config.yaml      # Centralized MLOps & pipeline configuration
├── scripts/
│   └── run_kaggle_demo.py        # Kaggle Secrets + Streamlit + ngrok launcher
├── src/
│   ├── config.py                 # YAML + Env + CLI configuration loader
│   ├── data_loaders.py           # Real Paderborn (.mat) & AI4I 2020 adapters
│   ├── kg_builder.py             # Industrial KG & Hilbert envelope-spectrum analyzer
│   ├── retrieval.py              # Path, Neighbor, Fuzzy retrieval + semantic ranking
│   ├── llm_engine.py             # 4-bit Qwen2.5-3B engine, ICL NER & index-based pruning
│   ├── agents.py                 # Event-driven Multi-Agent System (Orchestrator/RCA/Planner)
│   ├── tracking.py               # MLflow/DagsHub logger & entity-level grounding metrics
│   └── dashboard.py              # Static HTML engineering report generator
├── tests/
│   └── test_pipeline.py          # 57 automated unit & integration tests
└── .github/workflows/ci.yml      # GitHub Actions CI pipeline
```

---

## References

* **Ma et al. (2025):** *A knowledge-graph enhanced large language model-based fault diagnostic reasoning and maintenance decision support pipeline towards industry 5.0 (FDRKG-LLM)*, International Journal of Production Research.
* **Shi et al. (2026):** *Leveraging Multi-Agent System (MAS) and Fine-Tuned Small Language Models (SLMs) for Automated Telecom Network Troubleshooting*, Ericsson, arXiv:2511.00651.
* **Stanzione et al. (2026):** *Detect, Explain, Interpret: An End-to-End Benchmark for Time Series Anomaly Detection, Explainability and Interpretability (SHAD)*, NeurIPS 2026.