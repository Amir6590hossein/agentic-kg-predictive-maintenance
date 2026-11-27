# MAS-KG-SLM — Multi-Agent Knowledge-Graph Fault Diagnostic Reasoning

On-premise IIoT predictive-maintenance pipeline: envelope-spectrum telemetry gating →
ranked knowledge-graph subgraph retrieval → reportable subgraph pruning →
local 4-bit SLM (Qwen2.5-3B) → MLflow tracking + HTML/Streamlit review.

## Architecture (what the code actually does)

```
signal window (.mat / synthetic)
      │
      ▼  src/kg_builder.py :: TelemetryFeatureSummarizer
band-pass → Hilbert envelope → Hann → zero-padded FFT
BPFO/BPFI/BSF/FTF derived from 6203 geometry × shaft speed
robust z-score vs per-channel healthy baseline  ──► anomaly gate
      │
      ▼  src/agents.py :: OrchestratorAgent (event-driven)
DataRetrieverAgent
   ├─ ICL NER + intent recognition        (src/llm_engine.py)
   ├─ entity linking (cosine / FAISS)     (src/retrieval.py)
   ├─ path + neighbour + fuzzy retrieval, ALL semantically ranked
   └─ index-based pruning with explicit status report
RCAAnalyzerAgent      → 4 labelled lines + [P#] citations
SolutionPlannerAgent  → ≤6 numbered steps + [P#] citations
      │
      ▼  src/tracking.py
entity-level precision/recall/F1, citation metrics, fallback flags,
ground-truth hits, latency → MLflow (SQLite) + JSON artifacts
      │
      ▼  src/dashboard.py / app.py
```

## Claim audit (read this before citing the project)

| Component | Status |
|---|---|
| NetworkX knowledge graph | **implemented**, runtime store |
| Semantic path ranking | **implemented** (`rank_paths`, cosine) |
| FAISS | **implemented, optional** (`use_faiss=True`, `IndexFlatIP`) |
| Qwen2.5-3B NF4 4-bit | **implemented** (bitsandbytes, inference only) |
| SFT / RFT / LoRA fine-tuning | **NOT implemented** — inference + prompting only |
| Neo4j | **dependency only** — no driver calls; NetworkX is the store |
| LangChain | **dependency only** — no imports yet |
| Paderborn Bearing | **real `.mat` loader implemented**; needs the dataset mounted |
| AI4I 2020 | **real tabular loader + failure-flag ground truth**; the vibration window is an explicitly labelled **surrogate** |
| Pump cavitation case | **synthetic**, no public dataset behind it |

Every signal carries `signal_provenance` and `detection_eval_valid`.
**Never report detection performance from a surrogate/synthetic window.**

## Metric definitions

| Metric | Meaning |
|---|---|
| `entity_grounding_score` | F1 over canonical KG entity IDs (exact-phrase + numeric-suffix aliases) |
| `entity_grounding_precision` | share of mentioned KG entities that are inside the pruned evidence |
| `entity_grounding_recall` | share of pruned entities actually used in the answer |
| `legacy_token_grounding_score` | the OLD bag-of-tokens recall, kept only for before/after auditing |
| `path_citation_rate` | share of pruned paths cited as `[P#]` |
| `citation_hallucination_rate` | share of cited path IDs that do not exist |
| `prune_fallback_used` | 1 when the SLM did not produce parseable selections |
| `gt_*_hit` | dataset-label agreement (see `gt_verified_fields`) |

**Known limitation:** entity matching is phrase-based and cannot detect negation.
`gt_root_cause_hit == 1` means "mentioned", not "correctly asserted".

## Local quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # install torch separately for your CUDA
pytest -q
python main.py --mock                    # CPU-safe, no weights downloaded
python main.py --cases 8                 # real data if mounted
streamlit run app.py
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db
```

## CLI

```bash
python main.py --mock --cases 3
python main.py --cases 10 --use-faiss
python main.py --sweep --thresholds 0.35,0.45,0.55 --top-k 6,12 --mock
python main.py --no-4bit                 # fp16 3B (~6.2 GB) also fits a T4
python main.py --force                   # bypass gate for labelled faults only
```

Outputs in `artifacts/`: `benchmark_summary.json`, `suite_metrics.json`,
`sweep_results.json`, `diagnostic_dashboard.html`, `industrial_fault_kg.json`, `mlflow.db`.

## Dataset placement

```bash
export PADERBORN_ROOT=/path/to/paderborn     # contains K001/, KA01/, KI01/ ...
export AI4I_CSV=/path/to/ai4i2020.csv
```
Without these, the loader falls back to clearly-labelled synthetic windows.

## Signal-processing caveats

* A 0.1 s window at 64 kHz gives **10 Hz** envelope resolution: BPFO vs BPFI are
  separable, ±fr sidebands are **not**. Use ≥0.5 s for sideband analysis
  (`--window-size 32000`).
* Default baselines use **scale-free** features (kurtosis / crest / impulse), so
  real signals in physical units are never compared to synthetic amplitudes.
* For real data, calibrate from healthy `K0xx` runs (done automatically by
  `main.py`, or via the Streamlit button).

## Repository layout

```
app.py  main.py  requirements.txt  requirements-kaggle.txt
src/    config.py data_loaders.py kg_builder.py retrieval.py
        llm_engine.py agents.py tracking.py dashboard.py
tests/  test_pipeline.py
tools/  project_analyzer_gui.py      # notebook generator (dev tool, not runtime)
```

## References

* Ma et al., *FDRKG-LLM*, Int. J. Production Research, 2025 — KG retrieval + correction.
* Shi et al., Ericsson, arXiv:2511.00651 — MAS, SLM solution planner, HITL.
* Stanzione et al., *SHAD*, NeurIPS 2026 — detection / explanation / interpretation split.