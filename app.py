"""Real-time IIoT anomaly monitor + MAS KG diagnosis dashboard (Streamlit).

Changes vs. v1
--------------
* CUDA guard: the real 3B SLM cannot be selected on CPU (v1 silently loaded fp32).
* MAS calls are throttled (config.stream_min_diagnosis_interval_sec); telemetry
  ticks stay cheap, so a 90 s pipeline no longer freezes a 2 s refresh loop.
* Stale results are cleared when the regime / data source changes.
* Pruning status badge (ok / FALLBACK / skipped) + retrieval report exposed.
* Envelope spectrum, bearing-order match table and anomaly reasons shown.
* Optional real Paderborn replay + healthy-baseline calibration.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.agents import (
    DataRetrieverAgent,
    DiagnosticContext,
    OrchestratorAgent,
    RCAAnalyzerAgent,
    SolutionPlannerAgent,
)
from src.config import get_config
from src.data_loaders import IndustrialDatasetAdapter
from src.kg_builder import (
    HealthyBaseline,
    IndustrialKnowledgeGraph,
    TelemetryFeatureSummarizer,
    register_baseline,
)
from src.llm_engine import InformationExtractorAndCorrector, LocalSLMEngine
from src.retrieval import SubgraphRetriever
from src.tracking import DiagnosticExperimentTracker

st.set_page_config(page_title="MAS-KG Live Industrial Anomaly Monitor", layout="wide")

REGIMES = [
    "Normal Operation",
    "Bearing Outer Race Fault (BPFO)",
    "Pump Cavitation & Heat",
    "Rotor Overstrain & Thermal Spike (AI4I 2020)",
]


@st.cache_resource(show_spinner="Loading KG, retriever and SLM...")
def initialize_system(use_mock: bool, cfg_key: str) -> Dict[str, Any]:
    cfg = get_config()
    kg = IndustrialKnowledgeGraph()
    kg.build_default_industrial_kg()
    kg.save_to_json(cfg.kg_storage_path)

    retriever = SubgraphRetriever(graph=kg.graph, **cfg.retrieval_kwargs())
    slm = LocalSLMEngine(mock_mode=use_mock, **cfg.slm_kwargs())
    extractor = InformationExtractorAndCorrector(
        slm, cfg.entity_types, **cfg.extractor_kwargs()
    )
    orchestrator = OrchestratorAgent(
        retriever_agent=DataRetrieverAgent(
            retriever, extractor, max_candidate_paths=cfg.max_candidate_paths
        ),
        rca_agent=RCAAnalyzerAgent(slm),
        planner_agent=SolutionPlannerAgent(slm),
        anomaly_gate=cfg.anomaly_gate,
    )
    tracker = DiagnosticExperimentTracker(
        tracking_uri=cfg.mlflow_tracking_uri,
        experiment_name=cfg.mlflow_experiment_name,
        kg_entity_vocab=list(kg.graph.nodes()),
    )
    return {"cfg": cfg, "orchestrator": orchestrator, "tracker": tracker, "kg": kg.graph}


def generate_live_window(regime: str, tick: int, n: int, fs: float) -> Dict[str, Any]:
    t = np.linspace(0.0, n / fs, n, endpoint=False)
    rng = np.random.default_rng(seed=100 + tick)
    noise = rng.normal(0.0, 0.25, size=n)
    if regime == "Normal Operation":
        sig = 0.6 * np.sin(2 * np.pi * 50 * t) + noise
        channel = "drive_end_vibration_acc"
        query = "Routine vibration check on Drive_End_Bearing_6203."
        rpm = 1500.0
    elif regime == "Bearing Outer Race Fault (BPFO)":
        sig = np.sin(2 * np.pi * 120 * t) + noise
        sig[::150] += 8.5
        channel = "drive_end_vibration_acc"
        query = ("Abnormal high-frequency vibration impulses and BPFO harmonic peak "
                 "detected on Drive_End_Bearing_6203. Identify root cause and remediation.")
        rpm = 1500.0
    elif regime == "Pump Cavitation & Heat":
        sig = 0.8 * np.sin(2 * np.pi * 60 * t) + rng.normal(0.0, 1.45, size=n)
        channel = "pump_casing_acoustic_sensor"
        query = ("Excessive casing heat and acoustic noise observed in Centrifugal_Pump_Unit "
                 "hydraulic impeller assembly. Diagnose root cause and maintenance plan.")
        rpm = 1450.0
    else:
        sig = 1.9 * np.sin(2 * np.pi * 95 * t) + 0.7 * np.sin(2 * np.pi * 285 * t) + noise
        sig[::220] += 7.2
        channel = "rotor_torque_and_thermal_sensor"
        query = ("Elevated process temperature and torque spike detected on Rotor_Shaft_Coupling "
                 "in Induction_Motor_Rig. Diagnose overstrain failure and remediation.")
        rpm = 1365.0
    return {"signal": sig, "channel": channel, "query": query, "rpm": rpm,
            "meta": {"signal_provenance": "synthetic_calibrated",
                     "detection_eval_valid": False, "label_source": "synthetic_design"}}


@st.cache_data(show_spinner="Scanning Paderborn .mat files...")
def load_replay_cases(window_size: int, max_per_class: int = 3) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    queries = {
        "healthy": "Routine vibration check on Drive_End_Bearing_6203.",
        "outer_race": ("Abnormal high-frequency vibration impulses and BPFO harmonic peak "
                       "on Drive_End_Bearing_6203. Identify root cause and remediation."),
        "inner_race": ("Amplitude-modulated vibration noise with BPFI sidebands on "
                       "Drive_End_Bearing_6203. Identify root cause and remediation."),
        "combined": ("Broadband vibration damage on Drive_End_Bearing_6203 affecting both "
                     "races. Provide diagnosis and remediation."),
    }
    for path in IndustrialDatasetAdapter.find_paderborn_files():
        meta = IndustrialDatasetAdapter.parse_paderborn_metadata(path)
        damage = meta.get("damage_class")
        if damage not in queries or counts.get(damage, 0) >= max_per_class:
            continue
        try:
            sig, field_path = IndustrialDatasetAdapter._load_mat_signal(str(path))
        except Exception:
            continue
        if sig.size < window_size:
            continue
        start = int((sig.size - window_size) * 0.25)
        meta.update({"signal_provenance": "real_paderborn", "detection_eval_valid": True,
                     "label_source": "paderborn_bearing_code", "mat_field_path": field_path})
        cases.append({"signal": sig[start:start + window_size].copy(),
                      "channel": "drive_end_vibration_acc",
                      "query": queries[damage],
                      "rpm": float(meta.get("speed_rpm", 1500)),
                      "meta": meta,
                      "label": f"{damage} / {path.name}"})
        counts[damage] = counts.get(damage, 0) + 1
    return cases


def calibrate_real_baseline(window_size: int, fs: float) -> Optional[HealthyBaseline]:
    windows: List[np.ndarray] = []
    for path in IndustrialDatasetAdapter.find_paderborn_files():
        meta = IndustrialDatasetAdapter.parse_paderborn_metadata(path)
        if meta.get("damage_class") != "healthy":
            continue
        try:
            sig, _ = IndustrialDatasetAdapter._load_mat_signal(str(path))
        except Exception:
            continue
        if sig.size < window_size:
            continue
        for offset in (0.2, 0.4, 0.6):
            start = int((sig.size - window_size) * offset)
            windows.append(sig[start:start + window_size])
        if len(windows) >= 18:
            break
    if len(windows) < 3:
        return None
    baseline = HealthyBaseline.from_windows(
        "drive_end_vibration_acc", windows, fs,
        calibration_source="real_paderborn_healthy", scale_free_only=False,
    )
    register_baseline(baseline)
    return baseline


def prune_badge(report: Dict[str, Any]) -> None:
    status = str(report.get("status", "unknown"))
    if report.get("fallback_used"):
        st.error(f"Pruning FALLBACK: {status} — evidence selection was NOT performed by the SLM.")
    elif status == "ok":
        st.success(f"Pruning OK: {report.get('n_kept', 0)}/{report.get('n_candidates', 0)} paths kept.")
    elif status == "ok_empty":
        st.warning("Pruning OK but no path was judged relevant (empty evidence).")
    elif status.startswith("skipped"):
        st.info(f"Pipeline skipped: {status}")
    else:
        st.info(f"Pruning status: {status}")


def main() -> None:
    st.title("Real-Time IIoT Anomaly Detection & Multi-Agent KG Diagnosis")
    st.caption("Envelope-spectrum telemetry gating + ranked KG retrieval + local SLM + MLflow")

    cuda_available = torch.cuda.is_available()
    st.sidebar.header("Control Panel")
    if not cuda_available:
        st.sidebar.warning("No CUDA device: the real Qwen2.5-3B is disabled (fp32 CPU ~12 GB RAM).")
    use_mock = st.sidebar.checkbox(
        "Deterministic Mock SLM (CPU friendly)",
        value=not cuda_available,
        disabled=not cuda_available,
    )
    use_mock = bool(use_mock or not cuda_available)

    cfg = get_config()
    system = initialize_system(use_mock, f"{use_mock}|{cfg.max_new_tokens}|{cfg.use_faiss}")
    cfg = system["cfg"]
    orchestrator: OrchestratorAgent = system["orchestrator"]
    tracker: DiagnosticExperimentTracker = system["tracker"]

    replay_cases = load_replay_cases(cfg.live_window_samples)
    sources = ["Synthetic simulator"] + (["Paderborn replay (real)"] if replay_cases else [])
    data_source = st.sidebar.radio("Telemetry source", sources, index=0)
    regime = st.sidebar.selectbox("Simulated regime", REGIMES, index=0,
                                   disabled=data_source != "Synthetic simulator")

    stream_active = st.sidebar.toggle("Enable live stream", value=False)
    refresh_sec = st.sidebar.slider("Refresh interval (s)", 0.5, 5.0, cfg.stream_refresh_sec, 0.5)
    throttle_sec = st.sidebar.slider("Min seconds between MAS runs", 5.0, 180.0,
                                     cfg.stream_min_diagnosis_interval_sec, 5.0)
    force = st.sidebar.checkbox("Force diagnosis (bypass anomaly gate)", value=False)
    log_to_mlflow = st.sidebar.checkbox("Log to MLflow", value=True)

    if data_source == "Paderborn replay (real)":
        if st.sidebar.button("Calibrate baseline from healthy Paderborn"):
            baseline = calibrate_real_baseline(cfg.live_window_samples, cfg.sampling_rate_hz)
            if baseline is None:
                st.sidebar.error("Need >= 3 healthy windows (K0xx files) to calibrate.")
            else:
                st.session_state.real_baseline = baseline
                st.sidebar.success(f"Baseline calibrated on {baseline.n_windows} real windows.")

    for key, default in (("tick", 0), ("history", []), ("last_ctx", None),
                         ("last_run_id", None), ("last_mas_ts", 0.0),
                         ("source_key", None), ("real_baseline", None)):
        st.session_state.setdefault(key, default)

    source_key = f"{data_source}|{regime}"
    if st.session_state.source_key != source_key:
        st.session_state.source_key = source_key
        st.session_state.last_ctx = None
        st.session_state.last_run_id = None
        st.session_state.history = []

    col_a, col_b = st.columns([1, 5])
    step_clicked = col_a.button("Sample next window", use_container_width=True)
    if col_b.button("Reset buffer"):
        for key, value in (("tick", 0), ("history", []), ("last_ctx", None),
                           ("last_run_id", None), ("last_mas_ts", 0.0)):
            st.session_state[key] = value

    if not (step_clicked or stream_active):
        st.info("Select a source and press 'Sample next window' or enable the live stream.")
        return

    st.session_state.tick += 1
    if data_source == "Synthetic simulator":
        window = generate_live_window(regime, st.session_state.tick,
                                      cfg.live_window_samples, cfg.sampling_rate_hz)
        label = regime
    else:
        window = dict(replay_cases[(st.session_state.tick - 1) % len(replay_cases)])
        label = window["label"]

    baseline = st.session_state.real_baseline if data_source != "Synthetic simulator" else None
    indicators = TelemetryFeatureSummarizer.extract_signal_indicators(
        window["signal"], channel_name=window["channel"],
        sampling_rate=cfg.sampling_rate_hz, rpm=window["rpm"],
        baseline=baseline, signal_provenance=window["meta"].get("signal_provenance"),
    )

    st.session_state.history.append({
        "Window": st.session_state.tick, "RMS": indicators["rms"],
        "Kurtosis": indicators["kurtosis"], "Crest_Factor": indicators["crest_factor"],
        "Anomaly": int(indicators["anomaly_detected"]),
    })
    st.session_state.history = st.session_state.history[-cfg.stream_history_len:]

    st.caption(f"Source: {data_source} — {label}")
    k = st.columns(6)
    k[0].metric("Status", "ANOMALY" if indicators["anomaly_detected"] else "NORMAL")
    k[1].metric("RMS", f"{indicators['rms']:.4f}")
    k[2].metric("Kurtosis", f"{indicators['kurtosis']:.2f}")
    k[3].metric("Crest", f"{indicators['crest_factor']:.2f}")
    k[4].metric("Dominant f (Hz)", f"{indicators['dominant_freq_hz']:.1f}")
    k[5].metric("Anomaly score", f"{indicators['anomaly_score']:.3f}")
    st.caption(
        f"detection_mode={indicators['detection_mode']} | baseline={indicators['baseline_source']} "
        f"| rpm={indicators['rpm_used']} ({indicators['rpm_source']}) "
        f"| provenance={indicators['signal_provenance']}"
    )
    if indicators.get("resolution_warning"):
        st.warning(indicators["resolution_warning"])

    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"Waveform ({window['channel']})")
        st.line_chart(pd.DataFrame({"Amplitude": window["signal"][:800]}), height=220)
    with c2:
        st.subheader("Kurtosis & crest trend")
        hist = pd.DataFrame(st.session_state.history).set_index("Window")
        st.line_chart(hist[["Kurtosis", "Crest_Factor"]], height=220)

    with st.expander("Envelope spectrum & bearing-order matching", expanded=False):
        char = indicators["bearing_characteristic_hz"]
        st.write({key: f"{value:.2f} Hz" for key, value in char.items()})
        if indicators["envelope_peaks"]:
            st.dataframe(pd.DataFrame(indicators["envelope_peaks"]), use_container_width=True)
        per_fault = indicators["bearing_match"].get("per_fault", {})
        if per_fault:
            st.dataframe(
                pd.DataFrame([{"fault": key, **value} for key, value in per_fault.items()]),
                use_container_width=True,
            )
        if indicators["anomaly_reasons"]:
            st.write("Trigger reasons:", indicators["anomaly_reasons"])
        if indicators["z_scores"]:
            st.write("z-scores:", indicators["z_scores"])

    now = time.time()
    since_last = now - st.session_state.last_mas_ts
    should_run = indicators["anomaly_detected"] or force
    throttled = stream_active and not step_clicked and since_last < throttle_sec

    if should_run and not throttled:
        with st.spinner("Running multi-agent diagnostic pipeline..."):
            ctx: DiagnosticContext = orchestrator.diagnose(
                query=window["query"], signal_window=window["signal"],
                channel_name=window["channel"], sampling_rate=cfg.sampling_rate_hz,
                ground_truth=window["meta"], force=force,
            )
        ctx.telemetry_summary["dataset_metadata"] = window["meta"]
        st.session_state.last_ctx = ctx
        st.session_state.last_mas_ts = now
        if log_to_mlflow:
            st.session_state.last_run_id = tracker.log_diagnostic_run(
                run_name=f"live_{st.session_state.tick}",
                params={"source": data_source, "regime": label,
                        "slm_mode": "mock" if use_mock else cfg.slm_model_name,
                        "window_id": st.session_state.tick},
                ctx=ctx,
            )
    elif should_run and throttled:
        st.info(f"Anomaly active — MAS throttled, next run in {throttle_sec - since_last:.0f}s.")
    else:
        st.success("Nominal telemetry. MAS reasoning on standby.")

    if st.session_state.last_ctx is None:
        return

    ctx = st.session_state.last_ctx
    metrics = tracker.compute_grounding_metrics(ctx)
    st.divider()
    st.subheader("Multi-Agent Reasoning & KG Grounding")
    prune_badge(ctx.prune_report)

    m = st.columns(5)
    m[0].metric("Pruned paths", int(metrics["pruned_paths_count"]))
    m[1].metric("Noise reduction", f"{metrics['pruning_reduction_ratio']:.1%}")
    m[2].metric("Grounding F1", f"{metrics['entity_grounding_score']:.4f}")
    m[3].metric("Path citation", f"{metrics['path_citation_rate']:.2f}")
    m[4].metric("Latency (s)", f"{ctx.step_latencies_sec.get('total_pipeline', 0.0):.2f}")
    st.caption(
        f"legacy token score={metrics['legacy_token_grounding_score']:.4f} | "
        f"precision={metrics['entity_grounding_precision']:.3f} | "
        f"recall={metrics['entity_grounding_recall']:.3f}"
    )
    if st.session_state.last_run_id:
        st.caption(f"MLflow run: {st.session_state.last_run_id}")

    with st.expander("Verified KG reasoning paths", expanded=True):
        for idx, path in enumerate(ctx.pruned_paths):
            st.code(f"[P{idx}] {path}", language="text")
    with st.expander("Retrieval report", expanded=False):
        st.json(ctx.retrieval_report)

    o1, o2 = st.columns(2)
    o1.markdown("#### Root Cause Analysis")
    o1.info(ctx.rca_report or "—")
    o2.markdown("#### Maintenance Action Plan")
    o2.warning(ctx.remediation_plan or "—")

    if stream_active:
        time.sleep(refresh_sec)
        st.rerun()


if __name__ == "__main__":
    main()