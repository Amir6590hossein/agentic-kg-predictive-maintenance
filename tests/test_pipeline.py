"""Unit / integration tests for the MAS-KG fault diagnosis pipeline.

Focus of this revision
----------------------
* Parser robustness against REAL 3B-model output: prose wrappers, ```json fences,
  extra whitespace, unicode arrows.
* Explicit assertions on prune fallback flags (the v1 silent-failure bug).
* `ok_empty` distinguished from parse failure.
* Case-insensitive AI4I discovery + missing-column guard + failure-flag ground truth.
* Semantic (not alphabetical) path ranking regression test.
* Grounding-metric regression: legacy token recall == 1.0 while the answer is wrong.
* Full isolation via tmp_path (no writes into the real artifacts/ directory).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import src.kg_builder as kgb
from src.agents import (
    DataRetrieverAgent,
    DiagnosticContext,
    OrchestratorAgent,
    RCAAnalyzerAgent,
    SolutionPlannerAgent,
)
from src.config import get_config
from src.dashboard import DashboardDisplayAgent
from src.data_loaders import IndustrialDatasetAdapter
from src.kg_builder import (
    BearingGeometry,
    HealthyBaseline,
    IndustrialKnowledgeGraph,
    TelemetryFeatureSummarizer,
    register_baseline,
)
from src.llm_engine import (
    InformationExtractorAndCorrector,
    LocalSLMEngine,
    extract_json_array,
)
from src.retrieval import SubgraphRetriever
from src.tracking import (
    DiagnosticExperimentTracker,
    aggregate_suite_metrics,
    compute_grounding_metrics,
)


# --------------------------------------------------------------- isolation


@pytest.fixture(autouse=True)
def cfg(tmp_path, monkeypatch):
    """Anchor every path to tmp_path and neutralise module-level caches."""
    config = get_config(
        artifacts_dir=tmp_path / "artifacts",
        kg_storage_path=tmp_path / "artifacts" / "kg.json",
        mlflow_db_path=tmp_path / "artifacts" / "mlflow.db",
    )
    monkeypatch.setattr(kgb, "_cfg", lambda: config)
    monkeypatch.chdir(tmp_path)
    kgb._default_baselines.cache_clear()
    kgb.BASELINE_REGISTRY.clear()
    IndustrialDatasetAdapter._load_mat_signal.cache_clear()
    yield config
    kgb._default_baselines.cache_clear()
    kgb.BASELINE_REGISTRY.clear()


@pytest.fixture
def kg():
    builder = IndustrialKnowledgeGraph()
    builder.build_default_industrial_kg()
    return builder


@pytest.fixture
def retriever(cfg, kg):
    """Skip (not fail) when the embedding model cannot be downloaded."""
    try:
        return SubgraphRetriever(graph=kg.graph, **cfg.retrieval_kwargs())
    except Exception as exc:  # offline environment
        pytest.skip(f"Embedding model unavailable: {exc}")


class ScriptedSLM:
    """Deterministic stand-in that mimics real-model formatting quirks."""

    def __init__(self, ner=None, intent=None, prune=None, rca=None, plan=None):
        self.ner = ner if ner is not None else '["Drive_End_Bearing_6203", "BPFO_Harmonic_Peak_3.05x"]'
        self.intent = intent if intent is not None else '["root_cause", "remediation_action"]'
        self.prune = prune if prune is not None else "[0]"
        self.rca = rca if rca is not None else (
            "Component: Outer Race [P0]. Fault Mode: Outer Race Spalling [P0]. "
            "Root Cause: Cyclic Fatigue And Lubrication Starvation [P0]. Criticality: High."
        )
        self.plan = plan if plan is not None else (
            "1. Replace 6203 bearing and flush grease [P0]. 2. Re-check vibration [P0]."
        )
        self.last_generation_stats = {"generated_tokens": 42, "hit_token_cap": False}
        self.calls = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        s = system_prompt.lower()
        self.calls.append(s[:40])
        if "retrieval evaluator" in s:
            return self.prune
        if "named entity recognition" in s:
            return self.ner
        if "intent recognition" in s:
            return self.intent
        if "root cause analysis" in s:
            return self.rca
        if "solution planner" in s:
            return self.plan
        return "[]"


def make_orchestrator(retriever, slm, cfg, anomaly_gate=True):
    extractor = InformationExtractorAndCorrector(slm, cfg.entity_types, **cfg.extractor_kwargs())
    return OrchestratorAgent(
        retriever_agent=DataRetrieverAgent(retriever, extractor, cfg.max_candidate_paths),
        rca_agent=RCAAnalyzerAgent(slm),
        planner_agent=SolutionPlannerAgent(slm),
        anomaly_gate=anomaly_gate,
    )


def fault_signal(n=6400, fs=64000.0):
    t = np.linspace(0.0, n / fs, n, endpoint=False)
    sig = np.sin(2 * np.pi * 120 * t)
    sig[::150] += 8.5
    return sig


def healthy_signal(n=6400, fs=64000.0, seed=7):
    t = np.linspace(0.0, n / fs, n, endpoint=False)
    rng = np.random.default_rng(seed)
    return 0.6 * np.sin(2 * np.pi * 50 * t) + rng.normal(0.0, 0.25, n)


# ------------------------------------------------------------------- KG


def test_knowledge_graph_construction(kg):
    g = kg.graph
    assert g.number_of_nodes() >= 25
    assert g.number_of_edges() >= 25
    assert "Outer_Race_Spalling" in g.nodes
    assert g.nodes["Outer_Race"]["entity_type"] == "component"


def test_spectral_nodes_are_geometry_derived(kg):
    bpfo = kg.graph.nodes["BPFO_Harmonic_Peak_3.05x"]
    bpfi = kg.graph.nodes["BPFI_Sideband_Peak_4.95x"]
    assert bpfo["derivation"] == "geometry_derived"
    assert bpfo["characteristic_order"] == pytest.approx(3.0526, abs=1e-3)
    assert bpfi["characteristic_order"] == pytest.approx(4.9474, abs=1e-3)


def test_sensor_channels_are_retrieval_seeds(kg):
    channels = kg.channel_node_map()
    assert "drive_end_vibration_acc" in channels
    assert kg.graph.has_edge("drive_end_vibration_acc", "Drive_End_Bearing_6203")


def test_kg_json_roundtrip(cfg, kg):
    kg.save_to_json(cfg.kg_storage_path)
    restored = IndustrialKnowledgeGraph.load_from_json(cfg.kg_storage_path)
    assert restored.graph.number_of_nodes() == kg.graph.number_of_nodes()
    assert restored.graph.nodes["BPFO_Harmonic_Peak_3.05x"]["characteristic_order"] == pytest.approx(3.0526, abs=1e-3)


def test_bearing_geometry_identities():
    geom = BearingGeometry()
    orders = geom.characteristic_orders()
    # BPFO + BPFI == number of rolling elements (exact analytic identity)
    assert orders["BPFO"] + orders["BPFI"] == pytest.approx(geom.n_balls, abs=1e-9)
    assert orders["BSF"] == pytest.approx(1.99, abs=0.02)
    assert orders["FTF"] == pytest.approx(0.38, abs=0.01)
    hz = geom.characteristic_frequencies(1500.0)
    assert hz["BPFO"] == pytest.approx(76.3, abs=0.5)
    assert hz["BPFI"] == pytest.approx(123.7, abs=0.5)


# -------------------------------------------------------------- telemetry


def test_telemetry_feature_summarizer():
    """Legacy contract preserved: unknown channel -> uncalibrated heuristic mode."""
    summary = TelemetryFeatureSummarizer.extract_signal_indicators(
        fault_signal(), channel_name="test_channel"
    )
    assert summary["anomaly_detected"] is True
    assert summary["kurtosis"] > 4.5
    assert summary["crest_factor"] > 4.0
    assert summary["detection_mode"] == "heuristic_uncalibrated"
    assert summary["baseline_source"] == "none"


def test_envelope_and_bearing_match_present():
    summary = TelemetryFeatureSummarizer.extract_signal_indicators(
        fault_signal(), channel_name="drive_end_vibration_acc", rpm=1500.0
    )
    assert summary["envelope_available"] is True
    assert summary["window_applied"] == "hann"
    assert "BPFO" in summary["bearing_characteristic_hz"]
    assert "per_fault" in summary["bearing_match"]
    assert summary["rpm_source"] == "explicit"
    assert isinstance(summary["anomaly_reasons"], list)


def test_healthy_window_is_not_flagged():
    summary = TelemetryFeatureSummarizer.extract_signal_indicators(
        healthy_signal(), channel_name="drive_end_vibration_acc"
    )
    assert summary["detection_mode"] == "baseline_zscore"
    assert summary["anomaly_detected"] is False


def test_scale_free_detection_is_unit_invariant():
    """kurtosis / crest / impulse are dimensionless -> rescaling must not change the decision."""
    sig = fault_signal()
    a = TelemetryFeatureSummarizer.extract_signal_indicators(sig, "drive_end_vibration_acc")
    b = TelemetryFeatureSummarizer.extract_signal_indicators(sig * 1000.0, "drive_end_vibration_acc")
    assert a["anomaly_detected"] == b["anomaly_detected"]
    assert a["kurtosis"] == pytest.approx(b["kurtosis"], abs=1e-3)
    assert a["crest_factor"] == pytest.approx(b["crest_factor"], abs=1e-3)


def test_explicit_baseline_enables_rms_zscore():
    windows = [healthy_signal(seed=s) for s in range(6)]
    baseline = HealthyBaseline.from_windows(
        "pump_casing_acoustic_sensor", windows, 64000.0,
        calibration_source="test_healthy", scale_free_only=False,
    )
    register_baseline(baseline)
    assert "rms" in baseline.usable_features()
    t = np.linspace(0.0, 0.1, 6400, endpoint=False)
    cavitation = 0.8 * np.sin(2 * np.pi * 60 * t) + np.random.default_rng(42).normal(0, 1.45, 6400)
    summary = TelemetryFeatureSummarizer.extract_signal_indicators(
        cavitation, "pump_casing_acoustic_sensor"
    )
    assert summary["anomaly_detected"] is True
    assert summary["baseline_source"] == "test_healthy"


# ------------------------------------------------- JSON parser robustness


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("[0, 2]", [0, 2]),
        ('```json\n["Outer_Race"]\n```', ["Outer_Race"]),
        ("Sure! Here you go: [0, 2] hope it helps", [0, 2]),
        ("  [ 1 , 3 ]  \nExplanation: ...", [1, 3]),
        ('[["a", 1], ["b", 2]]', [["a", 1], ["b", 2]]),
        ("[]", []),
        ("no brackets at all", None),
        ("[0, 1", None),
    ],
)
def test_extract_json_array_handles_real_model_formatting(raw, expected):
    assert extract_json_array(raw) == expected


def test_extract_json_array_ignores_unicode_arrows_in_payload():
    raw = '["A→B", "C  ->  D"]'
    assert extract_json_array(raw) == ["A→B", "C  ->  D"]


# ------------------------------------------------------ pruning behaviour


@pytest.fixture
def candidates():
    return [
        "Outer_Race->exhibits_fault->Outer_Race_Spalling->caused_by->Cyclic_Fatigue_And_Lubrication_Starvation",
        "Inner_Race->exhibits_fault->Inner_Race_Pitting->caused_by->Shaft_Misalignment_And_Radial_Overload",
        "Outer_Race_Spalling->has_criticality->High",
    ]


def test_pruning_index_based_ok(cfg, candidates):
    slm = ScriptedSLM(prune="[0, 2]")
    ex = InformationExtractorAndCorrector(slm, cfg.entity_types)
    kept, report = ex.prune_paths_with_report("BPFO on bearing", candidates)
    assert kept == [candidates[0], candidates[2]]
    assert report["status"] == "ok"
    assert report["fallback_used"] is False
    assert report["n_kept"] == 2


def test_pruning_accepts_fenced_and_string_indices(cfg, candidates):
    for response in ('```json\n[0]\n```', '["0"]', "Indices: [0] — done"):
        ex = InformationExtractorAndCorrector(ScriptedSLM(prune=response), cfg.entity_types)
        kept, report = ex.prune_paths_with_report("q", candidates)
        assert kept == [candidates[0]]
        assert report["status"] == "ok"


def test_pruning_ok_empty_is_not_fallback(cfg, candidates):
    ex = InformationExtractorAndCorrector(ScriptedSLM(prune="[]"), cfg.entity_types)
    kept, report = ex.prune_paths_with_report("q", candidates)
    assert kept == []
    assert report["status"] == "ok_empty"
    assert report["fallback_used"] is False


def test_pruning_echoed_paths_with_unicode_arrows_flags_fallback(cfg, candidates):
    """v1 silently accepted nothing and returned 3 arbitrary paths. Now it must be flagged."""
    echoed = "\n".join(f"- {p.replace('->', ' → ')}" for p in candidates)
    ex = InformationExtractorAndCorrector(ScriptedSLM(prune=echoed), cfg.entity_types)
    kept, report = ex.prune_paths_with_report("q", candidates)
    assert report["status"] == "fallback_parse_failed"
    assert report["fallback_used"] is True
    assert kept == candidates[:3]  # documented degraded mode, top-ranked order


def test_pruning_out_of_range_indices_flags_fallback(cfg, candidates):
    ex = InformationExtractorAndCorrector(ScriptedSLM(prune="[99, -1]"), cfg.entity_types)
    kept, report = ex.prune_paths_with_report("q", candidates)
    assert report["status"] == "fallback_no_valid_index"
    assert report["fallback_used"] is True


def test_pruning_empty_input(cfg):
    ex = InformationExtractorAndCorrector(ScriptedSLM(), cfg.entity_types)
    kept, report = ex.prune_paths_with_report("q", [])
    assert kept == []
    assert report["status"] == "empty_input"


def test_pruning_fallback_policy_empty(cfg, candidates):
    ex = InformationExtractorAndCorrector(
        ScriptedSLM(prune="garbage"), cfg.entity_types, fallback_policy="empty"
    )
    kept, report = ex.prune_paths_with_report("q", candidates)
    assert kept == []
    assert report["fallback_used"] is True


def test_backward_compatible_wrapper_sets_report(cfg, candidates):
    ex = InformationExtractorAndCorrector(ScriptedSLM(prune="[1]"), cfg.entity_types)
    kept = ex.prune_irrelevant_paths("q", candidates)
    assert kept == [candidates[1]]
    assert ex.last_prune_report["status"] == "ok"


# ------------------------------------------------------------- NER / intent


def test_ner_parses_fenced_output(cfg):
    ex = InformationExtractorAndCorrector(
        ScriptedSLM(ner='```json\n["Outer_Race", "BPFO_Harmonic_Peak_3.05x"]\n```'),
        cfg.entity_types,
    )
    entities = ex.extract_entities("outer race damage")
    assert entities == ["Outer_Race", "BPFO_Harmonic_Peak_3.05x"]
    assert ex.last_extraction_report["status"] == "ok"


def test_ner_garbage_falls_back_to_identifiers_only(cfg):
    ex = InformationExtractorAndCorrector(ScriptedSLM(ner="I cannot help with that."), cfg.entity_types)
    entities = ex.extract_entities(
        "BPFO impulses detected on Drive_End_Bearing_6203 yesterday"
    )
    assert ex.last_extraction_report["status"] == "fallback_parse_failed"
    assert "Drive_End_Bearing_6203" in entities
    assert "BPFO" in entities
    assert "detected" not in entities and "yesterday" not in entities


def test_intent_filters_invalid_types(cfg):
    ex = InformationExtractorAndCorrector(
        ScriptedSLM(intent='["root_cause", "not_a_type"]'), cfg.entity_types
    )
    assert ex.recognize_intent("why?") == ["root_cause"]


# ------------------------------------------------------- retrieval ranking


def test_retrieval_reports_and_ranked_pool(cfg, retriever):
    res = retriever.retrieve_combined_subgraph(
        query_text="Outer race spalling with BPFO harmonic peaks and cyclic fatigue",
        extracted_entities=["Drive_End_Bearing_6203", "BPFO_Harmonic_Peak_3.05x"],
        target_intent_types=["root_cause", "remediation_action"],
    )
    assert len(res["G_path"]) > 0
    assert res["retrieval_report"]["ranking"] == "semantic_cosine"
    assert "G_ranked" in res and "path_scores" in res
    scores = [res["path_scores"][p] for p in res["G_ranked"] if p in res["path_scores"]]
    assert scores == sorted(scores, reverse=True), "G_ranked must be score-descending"


def test_ranking_is_semantic_not_alphabetical(cfg, retriever):
    """Regression: v1 used sorted(paths), so `[:3]` picked arbitrary branches."""
    paths = retriever.retrieve_path_subgraph(
        ["Drive_End_Bearing_6203"], ["root_cause", "remediation_action"]
    )
    ranked = retriever.rank_paths(
        "outer race spalling caused by cyclic fatigue and lubrication starvation", paths
    )
    assert ranked, "expected at least one path"
    assert "Outer_Race" in ranked[0][0]
    assert ranked[0][1] >= ranked[-1][1]


def test_pruning_keeps_outer_race_for_bpfo_query(cfg, retriever):
    res = retriever.retrieve_combined_subgraph(
        query_text="BPFO harmonic peak on Drive_End_Bearing_6203",
        extracted_entities=["Drive_End_Bearing_6203", "BPFO_Harmonic_Peak_3.05x"],
        target_intent_types=["root_cause", "remediation_action"],
    )
    slm = LocalSLMEngine(mock_mode=True)
    ex = InformationExtractorAndCorrector(slm, cfg.entity_types)
    pruned = ex.prune_irrelevant_paths(
        "BPFO harmonic peak on Drive_End_Bearing_6203", res["G_path"]
    )
    assert all("Inner_Race" not in p for p in pruned)
    assert any("Outer_Race" in p for p in pruned)


# ------------------------------------------------------------ data loaders


AI4I_HEADER = (
    "UDI,Product ID,Type,Air temperature [K],Process temperature [K],"
    "Rotational speed [rpm],Torque [Nm],Tool wear [min],Machine failure,"
    "TWF,HDF,PWF,OSF,RNF\n"
)


def write_ai4i(path: Path, rows: str) -> Path:
    path.write_text(AI4I_HEADER + rows, encoding="utf-8")
    return path


def test_find_ai4i_csv_is_case_insensitive(tmp_path):
    target = write_ai4i(tmp_path / "AI4I2020.csv", "1,M14860,M,298.1,308.6,1551,42.8,0,0,0,0,0,0\n")
    assert IndustrialDatasetAdapter.find_ai4i_csv(tmp_path) == target


def test_find_ai4i_csv_mixed_case_and_env_override(tmp_path, monkeypatch):
    write_ai4i(tmp_path / "Ai4I_2020_Data.csv", "1,L1,M,298,308,1500,40,0,0,0,0,0,0\n")
    assert IndustrialDatasetAdapter.find_ai4i_csv(tmp_path) is not None
    other = write_ai4i(tmp_path / "custom.csv", "1,L2,M,298,308,1500,40,0,0,0,0,0,0\n")
    monkeypatch.setenv("AI4I_CSV", str(other))
    assert IndustrialDatasetAdapter.find_ai4i_csv(tmp_path) == other


def test_ai4i_missing_column_raises(tmp_path):
    bad = tmp_path / "ai4i_bad.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Machine failure"):
        IndustrialDatasetAdapter.load_ai4i_dataframe(bad)


def test_ai4i_failure_flags_become_ground_truth(tmp_path):
    csv = write_ai4i(
        tmp_path / "ai4i2020.csv",
        "1,M14860,M,301.2,309.0,1350,65.0,220,1,0,1,0,1,0\n",
    )
    meta = IndustrialDatasetAdapter.load_ai4i_case(csv_path=csv)
    assert set(meta["failure_modes"]) == {"HDF", "OSF"}
    assert meta["expected_fault_mode"] == "Overstrain_And_Heat_Dissipation_Failure"
    assert meta["label_source"] == "ai4i_failure_flags"
    # AI4I is tabular: never claim real vibration or detection validity
    assert meta["is_true_vibration"] is False
    assert meta["detection_eval_valid"] is False
    assert meta["derived"]["derived_HDF"] is True
    assert meta["derived"]["derived_OSF"] is True


def test_ai4i_unmapped_modes_are_reported(tmp_path):
    csv = write_ai4i(
        tmp_path / "ai4i2020.csv",
        "1,L1,L,300,310,1500,40,250,1,1,0,0,0,0\n",
    )
    meta = IndustrialDatasetAdapter.load_ai4i_case(csv_path=csv)
    assert "TWF" in meta["unmapped_failure_modes"]
    assert meta["gt_kg_coverage"] == 0.0


@pytest.mark.parametrize(
    "name,code,damage,rpm",
    [
        ("N15_M07_F10_K001_1.mat", "K001", "healthy", 1500),
        ("N15_M07_F10_KA01_1.mat", "KA01", "outer_race", 1500),
        ("N09_M07_F10_KI01_1.mat", "KI01", "inner_race", 900),
        ("N15_M01_F10_KB23_1.mat", "KB23", "combined", 1500),
    ],
)
def test_paderborn_metadata_parsing(tmp_path, name, code, damage, rpm):
    meta = IndustrialDatasetAdapter.parse_paderborn_metadata(tmp_path / code / name)
    assert meta["bearing_code"] == code
    assert meta["damage_class"] == damage
    assert meta["speed_rpm"] == rpm


def test_benchmark_cases_contract():
    cases = IndustrialDatasetAdapter.get_benchmark_cases()
    assert len(cases) == 3
    for case_id, query, channel, sig, meta in cases:
        assert isinstance(case_id, str) and isinstance(query, str)
        assert len(sig) == 6400
        assert "signal_provenance" in meta
        assert "detection_eval_valid" in meta


# --------------------------------------------------------------- metrics


def _wrong_answer_ctx():
    """Reproduces the v1 case_01 failure: verbose text, wrong root cause."""
    outer = ("Induction_Motor_Rig->has_subsystem->Drive_End_Bearing_6203->has_component->"
             "Outer_Race->exhibits_fault->Outer_Race_Spalling->caused_by->"
             "Cyclic_Fatigue_And_Lubrication_Starvation")
    inner = ("Induction_Motor_Rig->has_subsystem->Drive_End_Bearing_6203->has_component->"
             "Inner_Race->exhibits_fault->Inner_Race_Pitting->caused_by->"
             "Shaft_Misalignment_And_Radial_Overload")
    ctx = DiagnosticContext(query="BPFO on Drive_End_Bearing_6203")
    ctx.candidate_paths = [outer, inner]
    ctx.pruned_paths = [outer]
    ctx.prune_report = {"status": "ok", "fallback_used": False}
    ctx.rca_report = (
        "Component: Drive End Bearing 6203. Fault Mode: Inner Race Pitting. "
        "Root Cause: Shaft Misalignment And Radial Overload. Criticality: High. "
        "Cyclic loading and fatigue were considered; lubrication was adequate and "
        "starvation was unlikely. The outer race showed no spalling."
    )
    ctx.remediation_plan = "1. Perform laser shaft alignment [P0]."
    ctx.ground_truth = {
        "expected_component": "Outer_Race",
        "expected_fault_mode": "Outer_Race_Spalling",
        "expected_root_cause": "Cyclic_Fatigue_And_Lubrication_Starvation",
        "gt_verified_fields": ["expected_component", "expected_fault_mode"],
        "detection_eval_valid": True,
    }
    return ctx


def test_legacy_token_metric_inflates_while_new_metric_does_not():
    m = compute_grounding_metrics(_wrong_answer_ctx())
    assert m["legacy_token_grounding_score"] == 1.0        # the old, misleading number
    assert m["entity_grounding_score"] < 0.5               # entity-level F1
    assert m["entity_grounding_precision"] < 0.5
    assert m["entity_unsupported_count"] >= 3
    assert m["gt_root_cause_hit"] == 0.0
    assert m["gt_fault_mode_hit"] == 0.0


def test_citation_metrics_detect_hallucinated_ids():
    ctx = _wrong_answer_ctx()
    ctx.remediation_plan = "1. Do X [P0]. 2. Do Y [P9]."
    m = compute_grounding_metrics(ctx)
    assert m["cited_paths_count"] == 1.0
    assert m["path_citation_rate"] == 1.0
    assert m["citation_hallucination_rate"] == pytest.approx(0.5)


def test_correct_answer_scores_high():
    ctx = _wrong_answer_ctx()
    ctx.rca_report = (
        "Component: Outer Race [P0]. Fault Mode: Outer Race Spalling [P0]. "
        "Root Cause: Cyclic Fatigue And Lubrication Starvation [P0]."
    )
    ctx.remediation_plan = "1. Replace 6203 bearing and flush grease [P0]."
    m = compute_grounding_metrics(ctx)
    assert m["entity_grounding_score"] > 0.8
    assert m["gt_root_cause_hit"] == 1.0
    assert m["gt_verified_all_hit"] == 1.0


def test_aggregate_suite_metrics_fallback_rate():
    a = compute_grounding_metrics(_wrong_answer_ctx())
    b = compute_grounding_metrics(_wrong_answer_ctx())
    b["prune_fallback_used"] = 1.0
    suite = aggregate_suite_metrics([{"metrics": a}, {"metrics": b}])
    assert suite["n_cases"] == 2.0
    assert suite["fallback_rate"] == 0.5
    assert suite["n_clean_pruned_runs"] == 1.0


# ------------------------------------------------------------------- MAS


def test_anomaly_gate_skips_nominal_window(cfg, retriever):
    orch = make_orchestrator(retriever, ScriptedSLM(), cfg, anomaly_gate=True)
    ctx = orch.diagnose(query="routine check", signal_window=healthy_signal(),
                        channel_name="drive_end_vibration_acc")
    assert ctx.diagnosis_skipped is True
    assert ctx.skip_reason == "no_anomaly_detected"
    assert ctx.rca_report == ""
    assert ctx.step_latencies_sec["rca_analysis"] == 0.0


def test_force_bypasses_gate(cfg, retriever):
    orch = make_orchestrator(retriever, ScriptedSLM(), cfg, anomaly_gate=True)
    ctx = orch.diagnose(query="BPFO on Drive_End_Bearing_6203",
                        signal_window=healthy_signal(),
                        channel_name="drive_end_vibration_acc", force=True)
    assert ctx.diagnosis_skipped is False
    assert ctx.rca_report != ""


def test_gate_disabled_runs_always(cfg, retriever):
    orch = make_orchestrator(retriever, ScriptedSLM(), cfg, anomaly_gate=False)
    ctx = orch.diagnose(query="routine check", signal_window=healthy_signal(),
                        channel_name="drive_end_vibration_acc")
    assert ctx.diagnosis_skipped is False


def test_reports_reach_context(cfg, retriever):
    slm = ScriptedSLM(prune="not json at all")
    orch = make_orchestrator(retriever, slm, cfg)
    ctx = orch.diagnose(query="BPFO peak on Drive_End_Bearing_6203",
                        signal_window=fault_signal(),
                        channel_name="drive_end_vibration_acc")
    assert ctx.prune_report["fallback_used"] is True
    assert ctx.retrieval_report["ranking"] == "semantic_cosine"
    assert ctx.candidate_paths
    assert "generation_stats" in ctx.__dataclass_fields__


def test_candidate_pool_is_capped(cfg, retriever):
    extractor = InformationExtractorAndCorrector(ScriptedSLM(), cfg.entity_types)
    agent = DataRetrieverAgent(retriever, extractor, max_candidate_paths=2)
    ctx = DiagnosticContext(query="BPFO peak on Drive_End_Bearing_6203")
    agent.run(ctx, signal_window=fault_signal(), channel_name="drive_end_vibration_acc")
    assert len(ctx.candidate_paths) <= 2
    assert ctx.retrieval_report["n_candidates_before_cap"] >= 2


# --------------------------------------------------------- end-to-end I/O


def test_end_to_end_mas_mlflow_and_dashboard(cfg, retriever, kg, tmp_path):
    orch = make_orchestrator(retriever, ScriptedSLM(), cfg)
    ctx = orch.diagnose(
        query="BPFO peak detected on Drive_End_Bearing_6203",
        signal_window=fault_signal(),
        channel_name="drive_end_vibration_acc",
        ground_truth={"expected_component": "Outer_Race",
                      "signal_provenance": "synthetic_calibrated"},
    )
    assert len(ctx.pruned_paths) > 0

    tracker = DiagnosticExperimentTracker(
        tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        experiment_name="pytest_experiment",
        kg_entity_vocab=list(kg.graph.nodes()),
    )
    run_id = tracker.log_diagnostic_run("pytest_run", {"mode": "scripted"}, ctx)
    assert isinstance(run_id, str) and len(run_id) > 0

    html_out = tmp_path / "dashboard.html"
    DashboardDisplayAgent.render_html_report(
        [{
            "case_id": "test_case",
            "mlflow_run_id": run_id,
            "metrics": tracker.compute_grounding_metrics(ctx),
            "latencies": ctx.step_latencies_sec,
            "pruned_paths": ctx.pruned_paths,
            "rca_report": ctx.rca_report,
            "remediation_plan": ctx.remediation_plan,
        }],
        html_out,
    )
    assert html_out.exists()
    assert "Multi-Agent Knowledge-Graph" in html_out.read_text(encoding="utf-8")


def test_context_is_json_serialisable(cfg, retriever):
    from dataclasses import asdict
    orch = make_orchestrator(retriever, ScriptedSLM(), cfg)
    ctx = orch.diagnose(query="BPFO on Drive_End_Bearing_6203",
                        signal_window=fault_signal(),
                        channel_name="drive_end_vibration_acc")
    json.dumps(asdict(ctx), default=str)  # must not raise


# ---------------------------------------------------------------- config


def test_config_paths_are_absolute_and_isolated(tmp_path):
    c = get_config(artifacts_dir=tmp_path / "a", mlflow_db_path=tmp_path / "a" / "m.db")
    assert Path(c.artifacts_dir).is_absolute()
    assert c.mlflow_tracking_uri.startswith("sqlite:///")
    assert str(tmp_path) in c.mlflow_tracking_uri
    assert Path(c.artifacts_dir).exists()


def test_config_rejects_invalid_fallback_policy(tmp_path):
    with pytest.raises(ValueError):
        get_config(artifacts_dir=tmp_path / "b", fallback_policy="nonsense")


def test_config_clamps_envelope_band_to_nyquist(tmp_path):
    c = get_config(artifacts_dir=tmp_path / "c", sampling_rate_hz=8000.0,
                   envelope_band_hz=(2000.0, 10000.0))
    assert c.envelope_band_hz[1] < 4000.0