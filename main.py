"""CLI / batch benchmark entry point for the MAS-KG fault diagnosis pipeline.

Changes vs. v1
--------------
* Honors SystemConfig via retrieval_kwargs / slm_kwargs / extractor_kwargs.
* Event-driven anomaly gate, with optional baseline calibration on real
  Paderborn healthy runs so the gate is legitimately usable on real data.
* N cases via --cases (get_case_suite), not a fixed 3.
* Grid sweep over similarity_threshold x top_k (--sweep).
* prune_status / retrieval_report / provenance persisted in the JSON summary.
* Suite-level aggregate metrics written next to the per-case summary.
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from src.agents import (
    DataRetrieverAgent,
    DiagnosticContext,
    OrchestratorAgent,
    RCAAnalyzerAgent,
    SolutionPlannerAgent,
)
from src.config import SystemConfig, get_config
from src.dashboard import DashboardDisplayAgent
from src.data_loaders import IndustrialDatasetAdapter
from src.kg_builder import (
    HealthyBaseline,
    IndustrialKnowledgeGraph,
    register_baseline,
)
from src.llm_engine import InformationExtractorAndCorrector, LocalSLMEngine
from src.retrieval import SubgraphRetriever
from src.tracking import DiagnosticExperimentTracker, aggregate_suite_metrics

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("main")

Case = Tuple[str, str, str, np.ndarray, Dict[str, Any]]


# ------------------------------------------------------------------ helpers


def build_slm(cfg: SystemConfig, use_mock: bool) -> LocalSLMEngine:
    return LocalSLMEngine(mock_mode=use_mock, **cfg.slm_kwargs())


def build_orchestrator(
    cfg: SystemConfig,
    graph,
    slm: LocalSLMEngine,
    similarity_threshold: Optional[float] = None,
    top_k: Optional[int] = None,
) -> OrchestratorAgent:
    kwargs = cfg.retrieval_kwargs()
    if similarity_threshold is not None:
        kwargs["similarity_threshold"] = similarity_threshold
    if top_k is not None:
        kwargs["top_k_path"] = top_k
        kwargs["top_k_neighbor"] = top_k
    retriever = SubgraphRetriever(graph=graph, **kwargs)
    extractor = InformationExtractorAndCorrector(slm, cfg.entity_types, **cfg.extractor_kwargs())
    return OrchestratorAgent(
        retriever_agent=DataRetrieverAgent(retriever, extractor, cfg.max_candidate_paths),
        rca_agent=RCAAnalyzerAgent(slm),
        planner_agent=SolutionPlannerAgent(slm),
        anomaly_gate=cfg.anomaly_gate,
    )


def calibrate_real_baseline(cfg: SystemConfig, max_windows: int = 18) -> Optional[HealthyBaseline]:
    """Build a healthy reference from real Paderborn K0xx runs (same physical units)."""
    windows: List[np.ndarray] = []
    n = cfg.live_window_samples
    for path in IndustrialDatasetAdapter.find_paderborn_files():
        meta = IndustrialDatasetAdapter.parse_paderborn_metadata(path)
        if meta.get("damage_class") != "healthy":
            continue
        try:
            signal, _ = IndustrialDatasetAdapter._load_mat_signal(str(path))
        except Exception as exc:
            logger.warning("Skipping %s (%s)", path.name, exc)
            continue
        if signal.size < n:
            continue
        for offset in (0.2, 0.4, 0.6):
            start = int((signal.size - n) * offset)
            windows.append(signal[start : start + n])
        if len(windows) >= max_windows:
            break
    if len(windows) < 3:
        return None
    baseline = HealthyBaseline.from_windows(
        "drive_end_vibration_acc", windows, cfg.sampling_rate_hz,
        calibration_source="real_paderborn_healthy", scale_free_only=False,
    )
    register_baseline(baseline)
    logger.info("Calibrated real baseline on %d healthy windows.", baseline.n_windows)
    return baseline


def select_cases(args) -> List[Case]:
    if args.cases <= 3 or args.synthetic_only:
        cases = IndustrialDatasetAdapter.get_benchmark_cases(
            window_size=args.window_size, prefer_real=not args.synthetic_only
        )
        return cases[: args.cases]
    return IndustrialDatasetAdapter.get_case_suite(
        max_cases=args.cases, window_size=args.window_size, include_healthy=True
    )


def case_rpm(meta: Dict[str, Any]) -> Optional[float]:
    for key in ("speed_rpm", "rotational_speed_rpm"):
        value = meta.get(key)
        if value:
            return float(value)
    return None


def run_case(
    orchestrator: OrchestratorAgent,
    tracker: DiagnosticExperimentTracker,
    case: Case,
    cfg: SystemConfig,
    use_mock: bool,
    args,
    sweep_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    case_id, query, channel, signal, meta = case
    is_healthy = str(meta.get("fault_class", "")).lower() == "healthy"
    force = bool(args.force and not is_healthy)  # never force a nominal case

    print(f"\n--- {case_id} | provenance={meta.get('signal_provenance')} ---")
    ctx: DiagnosticContext = orchestrator.diagnose(
        query=query,
        signal_window=signal,
        channel_name=channel,
        sampling_rate=cfg.sampling_rate_hz,
        rpm=case_rpm(meta),
        ground_truth=meta,
        force=force,
    )
    ctx.telemetry_summary["dataset_metadata"] = meta

    params = {
        "case_id": case_id,
        "slm_model": "mock-slm" if use_mock else cfg.slm_model_name,
        "use_4bit": cfg.use_4bit and torch.cuda.is_available() and not use_mock,
        "max_new_tokens": cfg.max_new_tokens,
        "temperature": cfg.temperature,
        "max_path_hops": cfg.max_path_hops,
        "similarity_threshold": cfg.similarity_threshold,
        "top_k_path": cfg.top_k_path,
        "forced": force,
        "window_size": args.window_size,
        **(sweep_params or {}),
    }
    run_id = tracker.log_diagnostic_run(run_name=case_id, params=params, ctx=ctx)
    metrics = tracker.compute_grounding_metrics(ctx)

    status = ctx.prune_report.get("status", "unknown")
    print(f"  run={run_id[:12]} anomaly={ctx.telemetry_summary.get('anomaly_detected')} "
          f"skipped={ctx.diagnosis_skipped} prune={status}")
    print(f"  paths {int(metrics['raw_paths_count'])}->{int(metrics['pruned_paths_count'])} "
          f"F1={metrics['entity_grounding_score']:.3f} "
          f"cite={metrics['path_citation_rate']:.2f} "
          f"latency={ctx.step_latencies_sec.get('total_pipeline', 0.0):.2f}s")
    if ctx.prune_report.get("fallback_used"):
        print("  !! PRUNING FALLBACK — evidence selection was not performed by the SLM")

    return {
        "case_id": case_id,
        "mlflow_run_id": run_id,
        "metrics": metrics,
        "latencies": ctx.step_latencies_sec,
        "prune_status": status,
        "prune_report": ctx.prune_report,
        "extraction_report": ctx.extraction_report,
        "retrieval_report": ctx.retrieval_report,
        "generation_stats": ctx.generation_stats,
        "diagnosis_skipped": ctx.diagnosis_skipped,
        "skip_reason": ctx.skip_reason,
        "forced": force,
        "signal_provenance": meta.get("signal_provenance"),
        "detection_eval_valid": bool(meta.get("detection_eval_valid", False)),
        "anomaly_reasons": ctx.telemetry_summary.get("anomaly_reasons", []),
        "detection_mode": ctx.telemetry_summary.get("detection_mode"),
        "candidate_paths": ctx.candidate_paths,
        "pruned_paths": ctx.pruned_paths,
        "rca_report": ctx.rca_report,
        "remediation_plan": ctx.remediation_plan,
    }


def write_json(path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def print_suite(suite: Dict[str, float]) -> None:
    print("\n=== Suite aggregate ===")
    for key in (
        "n_cases", "n_executed", "skip_rate", "fallback_rate", "ner_fallback_rate",
        "entity_grounding_f1_mean", "entity_precision_mean", "entity_recall_mean",
        "legacy_token_score_mean", "path_citation_rate_mean",
        "pruning_ratio_mean_clean_only", "gt_component_accuracy",
        "gt_fault_mode_accuracy", "n_real_signal_cases",
    ):
        if key in suite:
            print(f"  {key:34s} {suite[key]:.4f}")
    if suite.get("skip_rate", 0) > 0.5:
        print("\n  WARNING: most cases were skipped by the anomaly gate.")
        print("  Calibrate a real healthy baseline (default) or pass --force for labelled faults.")
    if suite.get("fallback_rate", 0) > 0.2:
        print("\n  WARNING: high pruning fallback rate — treat grounding numbers as degraded.")


# ------------------------------------------------------------------- modes


def run_pipeline(args) -> List[Dict[str, Any]]:
    cfg = get_config(
        max_new_tokens=args.max_new_tokens,
        use_4bit=not args.no_4bit,
        use_faiss=args.use_faiss,
        anomaly_gate=not args.no_gate,
        live_window_samples=args.window_size,
        mlflow_experiment_name=args.experiment or get_config().mlflow_experiment_name,
    )
    kg = IndustrialKnowledgeGraph()
    kg.build_default_industrial_kg()
    kg.save_to_json(cfg.kg_storage_path)

    if not args.synthetic_only and not args.no_calibrate:
        calibrate_real_baseline(cfg)

    slm = build_slm(cfg, args.mock)
    orchestrator = build_orchestrator(cfg, kg.graph, slm)
    tracker = DiagnosticExperimentTracker(
        tracking_uri=cfg.mlflow_tracking_uri,
        experiment_name=cfg.mlflow_experiment_name,
        kg_entity_vocab=list(kg.graph.nodes()),
    )

    cases = select_cases(args)
    print(f"Running {len(cases)} case(s) | mock={args.mock} | gate={cfg.anomaly_gate}")
    records = [run_case(orchestrator, tracker, c, cfg, args.mock, args) for c in cases]

    suite = aggregate_suite_metrics(records)
    write_json(cfg.artifacts_dir / "benchmark_summary.json", records)
    write_json(cfg.artifacts_dir / "suite_metrics.json", suite)
    DashboardDisplayAgent.render_html_report(records, cfg.artifacts_dir / "diagnostic_dashboard.html")
    print_suite(suite)
    print(f"\nArtifacts written to: {cfg.artifacts_dir}")
    return records


def run_sweep(args) -> Dict[str, Any]:
    cfg = get_config(
        max_new_tokens=args.max_new_tokens,
        use_4bit=not args.no_4bit,
        use_faiss=args.use_faiss,
        anomaly_gate=not args.no_gate,
        live_window_samples=args.window_size,
        mlflow_experiment_name=(args.experiment or "MAS_KG_Sweep"),
    )
    kg = IndustrialKnowledgeGraph()
    kg.build_default_industrial_kg()
    if not args.synthetic_only and not args.no_calibrate:
        calibrate_real_baseline(cfg)

    slm = build_slm(cfg, args.mock)  # loaded ONCE, reused across the grid
    tracker = DiagnosticExperimentTracker(
        cfg.mlflow_tracking_uri, cfg.mlflow_experiment_name,
        kg_entity_vocab=list(kg.graph.nodes()),
    )
    cases = select_cases(args)
    thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]
    top_ks = [int(x) for x in args.top_k.split(",") if x.strip()]
    if not args.mock:
        est = len(cases) * len(thresholds) * len(top_ks) * 2 * 20
        print(f"NOTE: real-SLM sweep ~{est / 60:.0f} min. Consider --mock for the grid.")

    grid: List[Dict[str, Any]] = []
    for threshold in thresholds:
        for top_k in top_ks:
            print(f"\n########## threshold={threshold} top_k={top_k} ##########")
            orch = build_orchestrator(cfg, kg.graph, slm, threshold, top_k)
            tag = {"sweep_threshold": threshold, "sweep_top_k": top_k}
            records = [
                run_case(orch, tracker, c, cfg, args.mock, args, sweep_params=tag)
                for c in cases
            ]
            suite = aggregate_suite_metrics(records)
            grid.append({"similarity_threshold": threshold, "top_k": top_k,
                         "suite": suite, "cases": records})

    ranked = sorted(
        grid,
        key=lambda g: (g["suite"].get("entity_grounding_f1_mean", 0.0),
                       -g["suite"].get("fallback_rate", 1.0)),
        reverse=True,
    )
    best = {"similarity_threshold": ranked[0]["similarity_threshold"],
            "top_k": ranked[0]["top_k"], "suite": ranked[0]["suite"]} if ranked else {}
    payload = {"best": best, "grid": grid}
    write_json(cfg.artifacts_dir / "sweep_results.json", payload)
    write_json(cfg.artifacts_dir / "benchmark_summary.json", ranked[0]["cases"] if ranked else [])
    if ranked:
        DashboardDisplayAgent.render_html_report(
            ranked[0]["cases"], cfg.artifacts_dir / "diagnostic_dashboard.html"
        )
        print(f"\nBest config: threshold={best['similarity_threshold']} top_k={best['top_k']}")
        print_suite(best["suite"])
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MAS-KG fault diagnostic reasoning pipeline")
    p.add_argument("--mock", action="store_true", help="deterministic CPU-safe SLM")
    p.add_argument("--cases", type=int, default=3, help="number of benchmark cases (N)")
    p.add_argument("--window-size", type=int, default=6400)
    p.add_argument("--synthetic-only", action="store_true", help="ignore real datasets")
    p.add_argument("--no-calibrate", action="store_true", help="skip real healthy baseline")
    p.add_argument("--force", action="store_true", help="bypass gate for labelled fault cases")
    p.add_argument("--no-gate", action="store_true", help="disable the anomaly gate entirely")
    p.add_argument("--no-4bit", action="store_true", help="fp16 instead of NF4 (3B fits a T4)")
    p.add_argument("--use-faiss", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--experiment", type=str, default=None)
    p.add_argument("--sweep", action="store_true", help="grid over threshold x top_k")
    p.add_argument("--thresholds", type=str, default="0.35,0.45,0.55")
    p.add_argument("--top-k", type=str, default="6,12")
    return p.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.sweep:
        run_sweep(arguments)
    else:
        run_pipeline(arguments)