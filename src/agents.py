"""Multi-Agent System (MAS) orchestration for rotating machinery fault diagnosis.

Changes vs. v1
--------------
* DiagnosticContext carries retrieval_report / prune_report / extraction_report,
  candidate_paths, path_scores, ground_truth and generation_stats -> observability.
* Uses the globally ranked `G_ranked` pool instead of concatenating three buckets.
* Calls prune_paths_with_report() so silent fallbacks become measurable.
* Event-driven anomaly gate in OrchestratorAgent.diagnose (Ericsson MAS style).
* Telemetry is computed ONCE by the orchestrator (was recomputed per agent).
* RCA / Planner prompts require numbered path citations [P0] and a word budget
  -> enables path_citation_rate and cuts T4 latency.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from src.kg_builder import TelemetryFeatureSummarizer
from src.llm_engine import InformationExtractorAndCorrector, LocalSLMEngine
from src.retrieval import SubgraphRetriever

logger = logging.getLogger(__name__)


@dataclass
class DiagnosticContext:
    """Shared state passed across agents during one diagnostic workflow."""

    query: str
    telemetry_summary: Dict[str, Any] = field(default_factory=dict)
    extracted_entities: List[str] = field(default_factory=list)
    target_intents: List[str] = field(default_factory=list)
    retrieved_subgraphs: Dict[str, Any] = field(default_factory=dict)
    pruned_paths: List[str] = field(default_factory=list)
    rca_report: str = ""
    remediation_plan: str = ""
    step_latencies_sec: Dict[str, float] = field(default_factory=dict)

    # --- observability (consumed by src/tracking.py) ---
    candidate_paths: List[str] = field(default_factory=list)
    path_scores: Dict[str, float] = field(default_factory=dict)
    retrieval_report: Dict[str, Any] = field(default_factory=dict)
    prune_report: Dict[str, Any] = field(default_factory=dict)
    extraction_report: Dict[str, Any] = field(default_factory=dict)
    generation_stats: Dict[str, Any] = field(default_factory=dict)

    # --- evaluation / control ---
    ground_truth: Dict[str, Any] = field(default_factory=dict)
    diagnosis_skipped: bool = False
    skip_reason: str = ""

    def numbered_paths_block(self) -> str:
        """Numbered evidence block so the SLM can cite [P0], [P1], ..."""
        if not self.pruned_paths:
            return "No matching KG paths."
        return "\n".join(f"[P{i}] {p}" for i, p in enumerate(self.pruned_paths))

    def resolved_ground_truth(self) -> Dict[str, Any]:
        """Explicit ground_truth wins; else fall back to dataset_metadata.

        The fallback keeps compatibility with main.py, which stores the dataset
        metadata under telemetry_summary['dataset_metadata'].
        """
        if self.ground_truth:
            return self.ground_truth
        meta = self.telemetry_summary.get("dataset_metadata")
        return meta if isinstance(meta, dict) else {}


class DataRetrieverAgent:
    """Telemetry summarization + ranked KG subgraph retrieval + reportable pruning."""

    def __init__(
        self,
        retriever: SubgraphRetriever,
        extractor: InformationExtractorAndCorrector,
        max_candidate_paths: int = 24,
    ) -> None:
        self.retriever = retriever
        self.extractor = extractor
        self.max_candidate_paths = max_candidate_paths

    def run(
        self,
        ctx: DiagnosticContext,
        signal_window: Optional[np.ndarray] = None,
        channel_name: str = "vibration_sensor",
        sampling_rate: float = 64000.0,
    ) -> DiagnosticContext:
        t0 = time.perf_counter()

        if signal_window is not None and not ctx.telemetry_summary:
            ctx.telemetry_summary = TelemetryFeatureSummarizer.extract_signal_indicators(
                np.asarray(signal_window, dtype=float),
                channel_name=channel_name,
                sampling_rate=sampling_rate,
            )

        ctx.extracted_entities = self.extractor.extract_entities(
            ctx.query, ctx.telemetry_summary
        )
        ctx.extraction_report = dict(getattr(self.extractor, "last_extraction_report", {}))
        ctx.target_intents = self.extractor.recognize_intent(ctx.query)

        raw = self.retriever.retrieve_combined_subgraph(
            query_text=ctx.query,
            extracted_entities=ctx.extracted_entities,
            target_intent_types=ctx.target_intents,
        )
        ctx.retrieved_subgraphs = raw
        ctx.retrieval_report = dict(raw.get("retrieval_report", {}))
        ctx.path_scores = dict(raw.get("path_scores", {}))

        # Prefer the globally ranked pool; fall back to bucket concat for old retrievers.
        ranked = raw.get("G_ranked") or (
            raw.get("G_path", []) + raw.get("G_neigh", []) + raw.get("G_fuzzy", [])
        )
        unique_candidates = list(dict.fromkeys(ranked))
        n_before_cap = len(unique_candidates)
        if n_before_cap > self.max_candidate_paths:
            unique_candidates = unique_candidates[: self.max_candidate_paths]
            logger.info(
                "Candidate pool capped %d -> %d for SLM context budget.",
                n_before_cap, self.max_candidate_paths,
            )
        ctx.candidate_paths = unique_candidates
        ctx.retrieval_report["n_candidates_before_cap"] = n_before_cap
        ctx.retrieval_report["n_candidates_sent_to_pruner"] = len(unique_candidates)

        if hasattr(self.extractor, "prune_paths_with_report"):
            kept, report = self.extractor.prune_paths_with_report(ctx.query, unique_candidates)
        else:  # legacy extractor without report support
            kept = self.extractor.prune_irrelevant_paths(ctx.query, unique_candidates)
            report = {"status": "legacy_no_report", "fallback_used": False}
        ctx.pruned_paths = kept
        ctx.prune_report = dict(report)

        if report.get("fallback_used"):
            logger.warning("Pruning fallback active (%s) for query: %.80s",
                           report.get("status"), ctx.query)

        ctx.step_latencies_sec["retrieval_and_pruning"] = round(time.perf_counter() - t0, 4)
        return ctx


class RCAAnalyzerAgent:
    """Correlates telemetry indicators with pruned KG reasoning paths."""

    def __init__(self, slm: LocalSLMEngine) -> None:
        self.slm = slm

    def run(self, ctx: DiagnosticContext) -> DiagnosticContext:
        t0 = time.perf_counter()
        system_prompt = (
            "You are a Root Cause Analysis (RCA) specialist for industrial rotating machinery. "
            "Use ONLY the telemetry indicators and the numbered Knowledge Graph paths provided. "
            "Cite the path IDs you rely on in square brackets, e.g. [P0] or [P1]. "
            "Never introduce components, fault modes or causes absent from those paths. "
            "If evidence is insufficient, write 'Insufficient evidence' instead of guessing. "
            "Output exactly four short labelled lines: Component, Fault Mode, Root Cause, Criticality. "
            "Keep the entire answer under 180 words."
        )
        user_prompt = (
            f"Operator Query: {ctx.query}\n"
            f"Telemetry Summary: {ctx.telemetry_summary}\n"
            f"Verified Knowledge Graph Reasoning Paths:\n{ctx.numbered_paths_block()}\n\n"
            "Provide the Root Cause Analysis with path citations."
        )
        ctx.rca_report = self.slm.generate(system_prompt, user_prompt)
        ctx.generation_stats["rca"] = dict(getattr(self.slm, "last_generation_stats", {}))
        ctx.step_latencies_sec["rca_analysis"] = round(time.perf_counter() - t0, 4)
        return ctx


class SolutionPlannerAgent:
    """Generates actionable maintenance steps grounded in the pruned KG paths."""

    def __init__(self, slm: LocalSLMEngine) -> None:
        self.slm = slm

    def run(self, ctx: DiagnosticContext) -> DiagnosticContext:
        t0 = time.perf_counter()
        system_prompt = (
            "You are a Maintenance Solution Planner in an Industry 5.0 predictive maintenance "
            "pipeline. Produce a numbered maintenance checklist grounded STRICTLY in the "
            "numbered Knowledge Graph paths and the Root Cause Analysis. "
            "Cite the path ID supporting each step, e.g. '1. ... [P0]'. "
            "Do not invent tools, tolerances or procedures that are not implied by the paths. "
            "Maximum 6 steps, under 220 words total."
        )
        user_prompt = (
            f"Root Cause Analysis:\n{ctx.rca_report}\n\n"
            f"Verified Knowledge Graph Paths:\n{ctx.numbered_paths_block()}\n\n"
            "Generate the executable maintenance checklist with path citations."
        )
        ctx.remediation_plan = self.slm.generate(system_prompt, user_prompt)
        ctx.generation_stats["planner"] = dict(getattr(self.slm, "last_generation_stats", {}))
        ctx.step_latencies_sec["solution_planning"] = round(time.perf_counter() - t0, 4)
        return ctx


class OrchestratorAgent:
    """Event-driven ReAct-style controller coordinating the diagnostic agents."""

    def __init__(
        self,
        retriever_agent: DataRetrieverAgent,
        rca_agent: RCAAnalyzerAgent,
        planner_agent: SolutionPlannerAgent,
        anomaly_gate: bool = True,
    ) -> None:
        self.retriever_agent = retriever_agent
        self.rca_agent = rca_agent
        self.planner_agent = planner_agent
        self.anomaly_gate = anomaly_gate

    def diagnose(
        self,
        query: str,
        signal_window: Optional[np.ndarray] = None,
        channel_name: str = "vibration_sensor",
        sampling_rate: float = 64000.0,
        rpm: Optional[float] = None,
        ground_truth: Optional[Dict[str, Any]] = None,
        force: bool = False,
    ) -> DiagnosticContext:
        """Run the workflow; skip expensive reasoning when telemetry is nominal."""
        total_t0 = time.perf_counter()
        ctx = DiagnosticContext(query=query)
        if ground_truth:
            ctx.ground_truth = dict(ground_truth)

        if signal_window is not None:
            t0 = time.perf_counter()
            provenance = ground_truth.get("signal_provenance") if ground_truth else None
            ctx.telemetry_summary = TelemetryFeatureSummarizer.extract_signal_indicators(
                np.asarray(signal_window, dtype=float),
                channel_name=channel_name,
                sampling_rate=sampling_rate,
                rpm=rpm,
                signal_provenance=provenance,
            )
            ctx.step_latencies_sec["telemetry_features"] = round(time.perf_counter() - t0, 4)

        gate_closed = (
            self.anomaly_gate
            and not force
            and signal_window is not None
            and not bool(ctx.telemetry_summary.get("anomaly_detected", False))
        )
        if gate_closed:
            ctx.diagnosis_skipped = True
            ctx.skip_reason = "no_anomaly_detected"
            ctx.prune_report = {"status": "skipped_no_anomaly", "fallback_used": False}
            ctx.retrieval_report = {"status": "skipped_no_anomaly"}
            for step in ("retrieval_and_pruning", "rca_analysis", "solution_planning"):
                ctx.step_latencies_sec[step] = 0.0
            ctx.step_latencies_sec["total_pipeline"] = round(time.perf_counter() - total_t0, 4)
            logger.info("Anomaly gate closed; MAS reasoning skipped.")
            return ctx

        ctx = self.retriever_agent.run(ctx, signal_window=None, channel_name=channel_name)
        ctx = self.rca_agent.run(ctx)
        ctx = self.planner_agent.run(ctx)
        ctx.step_latencies_sec["total_pipeline"] = round(time.perf_counter() - total_t0, 4)
        return ctx