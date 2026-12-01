"""MLflow experiment tracking, entity-level grounding, citation metrics, and suite aggregation."""

from __future__ import annotations

import json
import re
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set
import mlflow

from src.agents import DiagnosticContext


def _extract_entities_from_paths(paths: Iterable[str], diagnostic_only: bool = False) -> Set[str]:
    entities: Set[str] = set()
    skip_roots = {"Induction_Motor_Rig", "Drive_End_Bearing_6203", "Centrifugal_Pump_Unit",
                  "Hydraulic_Impeller_Assembly", "Stator_Winding_And_Rotor"}
    for path in paths:
        parts = path.split("->")
        for idx in range(0, len(parts), 2):
            node = parts[idx].strip()
            if not node:
                continue
            if diagnostic_only and node in skip_roots:
                continue
            entities.add(node)
    return entities


def _match_vocab_entities(text: str, vocab: Iterable[str]) -> Set[str]:
    text_low = text.lower()
    matched: Set[str] = set()
    for node in vocab:
        raw_low = node.lower()
        spaced = re.sub(r"\s+", " ", node.replace("_", " ").replace("-", " ")).strip().lower()
        # Strip trailing numeric order suffix (e.g. BPFO_Harmonic_Peak_3.05x -> bpfo harmonic peak)
        alias = re.sub(r"\s+\d+(?:\.\d+)?x$", "", spaced).strip()
        if raw_low in text_low or spaced in text_low or (len(alias) > 4 and alias in text_low):
            matched.add(node)
    return matched


def compute_grounding_metrics(
    ctx: DiagnosticContext,
    kg_entity_vocab: Optional[Iterable[str]] = None,
) -> Dict[str, float]:
    """Compute entity-level precision/recall/F1, legacy token recall, citation & GT metrics."""
    raw_g_path = ctx.retrieved_subgraphs.get("G_path", [])
    raw_g_neigh = ctx.retrieved_subgraphs.get("G_neigh", [])
    raw_g_fuzzy = ctx.retrieved_subgraphs.get("G_fuzzy", [])
    total_raw_paths = len(set(raw_g_path + raw_g_neigh + raw_g_fuzzy))
    pruned_count = len(ctx.pruned_paths)

    pruning_ratio = (
        round(1.0 - (pruned_count / total_raw_paths), 4)
        if total_raw_paths > 0
        else 0.0
    )

    # 1) Legacy bag-of-tokens recall (kept for auditing)
    
    kg_terms: Set[str] = set()
    for path in ctx.pruned_paths:
        parts = path.split("->")
        start_idx = 2 if len(parts) > 2 else 0
        for idx in range(start_idx, len(parts), 2):
            for tok in re.findall(r"[a-z0-9]+", parts[idx].lower()):
                if len(tok) > 3:
                    kg_terms.add(tok)

    combined_output = f"{ctx.rca_report} {ctx.remediation_plan}"
    combined_low = combined_output.lower()
    matched_terms = sum(1 for tok in kg_terms if tok in combined_low)
    legacy_score = round(matched_terms / len(kg_terms), 4) if kg_terms else 0.0

    # 2) Entity-level precision / recall / F1
    pruned_entities = _extract_entities_from_paths(ctx.pruned_paths)
    vocab = set(kg_entity_vocab or []) | pruned_entities | _extract_entities_from_paths(ctx.candidate_paths)
    mentioned_entities = _match_vocab_entities(combined_output, vocab)

    true_positives = len(mentioned_entities & pruned_entities)
    unsupported_count = len(mentioned_entities - pruned_entities)

    precision = (true_positives / len(mentioned_entities)) if mentioned_entities else 0.0
    diagnostic_pruned = _extract_entities_from_paths(ctx.pruned_paths, diagnostic_only=True) or pruned_entities
    tp_recall = len(mentioned_entities & diagnostic_pruned)
    recall = (tp_recall / len(diagnostic_pruned)) if diagnostic_pruned else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # 3) Path citation metrics [P0], [P1], ...
    cited_ids = {int(m) for m in re.findall(r"\[P(\d+)\]", combined_output)}
    valid_cited = {i for i in cited_ids if 0 <= i < pruned_count}
    invalid_cited = cited_ids - valid_cited

    path_citation_rate = (len(valid_cited) / pruned_count) if pruned_count > 0 else 0.0
    citation_hallucination_rate = (len(invalid_cited) / len(cited_ids)) if cited_ids else 0.0

    # 4) Ground-truth alignment metrics
    gt = ctx.resolved_ground_truth()
    gt_metrics: Dict[str, float] = {}
    verified_hits: List[float] = []
    verified_fields = set(gt.get("gt_verified_fields", []))

    for field_name, metric_key in (
        ("expected_component", "gt_component_hit"),
        ("expected_fault_mode", "gt_fault_mode_hit"),
        ("expected_root_cause", "gt_root_cause_hit"),
        ("expected_action", "gt_action_hit"),
    ):
        expected_val = gt.get(field_name)
        if expected_val:
            hit = 1.0 if _match_vocab_entities(combined_output, [str(expected_val)]) else 0.0
            gt_metrics[metric_key] = hit
            if field_name in verified_fields:
                verified_hits.append(hit)

    if verified_hits:
        gt_metrics["gt_verified_all_hit"] = 1.0 if all(h == 1.0 for h in verified_hits) else 0.0

    return {
        "raw_paths_count": float(total_raw_paths),
        "pruned_paths_count": float(pruned_count),
        "pruning_reduction_ratio": pruning_ratio,
        "legacy_token_grounding_score": legacy_score,
        "entity_grounding_score": round(f1, 4),
        "entity_grounding_precision": round(precision, 4),
        "entity_grounding_recall": round(recall, 4),
        "entity_unsupported_count": float(unsupported_count),
        "cited_paths_count": float(len(valid_cited)),
        "path_citation_rate": round(path_citation_rate, 4),
        "citation_hallucination_rate": round(citation_hallucination_rate, 4),
        "prune_fallback_used": 1.0 if ctx.prune_report.get("fallback_used") else 0.0,
        "ner_fallback_used": 1.0 if ctx.extraction_report.get("fallback_used") else 0.0,
        **gt_metrics,
    }


def aggregate_suite_metrics(records: List[Dict[str, Any]]) -> Dict[str, float]:
    """Aggregate case-level metrics into suite-level MLOps KPIs."""
    n_cases = len(records)
    if n_cases == 0:
        return {}

    executed = [r for r in records if not r.get("diagnosis_skipped", False)]
    n_executed = len(executed)
    clean_runs = [r for r in executed if r.get("metrics", {}).get("prune_fallback_used", 0.0) == 0.0]

    def _mean(items: List[Dict[str, Any]], key: str) -> float:
        vals = [r["metrics"][key] for r in items if key in r.get("metrics", {})]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    suite: Dict[str, float] = {
        "n_cases": float(n_cases),
        "n_executed": float(n_executed),
        "n_clean_pruned_runs": float(len(clean_runs)),
        "skip_rate": round((n_cases - n_executed) / n_cases, 4),
        "fallback_rate": _mean(executed, "prune_fallback_used"),
        "ner_fallback_rate": _mean(executed, "ner_fallback_used"),
        "entity_grounding_f1_mean": _mean(executed, "entity_grounding_score"),
        "entity_precision_mean": _mean(executed, "entity_grounding_precision"),
        "entity_recall_mean": _mean(executed, "entity_grounding_recall"),
        "legacy_token_score_mean": _mean(executed, "legacy_token_grounding_score"),
        "path_citation_rate_mean": _mean(executed, "path_citation_rate"),
        "pruning_ratio_mean_clean_only": _mean(clean_runs, "pruning_reduction_ratio"),
        "n_real_signal_cases": float(sum(1 for r in records if r.get("detection_eval_valid"))),
    }

    for gt_key, out_key in (
        ("gt_component_hit", "gt_component_accuracy"),
        ("gt_fault_mode_hit", "gt_fault_mode_accuracy"),
    ):
        vals = [r["metrics"][gt_key] for r in executed if gt_key in r.get("metrics", {})]
        if vals:
            suite[out_key] = round(sum(vals) / len(vals), 4)

    return suite


class DiagnosticExperimentTracker:
    """Tracks diagnostic runs, config/KG lineage, grounding scores, and artifacts in MLflow."""

    def __init__(
        self,
        tracking_uri: str,
        experiment_name: str,
        kg_entity_vocab: Optional[Iterable[str]] = None,
        config_path: Optional[Path] = Path("configs/pipeline_config.yaml"),
        kg_path: Optional[Path] = Path("artifacts/industrial_fault_kg.json"),
    ) -> None:
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.kg_entity_vocab = list(kg_entity_vocab) if kg_entity_vocab else None
        self.config_path = config_path
        self.kg_path = kg_path
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

    def compute_grounding_metrics(self, ctx: DiagnosticContext) -> Dict[str, float]:
        return compute_grounding_metrics(ctx, kg_entity_vocab=self.kg_entity_vocab)

    def log_diagnostic_run(
        self,
        run_name: str,
        params: Dict[str, Any],
        ctx: DiagnosticContext,
    ) -> str:
        metrics = self.compute_grounding_metrics(ctx)
        for step_name, latency in ctx.step_latencies_sec.items():
            metrics[f"latency_{step_name}_sec"] = latency

        with mlflow.start_run(run_name=run_name) as run:
            mlflow.set_tag("tracking_backend", self.tracking_uri)
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)

            if self.config_path and self.config_path.exists():
                mlflow.log_artifact(str(self.config_path), artifact_path="lineage")
            if self.kg_path and self.kg_path.exists():
                mlflow.log_artifact(str(self.kg_path), artifact_path="lineage")

            report_payload = asdict(ctx)
            with tempfile.TemporaryDirectory() as tmpdir:
                artifact_path = Path(tmpdir) / f"{run_name}_diagnostic_report.json"
                artifact_path.write_text(
                    json.dumps(report_payload, indent=2, default=str), encoding="utf-8"
                )
                mlflow.log_artifact(str(artifact_path), artifact_path="reports")

            return run.info.run_id