"""MLflow experiment tracking, artifact lineage, and KG grounding evaluation utilities."""

import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional
import mlflow

from src.agents import DiagnosticContext


class DiagnosticExperimentTracker:
    """Tracks diagnostic runs, config/KG lineage, grounding scores, and artifacts in MLflow."""

    def __init__(
        self,
        tracking_uri: str,
        experiment_name: str,
        config_path: Optional[Path] = Path("configs/pipeline_config.yaml"),
        kg_path: Optional[Path] = Path("artifacts/industrial_fault_kg.json"),
    ) -> None:
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.config_path = config_path
        self.kg_path = kg_path
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

    @staticmethod
    def compute_grounding_metrics(ctx: DiagnosticContext) -> Dict[str, float]:
        """Compute entity grounding coverage and path pruning efficiency."""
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

        kg_terms = set()
        for path in ctx.pruned_paths:
            parts = path.split("->")
            for idx in range(0, len(parts), 2):
                entity_tokens = parts[idx].lower().replace("_", " ").split()
                for tok in entity_tokens:
                    if len(tok) > 3:
                        kg_terms.add(tok)

        combined_output = f"{ctx.rca_report} {ctx.remediation_plan}".lower()
        matched_terms = sum(1 for tok in kg_terms if tok in combined_output)
        grounding_score = (
            round(matched_terms / len(kg_terms), 4) if kg_terms else 0.0
        )

        return {
            "raw_paths_count": float(total_raw_paths),
            "pruned_paths_count": float(pruned_count),
            "pruning_reduction_ratio": pruning_ratio,
            "entity_grounding_score": grounding_score,
        }

    def log_diagnostic_run(
        self,
        run_name: str,
        params: Dict[str, Any],
        ctx: DiagnosticContext,
    ) -> str:
        """Log parameters, metrics, config YAML, KG snapshot, and JSON report to MLflow."""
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
                    json.dumps(report_payload, indent=2), encoding="utf-8"
                )
                mlflow.log_artifact(str(artifact_path), artifact_path="reports")

            return run.info.run_id
        def aggregate_suite_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
            """Compute macro-averaged grounding, pruning, and latency metrics across benchmark cases."""
            if not records:
                return {}

            total_cases = len(records)
            avg_grounding = sum(
                r.get("metrics", {}).get("entity_grounding_score", 0.0) for r in records
            ) / total_cases
            avg_pruning = sum(
                r.get("metrics", {}).get("pruning_reduction_ratio", 0.0) for r in records
            ) / total_cases
            avg_latency = sum(
                r.get("latencies", {}).get("total_pipeline", 0.0) for r in records
            ) / total_cases

            return {
                "total_cases": float(total_cases),
                "mean_entity_grounding_score": round(avg_grounding, 4),
                "mean_pruning_reduction_ratio": round(avg_pruning, 4),
                "mean_total_latency_sec": round(avg_latency, 4),
            }