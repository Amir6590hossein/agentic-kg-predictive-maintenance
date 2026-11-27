"""MLflow tracking + evidence-grounded evaluation metrics.

Changes vs. v1
--------------
* Entity-level EXACT ID matching (with numeric-suffix aliases), not token soup.
* Adds precision / recall / F1 over canonical KG entities.
* Reports prune fallback and NER fallback explicitly (per-run flag + suite rate).
* Adds path citation metrics from [P#] markers.
* Adds ground-truth hits (Paderborn bearing code / AI4I failure flags).
* Keeps the old token-recall number as `legacy_token_grounding_score` so the
  before/after comparison is auditable.
* Logs prune_status / retrieval / provenance as MLflow params.
"""

from __future__ import annotations

import json
import re
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

import mlflow

from src.agents import DiagnosticContext

_GENERIC_ENTITIES = {"high", "medium", "low", "none", "normal", "critical", "unknown"}


# --------------------------------------------------------------------- helpers


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower().replace("_", " ").replace("-", " ")).strip()


def _entity_aliases(entity_id: str) -> Set[str]:
    """Exact-phrase aliases for a canonical KG node ID."""
    base = _norm(entity_id)
    if len(base) < 6 or base in _GENERIC_ENTITIES:
        return set()
    aliases = {base}
    trimmed = re.sub(r"\s+[\d.]+x?$", "", base)  # 'bpfo harmonic peak 3.05x' -> 'bpfo harmonic peak'
    if len(trimmed) >= 6:
        aliases.add(trimmed)
    return aliases


def _entities_from_paths(paths: Iterable[str]) -> Set[str]:
    """Path format is entity->relation->entity->... so even indices are entities."""
    entities: Set[str] = set()
    for path in paths:
        parts = str(path).split("->")
        for idx in range(0, len(parts), 2):
            node = parts[idx].strip()
            if node:
                entities.add(node)
    return entities


def _mentioned(entity_ids: Iterable[str], output_norm: str) -> Set[str]:
    found: Set[str] = set()
    for entity_id in entity_ids:
        aliases = _entity_aliases(entity_id)
        if any(alias in output_norm for alias in aliases):
            found.add(entity_id)
    return found


def _f(value: Any) -> float:
    try:
        out = float(value)
        return out if out == out else 0.0  # NaN guard
    except (TypeError, ValueError):
        return 0.0


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        try:
            return obj.item()
        except Exception:
            return str(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


# --------------------------------------------------------------------- metrics


def compute_grounding_metrics(
    ctx: DiagnosticContext,
    kg_entity_vocab: Optional[Iterable[str]] = None,
) -> Dict[str, float]:
    """Evidence-grounded evaluation of one diagnostic run."""
    retrieved = ctx.retrieved_subgraphs or {}
    bucket_union = list(
        dict.fromkeys(
            retrieved.get("G_path", [])
            + retrieved.get("G_neigh", [])
            + retrieved.get("G_fuzzy", [])
        )
    )
    candidates = list(ctx.candidate_paths) or bucket_union
    pruned = list(ctx.pruned_paths)

    n_raw, n_pruned = len(candidates), len(pruned)
    pruning_ratio = round(1.0 - (n_pruned / n_raw), 4) if n_raw else 0.0

    output_norm = _norm(f"{ctx.rca_report} {ctx.remediation_plan}")
    pruned_entities = _entities_from_paths(pruned)
    vocab = set(kg_entity_vocab) if kg_entity_vocab else _entities_from_paths(candidates + pruned)
    vocab |= pruned_entities

    mentioned = _mentioned(vocab, output_norm)
    supported = mentioned & pruned_entities

    precision = len(supported) / len(mentioned) if mentioned else 0.0
    recall = len(supported) / len(pruned_entities) if pruned_entities else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    # --- legacy token-recall metric, kept ONLY for before/after auditing ---
    kg_terms: Set[str] = set()
    for entity_id in pruned_entities:
        for tok in _norm(entity_id).split():
            if len(tok) > 3:
                kg_terms.add(tok)
    legacy = (
        sum(1 for tok in kg_terms if tok in output_norm) / len(kg_terms) if kg_terms else 0.0
    )

    # --- path citations [P#] ---
    cited = {int(m) for m in re.findall(r"\[P(\d+)\]", f"{ctx.rca_report} {ctx.remediation_plan}")}
    valid_cited = {i for i in cited if 0 <= i < n_pruned}
    citation_rate = len(valid_cited) / n_pruned if n_pruned else 0.0
    citation_hallucination = (len(cited) - len(valid_cited)) / len(cited) if cited else 0.0

    prune_report = ctx.prune_report or {}
    extraction_report = ctx.extraction_report or {}
    retrieval_report = ctx.retrieval_report or {}

    metrics: Dict[str, float] = {
        # legacy keys kept for dashboard.py / app.py compatibility
        "raw_paths_count": float(n_raw),
        "pruned_paths_count": float(n_pruned),
        "pruning_reduction_ratio": pruning_ratio,
        "entity_grounding_score": round(f1, 4),  # REDEFINED as entity-level F1
        # new entity-level metrics
        "entity_grounding_precision": round(precision, 4),
        "entity_grounding_recall": round(recall, 4),
        "entity_mentioned_count": float(len(mentioned)),
        "entity_supported_count": float(len(supported)),
        "entity_unsupported_count": float(len(mentioned - pruned_entities)),
        "legacy_token_grounding_score": round(legacy, 4),
        # evidence utilisation
        "path_citation_rate": round(citation_rate, 4),
        "citation_hallucination_rate": round(citation_hallucination, 4),
        "cited_paths_count": float(len(valid_cited)),
        # pipeline health
        "prune_fallback_used": 1.0 if prune_report.get("fallback_used") else 0.0,
        "ner_fallback_used": 1.0 if str(extraction_report.get("status", "")).startswith("fallback") else 0.0,
        "fuzzy_retrieval_triggered": 1.0 if retrieval_report.get("fuzzy_triggered") else 0.0,
        "seed_nodes_count": float(retrieval_report.get("n_seed_nodes", len(retrieved.get("seed_nodes", [])))),
        "retrieved_paths_total": float(
            retrieval_report.get("n_raw_path", 0) + retrieval_report.get("n_raw_neighbor", 0)
        ),
        "diagnosis_skipped": 1.0 if ctx.diagnosis_skipped else 0.0,
        "anomaly_detected": 1.0 if ctx.telemetry_summary.get("anomaly_detected") else 0.0,
    }

    # --- ground truth hits ---
    gt = ctx.resolved_ground_truth()
    expectations = {
        "expected_component": "gt_component_hit",
        "expected_fault_mode": "gt_fault_mode_hit",
        "expected_root_cause": "gt_root_cause_hit",
        "expected_action": "gt_action_hit",
    }
    available, verified_hits, verified_total = 0, 0, 0
    verified_fields = set(gt.get("gt_verified_fields") or list(expectations))
    for key, metric_name in expectations.items():
        expected = gt.get(key)
        if not expected:
            continue
        available += 1
        hit = bool(_entity_aliases(str(expected)) & set()) or any(
            alias in output_norm for alias in _entity_aliases(str(expected))
        )
        metrics[metric_name] = 1.0 if hit else 0.0
        if key in verified_fields:
            verified_total += 1
            verified_hits += int(hit)

    metrics["gt_available"] = 1.0 if available else 0.0
    metrics["gt_fields_count"] = float(available)
    metrics["gt_verified_all_hit"] = (
        round(verified_hits / verified_total, 4) if verified_total else 0.0
    )
    metrics["gt_detection_eval_valid"] = 1.0 if gt.get("detection_eval_valid") else 0.0
    return {k: _f(v) for k, v in metrics.items()}


def aggregate_suite_metrics(records: List[Dict[str, Any]]) -> Dict[str, float]:
    """Suite-level aggregation; fallback_rate is only meaningful across runs."""
    rows = [r.get("metrics", r) for r in records]
    rows = [r for r in rows if isinstance(r, dict)]
    if not rows:
        return {}

    def mean(key: str, subset: Optional[List[Dict[str, Any]]] = None) -> float:
        pool = subset if subset is not None else rows
        vals = [_f(r[key]) for r in pool if key in r]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    executed = [r for r in rows if not r.get("diagnosis_skipped")]
    clean = [r for r in executed if not r.get("prune_fallback_used")]
    gt_rows = [r for r in executed if r.get("gt_available")]
    real_rows = [r for r in rows if r.get("gt_detection_eval_valid")]

    return {
        "n_cases": float(len(rows)),
        "n_executed": float(len(executed)),
        "skip_rate": round(1.0 - len(executed) / len(rows), 4),
        "fallback_rate": mean("prune_fallback_used", executed),
        "ner_fallback_rate": mean("ner_fallback_used", executed),
        "entity_grounding_f1_mean": mean("entity_grounding_score", executed),
        "entity_precision_mean": mean("entity_grounding_precision", executed),
        "entity_recall_mean": mean("entity_grounding_recall", executed),
        "legacy_token_score_mean": mean("legacy_token_grounding_score", executed),
        "path_citation_rate_mean": mean("path_citation_rate", executed),
        "pruning_ratio_mean_clean_only": mean("pruning_reduction_ratio", clean),
        "n_clean_pruned_runs": float(len(clean)),
        "gt_component_accuracy": mean("gt_component_hit", gt_rows),
        "gt_fault_mode_accuracy": mean("gt_fault_mode_hit", gt_rows),
        "gt_verified_all_hit_mean": mean("gt_verified_all_hit", gt_rows),
        "n_gt_cases": float(len(gt_rows)),
        "n_real_signal_cases": float(len(real_rows)),
    }


# --------------------------------------------------------------------- tracker


class DiagnosticExperimentTracker:
    """Logs params, grounding metrics, latency and JSON artifacts to MLflow."""

    def __init__(
        self,
        tracking_uri: str,
        experiment_name: str,
        kg_entity_vocab: Optional[Iterable[str]] = None,
    ) -> None:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        self.kg_entity_vocab = set(kg_entity_vocab) if kg_entity_vocab else None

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
            metrics[f"latency_{step_name}_sec"] = _f(latency)

        gt = ctx.resolved_ground_truth()
        prune_report = ctx.prune_report or {}
        auto_params = {
            "prune_status": str(prune_report.get("status", "unknown"))[:120],
            "prune_fallback_used": bool(prune_report.get("fallback_used", False)),
            "ner_status": str((ctx.extraction_report or {}).get("status", "unknown"))[:120],
            "retrieval_ranking": str((ctx.retrieval_report or {}).get("ranking", "unknown"))[:60],
            "fuzzy_triggered": bool((ctx.retrieval_report or {}).get("fuzzy_triggered", False)),
            "diagnosis_skipped": ctx.diagnosis_skipped,
            "skip_reason": ctx.skip_reason or "none",
            "signal_provenance": str(gt.get("signal_provenance", "unspecified"))[:120],
            "gt_label_source": str(gt.get("label_source", "none"))[:120],
            "detection_eval_valid": bool(gt.get("detection_eval_valid", False)),
            "n_candidate_paths": len(ctx.candidate_paths),
        }
        merged = {**auto_params, **(params or {})}  # caller params win

        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({k: str(v)[:480] for k, v in merged.items()})
            mlflow.log_metrics(metrics)
            if ctx.prune_report:
                mlflow.set_tag("prune_status", str(ctx.prune_report.get("status", "unknown")))
            mlflow.set_tag("signal_provenance", str(gt.get("signal_provenance", "unspecified")))

            payload = _jsonable(asdict(ctx))
            with tempfile.TemporaryDirectory() as tmpdir:
                artifact_path = Path(tmpdir) / f"{run_name}_diagnostic_report.json"
                artifact_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                mlflow.log_artifact(str(artifact_path))
            return run.info.run_id