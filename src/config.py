"""Central configuration loader reading from configs/pipeline_config.yaml and environment variables."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List
import yaml


@dataclass
class SystemConfig:
    """Configuration parameters for models, graph retrieval, anomaly gate, and MLOps tracking."""

    project_root: Path = Path(".")
    config_file: Path = Path("configs/pipeline_config.yaml")
    artifacts_dir: Path = Path("artifacts")
    kg_storage_path: Path = Path("artifacts/industrial_fault_kg.json")

    # MLOps / MLflow settings
    tracking_backend: str = "auto"
    mlflow_tracking_uri: str = "sqlite:///artifacts/mlflow.db"
    mlflow_experiment_name: str = "MAS_KG_Rotating_Machinery_Diagnostics"
    log_kg_artifact: bool = True

    # Model identifiers
    slm_model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Quantization and generation settings
    use_4bit: bool = True
    max_new_tokens: int = 512
    temperature: float = 0.1
    top_p: float = 0.9

    # Knowledge Graph Retrieval parameters
    max_path_hops: int = 4
    similarity_threshold: float = 0.45
    top_k_fuzzy_paths: int = 3

    # Anomaly Gate thresholds
    kurtosis_threshold: float = 4.5
    crest_factor_threshold: float = 4.0
    rms_threshold: float = 1.5
    sampling_rate_hz: float = 64000.0

    # Serving settings
    streamlit_port: int = 8501

    entity_types: List[str] = field(
        default_factory=lambda: [
            "equipment",
            "component",
            "subsystem",
            "fault_mode",
            "symptom",
            "spectral_signature",
            "root_cause",
            "remediation_action",
            "criticality",
        ]
    )


def _resolve_mlflow_target(mlops_cfg: Dict[str, Any]) -> tuple[str, str]:
    """Select Databricks MLflow when credentials exist in env, otherwise fallback to local SQLite."""
    backend = os.getenv("MLFLOW_BACKEND", mlops_cfg.get("tracking_backend", "auto")).lower()
    has_databricks = bool(os.getenv("DATABRICKS_HOST") and os.getenv("DATABRICKS_TOKEN"))

    if backend == "databricks" or (backend == "auto" and has_databricks):
        exp_name = os.getenv(
            "DATABRICKS_EXPERIMENT_PATH",
            mlops_cfg.get("databricks_experiment_path", "/Users/default/MAS_KG_Diagnostics"),
        )
        return "databricks", exp_name

    sqlite_uri = mlops_cfg.get("local_sqlite_uri", "sqlite:///artifacts/mlflow.db")
    exp_name = mlops_cfg.get("local_experiment_name", "MAS_KG_Rotating_Machinery_Diagnostics")
    return sqlite_uri, exp_name


def get_config(config_path: str | Path = "configs/pipeline_config.yaml") -> SystemConfig:
    """Load YAML configuration, resolve environment overrides, and ensure directories exist."""
    cfg = SystemConfig(config_file=Path(config_path))

    if cfg.config_file.exists():
        raw: Dict[str, Any] = yaml.safe_load(cfg.config_file.read_text(encoding="utf-8")) or {}

        proj = raw.get("project", {})
        cfg.artifacts_dir = Path(proj.get("artifacts_dir", cfg.artifacts_dir))
        cfg.kg_storage_path = Path(proj.get("kg_storage_path", cfg.kg_storage_path))

        models = raw.get("models", {})
        cfg.slm_model_name = models.get("slm_model_name", cfg.slm_model_name)
        cfg.embedding_model_name = models.get("embedding_model_name", cfg.embedding_model_name)
        cfg.use_4bit = bool(models.get("use_4bit", cfg.use_4bit))
        cfg.max_new_tokens = int(models.get("max_new_tokens", cfg.max_new_tokens))
        cfg.temperature = float(models.get("temperature", cfg.temperature))
        cfg.top_p = float(models.get("top_p", cfg.top_p))

        ret = raw.get("retrieval", {})
        cfg.max_path_hops = int(ret.get("max_path_hops", cfg.max_path_hops))
        cfg.similarity_threshold = float(ret.get("similarity_threshold", cfg.similarity_threshold))
        cfg.top_k_fuzzy_paths = int(ret.get("top_k_fuzzy_paths", cfg.top_k_fuzzy_paths))

        gate = raw.get("anomaly_gate", {})
        cfg.kurtosis_threshold = float(gate.get("kurtosis_threshold", cfg.kurtosis_threshold))
        cfg.crest_factor_threshold = float(gate.get("crest_factor_threshold", cfg.crest_factor_threshold))
        cfg.rms_threshold = float(gate.get("rms_threshold", cfg.rms_threshold))
        cfg.sampling_rate_hz = float(gate.get("sampling_rate_hz", cfg.sampling_rate_hz))

        mlops = raw.get("mlops", {})
        cfg.tracking_backend = mlops.get("tracking_backend", cfg.tracking_backend)
        cfg.log_kg_artifact = bool(mlops.get("log_kg_artifact", cfg.log_kg_artifact))
        cfg.mlflow_tracking_uri, cfg.mlflow_experiment_name = _resolve_mlflow_target(mlops)

        serving = raw.get("serving", {})
        cfg.streamlit_port = int(serving.get("streamlit_port", cfg.streamlit_port))

        if "entity_types" in raw:
            cfg.entity_types = list(raw["entity_types"])
    else:
        cfg.mlflow_tracking_uri, cfg.mlflow_experiment_name = _resolve_mlflow_target({})

    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    return cfg