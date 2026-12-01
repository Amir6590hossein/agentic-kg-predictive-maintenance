"""Central configuration loader merging configs/pipeline_config.yaml, env vars, and CLI overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import yaml


@dataclass
class SystemConfig:
    """Configuration parameters for models, retrieval, signal processing, and MLOps tracking."""

    project_root: Path = Path(".")
    config_file: Path = Path("configs/pipeline_config.yaml")
    artifacts_dir: Path = Path("artifacts")
    kg_storage_path: Path = Path("artifacts/industrial_fault_kg.json")

    # MLOps / MLflow settings
    tracking_backend: str = "auto"
    mlflow_tracking_uri: str = "sqlite:///artifacts/mlflow.db"
    mlflow_experiment_name: str = "MAS_KG_Rotating_Machinery_Diagnostics"
    log_kg_artifact: bool = True

    # Model & generation settings
    slm_model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    use_4bit: bool = True
    max_new_tokens: int = 256
    temperature: float = 0.1
    top_p: float = 0.9
    allow_cpu: bool = False
    seed: Optional[int] = 42

    # Knowledge Graph Retrieval parameters
    max_path_hops: int = 4
    similarity_threshold: float = 0.45
    top_k_fuzzy_paths: int = 3
    top_k_path: int = 12
    top_k_neighbor: int = 12
    max_candidate_paths: int = 24
    use_faiss: bool = False

    # Extractor / Pruning fallback settings
    fallback_policy: str = "top_k"
    fallback_top_k: int = 3

    # Anomaly Gate & Signal Processing settings
    anomaly_gate: bool = True
    use_default_baseline: bool = True
    zscore_threshold: float = 4.0
    kurtosis_heuristic: float = 4.5
    crest_heuristic: float = 4.0
    baseline_relative_sigma_floor: float = 0.08
    sampling_rate_hz: float = 64000.0
    live_window_samples: int = 6400
    default_rpm: float = 1500.0
    envelope_band_hz: Tuple[float, float] = (1000.0, 5000.0)
    envelope_spectrum_max_hz: float = 500.0
    envelope_zero_pad_factor: int = 2
    bearing_harmonics: int = 3
    bearing_match_tolerance: float = 0.05
    bearing_match_min_score: float = 0.15
    bearing_min_matched_harmonics: int = 2

    # 6203 Bearing geometry
    n_balls: int = 8
    ball_diameter_mm: float = 6.75
    pitch_diameter_mm: float = 28.5
    contact_angle_deg: float = 0.0

    # Serving settings
    streamlit_port: int = 8501
    stream_refresh_sec: float = 2.0
    stream_min_diagnosis_interval_sec: float = 30.0
    stream_history_len: int = 40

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

    def retrieval_kwargs(self) -> Dict[str, Any]:
        return {
            "embedding_model_name": self.embedding_model_name,
            "similarity_threshold": self.similarity_threshold,
            "max_hops": self.max_path_hops,
            "top_k_fuzzy": self.top_k_fuzzy_paths,
            "top_k_path": self.top_k_path,
            "top_k_neighbor": self.top_k_neighbor,
            "use_faiss": self.use_faiss,
        }

    def slm_kwargs(self) -> Dict[str, Any]:
        return {
            "model_name": self.slm_model_name,
            "use_4bit": self.use_4bit,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "allow_cpu": self.allow_cpu,
            "seed": self.seed,
        }

    def extractor_kwargs(self) -> Dict[str, Any]:
        return {
            "fallback_policy": self.fallback_policy,
            "fallback_top_k": self.fallback_top_k,
        }

    def bearing_kwargs(self) -> Dict[str, Any]:
        return {
            "n_balls": self.n_balls,
            "ball_diameter_mm": self.ball_diameter_mm,
            "pitch_diameter_mm": self.pitch_diameter_mm,
            "contact_angle_deg": self.contact_angle_deg,
        }


def _resolve_mlflow_target(mlops_cfg: Dict[str, Any], default_sqlite: str) -> tuple[str, str]:
    """Select remote MLflow URI (DagsHub/Databricks) if set in env, otherwise local SQLite."""
    remote_uri = os.getenv("MLFLOW_TRACKING_URI")
    if remote_uri:
        exp_name = os.getenv(
            "MLFLOW_EXPERIMENT_NAME",
            mlops_cfg.get("local_experiment_name", "MAS_KG_Rotating_Machinery_Diagnostics"),
        )
        return remote_uri, exp_name

    exp_name = mlops_cfg.get("local_experiment_name", "MAS_KG_Rotating_Machinery_Diagnostics")
    return default_sqlite, exp_name


def get_config(
    config_path: str | Path = "configs/pipeline_config.yaml",
    **overrides: Any,
) -> SystemConfig:
    """Load YAML configuration, apply environment variables and keyword overrides."""
    cfg = SystemConfig(config_file=Path(config_path))

    if cfg.config_file.exists():
        raw: Dict[str, Any] = yaml.safe_load(cfg.config_file.read_text(encoding="utf-8")) or {}
        proj = raw.get("project", {})
        cfg.artifacts_dir = Path(proj.get("artifacts_dir", cfg.artifacts_dir))
        cfg.kg_storage_path = Path(proj.get("kg_storage_path", cfg.kg_storage_path))

        models = raw.get("models", {})
        for k in ("slm_model_name", "embedding_model_name", "use_4bit", "max_new_tokens", "temperature", "top_p"):
            if k in models:
                setattr(cfg, k, models[k])

        ret = raw.get("retrieval", {})
        for k in ("max_path_hops", "similarity_threshold", "top_k_fuzzy_paths", "top_k_path", "top_k_neighbor", "use_faiss"):
            if k in ret:
                setattr(cfg, k, ret[k])

        gate = raw.get("anomaly_gate", {})
        if "kurtosis_threshold" in gate:
            cfg.kurtosis_heuristic = float(gate["kurtosis_threshold"])
        if "crest_factor_threshold" in gate:
            cfg.crest_heuristic = float(gate["crest_factor_threshold"])
        if "sampling_rate_hz" in gate:
            cfg.sampling_rate_hz = float(gate["sampling_rate_hz"])

        mlops = raw.get("mlops", {})
        cfg.tracking_backend = mlops.get("tracking_backend", cfg.tracking_backend)
        cfg.log_kg_artifact = bool(mlops.get("log_kg_artifact", cfg.log_kg_artifact))
        default_sqlite = mlops.get("local_sqlite_uri", f"sqlite:///{(cfg.artifacts_dir / 'mlflow.db').as_posix()}")
        cfg.mlflow_tracking_uri, cfg.mlflow_experiment_name = _resolve_mlflow_target(mlops, default_sqlite)

        serving = raw.get("serving", {})
        if "streamlit_port" in serving:
            cfg.streamlit_port = int(serving["streamlit_port"])
        if "default_refresh_sec" in serving:
            cfg.stream_refresh_sec = float(serving["default_refresh_sec"])

        if "entity_types" in raw:
            cfg.entity_types = list(raw["entity_types"])

    # Handle explicit overrides (including test isolation kwargs)
    mlflow_db_path = overrides.pop("mlflow_db_path", None)
    for key, value in overrides.items():
        if value is not None and hasattr(cfg, key):
            setattr(cfg, key, value)

    cfg.artifacts_dir = Path(cfg.artifacts_dir).resolve()
    if "kg_storage_path" not in overrides:
        cfg.kg_storage_path = cfg.artifacts_dir / "industrial_fault_kg.json"
    else:
        cfg.kg_storage_path = Path(cfg.kg_storage_path).resolve()

    if mlflow_db_path is not None:
        cfg.mlflow_tracking_uri = f"sqlite:///{Path(mlflow_db_path).resolve().as_posix()}"
    elif not os.getenv("MLFLOW_TRACKING_URI"):
        cfg.mlflow_tracking_uri = f"sqlite:///{(cfg.artifacts_dir / 'mlflow.db').as_posix()}"

    if cfg.fallback_policy not in ("top_k", "empty"):
        raise ValueError(f"Invalid fallback_policy: {cfg.fallback_policy}")

    # Clamp envelope upper frequency strictly below Nyquist
    nyquist = 0.5 * cfg.sampling_rate_hz
    low_hz, high_hz = cfg.envelope_band_hz
    if high_hz >= nyquist:
        cfg.envelope_band_hz = (low_hz, round(0.95 * nyquist, 2))

    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    return cfg