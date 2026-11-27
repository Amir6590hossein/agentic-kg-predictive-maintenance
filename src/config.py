"""Central configuration for the MAS-KG Fault Diagnosis pipeline.

Changes vs. v1
--------------
* All paths anchored to PROJECT_ROOT = Path(__file__).resolve().parents[1]
  (v1 resolved relative to the current working directory).
* Absolute SQLite URI for MLflow.
* Exposes the new retrieval / pruning / signal-processing knobs.
* Greedy decoding (temperature=0.0) for reproducible runs.
* Convenience kwarg builders so callers stay in sync with the config.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class SystemConfig:
    """Configuration for models, graph retrieval, signal processing and tracking."""

    # ------------------------------------------------------------- paths
    project_root: Path = PROJECT_ROOT
    artifacts_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "artifacts")
    kg_storage_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "artifacts" / "industrial_fault_kg.json"
    )
    mlflow_db_path: Path = field(default_factory=lambda: PROJECT_ROOT / "artifacts" / "mlflow.db")
    mlflow_tracking_uri: str = ""  # derived in __post_init__
    mlflow_experiment_name: str = "MAS_KG_Rotating_Machinery_Diagnostics"

    # ------------------------------------------------------------ models
    slm_model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    use_4bit: bool = True
    # agents.py allows 180 / 220 words (~290 tokens). 256 is a safe ~50% cut
    # from 512. Drop to 200 only if you also tighten those word budgets.
    max_new_tokens: int = 256
    temperature: float = 0.0  # 0.0 -> greedy, reproducible
    top_p: float = 1.0
    slm_seed: Optional[int] = 42
    allow_cpu_slm: bool = False  # guard against 3B fp32 CPU load (~12 GB RAM)

    # --------------------------------------------------- KG retrieval
    max_path_hops: int = 4
    similarity_threshold: float = 0.45
    top_k_fuzzy_paths: int = 3
    top_k_path: int = 12
    top_k_neighbor: int = 12
    max_paths_enumerated: int = 2000
    encode_batch_size: int = 64
    embedding_cache_limit: int = 20000
    use_faiss: bool = False

    # ------------------------------------------------- pruning / MAS
    fallback_policy: str = "top_k"  # "top_k" | "empty"
    fallback_top_k: int = 3
    max_candidate_paths: int = 24
    anomaly_gate: bool = True
    force_diagnosis: bool = False

    # --------------------------------------------- signal processing
    sampling_rate_hz: float = 64000.0  # Paderborn acquisition rate
    default_rpm: float = 1500.0        # N15 operating condition
    envelope_band_hz: Tuple[float, float] = (2000.0, 10000.0)
    envelope_spectrum_max_hz: float = 1000.0
    envelope_zero_pad_factor: int = 4
    bearing_harmonics: int = 3
    bearing_match_tolerance: float = 0.02       # relative, e.g. 2% of target
    bearing_match_min_score: float = 0.06       # fraction of envelope energy
    bearing_min_matched_harmonics: int = 2
    zscore_threshold: float = 4.0
    baseline_relative_sigma_floor: float = 0.08
    use_default_baseline: bool = True
    kurtosis_heuristic: float = 4.5   # non-Fisher; Gaussian == 3.0
    crest_heuristic: float = 4.0
    live_window_samples: int = 6400   # 0.1 s @ 64 kHz

    # --------------------------------------- 6203 bearing geometry
    # These reproduce the KG orders: BPFO 3.0526x, BPFI 4.9474x,
    # BSF 1.9927x, FTF 0.3816x.
    bearing_n_balls: int = 8
    bearing_ball_diameter_mm: float = 6.75
    bearing_pitch_diameter_mm: float = 28.5
    bearing_contact_angle_deg: float = 0.0

    # ------------------------------------------------------- app / UI
    stream_refresh_sec: float = 2.0
    stream_min_diagnosis_interval_sec: float = 60.0  # MAS throttle on T4
    stream_history_len: int = 40

    # ------------------------------------------------------- ontology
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
            "sensor_channel",
        ]
    )

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root).resolve()
        for attr in ("artifacts_dir", "kg_storage_path", "mlflow_db_path"):
            value = Path(getattr(self, attr))
            if not value.is_absolute():
                value = self.project_root / value
            setattr(self, attr, value)

        if not self.mlflow_tracking_uri:
            self.mlflow_tracking_uri = f"sqlite:///{Path(self.mlflow_db_path).as_posix()}"

        if self.fallback_policy not in ("top_k", "empty"):
            raise ValueError("fallback_policy must be 'top_k' or 'empty'")
        if self.max_new_tokens < 32:
            raise ValueError("max_new_tokens too small for structured output")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be in [0, 2]")

        nyquist = self.sampling_rate_hz / 2.0
        low, high = self.envelope_band_hz
        if not 0.0 < low < high:
            raise ValueError("envelope_band_hz must satisfy 0 < low < high")
        if high >= nyquist:
            self.envelope_band_hz = (low, round(0.95 * nyquist, 2))
        if self.envelope_spectrum_max_hz >= nyquist:
            self.envelope_spectrum_max_hz = round(0.5 * nyquist, 2)

        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        Path(self.mlflow_db_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.kg_storage_path).parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------- kwarg builders

    def retrieval_kwargs(self) -> Dict[str, Any]:
        return {
            "embedding_model_name": self.embedding_model_name,
            "similarity_threshold": self.similarity_threshold,
            "max_hops": self.max_path_hops,
            "top_k_fuzzy": self.top_k_fuzzy_paths,
            "top_k_path": self.top_k_path,
            "top_k_neighbor": self.top_k_neighbor,
            "max_paths_enumerated": self.max_paths_enumerated,
            "encode_batch_size": self.encode_batch_size,
            "embedding_cache_limit": self.embedding_cache_limit,
            "use_faiss": self.use_faiss,
        }

    def slm_kwargs(self) -> Dict[str, Any]:
        return {
            "model_name": self.slm_model_name,
            "use_4bit": self.use_4bit,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "allow_cpu": self.allow_cpu_slm,
            "seed": self.slm_seed,
        }

    def extractor_kwargs(self) -> Dict[str, Any]:
        return {
            "fallback_policy": self.fallback_policy,
            "fallback_top_k": self.fallback_top_k,
        }

    def summarizer_kwargs(self) -> Dict[str, Any]:
        return {
            "sampling_rate": self.sampling_rate_hz,
            "rpm": None,  # let the summarizer fall back to default_rpm
            "use_default_baseline": self.use_default_baseline,
        }

    def bearing_kwargs(self) -> Dict[str, Any]:
        return {
            "n_balls": self.bearing_n_balls,
            "ball_diameter_mm": self.bearing_ball_diameter_mm,
            "pitch_diameter_mm": self.bearing_pitch_diameter_mm,
            "contact_angle_deg": self.bearing_contact_angle_deg,
        }


def get_config(**overrides: Any) -> SystemConfig:
    """Return a validated configuration; overrides are applied before validation."""
    return SystemConfig(**overrides)