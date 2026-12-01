"""Real dataset adapters for Paderborn Bearing (.mat) and AI4I 2020 (tabular).

Changes vs. v1
--------------
* Real Paderborn .mat loading with a robust structured-array walker.
* Case-insensitive AI4I CSV discovery + hard guard on required columns.
* AI4I TWF/HDF/PWF/OSF/RNF flags used as ground truth, plus physics-derived
  failure criteria (temperature gap, power window, tool-wear x torque).
* Every signal carries `signal_provenance` and `detection_eval_valid` so
  synthetic / surrogate data can never be silently reported as real.

HONESTY NOTES
-------------
* AI4I 2020 is a TABULAR snapshot dataset, not vibration telemetry. The window
  returned for it is an explicitly labelled SURROGATE and must not be used to
  report detection performance.
* Paderborn directory codes give the damaged race (component / fault location).
  Root-cause and remediation labels are OUR ontology, not dataset annotations;
  `gt_verified_fields` marks which expectations are dataset-verified.
"""

from __future__ import annotations

import logging
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PADERBORN_SAMPLING_RATE_HZ = 64000.0  # documented acquisition rate
DEFAULT_WINDOW_SIZE = 6400            # 0.1 s @ 64 kHz

BenchmarkCase = Tuple[str, str, str, np.ndarray, Dict[str, Any]]

# KG-consistent expectations per damaged race (Paderborn bearing codes)
_RACE_EXPECTATIONS: Dict[str, Dict[str, Any]] = {
    "outer_race": {
        "expected_component": "Outer_Race",
        "expected_fault_mode": "Outer_Race_Spalling",
        "expected_root_cause": "Cyclic_Fatigue_And_Lubrication_Starvation",
        "expected_action": "Replace_6203_Bearing_And_Flush_Grease",
    },
    "inner_race": {
        "expected_component": "Inner_Race",
        "expected_fault_mode": "Inner_Race_Pitting",
        "expected_root_cause": "Shaft_Misalignment_And_Radial_Overload",
        "expected_action": "Perform_Laser_Shaft_Alignment_And_Replace_Bearing",
    },
    "combined": {
        "expected_component": "Outer_Race",
        "expected_fault_mode": "Outer_Race_Spalling",
        "expected_root_cause": "Cyclic_Fatigue_And_Lubrication_Starvation",
        "expected_action": "Replace_6203_Bearing_And_Flush_Grease",
        "secondary_fault_mode": "Inner_Race_Pitting",
    },
    "healthy": {
        "expected_component": "Drive_End_Bearing_6203",
        "expect_no_fault": True,
    },
}

_AI4I_FAILURE_COLUMNS = ("TWF", "HDF", "PWF", "OSF", "RNF")

# AI4I failure flag -> KG entities. Unmapped flags are reported, never invented.
_AI4I_TO_KG: Dict[str, Dict[str, Any]] = {
    "HDF": {
        "expected_component": "Rotor_Shaft_Coupling",
        "expected_fault_mode": "Overstrain_And_Heat_Dissipation_Failure",
        "expected_root_cause": "Cooling_Channel_Blockage_And_Excessive_Load",
        "expected_action": "Reduce_Torque_Load_And_Inspect_Cooling_Fan",
    },
    "OSF": {
        "expected_component": "Rotor_Shaft_Coupling",
        "expected_fault_mode": "Overstrain_And_Heat_Dissipation_Failure",
        "expected_root_cause": "Cooling_Channel_Blockage_And_Excessive_Load",
        "expected_action": "Reduce_Torque_Load_And_Inspect_Cooling_Fan",
    },
    # TWF / PWF / RNF have no corresponding node in the current KG.
}


def _fit_window(signal: np.ndarray, window_size: int, offset_ratio: float = 0.25) -> np.ndarray:
    """Crop a deterministic window; tile if the source is shorter."""
    flat = np.asarray(signal, dtype=np.float64).ravel()
    n = flat.size
    if n == 0:
        raise ValueError("Empty signal.")
    if n >= window_size:
        start = int((n - window_size) * offset_ratio)
        return flat[start : start + window_size].copy()
    reps = int(np.ceil(window_size / n))
    return np.tile(flat, reps)[:window_size].copy()


class IndustrialDatasetAdapter:
    """Loads real Kaggle datasets, with clearly-labelled synthetic fallbacks."""

    # ------------------------------------------------------------ discovery

    @staticmethod
    def _search_roots(primary: Path) -> List[Path]:
        roots = [Path(primary)]
        roots += [Path(p) for p in ("data", "datasets", "input")]
        seen, out = set(), []
        for root in roots:
            key = str(root.resolve()) if root.exists() else str(root)
            if key not in seen:
                seen.add(key)
                out.append(root)
        return out

    @classmethod
    def find_ai4i_csv(cls, search_root: Path = Path("/kaggle/input")) -> Optional[Path]:
        """Case-insensitive search; honours the AI4I_CSV env override."""
        override = os.environ.get("AI4I_CSV")
        if override and Path(override).is_file():
            return Path(override)
        for root in cls._search_roots(search_root):
            if not root.exists():
                continue
            for csv_path in sorted(root.rglob("*.csv")):
                if "ai4i" in csv_path.name.lower():
                    logger.info("AI4I CSV found: %s", csv_path)
                    return csv_path
        return None

    @classmethod
    def find_paderborn_files(cls, search_root: Path = Path("/kaggle/input")) -> List[Path]:
        """Locate Paderborn .mat measurements by bearing-code token."""
        override = os.environ.get("PADERBORN_ROOT")
        roots = [Path(override)] if override else cls._search_roots(search_root)
        found: List[Path] = []
        for root in roots:
            if not root.exists():
                continue
            for mat_path in sorted(root.rglob("*.mat")):
                if cls.parse_paderborn_metadata(mat_path).get("bearing_code"):
                    found.append(mat_path)
        if found:
            logger.info("Paderborn .mat files found: %d", len(found))
        return found

    # ------------------------------------------------------------- Paderborn

    @staticmethod
    def parse_paderborn_metadata(path: Path) -> Dict[str, Any]:
        """Extract bearing code and operating point from directory / file name.

        Naming convention: N15_M07_F10_KA01_1.mat
          N15 -> 1500 rpm, M07 -> 0.7 Nm torque, F10 -> 1000 N radial force.
        Bearing codes: K0xx healthy, KAxx outer race, KIxx inner race, KBxx both.
        Verify against the official Paderborn documentation for your subset.
        """
        tokens = [path.parent.name] + path.stem.split("_")
        code = None
        for token in tokens:
            match = re.fullmatch(r"K[0ABIS]\d{2,3}", token, re.IGNORECASE)
            if match:
                code = token.upper()
                break
        meta: Dict[str, Any] = {"file": path.name, "bearing_code": code}
        if code:
            if code.startswith("K0"):
                meta["damage_class"] = "healthy"
            elif code.startswith("KA"):
                meta["damage_class"] = "outer_race"
            elif code.startswith("KI"):
                meta["damage_class"] = "inner_race"
            elif code.startswith("KB"):
                meta["damage_class"] = "combined"
            else:
                meta["damage_class"] = "unknown"
        for token in path.stem.split("_"):
            if re.fullmatch(r"N\d{2}", token):
                meta["speed_rpm"] = int(token[1:]) * 100
            elif re.fullmatch(r"M\d{2}", token):
                meta["torque_nm"] = int(token[1:]) / 10.0
            elif re.fullmatch(r"F\d{2}", token):
                meta["radial_force_n"] = int(token[1:]) * 100
        return meta

    @staticmethod
    def _walk_mat_arrays(
        obj: Any, path: str = "", depth: int = 0, max_depth: int = 10
    ) -> Iterator[Tuple[str, np.ndarray]]:
        """Yield (field_path, numeric_array) from nested MATLAB structs (record or mat_struct)."""
        if depth > max_depth:
            return
        if isinstance(obj, dict):
            for key, value in obj.items():
                if str(key).startswith("__"):
                    continue
                yield from IndustrialDatasetAdapter._walk_mat_arrays(
                    value, f"{path}.{key}", depth + 1, max_depth
                )
        elif hasattr(obj, "_fieldnames"):
            # Handle scipy.io.matlab.mat_struct (created when struct_as_record=False)
            label = getattr(obj, "Name", "")
            label_str = f"[{label}]" if isinstance(label, str) and label else ""
            for name in obj._fieldnames:
                try:
                    sub = getattr(obj, name)
                except Exception:
                    continue
                yield from IndustrialDatasetAdapter._walk_mat_arrays(
                    sub, f"{path}{label_str}.{name}", depth + 1, max_depth
                )
        elif isinstance(obj, np.ndarray):
            if obj.dtype.names:
                for name in obj.dtype.names:
                    try:
                        sub = obj[name]
                    except Exception:
                        continue
                    yield from IndustrialDatasetAdapter._walk_mat_arrays(
                        sub, f"{path}.{name}", depth + 1, max_depth
                    )
            elif obj.dtype == object:
                for idx, item in enumerate(obj.flat):
                    yield from IndustrialDatasetAdapter._walk_mat_arrays(
                        item, f"{path}[{idx}]", depth + 1, max_depth
                    )
            elif np.issubdtype(obj.dtype, np.number) and obj.size:
                yield path, obj
        elif isinstance(obj, np.void):
            for name in obj.dtype.names or ():
                try:
                    sub = obj[name]
                except Exception:
                    continue
                yield from IndustrialDatasetAdapter._walk_mat_arrays(
                    sub, f"{path}.{name}", depth + 1, max_depth
                )

    @classmethod
    @lru_cache(maxsize=8)
    def _load_mat_signal(cls, path_str: str) -> Tuple[np.ndarray, str]:
        """Load the vibration channel from a Paderborn .mat file (cached)."""
        from scipy.io import loadmat

        mat = loadmat(path_str, squeeze_me=True, struct_as_record=False)
        candidates = [
            (field, arr)
            for field, arr in cls._walk_mat_arrays(mat)
            if arr.size >= 1024
        ]
        if not candidates:
            raise ValueError(f"No numeric signal array found in {path_str}")
        vibration = [(f, a) for f, a in candidates if "vibration" in f.lower()]
        field, arr = max(vibration or candidates, key=lambda item: item[1].size)
        return np.asarray(arr, dtype=np.float64).ravel(), field

    @classmethod
    def load_paderborn_window(
        cls,
        damage_class: str = "outer_race",
        window_size: int = DEFAULT_WINDOW_SIZE,
        search_root: Path = Path("/kaggle/input"),
    ) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
        """Return a real Paderborn window for the requested damage class."""
        for mat_path in cls.find_paderborn_files(search_root):
            meta = cls.parse_paderborn_metadata(mat_path)
            if meta.get("damage_class") != damage_class:
                continue
            try:
                signal, field_path = cls._load_mat_signal(str(mat_path))
            except Exception as exc:
                logger.warning("Skipping %s (%s)", mat_path.name, exc)
                continue
            window = _fit_window(signal, window_size)
            meta.update(
                {
                    "dataset": "Paderborn_Bearing_6203",
                    "mat_field_path": field_path,
                    "source_samples": int(signal.size),
                    "sampling_rate_hz": PADERBORN_SAMPLING_RATE_HZ,
                    "window_samples": int(window.size),
                    "signal_provenance": "real_paderborn",
                    "is_true_vibration": True,
                    "detection_eval_valid": True,
                    "label_source": "paderborn_bearing_code",
                    # only component / fault location are dataset-verified
                    "gt_verified_fields": ["expected_component", "expected_fault_mode"],
                    "fault_class": f"{damage_class}_damage",
                }
            )
            meta.update(_RACE_EXPECTATIONS.get(damage_class, {}))
            return window, meta
        logger.warning("No real Paderborn '%s' file available.", damage_class)
        return None

    # ----------------------------------------------------------------- AI4I

    @staticmethod
    def load_ai4i_dataframe(csv_path: Path) -> pd.DataFrame:
        df = pd.read_csv(csv_path)
        if "Machine failure" not in df.columns:
            raise ValueError(
                f"'Machine failure' column missing in {csv_path}. "
                f"Found columns: {list(df.columns)[:12]}"
            )
        return df

    @staticmethod
    def _ai4i_derived(row: pd.Series) -> Dict[str, Any]:
        """Physics-derived AI4I failure criteria (documented dataset rules)."""
        air = float(row.get("Air temperature [K]", np.nan))
        proc = float(row.get("Process temperature [K]", np.nan))
        rpm = float(row.get("Rotational speed [rpm]", np.nan))
        torque = float(row.get("Torque [Nm]", np.nan))
        wear = float(row.get("Tool wear [min]", np.nan))
        variant = str(row.get("Type", "M")).strip().upper()[:1]

        temp_gap = proc - air
        power_w = torque * (2.0 * np.pi * rpm / 60.0)
        wear_torque = wear * torque
        osf_limit = {"L": 11000.0, "M": 12000.0, "H": 13000.0}.get(variant, 12000.0)
        return {
            "temp_gap_k": round(temp_gap, 3),
            "power_w": round(power_w, 2),
            "tool_wear_torque_product": round(wear_torque, 2),
            "osf_limit": osf_limit,
            "derived_HDF": bool(temp_gap < 8.6 and rpm < 1380.0),
            "derived_OSF": bool(wear_torque > osf_limit),
            "derived_PWF": bool(power_w < 3500.0 or power_w > 9000.0),
        }

    @classmethod
    def load_ai4i_case(
        cls,
        csv_path: Optional[Path] = None,
        prefer_mappable: bool = True,
    ) -> Dict[str, Any]:
        """Load a labelled failure record; expose failure flags as ground truth."""
        csv_path = csv_path or cls.find_ai4i_csv()
        if csv_path is not None:
            try:
                df = cls.load_ai4i_dataframe(Path(csv_path))
            except Exception as exc:
                logger.warning("AI4I load failed (%s); using calibrated record.", exc)
                df = None
            if df is not None:
                failures = df[df["Machine failure"] == 1]
                if not failures.empty:
                    chosen = None
                    if prefer_mappable:
                        for _, row in failures.iterrows():
                            if any(int(row.get(c, 0) or 0) == 1 for c in _AI4I_TO_KG):
                                chosen = row
                                break
                    if chosen is None:
                        chosen = failures.iloc[0]
                    return cls._ai4i_meta_from_row(chosen, Path(csv_path))
        return cls._ai4i_fallback_meta()

    @classmethod
    def _ai4i_meta_from_row(cls, row: pd.Series, csv_path: Path) -> Dict[str, Any]:
        flags = [c for c in _AI4I_FAILURE_COLUMNS if int(row.get(c, 0) or 0) == 1]
        mapped = [c for c in flags if c in _AI4I_TO_KG]
        meta: Dict[str, Any] = {
            "dataset": "AI4I_2020",
            "source": f"AI4I_2020_CSV ({csv_path.name})",
            "product_id": str(row.get("Product ID", "unknown")),
            "product_variant": str(row.get("Type", "M")),
            "air_temp_k": float(row.get("Air temperature [K]", 300.0)),
            "process_temp_k": float(row.get("Process temperature [K]", 310.0)),
            "rotational_speed_rpm": float(row.get("Rotational speed [rpm]", 1500.0)),
            "torque_nm": float(row.get("Torque [Nm]", 40.0)),
            "tool_wear_min": float(row.get("Tool wear [min]", 0.0)),
            "machine_failure": int(row.get("Machine failure", 1)),
            "failure_modes": flags,
            "unmapped_failure_modes": [c for c in flags if c not in _AI4I_TO_KG],
            "signal_provenance": "surrogate_from_tabular_operating_point",
            "is_true_vibration": False,
            "detection_eval_valid": False,  # tabular dataset: no real vibration
            "label_source": "ai4i_failure_flags",
            "gt_verified_fields": ["expected_component", "expected_fault_mode"],
            "fault_class": "_".join(flags) or "Machine_failure",
        }
        meta["derived"] = cls._ai4i_derived(row)
        if mapped:
            meta.update(_AI4I_TO_KG[mapped[0]])
            meta["kg_mapped_mode"] = mapped[0]
        meta["gt_kg_coverage"] = round(len(mapped) / len(flags), 4) if flags else 0.0
        return meta

    @staticmethod
    def _ai4i_fallback_meta() -> Dict[str, Any]:
        return {
            "dataset": "AI4I_2020",
            "source": "AI4I_2020_Calibrated_Benchmark",
            "product_id": "M14860_SYNTH",
            "product_variant": "M",
            "air_temp_k": 301.2,
            "process_temp_k": 312.6,
            "rotational_speed_rpm": 1365.0,
            "torque_nm": 64.8,
            "tool_wear_min": 218.0,
            "machine_failure": 1,
            "failure_modes": ["HDF", "OSF"],
            "unmapped_failure_modes": [],
            "kg_mapped_mode": "HDF",
            "gt_kg_coverage": 1.0,
            "signal_provenance": "synthetic_calibrated",
            "is_true_vibration": False,
            "detection_eval_valid": False,
            "label_source": "synthetic_design",
            "gt_verified_fields": ["expected_component", "expected_fault_mode"],
            "fault_class": "HDF_OSF",
            **_AI4I_TO_KG["HDF"],
        }

    # ------------------------------------------------------------ synthesis

    @staticmethod
    def synthesize_signal(
        kind: str,
        window_size: int = DEFAULT_WINDOW_SIZE,
        seed: int = 42,
        meta: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Clearly-labelled synthetic / surrogate windows (never passed off as real)."""
        duration = window_size / PADERBORN_SAMPLING_RATE_HZ
        t = np.linspace(0.0, duration, window_size, endpoint=False)
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, 0.25, size=window_size)

        if kind == "bpfo":
            sig = np.sin(2 * np.pi * 120 * t) + noise
            sig[::150] += 8.5
            return sig
        if kind == "cavitation":
            return 0.8 * np.sin(2 * np.pi * 60 * t) + rng.normal(0.0, 1.45, size=window_size)
        if kind == "ai4i_surrogate":
            m = meta or {}
            shaft_hz = float(m.get("rotational_speed_rpm", 1365.0)) / 60.0
            amp = 0.6 + float(m.get("torque_nm", 60.0)) / 60.0
            sig = amp * np.sin(2 * np.pi * shaft_hz * t)
            sig += 0.4 * amp * np.sin(2 * np.pi * 3 * shaft_hz * t) + noise
            sig[::220] += 7.2  # impulsive load events consistent with the failure label
            return sig
        if kind == "healthy":
            return 0.6 * np.sin(2 * np.pi * 50 * t) + noise
        raise ValueError(f"Unknown signal kind: {kind}")

    # ------------------------------------------------------------ case suites

    @classmethod
    def get_benchmark_cases(
        cls,
        window_size: int = DEFAULT_WINDOW_SIZE,
        prefer_real: bool = True,
    ) -> List[BenchmarkCase]:
        """Three canonical cases (kept stable for the existing pytest suite)."""
        cases: List[BenchmarkCase] = []

        real = cls.load_paderborn_window("outer_race", window_size) if prefer_real else None
        if real is not None:
            sig_bpfo, meta_bpfo = real
        else:
            sig_bpfo = cls.synthesize_signal("bpfo", window_size)
            meta_bpfo = {
                "dataset": "Paderborn_Bearing_6203",
                "fault_class": "Outer_Race_BPFO",
                "signal_provenance": "synthetic_calibrated",
                "is_true_vibration": False,
                "detection_eval_valid": False,
                "label_source": "synthetic_design",
                "gt_verified_fields": ["expected_component", "expected_fault_mode"],
                **_RACE_EXPECTATIONS["outer_race"],
            }
        cases.append((
            "case_01_paderborn_bearing_bpfo",
            "Abnormal high-frequency vibration impulses and BPFO harmonic peak detected on "
            "Drive_End_Bearing_6203. Identify root cause and maintenance plan.",
            "drive_end_vibration_acc",
            sig_bpfo,
            meta_bpfo,
        ))

        cases.append((
            "case_02_pump_cavitation",
            "Excessive casing heat and acoustic noise observed in Centrifugal_Pump_Unit "
            "hydraulic impeller assembly. Provide diagnosis and remediation steps.",
            "pump_casing_acoustic_sensor",
            cls.synthesize_signal("cavitation", window_size),
            {
                "dataset": "Hydraulic_Pump_Telemetry",
                "fault_class": "Cavitation_Seal_Wear",
                "signal_provenance": "synthetic_calibrated",
                "is_true_vibration": False,
                "detection_eval_valid": False,
                "label_source": "synthetic_design",
                "gt_verified_fields": ["expected_component", "expected_fault_mode"],
                "expected_component": "Mechanical_Seal_And_Vanes",
                "expected_fault_mode": "Cavitation_And_Seal_Wear",
                "expected_root_cause": "Low_Suction_Pressure_Or_High_Fluid_Viscosity",
                "expected_action": "Clean_Suction_Strainer_And_Verify_NPSH",
            },
        ))

        meta_ai4i = cls.load_ai4i_case()
        cases.append((
            "case_03_ai4i_overstrain_thermal",
            "Elevated process temperature and torque spike detected on Rotor_Shaft_Coupling "
            "in Induction_Motor_Rig. Diagnose overstrain failure and remediation.",
            "rotor_torque_and_thermal_sensor",
            cls.synthesize_signal("ai4i_surrogate", window_size, meta=meta_ai4i),
            meta_ai4i,
        ))
        return cases

    @classmethod
    def get_case_suite(
        cls,
        max_cases: int = 12,
        window_size: int = DEFAULT_WINDOW_SIZE,
        include_healthy: bool = True,
    ) -> List[BenchmarkCase]:
        """Larger suite: inner-race + healthy Paderborn cases on top of the canonical 3."""
        cases = list(cls.get_benchmark_cases(window_size=window_size))
        for damage_class, query in (
            ("inner_race",
             "Amplitude-modulated vibration noise with BPFI sidebands on "
             "Drive_End_Bearing_6203. Identify root cause and maintenance plan."),
            ("combined",
             "Broadband vibration damage signatures on Drive_End_Bearing_6203 affecting "
             "both races. Provide diagnosis and remediation."),
        ):
            real = cls.load_paderborn_window(damage_class, window_size)
            if real is None:
                continue
            sig, meta = real
            cases.append((f"case_paderborn_{damage_class}", query,
                          "drive_end_vibration_acc", sig, meta))
            if len(cases) >= max_cases:
                return cases[:max_cases]

        if include_healthy:
            real = cls.load_paderborn_window("healthy", window_size)
            if real is not None:
                sig, meta = real
            else:
                sig = cls.synthesize_signal("healthy", window_size)
                meta = {
                    "dataset": "Paderborn_Bearing_6203",
                    "fault_class": "healthy",
                    "signal_provenance": "synthetic_calibrated",
                    "is_true_vibration": False,
                    "detection_eval_valid": False,
                    "label_source": "synthetic_design",
                    **_RACE_EXPECTATIONS["healthy"],
                }
            cases.append((
                "case_healthy_reference",
                "Routine vibration check on Drive_End_Bearing_6203.",
                "drive_end_vibration_acc", sig, meta,
            ))
        return cases[:max_cases]