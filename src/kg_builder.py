"""Industrial Fault Diagnosis KG + physics-grounded telemetry summarization.

Changes vs. v1
--------------
* Envelope spectrum: band-pass -> Hilbert -> Hann window -> zero-padded FFT
  (v1 used a raw, unwindowed FFT of the signal itself).
* BPFO / BPFI / BSF / FTF derived from 6203 geometry and shaft speed,
  reproducing the KG's 3.05x / 4.95x orders instead of hard-coding them.
* Anomaly decision by robust z-score against a per-channel healthy baseline;
  absolute heuristics remain only as an explicitly-flagged uncalibrated mode.
* Scale-free features (kurtosis / crest / impulse factor) drive the default
  baselines so real signals in physical units are not compared against
  synthetic amplitudes.
* Every decision carries `anomaly_reasons`, `detection_mode`, `baseline_source`.

HONESTY NOTES
-------------
* A 0.1 s window gives 10 Hz envelope resolution: BPFO vs BPFI are separable,
  but +/- fr sidebands are marginal. Use >= 0.5 s for sideband analysis.
* Root-cause / remediation nodes are OUR domain ontology, not dataset labels.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np

logger = logging.getLogger(__name__)

try:
    from scipy import signal as sp_signal

    _HAS_SCIPY = True
except ImportError:  # numpy-only fallbacks are provided below
    sp_signal = None
    _HAS_SCIPY = False

_EPS = 1e-12


@lru_cache(maxsize=1)
def _cfg():
    from src.config import get_config

    return get_config()


# =============================================================== ontology


class IndustrialKnowledgeGraph:
    """Typed directed KG for rotating machinery fault diagnosis."""

    ONTOLOGY_VERSION = "2.0.0"

    def __init__(self) -> None:
        self.graph = nx.DiGraph()

    def add_triple(
        self,
        head: str,
        head_type: str,
        relation: str,
        tail: str,
        tail_type: str,
        metadata: Optional[Dict[str, Any]] = None,
        head_metadata: Optional[Dict[str, Any]] = None,
        tail_metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add a typed triple. Per-node metadata no longer leaks across nodes."""
        shared = dict(metadata or {})
        for node, node_type, own in (
            (head, head_type, head_metadata),
            (tail, tail_type, tail_metadata),
        ):
            attrs = {**shared, **dict(own or {})}
            if not self.graph.has_node(node):
                self.graph.add_node(node, entity_type=node_type, **attrs)
            else:
                self.graph.nodes[node].update(attrs)
        self.graph.add_edge(head, tail, relation=relation)

    def build_default_industrial_kg(self) -> nx.DiGraph:
        provenance = {
            "ontology_version": self.ONTOLOGY_VERSION,
            "label_kind": "domain_ontology",
        }
        triples: List[Tuple[str, str, str, str, str]] = [
            # --- Bearing outer race (BPFO) ---
            ("Induction_Motor_Rig", "equipment", "has_subsystem", "Drive_End_Bearing_6203", "subsystem"),
            ("Drive_End_Bearing_6203", "subsystem", "has_component", "Outer_Race", "component"),
            ("Outer_Race", "component", "exhibits_fault", "Outer_Race_Spalling", "fault_mode"),
            ("Outer_Race_Spalling", "fault_mode", "manifests_as", "High_Frequency_Vibration_Impulses", "symptom"),
            ("Outer_Race_Spalling", "fault_mode", "has_spectral_marker", "BPFO_Harmonic_Peak_3.05x", "spectral_signature"),
            ("Outer_Race_Spalling", "fault_mode", "caused_by", "Cyclic_Fatigue_And_Lubrication_Starvation", "root_cause"),
            ("Outer_Race_Spalling", "fault_mode", "has_criticality", "High", "criticality"),
            ("Cyclic_Fatigue_And_Lubrication_Starvation", "root_cause", "resolved_by", "Replace_6203_Bearing_And_Flush_Grease", "remediation_action"),
            # --- Bearing inner race (BPFI) ---
            ("Drive_End_Bearing_6203", "subsystem", "has_component", "Inner_Race", "component"),
            ("Inner_Race", "component", "exhibits_fault", "Inner_Race_Pitting", "fault_mode"),
            ("Inner_Race_Pitting", "fault_mode", "manifests_as", "Amplitude_Modulated_Vibration_Noise", "symptom"),
            ("Inner_Race_Pitting", "fault_mode", "has_spectral_marker", "BPFI_Sideband_Peak_4.95x", "spectral_signature"),
            ("Inner_Race_Pitting", "fault_mode", "caused_by", "Shaft_Misalignment_And_Radial_Overload", "root_cause"),
            ("Inner_Race_Pitting", "fault_mode", "has_criticality", "High", "criticality"),
            ("Shaft_Misalignment_And_Radial_Overload", "root_cause", "resolved_by", "Perform_Laser_Shaft_Alignment_And_Replace_Bearing", "remediation_action"),
            # --- Centrifugal pump cavitation ---
            ("Centrifugal_Pump_Unit", "equipment", "has_subsystem", "Hydraulic_Impeller_Assembly", "subsystem"),
            ("Hydraulic_Impeller_Assembly", "subsystem", "has_component", "Mechanical_Seal_And_Vanes", "component"),
            ("Mechanical_Seal_And_Vanes", "component", "exhibits_fault", "Cavitation_And_Seal_Wear", "fault_mode"),
            ("Cavitation_And_Seal_Wear", "fault_mode", "manifests_as", "Excessive_Casing_Heat_And_Acoustic_Noise", "symptom"),
            ("Cavitation_And_Seal_Wear", "fault_mode", "has_spectral_marker", "Broadband_High_Frequency_Energy_Surge", "spectral_signature"),
            ("Cavitation_And_Seal_Wear", "fault_mode", "caused_by", "Low_Suction_Pressure_Or_High_Fluid_Viscosity", "root_cause"),
            ("Cavitation_And_Seal_Wear", "fault_mode", "has_criticality", "Medium", "criticality"),
            ("Low_Suction_Pressure_Or_High_Fluid_Viscosity", "root_cause", "resolved_by", "Clean_Suction_Strainer_And_Verify_NPSH", "remediation_action"),
            # --- Thermal / overstrain (AI4I HDF / OSF) ---
            ("Induction_Motor_Rig", "equipment", "has_subsystem", "Stator_Winding_And_Rotor", "subsystem"),
            ("Stator_Winding_And_Rotor", "subsystem", "has_component", "Rotor_Shaft_Coupling", "component"),
            ("Rotor_Shaft_Coupling", "component", "exhibits_fault", "Overstrain_And_Heat_Dissipation_Failure", "fault_mode"),
            ("Overstrain_And_Heat_Dissipation_Failure", "fault_mode", "manifests_as", "Elevated_Process_Temperature_And_Torque_Spike", "symptom"),
            ("Overstrain_And_Heat_Dissipation_Failure", "fault_mode", "has_spectral_marker", "Elevated_RMS_And_Kurtosis_Index", "spectral_signature"),
            ("Overstrain_And_Heat_Dissipation_Failure", "fault_mode", "caused_by", "Cooling_Channel_Blockage_And_Excessive_Load", "root_cause"),
            ("Overstrain_And_Heat_Dissipation_Failure", "fault_mode", "has_criticality", "High", "criticality"),
            ("Cooling_Channel_Blockage_And_Excessive_Load", "root_cause", "resolved_by", "Reduce_Torque_Load_And_Inspect_Cooling_Fan", "remediation_action"),
        ]
        for head, head_type, rel, tail, tail_type in triples:
            self.add_triple(head, head_type, rel, tail, tail_type, metadata=provenance)

        # Sensor channels point INTO the asset so a channel can act as a
        # retrieval seed (SHAD-style sensor -> component mapping).
        for channel, target in (
            ("drive_end_vibration_acc", "Drive_End_Bearing_6203"),
            ("pump_casing_acoustic_sensor", "Hydraulic_Impeller_Assembly"),
            ("rotor_torque_and_thermal_sensor", "Stator_Winding_And_Rotor"),
        ):
            self.add_triple(channel, "sensor_channel", "observes", target, "subsystem",
                            metadata=provenance)

        self.annotate_bearing_geometry()
        return self.graph

    def annotate_bearing_geometry(self, geometry: Optional["BearingGeometry"] = None) -> None:
        """Attach derivable characteristic orders to the spectral marker nodes."""
        geom = geometry or BearingGeometry(**_cfg().bearing_kwargs())
        orders = geom.characteristic_orders()
        for node, key, formula in (
            ("BPFO_Harmonic_Peak_3.05x", "BPFO", "(n/2)*fr*(1 - (Dw/Dm)*cos(phi))"),
            ("BPFI_Sideband_Peak_4.95x", "BPFI", "(n/2)*fr*(1 + (Dw/Dm)*cos(phi))"),
        ):
            if node in self.graph:
                self.graph.nodes[node].update(
                    characteristic_order=round(orders[key], 4),
                    formula=formula,
                    bearing_designation="6203",
                    n_balls=geom.n_balls,
                    ball_diameter_mm=geom.ball_diameter_mm,
                    pitch_diameter_mm=geom.pitch_diameter_mm,
                    derivation="geometry_derived",
                )

    def channel_node_map(self) -> Dict[str, str]:
        return {
            node: attrs
            for node, attrs in self.graph.nodes(data=True)
            if attrs.get("entity_type") == "sensor_channel"
        }

    def save_to_json(self, path: Path) -> None:
        data = {
            "ontology_version": self.ONTOLOGY_VERSION,
            "nodes": [{"id": n, **a} for n, a in self.graph.nodes(data=True)],
            "edges": [{"source": u, "target": v, **a} for u, v, a in self.graph.edges(data=True)],
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

    @classmethod
    def load_from_json(cls, path: Path) -> "IndustrialKnowledgeGraph":
        instance = cls()
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for node in data["nodes"]:
            attrs = dict(node)
            instance.graph.add_node(attrs.pop("id"), **attrs)
        for edge in data["edges"]:
            attrs = dict(edge)
            instance.graph.add_edge(attrs.pop("source"), attrs.pop("target"), **attrs)
        return instance


# ======================================================== bearing physics


@dataclass
class BearingGeometry:
    """Rolling-element bearing geometry -> characteristic defect orders."""

    n_balls: int = 8
    ball_diameter_mm: float = 6.75
    pitch_diameter_mm: float = 28.5
    contact_angle_deg: float = 0.0
    designation: str = "6203"

    def characteristic_orders(self) -> Dict[str, float]:
        """Orders relative to shaft rotation frequency fr."""
        ratio = (self.ball_diameter_mm / self.pitch_diameter_mm) * math.cos(
            math.radians(self.contact_angle_deg)
        )
        half_n = self.n_balls / 2.0
        return {
            "BPFO": half_n * (1.0 - ratio),
            "BPFI": half_n * (1.0 + ratio),
            "FTF": 0.5 * (1.0 - ratio),
            "BSF": (self.pitch_diameter_mm / (2.0 * self.ball_diameter_mm))
            * (1.0 - ratio ** 2),
        }

    def characteristic_frequencies(self, rpm: float) -> Dict[str, float]:
        fr = float(rpm) / 60.0
        return {k: round(v * fr, 4) for k, v in self.characteristic_orders().items()}


# ============================================================== baselines


@dataclass
class HealthyBaseline:
    """Robust per-channel nominal reference (median / MAD-based sigma)."""

    channel: str
    median: Dict[str, float] = field(default_factory=dict)
    sigma: Dict[str, float] = field(default_factory=dict)
    n_windows: int = 0
    sampling_rate_hz: float = 64000.0
    calibration_source: str = "unspecified"
    scale_free_only: bool = True
    relative_sigma_floor: float = 0.08

    SCALE_FREE_FEATURES = ("kurtosis", "crest_factor", "impulse_factor")
    SCALE_DEPENDENT_FEATURES = ("rms", "envelope_rms")

    @classmethod
    def from_windows(
        cls,
        channel: str,
        windows: Sequence[np.ndarray],
        sampling_rate: float,
        calibration_source: str,
        scale_free_only: bool = True,
        rpm: Optional[float] = None,
        relative_sigma_floor: Optional[float] = None,
    ) -> "HealthyBaseline":
        cfg = _cfg()
        floor = cfg.baseline_relative_sigma_floor if relative_sigma_floor is None else relative_sigma_floor
        rows: Dict[str, List[float]] = {}
        for window in windows:
            feats = TelemetryFeatureSummarizer._compute_features(
                np.asarray(window, dtype=float), sampling_rate=sampling_rate, rpm=rpm
            )
            for key, value in feats.items():
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    rows.setdefault(key, []).append(float(value))

        median: Dict[str, float] = {}
        sigma: Dict[str, float] = {}
        for key, values in rows.items():
            arr = np.asarray(values, dtype=float)
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med)))
            sigma[key] = max(1.4826 * mad, floor * abs(med), 1e-6)
            median[key] = med
        return cls(
            channel=channel,
            median=median,
            sigma=sigma,
            n_windows=len(windows),
            sampling_rate_hz=float(sampling_rate),
            calibration_source=calibration_source,
            scale_free_only=scale_free_only,
            relative_sigma_floor=floor,
        )

    def usable_features(self) -> Tuple[str, ...]:
        if self.scale_free_only:
            return self.SCALE_FREE_FEATURES
        return self.SCALE_FREE_FEATURES + self.SCALE_DEPENDENT_FEATURES

    def z(self, feature: str, value: float) -> float:
        if feature not in self.median:
            return 0.0
        return float((value - self.median[feature]) / max(self.sigma[feature], 1e-9))


BASELINE_REGISTRY: Dict[str, HealthyBaseline] = {}


def register_baseline(baseline: HealthyBaseline) -> None:
    BASELINE_REGISTRY[baseline.channel] = baseline
    logger.info("Registered baseline for %s (%s, n=%d)",
                baseline.channel, baseline.calibration_source, baseline.n_windows)


def get_baseline(channel: str) -> Optional[HealthyBaseline]:
    if channel in BASELINE_REGISTRY:
        return BASELINE_REGISTRY[channel]
    return _default_baselines().get(channel)


@lru_cache(maxsize=1)
def _default_baselines() -> Dict[str, HealthyBaseline]:
    """Documented nominal references.

    * drive_end_vibration_acc -> broadband Gaussian reference, because healthy
      rolling-bearing vibration is broadband. This keeps real signals in
      physical units comparable (kurtosis ~3, crest ~3.8).
    * pump / rotor channels -> tonal + noise reference, because blade-pass and
      shaft harmonics dominate those signals.
    Only scale-free features are used, so units never matter.
    """
    cfg = _cfg()
    fs = cfg.sampling_rate_hz
    n = cfg.live_window_samples
    t = np.linspace(0.0, n / fs, n, endpoint=False)
    specs = {
        "drive_end_vibration_acc": ("broadband_gaussian_reference", None),
        "pump_casing_acoustic_sensor": ("tonal_noise_reference", 60.0),
        "rotor_torque_and_thermal_sensor": ("tonal_noise_reference", 95.0),
    }
    out: Dict[str, HealthyBaseline] = {}
    for channel, (source, tone) in specs.items():
        windows = []
        for seed in range(12):
            rng = np.random.default_rng(seed)
            if tone is None:
                windows.append(rng.normal(0.0, 1.0, size=n))
            elif channel.startswith("rotor"):
                windows.append(
                    1.9 * np.sin(2 * np.pi * tone * t)
                    + 0.7 * np.sin(2 * np.pi * 3 * tone * t)
                    + rng.normal(0.0, 0.25, size=n)
                )
            else:
                windows.append(0.8 * np.sin(2 * np.pi * tone * t) + rng.normal(0.0, 0.25, size=n))
        out[channel] = HealthyBaseline.from_windows(
            channel, windows, fs, calibration_source=source, scale_free_only=True
        )
    return out


# ================================================== signal processing


def _next_pow2(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())


@lru_cache(maxsize=16)
def _bandpass_sos(low: float, high: float, fs: float, order: int = 4):
    return sp_signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")


def _bandpass(x: np.ndarray, fs: float, low: float, high: float) -> np.ndarray:
    """Zero-phase band-pass; tapered FFT mask if scipy is unavailable."""
    if _HAS_SCIPY:
        return sp_signal.sosfiltfilt(_bandpass_sos(low, high, fs), x)
    n = x.size
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    taper = max((high - low) * 0.1, 1.0)
    mask = np.zeros_like(freqs)
    inside = (freqs >= low) & (freqs <= high)
    mask[inside] = 1.0
    lower = (freqs >= low - taper) & (freqs < low)
    upper = (freqs > high) & (freqs <= high + taper)
    mask[lower] = 0.5 * (1 - np.cos(np.pi * (freqs[lower] - (low - taper)) / taper))
    mask[upper] = 0.5 * (1 + np.cos(np.pi * (freqs[upper] - high) / taper))
    return np.fft.irfft(np.fft.rfft(x) * mask, n=n)


def _envelope(x: np.ndarray) -> np.ndarray:
    """|analytic signal| via FFT (identical to scipy.signal.hilbert)."""
    n = x.size
    spectrum = np.fft.fft(x)
    h = np.zeros(n)
    h[0] = 1.0
    if n % 2 == 0:
        h[n // 2] = 1.0
        h[1 : n // 2] = 2.0
    else:
        h[1 : (n + 1) // 2] = 2.0
    return np.abs(np.fft.ifft(spectrum * h))


class TelemetryFeatureSummarizer:
    """Time-domain + envelope-spectrum descriptors with baseline-relative gating."""

    # ---------------------------------------------------- core features

    @staticmethod
    def _compute_features(
        signal_window: np.ndarray,
        sampling_rate: Optional[float] = None,
        rpm: Optional[float] = None,
        geometry: Optional[BearingGeometry] = None,
    ) -> Dict[str, Any]:
        cfg = _cfg()
        fs = float(sampling_rate if sampling_rate is not None else cfg.sampling_rate_hz)
        x = np.asarray(signal_window, dtype=float).ravel()
        x = x[np.isfinite(x)]
        n = int(x.size)
        if n < 64:
            raise ValueError(f"Window too short for spectral analysis: n={n}")

        rpm_used = float(rpm) if rpm else float(cfg.default_rpm)
        rpm_source = "explicit" if rpm else "config_default"
        geom = geometry or BearingGeometry(**cfg.bearing_kwargs())
        char_hz = geom.characteristic_frequencies(rpm_used)
        shaft_hz = rpm_used / 60.0

        # --- time domain ---
        centered = x - float(np.mean(x))
        rms = float(np.sqrt(np.mean(np.square(x))))
        peak = float(np.max(np.abs(x)))
        std = float(np.std(x))
        kurtosis = float(np.mean((centered / (std + _EPS)) ** 4))  # non-Fisher
        crest = float(peak / (rms + _EPS))
        impulse = float(peak / (float(np.mean(np.abs(x))) + _EPS))

        # --- windowed raw spectrum ---
        hann = np.hanning(n)
        raw_spec = np.abs(np.fft.rfft(centered * hann))
        raw_freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        raw_power = raw_spec ** 2
        total_power = float(np.sum(raw_power)) + _EPS
        dominant_freq = float(raw_freqs[int(np.argmax(raw_spec))])
        centroid = float(np.sum(raw_freqs * raw_power) / total_power)

        band_low, band_high = cfg.envelope_band_hz
        band_high = min(band_high, 0.95 * fs / 2.0)
        hf_ratio = float(np.sum(raw_power[raw_freqs >= band_low]) / total_power)

        # --- envelope spectrum ---
        resolution = fs / n
        envelope_ok = band_low < band_high and n >= 256
        envelope_rms = 0.0
        peaks: List[Dict[str, float]] = []
        match: Dict[str, Any] = {
            "best_label": "none", "best_score": 0.0,
            "best_matched_harmonics": 0, "per_fault": {},
        }
        if envelope_ok:
            filtered = _bandpass(centered, fs, band_low, band_high)
            env = _envelope(filtered)
            envelope_rms = float(np.sqrt(np.mean(np.square(env))))
            env = env - float(np.mean(env))
            nfft = cfg.envelope_zero_pad_factor * _next_pow2(n)
            env_spec = np.abs(np.fft.rfft(env * np.hanning(n), n=nfft))
            env_freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
            sel = (env_freqs >= max(0.5, resolution / 2)) & (
                env_freqs <= cfg.envelope_spectrum_max_hz
            )
            band_freqs, band_spec = env_freqs[sel], env_spec[sel]
            band_total = float(np.sum(band_spec)) + _EPS
            rel = band_spec / band_total

            if band_spec.size > 4:
                local_max = np.where(
                    (band_spec[1:-1] > band_spec[:-2]) & (band_spec[1:-1] >= band_spec[2:])
                )[0] + 1
                order = local_max[np.argsort(-band_spec[local_max])]
                min_sep = max(1, int(round(resolution / (fs / nfft))))
                chosen: List[int] = []
                for idx in order:
                    if all(abs(int(idx) - c) >= min_sep for c in chosen):
                        chosen.append(int(idx))
                    if len(chosen) >= 8:
                        break
                peaks = [
                    {"freq_hz": round(float(band_freqs[i]), 3),
                     "relative_amplitude": round(float(rel[i]), 5)}
                    for i in chosen
                ]

            per_fault: Dict[str, Any] = {}
            for label, f0 in char_hz.items():
                score, hits, hit_freqs = 0.0, 0, []
                for harmonic in range(1, cfg.bearing_harmonics + 1):
                    target = harmonic * f0
                    if target > cfg.envelope_spectrum_max_hz or target <= 0:
                        continue
                    tol = max(cfg.bearing_match_tolerance * target, resolution / 2.0)
                    window = np.abs(band_freqs - target) <= tol
                    if not np.any(window):
                        continue
                    amplitude = float(np.max(rel[window]))
                    if amplitude >= 1e-4:
                        score += amplitude
                        hits += 1
                        hit_freqs.append(round(float(band_freqs[window][np.argmax(rel[window])]), 3))
                per_fault[label] = {
                    "score": round(score, 5),
                    "matched_harmonics": hits,
                    "expected_hz": round(f0, 3),
                    "matched_freqs_hz": hit_freqs,
                }
            ranked = sorted(per_fault.items(), key=lambda kv: kv[1]["score"], reverse=True)
            if ranked and ranked[0][1]["score"] > 0:
                match = {
                    "best_label": ranked[0][0],
                    "best_score": ranked[0][1]["score"],
                    "best_matched_harmonics": ranked[0][1]["matched_harmonics"],
                    "per_fault": per_fault,
                }
            else:
                match["per_fault"] = per_fault

        return {
            "n_samples": n,
            "sampling_rate_hz": round(fs, 2),
            "duration_sec": round(n / fs, 5),
            "nyquist_hz": round(fs / 2.0, 2),
            "freq_resolution_hz": round(resolution, 4),
            "rms": round(rms, 6),
            "peak": round(peak, 6),
            "crest_factor": round(crest, 4),
            "impulse_factor": round(impulse, 4),
            "kurtosis": round(kurtosis, 4),
            "dominant_freq_hz": round(dominant_freq, 2),
            "spectral_centroid_hz": round(centroid, 2),
            "high_freq_energy_ratio": round(hf_ratio, 5),
            "envelope_available": bool(envelope_ok),
            "envelope_band_hz": [round(band_low, 2), round(band_high, 2)],
            "envelope_rms": round(envelope_rms, 6),
            "envelope_peaks": peaks,
            "bearing_match": match,
            "bearing_characteristic_hz": char_hz,
            "bearing_orders": {k: round(v, 4) for k, v in geom.characteristic_orders().items()},
            "bearing_designation": geom.designation,
            "shaft_freq_hz": round(shaft_hz, 4),
            "rpm_used": round(rpm_used, 2),
            "rpm_source": rpm_source,
            "window_applied": "hann",
            "zero_pad_factor": int(cfg.envelope_zero_pad_factor),
            "sidebands_resolvable": bool(resolution <= shaft_hz / 2.0),
            "filter_backend": "scipy_butter_sosfiltfilt" if _HAS_SCIPY else "numpy_tapered_fft_mask",
        }

    # -------------------------------------------------- public summary

    @staticmethod
    def extract_signal_indicators(
        signal_window: np.ndarray,
        channel_name: str,
        sampling_rate: Optional[float] = None,
        *,
        rpm: Optional[float] = None,
        baseline: Optional[HealthyBaseline] = None,
        use_default_baseline: Optional[bool] = None,
        geometry: Optional[BearingGeometry] = None,
        signal_provenance: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compute descriptors and decide anomaly with transparent reasons.

        detection_mode:
          baseline_zscore          - robust z-score vs a healthy reference
          heuristic_uncalibrated   - absolute kurtosis / crest heuristics
          no_reference             - nothing available, anomaly=False
        """
        cfg = _cfg()
        feats = TelemetryFeatureSummarizer._compute_features(
            signal_window, sampling_rate=sampling_rate, rpm=rpm, geometry=geometry
        )
        allow_default = cfg.use_default_baseline if use_default_baseline is None else use_default_baseline
        ref = baseline
        if ref is None and allow_default:
            candidate = get_baseline(channel_name)
            # A scale-dependent synthetic baseline must never be applied to
            # real signals; scale-free defaults are unit-safe.
            if candidate is not None and (
                candidate.scale_free_only
                or not str(signal_provenance or "").startswith("real_")
            ):
                ref = candidate

        reasons: List[str] = []
        z_scores: Dict[str, float] = {}
        ratios: List[float] = []

        if ref is not None:
            mode = "baseline_zscore"
            for feature in ref.usable_features():
                if feature not in feats:
                    continue
                z = ref.z(feature, float(feats[feature]))
                z_scores[feature] = round(z, 3)
                ratios.append(max(0.0, z) / cfg.zscore_threshold)
                if z > cfg.zscore_threshold:
                    reasons.append(f"{feature}_z={z:.1f}")
        else:
            mode = "heuristic_uncalibrated" if allow_default else "no_reference"
            if allow_default:
                for feature, threshold in (
                    ("kurtosis", cfg.kurtosis_heuristic),
                    ("crest_factor", cfg.crest_heuristic),
                ):
                    value = float(feats[feature])
                    ratios.append(value / threshold)
                    if value > threshold:
                        reasons.append(f"{feature}={value:.2f}>{threshold}")

        # Scale-free physical evidence, always evaluated.
        match = feats["bearing_match"]
        if (
            match["best_score"] >= cfg.bearing_match_min_score
            and match["best_matched_harmonics"] >= cfg.bearing_min_matched_harmonics
        ):
            reasons.append(
                f"bearing_order_match={match['best_label']}"
                f"({match['best_matched_harmonics']} harmonics, score={match['best_score']:.3f})"
            )
            ratios.append(match["best_score"] / cfg.bearing_match_min_score)

        max_ratio = max(ratios) if ratios else 0.0
        feats.update(
            {
                "channel": channel_name,
                "anomaly_detected": bool(reasons),
                "anomaly_reasons": reasons,
                "anomaly_score": round(float(1.0 - math.exp(-max_ratio)), 4),
                "detection_mode": mode,
                "baseline_source": ref.calibration_source if ref else "none",
                "baseline_n_windows": ref.n_windows if ref else 0,
                "baseline_scale_free_only": bool(ref.scale_free_only) if ref else True,
                "z_scores": z_scores,
                "signal_provenance": signal_provenance or "unspecified",
            }
        )
        if not feats["sidebands_resolvable"]:
            feats["resolution_warning"] = (
                f"Envelope resolution {feats['freq_resolution_hz']} Hz exceeds fr/2 "
                f"({feats['shaft_freq_hz'] / 2:.2f} Hz); BPFI sidebands are not resolvable. "
                "Use a window >= 0.5 s for sideband analysis."
            )
        return feats