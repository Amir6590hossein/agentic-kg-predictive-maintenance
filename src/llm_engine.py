"""Local SLM (Qwen2.5-3B, 4-bit) engine + ICL extraction + subgraph correction.

Changes vs. v1
--------------
* Correct regex escaping + balanced-bracket JSON parsing (v1's `r"\\[...\\]"`
  never matched, so NER silently fell back to raw query words).
* Index-based pruning instead of exact string match (v1 failed on any whitespace
  or arrow variation the 3B model produced).
* Fallback is EXPLICIT and reportable, never silent.
* `[]` (genuinely nothing relevant) is distinguished from parse failure.
* Hard guard against loading 3B in fp32 on CPU (~12 GB RAM -> OOM).
* Generation stats for latency/token debugging on T4.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------- parsing


def extract_json_array(raw: str) -> Optional[List[Any]]:
    """Robustly pull the first JSON array out of an LLM response."""
    if not raw:
        return None
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned, flags=re.MULTILINE).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            return parsed
    except (json.JSONDecodeError, ValueError):
        pass

    start = cleaned.find("[")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(cleaned)):
        char = cleaned[i]
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                try:
                    parsed = json.loads(cleaned[start : i + 1])
                    if isinstance(parsed, list):
                        return parsed
                except (json.JSONDecodeError, ValueError):
                    return None
    return None


# ------------------------------------------------------------------ SLM engine


class LocalSLMEngine:
    """Qwen2.5-3B-Instruct wrapper with NF4 quantization and deterministic mock mode."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        use_4bit: bool = True,
        max_new_tokens: int = 512,
        temperature: float = 0.1,
        top_p: float = 0.9,
        mock_mode: bool = False,
        allow_cpu: bool = False,
        seed: Optional[int] = 42,
    ) -> None:
        self.model_name = model_name
        self.use_4bit = use_4bit
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.mock_mode = mock_mode
        self.allow_cpu = allow_cpu
        self.tokenizer = None
        self.model = None
        self.last_generation_stats: Dict[str, Any] = {}

        if seed is not None:
            torch.manual_seed(seed)

        if not self.mock_mode:
            self._load_model()

    def _load_model(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        has_cuda = torch.cuda.is_available()
        if not has_cuda and not self.allow_cpu:
            raise RuntimeError(
                "CUDA is required to load Qwen2.5-3B. A 3B fp32 CPU load needs ~12 GB RAM "
                "and will very likely OOM.\n"
                "  -> use LocalSLMEngine(mock_mode=True) on CPU, or run on Kaggle T4,\n"
                "  -> or pass allow_cpu=True explicitly if you really have the RAM."
            )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if has_cuda and self.use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=bnb_config,
                device_map="auto",
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if has_cuda else torch.float32,
                device_map="auto" if has_cuda else None,
            )
        self.model.eval()

    def _input_device(self) -> torch.device:
        """device_map='auto' can shard; use the embedding device, not model.device."""
        try:
            return self.model.get_input_embeddings().weight.device
        except Exception:
            return next(self.model.parameters()).device

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if self.mock_mode or self.model is None or self.tokenizer is None:
            return self._mock_generate(system_prompt, user_prompt)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self._input_device())

        do_sample = self.temperature > 0.0
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs.update(temperature=max(self.temperature, 1e-4), top_p=self.top_p)

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        prompt_len = int(inputs.input_ids.shape[1])
        new_ids = outputs[0][prompt_len:]
        self.last_generation_stats = {
            "prompt_tokens": prompt_len,
            "generated_tokens": int(new_ids.shape[0]),
            "hit_token_cap": int(new_ids.shape[0]) >= self.max_new_tokens,
            "decoding": "sampling" if do_sample else "greedy",
        }
        return self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()

    # ------------------------------------------------------------------- mock

    @staticmethod
    def _mock_generate(system_prompt: str, user_prompt: str) -> str:
        """Deterministic rule-based stand-in for CPU unit tests."""
        sys_lower = system_prompt.lower()

        if "named entity recognition" in sys_lower:
            candidates = re.findall(r"[A-Za-z0-9_]+(?:_[A-Za-z0-9_]+)+", user_prompt)
            filtered = [
                c for c in candidates
                if "sensor" not in c.lower() and not c.lower().endswith("_acc")
            ]
            if not filtered:
                low = user_prompt.lower()
                if "pump" in low or "cavitation" in low:
                    filtered = ["Centrifugal_Pump_Unit", "Cavitation_And_Seal_Wear"]
                else:
                    filtered = ["Drive_End_Bearing_6203", "BPFO_Harmonic_Peak_3.05x"]
            return json.dumps(list(dict.fromkeys(filtered))[:5])

        if "intent recognition" in sys_lower:
            return json.dumps(["root_cause", "remediation_action", "criticality"])

        if "retrieval evaluator" in sys_lower:
            block = user_prompt.split("Candidate Paths:")[-1].split("User Query:")[0]
            entries = re.findall(r"\[(\d+)\]\s*(\S+)", block)
            query_part = user_prompt.split("User Query:")[-1].lower()
            kept: List[int] = []
            for idx_str, path in entries:
                pl = path.lower()
                if "bpfo" in query_part and "inner_race" in pl:
                    continue
                if "bpfi" in query_part and "outer_race" in pl:
                    continue
                kept.append(int(idx_str))
            return json.dumps(kept)

        if "pump" in user_prompt.lower() or "cavitation" in user_prompt.lower():
            return (
                "Diagnostic Assessment: Cavitation and Seal Wear in Centrifugal Pump Unit "
                "with excessive casing heat and broadband acoustic surge. "
                "Root Cause: Low suction pressure or high fluid viscosity. "
                "Recommended Maintenance Action: Clean suction strainer and verify NPSH."
            )
        return (
            "Diagnostic Assessment: Outer Race Spalling characterized by BPFO harmonic "
            "peaks (3.05x) and elevated kurtosis. "
            "Root Cause: Cyclic fatigue and lubrication starvation. "
            "Recommended Maintenance Action: Replace 6203 bearing and flush grease."
        )


# ------------------------------------------------- extraction + correction


class InformationExtractorAndCorrector:
    """ICL entity/intent extraction and subgraph pruning (FDRKG-LLM §4.1 & §4.3)."""

    def __init__(
        self,
        slm: LocalSLMEngine,
        entity_types: List[str],
        fallback_policy: str = "top_k",
        fallback_top_k: int = 3,
    ) -> None:
        if fallback_policy not in ("top_k", "empty"):
            raise ValueError("fallback_policy must be 'top_k' or 'empty'")
        self.slm = slm
        self.entity_types = entity_types
        self.fallback_policy = fallback_policy
        self.fallback_top_k = fallback_top_k
        self.last_extraction_report: Dict[str, Any] = {}
        self.last_prune_report: Dict[str, Any] = {}

    # ------------------------------------------------------------------- NER

    def extract_entities(
        self, query: str, telemetry_summary: Optional[Dict[str, Any]] = None
    ) -> List[str]:
        system_prompt = (
            "You are a Named Entity Recognition (NER) model for industrial rotating machinery. "
            f"Valid entity types: {', '.join(self.entity_types)}. "
            "Extract technical entities, symptoms, components and spectral markers. "
            "Output ONLY a valid JSON list of strings, no prose."
        )
        telemetry_str = json.dumps(telemetry_summary) if telemetry_summary else "None"
        user_prompt = (
            'Example Input: High vibration and BPFO peak on Drive End Bearing 6203.\n'
            'Example Output: ["Drive_End_Bearing_6203", "High_Frequency_Vibration_Impulses", '
            '"BPFO_Harmonic_Peak_3.05x"]\n\n'
            f"Telemetry Context: {telemetry_str}\n"
            f"Query: {query}"
        )
        raw = self.slm.generate(system_prompt, user_prompt)
        parsed = extract_json_array(raw)

        if parsed is not None:
            entities = [str(x).strip() for x in parsed if str(x).strip()]
            if entities:
                self.last_extraction_report = {"status": "ok", "n_entities": len(entities)}
                return entities[:8]
            self.last_extraction_report = {"status": "ok_empty", "n_entities": 0}
            return []

        # domain-aware fallback: keep only tokens that look like domain identifiers
        logger.warning("NER JSON parse failed; using identifier-based fallback.")
        identifiers = re.findall(r"[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+", query)
        acronyms = re.findall(r"\b(?:BPFO|BPFI|BSF|FTF|RMS|NPSH)\b", query)
        fallback = list(dict.fromkeys(identifiers + acronyms))[:5]
        self.last_extraction_report = {
            "status": "fallback_parse_failed",
            "n_entities": len(fallback),
            "raw_excerpt": raw[:200],
        }
        return fallback

    # ---------------------------------------------------------------- intent

    def recognize_intent(self, query: str) -> List[str]:
        system_prompt = (
            "You are an Intent Recognition model for fault diagnosis. "
            f"Choose target node types from: {', '.join(self.entity_types)}. "
            "Output ONLY a valid JSON list of target entity types."
        )
        user_prompt = (
            "Example Input: What caused the bearing fault and how do we fix it?\n"
            'Example Output: ["root_cause", "remediation_action", "criticality"]\n\n'
            f"Query: {query}"
        )
        raw = self.slm.generate(system_prompt, user_prompt)
        parsed = extract_json_array(raw)
        if parsed is not None:
            valid = [str(x) for x in parsed if str(x) in self.entity_types]
            if valid:
                return list(dict.fromkeys(valid))
        return ["root_cause", "remediation_action"]

    # -------------------------------------------------------------- pruning

    def prune_paths_with_report(
        self, query: str, candidate_paths: List[str]
    ) -> Tuple[List[str], Dict[str, Any]]:
        """Index-based pruning. Returns (kept_paths, report).

        Report `status` values:
          empty_input | ok | ok_empty | fallback_parse_failed | fallback_no_valid_index
        """
        base: Dict[str, Any] = {
            "n_candidates": len(candidate_paths),
            "n_kept": 0,
            "n_returned": 0,
            "fallback_used": False,
        }
        if not candidate_paths:
            return [], {**base, "status": "empty_input"}

        numbered = "\n".join(f"[{i}] {p}" for i, p in enumerate(candidate_paths))
        system_prompt = (
            "You are a Retrieval Evaluator responsible for pruning irrelevant knowledge graph paths. "
            "Select ONLY the paths relevant to the user query, and ALWAYS preserve paths containing "
            "'caused_by' (root cause) or 'resolved_by' (remediation action) for the matched fault. "
            "Return ONLY a JSON list of the selected path indices, e.g. [0, 2]. "
            "If no path is relevant, return []. Do not repeat the paths."
        )

        user_prompt = (
            f"Candidate Paths:\n{numbered}\n\n"
            f"User Query: {query}\n\n"
            "Return the JSON list of relevant indices now."
        )
        raw = self.slm.generate(system_prompt, user_prompt)

        def _fallback(status: str) -> Tuple[List[str], Dict[str, Any]]:
            kept = (
                candidate_paths[: self.fallback_top_k]
                if self.fallback_policy == "top_k"
                else []
            )
            logger.warning(
                "Subgraph pruning %s (%d candidates -> %d returned).",
                status, len(candidate_paths), len(kept),
            )
            return kept, {
                **base,
                "status": status,
                "fallback_used": True,
                "n_returned": len(kept),
                "raw_excerpt": raw[:200],
            }

        parsed = extract_json_array(raw)
        if parsed is None:
            return _fallback("fallback_parse_failed")

        indices: List[int] = []
        for item in parsed:
            if isinstance(item, bool):
                continue
            if isinstance(item, int):
                indices.append(item)
            elif isinstance(item, str) and item.strip().isdigit():
                indices.append(int(item.strip()))
        indices = [i for i in dict.fromkeys(indices) if 0 <= i < len(candidate_paths)]

        if not indices:
            # explicit empty answer is a VALID outcome, not a failure
            if len(parsed) == 0:
                return [], {**base, "status": "ok_empty"}
            return _fallback("fallback_no_valid_index")

        kept = [candidate_paths[i] for i in indices]
        return kept, {
            **base,
            "status": "ok",
            "n_kept": len(kept),
            "n_returned": len(kept),
        }

    def prune_irrelevant_paths(self, query: str, candidate_paths: List[str]) -> List[str]:
        """Backward-compatible wrapper. Inspect `self.last_prune_report` for status."""
        kept, report = self.prune_paths_with_report(query, candidate_paths)
        self.last_prune_report = report
        return kept