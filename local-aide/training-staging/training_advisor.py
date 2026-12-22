#!/usr/bin/env python3
"""Deterministic Training Method Advisor (SFT / GRPO / DPO).

Pure-stdlib implementation reading ``training-packs.json`` and applying the exact
shared policy rules verified against ``test/fixtures/training-advisor-cases.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PACKS_PATH = SCRIPT_DIR / "training-packs.json"

METHOD_ORDER = ("sft", "grpo", "dpo")

_CUSTOM_DPO_FORMATS = frozenset({"dpo_pairs", "preference", "chosen_rejected", "dpo", "pairwise"})
_CUSTOM_GRPO_FORMATS = frozenset({"grpo_verifiable", "verifiable", "code_tests", "math_exact", "grpo"})

_FALLBACK_PACKS_CFG: Dict[str, Any] = {
    "schemaVersion": 1,
    "methods": {
        "sft": {
            "displayName": "SFT (rsLoRA)",
            "shortLabel": "SFT",
            "trainer": "SFTTrainer",
            "vramMultiplier": 1.08,
            "vramOverheadGb": 2.4,
            "requiresPreferencePairs": False,
            "requiresVerifiableRewards": False,
        },
        "grpo": {
            "displayName": "RL — GRPO",
            "shortLabel": "GRPO",
            "trainer": "GRPOTrainer",
            "vramMultiplier": 1.20,
            "vramOverheadGb": 4.2,
            "requiresPreferencePairs": False,
            "requiresVerifiableRewards": True,
        },
        "dpo": {
            "displayName": "Preference RL — DPO",
            "shortLabel": "DPO",
            "trainer": "DPOTrainer",
            "vramMultiplier": 1.14,
            "vramOverheadGb": 3.0,
            "requiresPreferencePairs": True,
            "requiresVerifiableRewards": False,
        },
    },
    "packs": [
        {"id": "coding", "verifiability": "executable_tests", "hasPreferencePairs": True},
        {"id": "literature", "verifiability": "stylistic_rubric", "hasPreferencePairs": True},
        {"id": "math", "verifiability": "symbolic_answer", "hasPreferencePairs": False},
        {"id": "general", "verifiability": "mixed", "hasPreferencePairs": True},
        {"id": "custom", "verifiability": "auto_detect", "hasPreferencePairs": False},
    ],
    "advisorPolicy": {
        "verifiableWeightThreshold": 0.50,
        "stylisticWeightThreshold": 0.50,
        "preferenceWeightThreshold": 0.50,
        "lowVerifiableCeilingForDpo": 0.30,
        "moeOffloadBonusGb": 2.5,
        "moeOffloadMinGpuGb": 20.0,
        "vramSafetyMarginGb": 0.5,
        "tightGrpoHeadroomGb": 2.5,
        "consecutiveRejectionRecoveryCount": 2,
    },
}


def load_packs_config(path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Load ``training-packs.json`` with embedded fallback defaults if absent."""
    candidates: List[Path] = []
    if path is not None:
        candidates.append(Path(path))
    candidates.append(DEFAULT_PACKS_PATH)
    for cand in candidates:
        if cand.is_file():
            try:
                loaded = json.loads(cand.read_text(encoding="utf-8-sig"))
                if isinstance(loaded, dict) and "methods" in loaded and "packs" in loaded:
                    return loaded
            except (OSError, json.JSONDecodeError):
                continue
    return json.loads(json.dumps(_FALLBACK_PACKS_CFG))


def _get_field(obj: Optional[Dict[str, Any]], *names: str, default: Any = None) -> Any:
    if not isinstance(obj, dict):
        return default
    for n in names:
        if n in obj and obj[n] is not None:
            return obj[n]
    return default


def _normalize_selections(dataset_selections: Optional[Sequence[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    raw_items = [dict(x) for x in (dataset_selections or []) if isinstance(x, dict)]
    if not raw_items:
        raw_items = [{"packId": "general", "weight": 1.0}]

    weights: List[float] = []
    for item in raw_items:
        try:
            w = float(_get_field(item, "weight", default=1.0))
        except (TypeError, ValueError):
            w = 1.0
        weights.append(max(0.0, w))

    total_w = sum(weights)
    if total_w <= 0.0:
        weights = [1.0 / len(raw_items)] * len(raw_items)
    else:
        weights = [w / total_w for w in weights]

    normalized: List[Dict[str, Any]] = []
    for item, norm_w in zip(raw_items, weights):
        pack_id = str(_get_field(item, "packId", "pack_id", "id", default="general")).strip().lower() or "general"
        custom_fmt = str(_get_field(item, "customFormat", "custom_format", default="") or "").strip().lower()
        normalized.append(
            {
                "packId": pack_id,
                "weight": norm_w,
                "customFormat": custom_fmt,
                "customPath": _get_field(item, "customPath", "custom_path"),
                "customHfRepo": _get_field(item, "customHfRepo", "custom_hf_repo"),
            }
        )
    return normalized


def _estimate_model_size_gb(model_info: Dict[str, Any]) -> float:
    size_gb = float(_get_field(model_info, "sizeGb", "size_gb", default=0.0) or 0.0)
    if size_gb > 0.0:
        return size_gb
    size_bytes = float(_get_field(model_info, "sizeBytes", "size_bytes", default=0.0) or 0.0)
    if size_bytes > 0.0:
        return size_bytes / (1024.0**3)
    params_b = float(_get_field(model_info, "paramBillions", "param_billions", default=0.0) or 0.0)
    if params_b > 0.0:
        return round(params_b * 0.58, 2)
    return 4.0


def recommend(
    model_info: Optional[Dict[str, Any]],
    dataset_selections: Optional[Sequence[Dict[str, Any]]],
    vram_gb: float,
    history_summary: Optional[Dict[str, Any]] = None,
    packs_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Deterministically recommend SFT, GRPO, or DPO for the given model, packs, GPU, and history.

    Returns a dictionary matching ``TrainingAdvisorRecommendation`` in ``OfloModels.cs``:
    ``recommendedMethod``, ``confidence``, ``headline``, ``rationale``, ``warnings``,
    ``methodMatrix``, and ``evaluatedUtc``.
    """
    cfg = packs_cfg if isinstance(packs_cfg, dict) else load_packs_config()
    methods_cfg: Dict[str, Dict[str, Any]] = cfg.get("methods") or _FALLBACK_PACKS_CFG["methods"]
    packs_by_id: Dict[str, Dict[str, Any]] = {
        str(p.get("id", "")).strip().lower(): p
        for p in (cfg.get("packs") or _FALLBACK_PACKS_CFG["packs"])
        if isinstance(p, dict) and p.get("id")
    }
    policy: Dict[str, Any] = dict(_FALLBACK_PACKS_CFG["advisorPolicy"])
    if isinstance(cfg.get("advisorPolicy"), dict):
        policy.update(cfg["advisorPolicy"])

    verifiable_thresh = float(policy["verifiableWeightThreshold"])
    stylistic_thresh = float(policy["stylisticWeightThreshold"])
    pref_thresh = float(policy["preferenceWeightThreshold"])
    low_verif_dpo_ceil = float(policy["lowVerifiableCeilingForDpo"])
    moe_bonus_gb = float(policy["moeOffloadBonusGb"])
    moe_min_gpu_gb = float(policy["moeOffloadMinGpuGb"])
    safety_margin_gb = float(policy["vramSafetyMarginGb"])
    tight_grpo_headroom_gb = float(policy["tightGrpoHeadroomGb"])
    consec_rej_recovery = int(policy["consecutiveRejectionRecoveryCount"])

    m = dict(model_info or {})
    h = dict(history_summary or {})
    selections = _normalize_selections(dataset_selections)

    model_tag = str(_get_field(m, "tag", "name", default="selected-model") or "selected-model")
    is_base = bool(_get_field(m, "isBaseModel", "is_base_model", default=False))
    is_instruct_raw = _get_field(m, "isInstruct", "is_instruct", default=None)
    is_instruct = (not is_base) if is_instruct_raw is None else bool(is_instruct_raw)
    if is_base:
        is_instruct = False
    is_moe = bool(_get_field(m, "isMoe", "is_moe", default=False))
    size_gb = _estimate_model_size_gb(m)

    gpu_vram = max(0.0, float(vram_gb or 0.0))
    moe_bonus = moe_bonus_gb if (is_moe and gpu_vram >= moe_min_gpu_gb) else 0.0
    effective_vram = max(0.0, gpu_vram - safety_margin_gb + moe_bonus) if gpu_vram > 0.0 else 0.0

    prior_sft_rounds = int(_get_field(h, "priorSftRounds", "prior_sft_rounds", default=0) or 0)
    fit_state = str(_get_field(h, "fitState", "fit_state", default="none") or "none").strip().lower()
    consec_rej = int(_get_field(h, "consecutiveRejections", "consecutive_rejections", default=0) or 0)

    # Aggregate normalized dataset pack signals
    verifiable_weight = 0.0
    stylistic_weight = 0.0
    preference_weight = 0.0
    custom_dpo_weight = 0.0
    custom_grpo_weight = 0.0
    pack_ids: List[str] = []

    for sel in selections:
        pid = sel["packId"]
        w = float(sel["weight"])
        pack_ids.append(pid)
        pack_def = packs_by_id.get(pid, {})
        verif_kind = str(pack_def.get("verifiability") or "").strip().lower()
        has_pref = bool(pack_def.get("hasPreferencePairs", False))
        cfmt = sel["customFormat"]

        if pid == "custom":
            if cfmt in _CUSTOM_GRPO_FORMATS:
                verifiable_weight += w
                custom_grpo_weight += w
            elif cfmt in _CUSTOM_DPO_FORMATS:
                preference_weight += w
                custom_dpo_weight += w
        else:
            if verif_kind in ("executable_tests", "symbolic_answer"):
                verifiable_weight += w
            if verif_kind == "stylistic_rubric":
                stylistic_weight += w
            if has_pref:
                preference_weight += w

    # Build per-method feasibility matrix
    method_matrix: Dict[str, Dict[str, Any]] = {}
    est_vram: Dict[str, float] = {}
    fits_map: Dict[str, bool] = {}
    supported_map: Dict[str, bool] = {
        "sft": True,
        "grpo": verifiable_weight > 0.0,
        "dpo": preference_weight > 0.0,
    }

    for mid in METHOD_ORDER:
        mdef = methods_cfg.get(mid, _FALLBACK_PACKS_CFG["methods"][mid])
        mult = float(mdef.get("vramMultiplier", 1.1))
        overhead = float(mdef.get("vramOverheadGb", 2.4))
        est = round(size_gb * mult + overhead, 2)
        fits = bool(gpu_vram > 0.0 and est <= effective_vram + 1e-9)
        headroom = round(effective_vram - est, 2) if gpu_vram > 0.0 else -est
        est_vram[mid] = est
        fits_map[mid] = fits

        if gpu_vram <= 0.0:
            note = f"No GPU VRAM detected (est. {est:.1f} GB required)."
        elif not fits:
            note = f"Exceeds usable VRAM ({est:.1f} GB est. > {effective_vram:.1f} GB budget)."
        elif not supported_map[mid]:
            if mid == "grpo":
                note = f"Fits VRAM ({est:.1f} GB), but selected packs lack verifiable code/math rewards."
            else:
                note = f"Fits VRAM ({est:.1f} GB), but selected packs do not provide preference pairs."
        elif mid == "grpo" and headroom < tight_grpo_headroom_gb:
            note = f"Fits with tight headroom ({est:.1f} GB / {effective_vram:.1f} GB); auto num_generations=2 recommended."
        else:
            note = f"Fits VRAM ({est:.1f} GB / {effective_vram:.1f} GB) and compatible with selected packs."

        method_matrix[mid] = {
            "supportedByPacks": supported_map[mid],
            "fitsVram": fits,
            "estimatedVramGb": est,
            "note": note,
        }

    warnings: List[str] = []
    recommended = "sft"
    confidence = 0.85
    headline = ""
    rationale = ""
    pack_label = ", ".join(dict.fromkeys(pack_ids))

    # Rule 1: No GPU detected -> warn and default to SFT
    if gpu_vram <= 0.0:
        recommended = "sft"
        confidence = 0.45
        warnings.append(
            f"No CUDA GPU VRAM detected (0.0 GB); defaulting to SFT ({est_vram['sft']:.1f} GB est.) for minimum footprint."
        )
        headline = "Defaulting to SFT (no GPU VRAM detected)"
        rationale = (
            f"GPU VRAM reported 0.0 GB for {model_tag}. SFT (rsLoRA) has the lowest memory "
            f"requirement ({est_vram['sft']:.1f} GB est.) and serves as the safe default until a GPU is available."
        )

    # Rule 2: Base (non-instruct) models must warm up with SFT first
    elif is_base or not is_instruct:
        recommended = "sft"
        confidence = 0.92 if fits_map["sft"] else 0.60
        if not fits_map["sft"]:
            warnings.append(
                f"Estimated SFT VRAM ({est_vram['sft']:.1f} GB) exceeds usable GPU budget ({effective_vram:.1f} GB); enable layer offload."
            )
        headline = "Start with SFT (rsLoRA) on base model"
        rationale = (
            f"{model_tag} is a base/non-instruct checkpoint. Supervised fine-tuning (SFT) establishes "
            f"instruction-following and formatting on [{pack_label}] before running GRPO or DPO."
        )

    # Rule 3: Explicit custom dataset schema locks (DPO pairs or GRPO verifiable)
    elif custom_dpo_weight >= pref_thresh:
        if fits_map["dpo"]:
            recommended = "dpo"
            confidence = 0.95
            headline = "Use DPO for custom preference-pair dataset"
            rationale = (
                f"Custom dataset schema is preference pairs (chosen/rejected). DPO with implicit PEFT "
                f"reference (ref_model=None) trains directly on pairwise preferences within {est_vram['dpo']:.1f} GB VRAM."
            )
        else:
            recommended = "sft"
            confidence = 0.65
            warnings.append(
                f"Custom DPO pairs detected, but DPO needs ~{est_vram['dpo']:.1f} GB > {effective_vram:.1f} GB usable VRAM; falling back to SFT on chosen responses."
            )
            headline = "Fallback to SFT (VRAM too tight for custom DPO)"
            rationale = (
                f"DPO requires ~{est_vram['dpo']:.1f} GB VRAM on {model_tag}, exceeding {effective_vram:.1f} GB budget. "
                f"Falling back to SFT on the chosen completions."
            )

    elif custom_grpo_weight >= verifiable_thresh:
        if fits_map["grpo"]:
            recommended = "grpo"
            confidence = 0.95
            grpo_headroom = effective_vram - est_vram["grpo"]
            if grpo_headroom < tight_grpo_headroom_gb:
                warnings.append(
                    f"Tight GRPO VRAM headroom ({grpo_headroom:.1f} GB remaining); using num_generations=2 and slower rollout steps."
                )
            headline = "Use GRPO for custom verifiable reward dataset"
            rationale = (
                f"Custom dataset includes verifiable reward targets. GRPO optimizes {model_tag} directly "
                f"against deterministic pass/fail rewards within {est_vram['grpo']:.1f} GB VRAM."
            )
        else:
            recommended = "sft"
            confidence = 0.65
            warnings.append(
                f"Custom verifiable dataset detected, but GRPO needs ~{est_vram['grpo']:.1f} GB > {effective_vram:.1f} GB usable VRAM; falling back to SFT."
            )
            headline = "Fallback to SFT (VRAM too tight for custom GRPO)"
            rationale = (
                f"GRPO rollouts require ~{est_vram['grpo']:.1f} GB VRAM on {model_tag}, exceeding {effective_vram:.1f} GB budget. "
                f"Using SFT (rsLoRA) instead."
            )

    # Rule 4: Verifiable domain packs (coding / math) >= threshold -> GRPO if it fits VRAM
    elif verifiable_weight >= verifiable_thresh:
        if fits_map["grpo"]:
            recommended = "grpo"
            grpo_headroom = effective_vram - est_vram["grpo"]
            if fit_state in ("plateau", "overfitting") or prior_sft_rounds >= 1:
                confidence = 0.92
            else:
                confidence = 0.86
            if grpo_headroom < tight_grpo_headroom_gb:
                warnings.append(
                    f"Tight GRPO VRAM headroom ({grpo_headroom:.1f} GB left on {gpu_vram:.1f} GB GPU"
                    + (", MoE offload active" if moe_bonus > 0 else "")
                    + "); auto-reducing num_generations to 2 and expect slower rollout steps."
                )
            headline = "Use RL (GRPO) with verifiable code/math rewards"
            rationale = (
                f"Selected packs [{pack_label}] are {int(round(verifiable_weight * 100))}% verifiable "
                f"(>= {int(round(verifiable_thresh * 100))}% threshold) and {model_tag} is instruct-tuned. "
                f"GRPO directly optimizes executable test / exact math pass rate ({est_vram['grpo']:.1f} GB est.)."
            )
        else:
            recommended = "sft"
            confidence = 0.72 if fits_map["sft"] else 0.50
            warnings.append(
                f"GRPO needs ~{est_vram['grpo']:.1f} GB VRAM on {model_tag} (usable budget {effective_vram:.1f} GB); falling back to SFT."
            )
            headline = "Fallback to SFT (insufficient VRAM for GRPO)"
            rationale = (
                f"Packs [{pack_label}] favor GRPO, but GRPO rollouts require ~{est_vram['grpo']:.1f} GB vs "
                f"{effective_vram:.1f} GB usable VRAM. SFT ({est_vram['sft']:.1f} GB est.) fits safely on this GPU."
            )

    # Rule 5: Stylistic / literature dominance -> DPO if it fits VRAM
    elif (
        stylistic_weight >= stylistic_thresh
        and preference_weight >= pref_thresh
        and verifiable_weight <= low_verif_dpo_ceil
    ):
        if fits_map["dpo"]:
            recommended = "dpo"
            confidence = 0.90
            headline = "Use Preference RL (DPO) for prose & style alignment"
            rationale = (
                f"Selected packs [{pack_label}] are {int(round(stylistic_weight * 100))}% stylistic with "
                f"preference pairs available. DPO (ref_model=None) refines writing quality without "
                f"executable tests ({est_vram['dpo']:.1f} GB est.)."
            )
        else:
            recommended = "sft"
            confidence = 0.68
            warnings.append(
                f"DPO needs ~{est_vram['dpo']:.1f} GB VRAM vs {effective_vram:.1f} GB budget; falling back to SFT."
            )
            headline = "Fallback to SFT (insufficient VRAM for DPO)"
            rationale = (
                f"Stylistic packs [{pack_label}] favor DPO, but GPU VRAM ({effective_vram:.1f} GB usable) "
                f"is below DPO's {est_vram['dpo']:.1f} GB estimate; using SFT instead."
            )

    # Rule 6: Overfitting or consecutive rejection recovery -> DPO on low-verifiable preference packs
    elif (
        (fit_state == "overfitting" or consec_rej >= consec_rej_recovery)
        and preference_weight >= pref_thresh
        and verifiable_weight <= low_verif_dpo_ceil
    ):
        if fits_map["dpo"]:
            recommended = "dpo"
            confidence = 0.88
            headline = "Switch to DPO to recover from SFT overfitting"
            rationale = (
                f"Digest history shows fitState={fit_state} and consecutiveRejections={consec_rej}. "
                f"Switching to DPO (implicit PEFT reference) regularizes against memorization on [{pack_label}] "
                f"({est_vram['dpo']:.1f} GB est.)."
            )
        else:
            recommended = "sft"
            confidence = 0.60
            warnings.append(
                f"Overfitting detected, but DPO needs ~{est_vram['dpo']:.1f} GB > {effective_vram:.1f} GB budget; staying on SFT with reduced LR."
            )
            headline = "Keep SFT with LR decay (VRAM tight for DPO recovery)"
            rationale = (
                f"History indicates overfitting on [{pack_label}], but DPO exceeds available VRAM; "
                f"continuing SFT with lower learning rate."
            )

    # Rule 7: Post-SFT instruct model on general/preference-capable low-verifiable mix -> DPO
    elif (
        prior_sft_rounds >= 1
        and preference_weight >= pref_thresh
        and verifiable_weight <= low_verif_dpo_ceil
    ):
        if fits_map["dpo"]:
            recommended = "dpo"
            confidence = 0.84
            headline = "Advance to Preference RL (DPO) after SFT warmup"
            rationale = (
                f"{model_tag} completed {prior_sft_rounds} SFT round(s) on [{pack_label}] with preference "
                f"pairs available. DPO improves response helpfulness and calibration ({est_vram['dpo']:.1f} GB est.)."
            )
        else:
            recommended = "sft"
            confidence = 0.70
            warnings.append(
                f"DPO requires ~{est_vram['dpo']:.1f} GB > {effective_vram:.1f} GB budget; continuing with SFT."
            )
            headline = "Continue SFT (VRAM too tight for DPO)"
            rationale = (
                f"GPU budget ({effective_vram:.1f} GB usable) cannot fit DPO ({est_vram['dpo']:.1f} GB est.); "
                f"continuing with SFT (rsLoRA)."
            )

    # Rule 8: Default to SFT (cold-start general mix or custom chat/text without RL/DPO signals)
    else:
        recommended = "sft"
        confidence = 0.85 if fits_map["sft"] else 0.50
        if not fits_map["sft"]:
            warnings.append(
                f"Estimated SFT VRAM ({est_vram['sft']:.1f} GB) exceeds usable GPU budget ({effective_vram:.1f} GB)."
            )
        if prior_sft_rounds == 0 and preference_weight >= pref_thresh:
            headline = "Start with SFT (rsLoRA) warmup before DPO"
            rationale = (
                f"Cold start (0 prior SFT rounds for this model digest) on [{pack_label}]. "
                f"Run SFT first to adapt domain distributions ({est_vram['sft']:.1f} GB est.), then advance to DPO."
            )
        else:
            headline = "Use SFT (rsLoRA) for supervised chat/text data"
            rationale = (
                f"Selected packs [{pack_label}] provide supervised chat/text data without verifiable "
                f"rewards or preference pairs. SFT (rsLoRA) is the optimal fit ({est_vram['sft']:.1f} GB est.)."
            )

    return {
        "recommendedMethod": recommended,
        "confidence": round(float(confidence), 2),
        "headline": headline,
        "rationale": rationale,
        "warnings": warnings,
        "methodMatrix": method_matrix,
        "evaluatedUtc": datetime.now(timezone.utc).isoformat(),
    }


def _cli_main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Deterministic Oflo Training Method Advisor")
    ap.add_argument("--input", required=True, help="JSON file containing model, datasets, gpuVramGb, history")
    ap.add_argument("--packs", default=None, help="Optional path to training-packs.json")
    args = ap.parse_args(argv)
    payload = json.loads(Path(args.input).read_text(encoding="utf-8-sig"))
    packs_cfg = load_packs_config(args.packs) if args.packs else load_packs_config()
    rec = recommend(
        model_info=payload.get("model") or {},
        dataset_selections=payload.get("datasets") or [],
        vram_gb=float(payload.get("gpuVramGb", 0.0) or 0.0),
        history_summary=payload.get("history") or {},
        packs_cfg=packs_cfg,
    )
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
