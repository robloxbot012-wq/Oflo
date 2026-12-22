#!/usr/bin/env python3
"""Pure-Python stratified Testing Loss & paired statistical significance module.

Stdlib-only (no torch/transformers imports). Replaces raw token-weighted micro averages
(where a handful of long proofs dominate the score) with category-balanced per-task
mean NLL, stratified paired standard error, noise-gated checkpoint decisions, and
blind-audit regression gating.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_CATEGORY_WEIGHTS: Dict[str, float] = {
    "coding": 0.25,
    "reasoning": 0.20,
    "science": 0.20,
    "general": 0.15,
    "local_aide": 0.20,
}


def _is_finite(v: Any) -> bool:
    if isinstance(v, bool):
        return False
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _sample_var(vals: Sequence[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    m = sum(vals) / n
    return sum((x - m) ** 2 for x in vals) / (n - 1)


@dataclass(frozen=True)
class TaskEvalResult:
    task_id: str
    category: str
    nll_sum: float
    token_count: int

    @property
    def mean_nll(self) -> float:
        return self.nll_sum / max(1, self.token_count)


@dataclass(frozen=True)
class CategoryStat:
    category: str
    count: int
    macro_loss: float
    micro_loss: float
    weight: float
    paired_delta: Optional[float] = None
    paired_se: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "count": self.count,
            "macroLoss": round(self.macro_loss, 4),
            "microLoss": round(self.micro_loss, 4),
            "weight": round(self.weight, 4),
            "pairedDelta": round(self.paired_delta, 4) if self.paired_delta is not None else None,
            "pairedSe": round(self.paired_se, 5) if self.paired_se is not None else None,
        }


@dataclass(frozen=True)
class EvalSummary:
    macro_loss: float
    micro_loss: float
    macro_se: float
    ci95: float
    paired_delta: Optional[float]
    paired_se: Optional[float]
    paired_ci95: Optional[float]
    paired_z: Optional[float]
    paired_count: int
    task_count: int
    total_tokens: int
    categories: Dict[str, CategoryStat]
    task_losses: Dict[str, float]

    def to_status_categories(self) -> Dict[str, Dict[str, Any]]:
        return {k: v.to_dict() for k, v in sorted(self.categories.items())}

    def category_compact_str(self) -> str:
        order = ("coding", "reasoning", "science", "general", "local_aide")
        short = {"coding": "Code", "reasoning": "Reason", "science": "Sci", "general": "Gen", "local_aide": "Local"}
        parts: List[str] = []
        for k in order:
            if k in self.categories:
                parts.append(f"{short[k]}={self.categories[k].macro_loss:.3f}")
        for k, v in sorted(self.categories.items()):
            if k not in short:
                parts.append(f"{k}={v.macro_loss:.3f}")
        return " ".join(parts)


def summarize_eval(
    results: Sequence[TaskEvalResult],
    category_weights: Optional[Dict[str, float]] = None,
    ref_task_losses: Optional[Dict[str, float]] = None,
) -> EvalSummary:
    """Aggregate per-task NLL results into category-balanced macro loss + paired stats."""
    valid = [
        r for r in results
        if r.token_count > 0 and _is_finite(r.nll_sum) and r.nll_sum >= 0.0
    ]
    if not valid:
        return EvalSummary(
            macro_loss=9.999,
            micro_loss=9.999,
            macro_se=0.0,
            ci95=0.0,
            paired_delta=None,
            paired_se=None,
            paired_ci95=None,
            paired_z=None,
            paired_count=0,
            task_count=0,
            total_tokens=0,
            categories={},
            task_losses={},
        )

    weights_cfg = dict(DEFAULT_CATEGORY_WEIGHTS)
    if isinstance(category_weights, dict):
        for k, v in category_weights.items():
            if _is_finite(v) and float(v) > 0.0:
                weights_cfg[str(k)] = float(v)

    by_cat: Dict[str, List[TaskEvalResult]] = {}
    tot_nll = 0.0
    tot_tok = 0
    task_losses: Dict[str, float] = {}
    for r in valid:
        cat = (r.category or "general").strip().lower()
        by_cat.setdefault(cat, []).append(r)
        tot_nll += r.nll_sum
        tot_tok += r.token_count
        task_losses[r.task_id] = round(r.mean_nll, 5)

    micro_loss = tot_nll / max(1, tot_tok)

    raw_w: Dict[str, float] = {}
    fallback_w = 1.0 / max(1, len(by_cat))
    for cat in by_cat:
        raw_w[cat] = weights_cfg.get(cat, fallback_w)
    sum_w = sum(raw_w.values()) or 1.0
    norm_w = {cat: raw_w[cat] / sum_w for cat in by_cat}

    macro_loss = 0.0
    macro_var = 0.0
    cat_stats: Dict[str, CategoryStat] = {}

    # Paired accumulators
    paired_by_cat: Dict[str, List[float]] = {}
    ref_map = ref_task_losses if isinstance(ref_task_losses, dict) else {}

    for cat, items in by_cat.items():
        losses = [x.mean_nll for x in items]
        c_macro = sum(losses) / len(losses)
        c_micro = sum(x.nll_sum for x in items) / max(1, sum(x.token_count for x in items))
        c_var = _sample_var(losses)
        w = norm_w[cat]
        macro_loss += w * c_macro
        macro_var += (w * w) * (c_var / len(losses))

        p_diffs: List[float] = []
        for x in items:
            ref_v = ref_map.get(x.task_id)
            if ref_v is not None and _is_finite(ref_v):
                p_diffs.append(x.mean_nll - float(ref_v))
        c_p_delta: Optional[float] = None
        c_p_se: Optional[float] = None
        if p_diffs:
            paired_by_cat[cat] = p_diffs
            c_p_delta = sum(p_diffs) / len(p_diffs)
            c_p_se = math.sqrt(_sample_var(p_diffs) / len(p_diffs)) if len(p_diffs) >= 2 else 0.0

        cat_stats[cat] = CategoryStat(
            category=cat,
            count=len(items),
            macro_loss=c_macro,
            micro_loss=c_micro,
            weight=w,
            paired_delta=c_p_delta,
            paired_se=c_p_se,
        )

    macro_se = math.sqrt(max(0.0, macro_var))
    ci95 = 1.96 * macro_se

    paired_count = sum(len(v) for v in paired_by_cat.values())
    paired_delta: Optional[float] = None
    paired_se: Optional[float] = None
    paired_ci95: Optional[float] = None
    paired_z: Optional[float] = None
    if paired_count >= 2:
        p_sum_w = sum(norm_w[c] for c in paired_by_cat) or 1.0
        p_delta = 0.0
        p_var = 0.0
        for cat, diffs in paired_by_cat.items():
            pw = norm_w[cat] / p_sum_w
            p_delta += pw * (sum(diffs) / len(diffs))
            p_var += (pw * pw) * (_sample_var(diffs) / len(diffs))
        paired_delta = p_delta
        paired_se = math.sqrt(max(0.0, p_var))
        paired_ci95 = 1.96 * paired_se
        paired_z = p_delta / max(paired_se, 1e-5)

    return EvalSummary(
        macro_loss=round(macro_loss, 4),
        micro_loss=round(micro_loss, 4),
        macro_se=round(macro_se, 5),
        ci95=round(ci95, 4),
        paired_delta=round(paired_delta, 4) if paired_delta is not None else None,
        paired_se=round(paired_se, 5) if paired_se is not None else None,
        paired_ci95=round(paired_ci95, 4) if paired_ci95 is not None else None,
        paired_z=round(paired_z, 2) if paired_z is not None else None,
        paired_count=paired_count,
        task_count=len(valid),
        total_tokens=tot_tok,
        categories=cat_stats,
        task_losses=task_losses,
    )


def is_statistically_better(
    summary: EvalSummary,
    prev_best: float,
    min_margin: float = 0.001,
    z_threshold: float = -1.0,
) -> Tuple[bool, str]:
    """Noise-gated improvement test comparing summary against previous best (and paired bestTaskLosses)."""
    if summary.task_count <= 0:
        return False, "no_valid_tasks"
    raw_drop = prev_best - summary.macro_loss
    if raw_drop <= min_margin:
        return False, f"drop_below_margin ({raw_drop:+.4f} <= {min_margin:.4f})"
    if summary.paired_se is not None and summary.paired_z is not None and summary.paired_count >= 16:
        if summary.paired_z <= z_threshold or raw_drop >= max(min_margin, summary.paired_se):
            return True, f"significant_drop ({raw_drop:+.4f}, paired_z={summary.paired_z:+.2f}, se={summary.paired_se:.4f})"
        return False, f"within_paired_noise (drop={raw_drop:+.4f}, paired_z={summary.paired_z:+.2f}, se={summary.paired_se:.4f})"
    return True, f"unpaired_drop ({raw_drop:+.4f})"


def is_audit_regressed(
    audit_summary: EvalSummary,
    live_audit_loss: Optional[float],
    z_reject: float = 1.96,
    min_regress: float = 0.005,
) -> Tuple[bool, str]:
    """Detect statistically significant regression on the sealed 128-task blind audit set."""
    if live_audit_loss is None or not _is_finite(live_audit_loss) or audit_summary.task_count <= 0:
        return False, "no_live_audit_baseline"
    return is_audit_loss_regressed(
        audit_summary.macro_loss, live_audit_loss, audit_summary.paired_se,
        audit_summary.paired_z, audit_summary.paired_count, z_reject, min_regress,
    )


def is_audit_loss_regressed(
    audit_loss: Optional[float],
    live_audit_loss: Optional[float],
    paired_se: Optional[float] = None,
    paired_z: Optional[float] = None,
    paired_count: Optional[int] = None,
    z_reject: float = 1.96,
    min_regress: float = 0.005,
) -> Tuple[bool, str]:
    """Scalar blind-audit regression check shared by continuous_trainer and eval_and_promote."""
    if audit_loss is None or live_audit_loss is None or not (_is_finite(audit_loss) and _is_finite(live_audit_loss)):
        return False, "no_live_audit_baseline"
    rise = float(audit_loss) - float(live_audit_loss)
    if rise <= min_regress:
        return False, f"audit_ok (delta={rise:+.4f})"
    z_val = paired_z if paired_z is not None else (rise / max(float(paired_se), 1e-5) if paired_se is not None and _is_finite(paired_se) else None)
    if z_val is not None and (paired_count is None or int(paired_count) >= 16):
        if float(z_val) >= z_reject:
            return True, f"audit_regressed (delta={rise:+.4f}, paired_z={float(z_val):+.2f} >= {z_reject:.2f})"
        return False, f"audit_rise_not_significant (delta={rise:+.4f}, paired_z={float(z_val):+.2f})"
    return True, f"audit_regressed_unpaired (delta={rise:+.4f} > {min_regress:.4f})"


def compute_anchor_fresh_drift(
    anchor_macro: float,
    fresh_macro: float,
    prev_drift_ema: Optional[float] = None,
    alpha: float = 0.4,
) -> Tuple[float, float]:
    """Return (instant_drift, ema_drift) where drift = fresh_macro - anchor_macro."""
    drift = round(float(fresh_macro) - float(anchor_macro), 4)
    if prev_drift_ema is None or not _is_finite(prev_drift_ema):
        ema = drift
    else:
        ema = round(alpha * drift + (1.0 - alpha) * float(prev_drift_ema), 4)
    return drift, ema
