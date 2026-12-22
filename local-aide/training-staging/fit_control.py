#!/usr/bin/env python3
"""Pure-Python overfitting/underfitting detector and bounded ladder controller.

Stdlib-only (no torch, unsloth, transformers, or trl imports). Designed as the single
authoritative source of fit verdicts and hyperparameter adjustments for Qwen4-35B-A3B
continuous rsLoRA training, consumed read-only by LocalAideMonitor.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import math
import random
import statistics
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

FitState = Literal["warming_up", "healthy", "overfitting", "underfitting", "plateau"]
FitSubtype = Optional[Literal["memorization", "instability", "noisy"]]
ControllerPhase = Literal["idle", "trial", "cooldown"]

SCHEMA_VERSION = 1

DEFAULT_LADDERS: Dict[str, Tuple[float, ...]] = {
    "lr": (5e-6, 7.5e-6, 1e-5, 1.5e-5, 2e-5, 3e-5, 4e-5),
    "wd": (0.0, 0.01, 0.03, 0.05, 0.1),
    "steps": (12, 16, 20, 24, 28),
    "reuse": (0.0, 0.25, 0.5, 1.0),
}

DEFAULT_LEVER_INDICES: Dict[str, int] = {
    "lr": 4,     # 2e-5
    "wd": 1,     # 0.01
    "steps": 2,  # 20
    "reuse": 3,  # 1.0
}

LEVER_ORDER: Tuple[str, ...] = ("lr", "wd", "steps", "reuse")


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _clean_float(val: Any) -> Optional[float]:
    if not _is_finite_number(val):
        return None
    return float(val)


def _round_opt(val: Optional[float], digits: int = 4) -> Optional[float]:
    if val is None or not math.isfinite(val):
        return None
    return round(val, digits)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class FitConfig:
    mode: str = "act"  # "act" | "observe"
    window: int = 6
    warmup: int = 3
    z_enter: float = 2.0
    z_stay: float = 1.0
    rise_enter: float = 3.0
    rise_stay: float = 1.5
    gap_z_enter: float = 1.0
    gap_z_stay: float = 0.5
    sigma_floor: float = 0.004
    # Configurable margin variables relative to baseline offset gap_ref
    overfit_test_rise: float = 0.015
    overfit_gap_margin: float = 0.08
    underfit_gap_margin: float = 0.06
    underfit_train_floor: float = 0.90
    underfit_min_drop: float = 0.02
    trial_rounds: int = 3
    cooldown_rounds: int = 3
    ban_rounds: int = 30
    reversal_window: int = 50
    min_conf: float = 0.60
    ladders: Tuple[Tuple[str, Tuple[float, ...]], ...] = tuple(
        (k, DEFAULT_LADDERS[k]) for k in LEVER_ORDER
    )

    def ladder(self, name: str) -> Tuple[float, ...]:
        for k, vals in self.ladders:
            if k == name:
                return vals
        return DEFAULT_LADDERS[name]

    @classmethod
    def from_dict(cls, raw: Optional[Dict[str, Any]]) -> "FitConfig":
        if not isinstance(raw, dict):
            return cls()
        fc = raw.get("fit_control") if "fit_control" in raw and isinstance(raw.get("fit_control"), dict) else raw
        mode = str(fc.get("mode", "act")).strip().lower()
        if mode not in ("act", "observe"):
            mode = "act"
        raw_ladders = fc.get("ladders") if isinstance(fc.get("ladders"), dict) else {}
        ladders_list: List[Tuple[str, Tuple[float, ...]]] = []
        for k in LEVER_ORDER:
            cand = raw_ladders.get(k)
            if isinstance(cand, list) and len(cand) >= 2 and all(_is_finite_number(x) for x in cand):
                vals = tuple(sorted(float(x) for x in cand))
            else:
                vals = DEFAULT_LADDERS[k]
            ladders_list.append((k, vals))

        def _f(key: str, default: float, lo: float = 0.0) -> float:
            v = _clean_float(fc.get(key))
            return default if v is None else max(lo, v)

        def _i(key: str, default: int, lo: int = 1) -> int:
            v = _clean_float(fc.get(key))
            return default if v is None else max(lo, int(round(v)))

        return cls(
            mode=mode,
            window=_i("window", 6, 3),
            warmup=_i("warmup", 3, 2),
            z_enter=_f("z_enter", 2.0, 0.5),
            z_stay=_f("z_stay", 1.0, 0.1),
            rise_enter=_f("rise_enter", 3.0, 0.5),
            rise_stay=_f("rise_stay", 1.5, 0.1),
            gap_z_enter=_f("gap_z_enter", 1.0, 0.1),
            gap_z_stay=_f("gap_z_stay", 0.5, 0.05),
            sigma_floor=_f("sigma_floor", 0.004, 1e-4),
            overfit_test_rise=_f("overfit_test_rise", 0.015, 0.0),
            overfit_gap_margin=_f("overfit_gap_margin", 0.08, 0.0),
            underfit_gap_margin=_f("underfit_gap_margin", 0.06, 0.0),
            underfit_train_floor=_f("underfit_train_floor", 0.90, 0.0),
            underfit_min_drop=_f("underfit_min_drop", 0.02, 0.0),
            trial_rounds=_i("trial_rounds", 3, 1),
            cooldown_rounds=_i("cooldown_rounds", 3, 1),
            ban_rounds=_i("ban_rounds", 30, 1),
            reversal_window=_i("reversal_window", 50, 1),
            min_conf=_clamp(_f("min_conf", 0.60, 0.0), 0.0, 1.0),
            ladders=tuple(ladders_list),
        )


@dataclass(frozen=True)
class RoundObs:
    round: int
    step_start: int
    step_end: int
    steps_ran: int
    steps_planned: int
    train_late: Optional[float]
    train_mean: Optional[float]
    test_loss: float
    lr: float
    wd: float
    round_steps: int
    reuse: float
    chunk_epochs: Optional[float] = None
    restored: bool = False
    is_baseline: bool = False

    @property
    def valid(self) -> bool:
        if self.is_baseline:
            return True
        if self.steps_ran <= 0:
            return False
        min_steps = max(5, math.ceil(0.5 * max(1, self.steps_planned)))
        return self.steps_ran >= min_steps

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round": self.round,
            "stepStart": self.step_start,
            "stepEnd": self.step_end,
            "stepsRan": self.steps_ran,
            "stepsPlanned": self.steps_planned,
            "trainLate": _round_opt(self.train_late, 4),
            "trainMean": _round_opt(self.train_mean, 4),
            "testLoss": round(self.test_loss, 4),
            "lr": float(f"{self.lr:.8g}"),
            "wd": round(self.wd, 4),
            "roundSteps": self.round_steps,
            "reuse": round(self.reuse, 3),
            "chunkEpochs": _round_opt(self.chunk_epochs, 3),
            "restored": self.restored,
            "isBaseline": self.is_baseline,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> Optional["RoundObs"]:
        if not isinstance(d, dict):
            return None
        tl = _clean_float(d.get("testLoss", d.get("test_loss")))
        if tl is None:
            return None
        return cls(
            round=int(d.get("round", 0) or 0),
            step_start=int(d.get("stepStart", d.get("step_start", 0)) or 0),
            step_end=int(d.get("stepEnd", d.get("step_end", 0)) or 0),
            steps_ran=int(d.get("stepsRan", d.get("steps_ran", 0)) or 0),
            steps_planned=int(d.get("stepsPlanned", d.get("steps_planned", 20)) or 20),
            train_late=_clean_float(d.get("trainLate", d.get("train_late"))),
            train_mean=_clean_float(d.get("trainMean", d.get("train_mean"))),
            test_loss=tl,
            lr=float(_clean_float(d.get("lr")) or 2e-5),
            wd=float(_clean_float(d.get("wd")) or 0.01),
            round_steps=int(d.get("roundSteps", d.get("round_steps", 20)) or 20),
            reuse=float(_clean_float(d.get("reuse")) if _clean_float(d.get("reuse")) is not None else 1.0),
            chunk_epochs=_clean_float(d.get("chunkEpochs", d.get("chunk_epochs"))),
            restored=bool(d.get("restored", False)),
            is_baseline=bool(d.get("isBaseline", d.get("is_baseline", False))),
        )


def compute_train_stats(step_losses: Sequence[Any]) -> Tuple[Optional[float], Optional[float]]:
    """Return (train_late, train_mean) ignoring non-finite values.

    train_late is the median of the last ceil(n/2) finite losses so warmup noise is excluded.
    """
    clean = [float(x) for x in step_losses if _is_finite_number(x)]
    if not clean:
        return None, None
    half = math.ceil(len(clean) / 2.0)
    tail = clean[-half:]
    return round(statistics.median(tail), 4), round(sum(clean) / len(clean), 4)


@dataclass(frozen=True)
class FitSignals:
    test_slope: Optional[float] = None
    test_z: Optional[float] = None
    train_slope: Optional[float] = None
    train_z: Optional[float] = None
    gap: Optional[float] = None
    gap_ref: Optional[float] = None
    gap_delta: Optional[float] = None
    gap_slope: Optional[float] = None
    gap_z: Optional[float] = None
    generalization_ratio: Optional[float] = None
    sigma: float = 0.004
    rise_from_best: Optional[float] = None
    rise_z: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "testSlope": _round_opt(self.test_slope, 5),
            "testZ": _round_opt(self.test_z, 2),
            "trainSlope": _round_opt(self.train_slope, 5),
            "trainZ": _round_opt(self.train_z, 2),
            "gap": _round_opt(self.gap, 4),
            "gapRef": _round_opt(self.gap_ref, 4),
            "gapDelta": _round_opt(self.gap_delta, 4),
            "gapSlope": _round_opt(self.gap_slope, 5),
            "gapZ": _round_opt(self.gap_z, 2),
            "generalizationRatio": _round_opt(self.generalization_ratio, 3),
            "sigma": round(self.sigma, 5),
            "riseFromBest": _round_opt(self.rise_from_best, 4),
            "riseZ": _round_opt(self.rise_z, 2),
        }


@dataclass(frozen=True)
class FitVerdict:
    round: int
    state: FitState
    subtype: FitSubtype
    confidence: float
    n_valid: int
    actionable: bool
    is_partial: bool
    signals: FitSignals
    explanation: str

    def severity(self) -> str:
        if self.state == "healthy":
            return "healthy"
        if self.state == "overfitting":
            return "danger"
        if self.state == "underfitting":
            return "warn"
        if self.state == "plateau":
            return "info"
        return "neutral"


@dataclass(frozen=True)
class Trial:
    lever: str
    from_idx: int
    to_idx: int
    direction: int  # +1 | -1
    decided_round: int
    effective_round: int
    ref_test: float
    sigma: float
    reason: str
    rounds_seen: Tuple[float, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lever": self.lever,
            "fromIdx": self.from_idx,
            "toIdx": self.to_idx,
            "direction": self.direction,
            "decidedRound": self.decided_round,
            "effectiveRound": self.effective_round,
            "refTest": round(self.ref_test, 5),
            "sigma": round(self.sigma, 5),
            "reason": self.reason,
            "roundsSeen": [round(x, 5) for x in self.rounds_seen],
        }

    @classmethod
    def from_dict(cls, d: Any) -> Optional["Trial"]:
        if not isinstance(d, dict):
            return None
        lever = str(d.get("lever", ""))
        if lever not in DEFAULT_LADDERS:
            return None
        seen_raw = d.get("roundsSeen") if isinstance(d.get("roundsSeen"), list) else []
        seen = tuple(float(x) for x in seen_raw if _is_finite_number(x))
        return cls(
            lever=lever,
            from_idx=int(d.get("fromIdx", 0) or 0),
            to_idx=int(d.get("toIdx", 0) or 0),
            direction=1 if int(d.get("direction", 1) or 1) >= 0 else -1,
            decided_round=int(d.get("decidedRound", 0) or 0),
            effective_round=int(d.get("effectiveRound", 0) or 0),
            ref_test=float(_clean_float(d.get("refTest")) or 0.0),
            sigma=max(1e-4, float(_clean_float(d.get("sigma")) or 0.004)),
            reason=str(d.get("reason", "")),
            rounds_seen=seen,
        )


@dataclass(frozen=True)
class ControlEvent:
    round: int
    kind: str  # apply | keep | revert | worse_streak | blocked
    lever: str
    from_value: Any
    to_value: Any
    reason: str
    verdict_state: str
    confidence: float
    effective_round: int
    timestamp_utc: str = ""

    def label(self) -> str:
        def _fmt(v: Any) -> str:
            if isinstance(v, float):
                if abs(v) > 0 and abs(v) < 1e-3:
                    return f"{v:.2g}"
                return f"{v:.3g}"
            return str(v)

        if self.kind == "revert":
            return f"R{self.round}: Reverted {self.lever} {_fmt(self.from_value)}->{_fmt(self.to_value)} (+restore best)"
        if self.kind == "keep":
            return f"R{self.round}: Kept {self.lever}={_fmt(self.to_value)}"
        if self.kind == "worse_streak":
            if self.from_value != self.to_value:
                return f"R{self.round}: Restored best & {self.lever} {_fmt(self.from_value)}->{_fmt(self.to_value)}"
            return f"R{self.round}: Restored best weights (worse streak)"
        if self.kind == "blocked":
            return f"R{self.round}: {self.verdict_state} blocked ({self.reason})"
        return f"R{self.round}: {self.lever} {_fmt(self.from_value)}->{_fmt(self.to_value)} ({self.reason})"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round": self.round,
            "kind": self.kind,
            "lever": self.lever,
            "from": self.from_value,
            "to": self.to_value,
            "reason": self.reason,
            "verdictState": self.verdict_state,
            "confidence": round(self.confidence, 3),
            "effectiveRound": self.effective_round,
            "timestampUtc": self.timestamp_utc,
            "label": self.label(),
        }

    @classmethod
    def from_dict(cls, d: Any) -> Optional["ControlEvent"]:
        if not isinstance(d, dict):
            return None
        return cls(
            round=int(d.get("round", 0) or 0),
            kind=str(d.get("kind", "")),
            lever=str(d.get("lever", "")),
            from_value=d.get("from"),
            to_value=d.get("to"),
            reason=str(d.get("reason", "")),
            verdict_state=str(d.get("verdictState", "")),
            confidence=float(_clean_float(d.get("confidence")) or 0.0),
            effective_round=int(d.get("effectiveRound", 0) or 0),
            timestamp_utc=str(d.get("timestampUtc", "")),
        )


def _tuple_map_get(pairs: Tuple[Tuple[str, int], ...], key: str, default: Optional[int] = None) -> Optional[int]:
    for k, v in pairs:
        if k == key:
            return v
    return default


def _tuple_map_set(pairs: Tuple[Tuple[str, int], ...], key: str, val: int) -> Tuple[Tuple[str, int], ...]:
    out = dict(pairs)
    out[key] = int(val)
    return tuple((k, out[k]) for k in sorted(out.keys()))


@dataclass(frozen=True)
class ControllerState:
    schema: int = SCHEMA_VERSION
    phase: ControllerPhase = "idle"
    levers: Tuple[Tuple[str, int], ...] = tuple((k, DEFAULT_LEVER_INDICES[k]) for k in LEVER_ORDER)
    trial: Optional[Trial] = None
    cooldown_left: int = 0
    bans: Tuple[Tuple[str, int, int], ...] = ()  # (lever, direction, until_round)
    last_reversal: Tuple[Tuple[str, int], ...] = ()
    rev_history: Tuple[Tuple[str, int], ...] = ()  # (lever, flip_round) within reversal_window
    last_dir: Tuple[Tuple[str, int], ...] = ()
    streak_state: FitState = "warming_up"
    streak_len: int = 0
    last_verdict_state: FitState = "warming_up"
    last_verdict_conf: float = 0.0
    gap_ref: Optional[float] = None
    last_processed_round: int = -1
    last_blocked_streak_key: str = ""

    def lever_index(self, name: str) -> int:
        val = _tuple_map_get(self.levers, name)
        return DEFAULT_LEVER_INDICES[name] if val is None else val

    def levers_dict(self) -> Dict[str, int]:
        return {k: self.lever_index(k) for k in LEVER_ORDER}

    def with_lever(self, name: str, idx: int, cfg: FitConfig) -> "ControllerState":
        ladder = cfg.ladder(name)
        clamped = max(0, min(len(ladder) - 1, int(idx)))
        cur = self.levers_dict()
        cur[name] = clamped
        return replace(self, levers=tuple((k, cur[k]) for k in LEVER_ORDER))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "phase": self.phase,
            "levers": self.levers_dict(),
            "trial": self.trial.to_dict() if self.trial is not None else None,
            "cooldownLeft": self.cooldown_left,
            "bans": [{"lever": l, "dir": d, "untilRound": u} for l, d, u in self.bans],
            "lastReversal": dict(self.last_reversal),
            "revHistory": [{"lever": l, "round": r} for l, r in self.rev_history],
            "lastDir": dict(self.last_dir),
            "streakState": self.streak_state,
            "streakLen": self.streak_len,
            "lastVerdictState": self.last_verdict_state,
            "lastVerdictConf": round(self.last_verdict_conf, 3),
            "gapRef": _round_opt(self.gap_ref, 5),
            "lastProcessedRound": self.last_processed_round,
            "lastBlockedStreakKey": self.last_blocked_streak_key,
        }

    @classmethod
    def from_dict(cls, d: Any, cfg: FitConfig) -> "ControllerState":
        if not isinstance(d, dict):
            return cls()
        phase = str(d.get("phase", "idle"))
        if phase not in ("idle", "trial", "cooldown"):
            phase = "idle"
        raw_levers = d.get("levers") if isinstance(d.get("levers"), dict) else {}
        levers_pairs: List[Tuple[str, int]] = []
        for k in LEVER_ORDER:
            ladder = cfg.ladder(k)
            idx = raw_levers.get(k, DEFAULT_LEVER_INDICES[k])
            try:
                idx_i = max(0, min(len(ladder) - 1, int(idx)))
            except (TypeError, ValueError):
                idx_i = min(len(ladder) - 1, DEFAULT_LEVER_INDICES[k])
            levers_pairs.append((k, idx_i))
        trial = Trial.from_dict(d.get("trial"))
        if phase == "trial" and trial is None:
            phase = "idle"
        bans_list: List[Tuple[str, int, int]] = []
        for b in (d.get("bans") or []):
            if isinstance(b, dict) and b.get("lever") in DEFAULT_LADDERS:
                bans_list.append((
                    str(b["lever"]),
                    1 if int(b.get("dir", 1) or 1) >= 0 else -1,
                    int(b.get("untilRound", 0) or 0),
                ))
        lr_map = d.get("lastReversal") if isinstance(d.get("lastReversal"), dict) else {}
        ld_map = d.get("lastDir") if isinstance(d.get("lastDir"), dict) else {}
        last_rev = tuple((str(k), int(v)) for k, v in sorted(lr_map.items()) if k in DEFAULT_LADDERS and _is_finite_number(v))
        rev_hist_list: List[Tuple[str, int]] = []
        for rh in (d.get("revHistory") or []):
            if isinstance(rh, dict) and rh.get("lever") in DEFAULT_LADDERS and _is_finite_number(rh.get("round")):
                rev_hist_list.append((str(rh["lever"]), int(rh["round"])))
        last_dir = tuple((str(k), 1 if int(v) >= 0 else -1) for k, v in sorted(ld_map.items()) if k in DEFAULT_LADDERS and _is_finite_number(v))

        valid_states = ("warming_up", "healthy", "overfitting", "underfitting", "plateau")
        s_state = str(d.get("streakState", "warming_up"))
        if s_state not in valid_states:
            s_state = "warming_up"
        lv_state = str(d.get("lastVerdictState", "warming_up"))
        if lv_state not in valid_states:
            lv_state = "warming_up"

        return cls(
            schema=int(d.get("schema", SCHEMA_VERSION) or SCHEMA_VERSION),
            phase=phase,  # type: ignore[arg-type]
            levers=tuple(levers_pairs),
            trial=trial,
            cooldown_left=max(0, int(d.get("cooldownLeft", 0) or 0)),
            bans=tuple(bans_list),
            last_reversal=last_rev,
            rev_history=tuple(rev_hist_list),
            last_dir=last_dir,
            streak_state=s_state,  # type: ignore[arg-type]
            streak_len=max(0, int(d.get("streakLen", 0) or 0)),
            last_verdict_state=lv_state,  # type: ignore[arg-type]
            last_verdict_conf=_clamp(float(_clean_float(d.get("lastVerdictConf")) or 0.0), 0.0, 1.0),
            gap_ref=_clean_float(d.get("gapRef")),
            last_processed_round=int(d.get("lastProcessedRound", -1) if d.get("lastProcessedRound") is not None else -1),
            last_blocked_streak_key=str(d.get("lastBlockedStreakKey", "")),
        )


@dataclass(frozen=True)
class Decision:
    levers: Dict[str, Any]
    restore_best: bool = False
    event: Optional[ControlEvent] = None


def hyperparams_from_state(state: ControllerState, cfg: FitConfig) -> Dict[str, Any]:
    return {
        "lr": float(cfg.ladder("lr")[state.lever_index("lr")]),
        "wd": float(cfg.ladder("wd")[state.lever_index("wd")]),
        "round_steps": int(round(cfg.ladder("steps")[state.lever_index("steps")])),
        "reuse": float(cfg.ladder("reuse")[state.lever_index("reuse")]),
    }


def _nearest_rung_le(ladder: Tuple[float, ...], target: float) -> int:
    best_i = 0
    for i, val in enumerate(ladder):
        if val <= target + 1e-12:
            best_i = i
    return best_i


def migrate_controller_state(metrics: Dict[str, Any], cfg_raw: Dict[str, Any], cfg: FitConfig) -> ControllerState:
    """Create initial ControllerState aligned to existing metrics/config on first load."""
    cur_lr = _clean_float(metrics.get("currentLr")) or _clean_float(cfg_raw.get("learning_rate")) or 2e-5
    cur_wd = _clean_float(metrics.get("currentWeightDecay"))
    if cur_wd is None:
        cur_wd = _clean_float(cfg_raw.get("weight_decay"))
    if cur_wd is None:
        cur_wd = 0.01
    cur_steps = _clean_float(metrics.get("currentRoundSteps")) or _clean_float(cfg_raw.get("round_steps")) or 20
    cur_reuse = _clean_float(metrics.get("currentReuseFraction"))
    if cur_reuse is None:
        cur_reuse = 1.0

    levers = (
        ("lr", _nearest_rung_le(cfg.ladder("lr"), cur_lr)),
        ("wd", _nearest_rung_le(cfg.ladder("wd"), cur_wd)),
        ("steps", _nearest_rung_le(cfg.ladder("steps"), cur_steps)),
        ("reuse", _nearest_rung_le(cfg.ladder("reuse"), cur_reuse)),
    )
    return ControllerState(levers=levers)


# --- Robust Statistics ---

def theil_sen_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    slopes: List[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[j] - xs[i]
            if dx != 0:
                slopes.append((ys[j] - ys[i]) / dx)
    return statistics.median(slopes) if slopes else 0.0


def robust_sigma(xs: Sequence[float], ys: Sequence[float], slope: float, floor: float) -> float:
    n = len(xs)
    if n <= 2:
        return floor
    intercept = statistics.median([y - slope * x for x, y in zip(xs, ys)])
    residuals = [y - (slope * x + intercept) for x, y in zip(xs, ys)]
    abs_res = sorted(abs(r) for r in residuals)
    if n == 3:
        # At n=3, 2 of 3 Theil-Sen residuals can be 0 (collapsing MAD to 0 on a 1-point outlier).
        rms = math.sqrt(sum(r * r for r in residuals) / n)
        return max(floor, rms)
    mad = statistics.median(abs_res)
    mad_scale = 1.4826 * mad * math.sqrt(n / (n - 2.0))
    # Guard odd-n bimodal/alternating collapse where >n/2 residuals are 0 while the rest bounce widely:
    # trimming only the single largest |r| stays immune to 1-point outliers yet catches alternating noise.
    trimmed = abs_res[:-1]
    trimmed_rms = math.sqrt(sum(r * r for r in trimmed) / max(1, len(trimmed)))
    return max(floor, mad_scale, trimmed_rms)


def standardized_z(xs: Sequence[float], slope: float, sigma: float) -> float:
    if len(xs) < 2 or sigma <= 0:
        return 0.0
    x_bar = sum(xs) / len(xs)
    sxx = sum((x - x_bar) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0
    se = sigma / math.sqrt(sxx)
    return slope / se


def evidence_prob(z: float) -> float:
    """Two-sided normal evidence strength 2*Phi(|z|) - 1 in [0, 1]."""
    return _clamp(math.erf(abs(z) / math.sqrt(2.0)), 0.0, 1.0)


def flatness_score(z: float, z_sig: float) -> float:
    if z_sig <= 0:
        return 0.0
    return _clamp((z_sig - abs(z)) / z_sig, 0.0, 1.0)


# --- Detector ---

def detect(
    observations: Sequence[RoundObs],
    state: ControllerState,
    cfg: FitConfig,
) -> Tuple[FitVerdict, Optional[float]]:
    """Compute FitVerdict and updated gap_ref purely from observations + prior state."""
    if not observations:
        return (
            FitVerdict(
                round=0,
                state="warming_up",
                subtype=None,
                confidence=0.0,
                n_valid=0,
                actionable=False,
                is_partial=False,
                signals=FitSignals(sigma=cfg.sigma_floor),
                explanation="Waiting for training rounds to establish baseline.",
            ),
            state.gap_ref,
        )

    latest = observations[-1]
    valid_all = [o for o in observations if o.valid]
    n_valid_total = len(valid_all)

    # Freeze gap_ref as median(test - train_late) over the first warmup valid non-baseline rounds
    gap_ref = state.gap_ref
    if gap_ref is None:
        first_gaps = [
            o.test_loss - o.train_late
            for o in valid_all
            if not o.is_baseline and o.train_late is not None
        ]
        if len(first_gaps) >= cfg.warmup:
            gap_ref = round(statistics.median(first_gaps[: cfg.warmup]), 5)

    # Partial round (e.g. 1-step Stop) carries zero weight and holds prior verdict
    if not latest.valid:
        held_state = state.last_verdict_state
        held_conf = round(_clamp(state.last_verdict_conf * 0.75, 0.0, 1.0), 2)
        gap_now = (latest.test_loss - latest.train_late) if latest.train_late is not None else None
        gap_delta = (gap_now - gap_ref) if (gap_now is not None and gap_ref is not None) else None
        gen_ratio = (latest.test_loss / max(latest.train_late, 0.05)) if latest.train_late is not None else None
        return (
            FitVerdict(
                round=latest.round,
                state=held_state,
                subtype=None,
                confidence=held_conf,
                n_valid=n_valid_total,
                actionable=False,
                is_partial=True,
                signals=FitSignals(
                    gap=gap_now,
                    gap_ref=gap_ref,
                    gap_delta=gap_delta,
                    generalization_ratio=gen_ratio,
                    sigma=cfg.sigma_floor,
                ),
                explanation=(
                    f"Round {latest.round} ended early ({latest.steps_ran}/{latest.steps_planned} steps); "
                    f"ignored for fit signals, holding {held_state}."
                ),
            ),
            gap_ref,
        )

    if n_valid_total < cfg.warmup:
        gap_now = (latest.test_loss - latest.train_late) if latest.train_late is not None else None
        gen_ratio = (latest.test_loss / max(latest.train_late, 0.05)) if latest.train_late is not None else None
        return (
            FitVerdict(
                round=latest.round,
                state="warming_up",
                subtype=None,
                confidence=round(_clamp(n_valid_total / float(cfg.warmup), 0.0, 1.0), 2),
                n_valid=n_valid_total,
                actionable=False,
                is_partial=False,
                signals=FitSignals(
                    gap=gap_now,
                    gap_ref=gap_ref,
                    generalization_ratio=gen_ratio,
                    sigma=cfg.sigma_floor,
                ),
                explanation=f"Warming up ({n_valid_total}/{cfg.warmup} valid rounds collected).",
            ),
            gap_ref,
        )

    win = valid_all[-cfg.window :]
    n = len(win)
    xs_t = [float(i) for i in range(n)]
    ys_t = [o.test_loss for o in win]
    test_slope = theil_sen_slope(xs_t, ys_t)
    sigma_t = robust_sigma(xs_t, ys_t, test_slope, cfg.sigma_floor)
    test_z = standardized_z(xs_t, test_slope, sigma_t)

    best_val = min(ys_t)
    best_idx = max(i for i, v in enumerate(ys_t) if v == best_val)
    if best_idx >= n - 1 or test_slope <= 0.0:
        rise_from_best = 0.0
    else:
        post_best = ys_t[best_idx + 1 :]
        rise_from_best = max(0.0, statistics.median(post_best[-3:]) - best_val)
    rise_z = rise_from_best / sigma_t
    test_drop = -test_slope * max(1, n - 1)

    # Train & gap series (non-baseline observations with finite train_late)
    train_pts = [(float(i), o.train_late, o.test_loss - o.train_late) for i, o in enumerate(win) if o.train_late is not None]
    train_slope: Optional[float] = None
    train_z: Optional[float] = None
    gap_now: Optional[float] = None
    gap_delta: Optional[float] = None
    gap_slope: Optional[float] = None
    gap_z: Optional[float] = None
    gen_ratio: Optional[float] = None
    train_now: Optional[float] = None
    train_drop: float = 0.0

    if train_pts:
        xs_l = [p[0] for p in train_pts]
        ys_l = [p[1] for p in train_pts]
        ys_g = [p[2] for p in train_pts]
        train_now = ys_l[-1]
        gap_now = ys_g[-1]
        if gap_ref is None:
            gap_ref = round(statistics.median(ys_g[: min(len(ys_g), cfg.warmup)]), 5)
        gap_delta = gap_now - gap_ref
        tail_l = ys_l[-3:] if len(ys_l) >= 3 else ys_l
        tail_t = ys_t[-3:] if n >= 3 else ys_t
        gen_ratio = statistics.median(tail_t) / max(statistics.median(tail_l), 0.05)
        if len(train_pts) >= 2:
            train_slope = theil_sen_slope(xs_l, ys_l)
            train_drop = -train_slope * max(1.0, xs_l[-1] - xs_l[0])
            sigma_l = robust_sigma(xs_l, ys_l, train_slope, cfg.sigma_floor)
            train_z = standardized_z(xs_l, train_slope, sigma_l)
            gap_slope = theil_sen_slope(xs_l, ys_g)
            sigma_g = robust_sigma(xs_l, ys_g, gap_slope, cfg.sigma_floor)
            gap_z = standardized_z(xs_l, gap_slope, sigma_g)

    signals = FitSignals(
        test_slope=test_slope,
        test_z=test_z,
        train_slope=train_slope,
        train_z=train_z,
        gap=gap_now,
        gap_ref=gap_ref,
        gap_delta=gap_delta,
        gap_slope=gap_slope,
        gap_z=gap_z,
        generalization_ratio=gen_ratio,
        sigma=sigma_t,
        rise_from_best=rise_from_best,
        rise_z=rise_z,
    )

    prev = state.last_verdict_state
    suff = _clamp(n / float(cfg.window), 0.0, 1.0)

    def _check_overfit(is_stay: bool) -> Optional[Tuple[FitSubtype, float, str]]:
        z_thr = cfg.z_stay if is_stay else cfg.z_enter
        r_thr = cfg.rise_stay if is_stay else cfg.rise_enter
        gz_thr = cfg.gap_z_stay if is_stay else cfg.gap_z_enter
        rise_margin = (cfg.overfit_test_rise * 0.55) if is_stay else cfg.overfit_test_rise
        gap_margin = (cfg.overfit_gap_margin * 0.50) if is_stay else cfg.overfit_gap_margin

        has_test_evidence = (test_slope > 0.0) and (test_z >= z_thr or rise_z >= r_thr) and (rise_from_best >= rise_margin)
        if not has_test_evidence:
            return None

        # Instability: both train and test rising significantly -> LR too high
        if train_z is not None and train_z >= z_thr:
            conf = suff * min(max(evidence_prob(test_z), evidence_prob(rise_z)), evidence_prob(train_z))
            expl = (
                f"Both Testing Loss (+{rise_from_best:.3f}, {rise_z:.1f} sigma) and train loss "
                f"(z={train_z:+.1f}) are rising - step instability."
            )
            return ("instability", conf, expl)

        # Memorization: test rising past margin while train is flat/falling and gap widens past margin
        train_not_rising = (train_z is None) or (train_z < 1.0)
        gap_confirmed = (
            (gap_delta is not None and gap_delta >= gap_margin)
            or (gap_z is not None and gap_z >= gz_thr and (gap_delta is None or gap_delta >= gap_margin * 0.5))
            or (train_pts == [])
        )
        if train_not_rising and gap_confirmed:
            base_p = max(evidence_prob(test_z), evidence_prob(rise_z))
            gap_p = evidence_prob(gap_z) if gap_z is not None else 0.75
            if gap_delta is not None and cfg.overfit_gap_margin > 0:
                gap_p = max(gap_p, _clamp(gap_delta / (cfg.overfit_gap_margin * 1.5), 0.0, 1.0))
            conf = suff * min(base_p, gap_p)
            gd_txt = f", gap delta={gap_delta:+.3f}" if gap_delta is not None else ""
            expl = (
                f"Testing Loss +{rise_from_best:.3f} above window best ({rise_z:.1f} sigma{gd_txt}) "
                f"while train loss holds/falls - memorization."
            )
            return ("memorization", conf, expl)
        return None

    def _check_healthy(is_stay: bool) -> Optional[Tuple[FitSubtype, float, str]]:
        z_thr = cfg.z_stay if is_stay else cfg.z_enter
        if test_z <= -z_thr:
            conf = suff * evidence_prob(test_z)
            expl = (
                f"Testing Loss improving cleanly ({test_slope:+.4f}/rd, z={test_z:.1f}, "
                f"sigma={sigma_t:.4f})."
            )
            return (None, conf, expl)
        return None

    def _check_underfit(is_stay: bool) -> Optional[Tuple[FitSubtype, float, str]]:
        z_thr = cfg.z_stay if is_stay else cfg.z_enter
        if sigma_t > (2.5 * cfg.sigma_floor):
            return None
        if abs(test_z) >= z_thr:
            return None
        if train_now is None or train_z is None:
            return None
        gap_tol = (cfg.underfit_gap_margin * 1.5) if is_stay else cfg.underfit_gap_margin
        if abs(train_z) >= z_thr:
            return None
        if train_now < cfg.underfit_train_floor:
            return None
        if gap_delta is not None and gap_delta > gap_tol:
            return None
        if train_drop >= cfg.underfit_min_drop or test_drop >= cfg.underfit_min_drop:
            return None
        margin_s = 1.0 if gap_delta is None else _clamp((gap_tol - gap_delta) / max(gap_tol, 1e-4), 0.25, 1.0)
        conf = suff * min(flatness_score(test_z, cfg.z_enter), flatness_score(train_z, cfg.z_enter), margin_s)
        expl = (
            f"Train ({train_now:.3f}, delta={-train_drop:+.3f}) and Testing Loss (delta={-test_drop:+.3f}) "
            f"are stalled above floor ({cfg.underfit_train_floor:.2f}) - underfitting."
        )
        return (None, conf, expl)

    def _build_plateau() -> Tuple[FitSubtype, float, str]:
        is_noisy = sigma_t > (3.0 * cfg.sigma_floor)
        subtype: FitSubtype = "noisy" if is_noisy else None
        conf = suff * flatness_score(test_z, cfg.z_enter)
        if is_noisy:
            expl = f"Testing Loss noisy (sigma={sigma_t:.3f}, z={test_z:+.1f}); holding steady."
        else:
            expl = f"Testing Loss flat ({test_slope:+.4f}/rd, z={test_z:+.1f}); converged plateau."
        return (subtype, conf, expl)

    chosen_state: Optional[FitState] = None
    chosen_sub: FitSubtype = None
    chosen_conf = 0.0
    chosen_expl = ""

    # Stay check first for hysteresis
    if prev == "overfitting":
        hit = _check_overfit(is_stay=True)
        if hit is not None:
            chosen_state, (chosen_sub, chosen_conf, chosen_expl) = "overfitting", hit
    elif prev == "healthy":
        hit = _check_healthy(is_stay=True)
        if hit is not None:
            chosen_state, (chosen_sub, chosen_conf, chosen_expl) = "healthy", hit
    elif prev == "underfitting":
        hit = _check_underfit(is_stay=True)
        if hit is not None:
            chosen_state, (chosen_sub, chosen_conf, chosen_expl) = "underfitting", hit

    # Fresh entry checks in strict priority order
    if chosen_state is None:
        hit = _check_overfit(is_stay=False)
        if hit is not None:
            chosen_state, (chosen_sub, chosen_conf, chosen_expl) = "overfitting", hit
    if chosen_state is None:
        hit = _check_healthy(is_stay=False)
        if hit is not None:
            chosen_state, (chosen_sub, chosen_conf, chosen_expl) = "healthy", hit
    if chosen_state is None:
        hit = _check_underfit(is_stay=False)
        if hit is not None:
            chosen_state, (chosen_sub, chosen_conf, chosen_expl) = "underfitting", hit
    if chosen_state is None:
        chosen_state = "plateau"
        chosen_sub, chosen_conf, chosen_expl = _build_plateau()

    next_streak = (state.streak_len + 1) if chosen_state == state.streak_state else 1
    conf_rounded = round(_clamp(chosen_conf, 0.0, 1.0), 2)
    actionable = (
        chosen_state in ("overfitting", "underfitting")
        and conf_rounded >= cfg.min_conf
        and next_streak >= 2
        and not latest.is_baseline
    )

    return (
        FitVerdict(
            round=latest.round,
            state=chosen_state,
            subtype=chosen_sub,
            confidence=conf_rounded,
            n_valid=n_valid_total,
            actionable=actionable,
            is_partial=False,
            signals=signals,
            explanation=chosen_expl,
        ),
        gap_ref,
    )


# --- Controller ---

def _is_banned(bans: Tuple[Tuple[str, int, int], ...], lever: str, direction: int, round_num: int) -> bool:
    for b_lev, b_dir, until in bans:
        if b_lev == lever and b_dir == direction and round_num <= until:
            return True
    return False


def _prune_bans(bans: Tuple[Tuple[str, int, int], ...], round_num: int) -> Tuple[Tuple[str, int, int], ...]:
    return tuple((l, d, u) for l, d, u in bans if round_num <= u)


def _prune_rev_history(
    rev_history: Tuple[Tuple[str, int], ...], round_num: int, window: int
) -> Tuple[Tuple[str, int], ...]:
    return tuple((l, r) for l, r in rev_history if (round_num - r) < window)


def _record_mutation_dir(
    state: ControllerState, lever: str, direction: int, round_num: int, cfg: FitConfig
) -> Tuple[Tuple[Tuple[str, int], ...], Tuple[Tuple[str, int], ...], Tuple[Tuple[str, int], ...]]:
    """Return updated (last_dir, last_reversal, rev_history) for a lever mutation."""
    prev_dir = _tuple_map_get(state.last_dir, lever)
    new_last_dir = _tuple_map_set(state.last_dir, lever, direction)
    new_last_rev = state.last_reversal
    new_rev_hist = _prune_rev_history(state.rev_history, round_num, cfg.reversal_window)
    if prev_dir is not None and prev_dir == -direction:
        new_last_rev = _tuple_map_set(new_last_rev, lever, round_num)
        new_rev_hist = new_rev_hist + ((lever, round_num),)
    return new_last_dir, new_last_rev, new_rev_hist


def _move_allowed(
    state: ControllerState,
    lever: str,
    direction: int,
    obs: RoundObs,
    streak_len: int,
    cfg: FitConfig,
) -> Tuple[bool, str]:
    ladder = cfg.ladder(lever)
    cur_idx = state.lever_index(lever)
    nxt_idx = cur_idx + direction
    if nxt_idx < 0 or nxt_idx >= len(ladder):
        return False, "at_cap"
    if _is_banned(state.bans, lever, direction, obs.round):
        return False, "banned"
    if lever == "steps" and direction > 0 and obs.chunk_epochs is not None and obs.round_steps > 0:
        projected_epochs = obs.chunk_epochs * (ladder[nxt_idx] / float(obs.round_steps))
        if projected_epochs > 1.0:
            return False, "chunk_epochs_cap"
    recent_flips = sum(
        1 for l, r in state.rev_history if l == lever and (obs.round - r) < cfg.reversal_window
    )
    prev_dir = _tuple_map_get(state.last_dir, lever)
    if prev_dir is not None and prev_dir == -direction:
        if recent_flips >= 1:
            return False, "reversal_budget"
        last_rev = _tuple_map_get(state.last_reversal, lever)
        if last_rev is not None and (obs.round - last_rev) < cfg.reversal_window:
            return False, "reversal_budget"
        if streak_len < 4:
            return False, "reversal_streak"
    else:
        # Even a same-direction move could revert inside this window; preserve <= 2 flips / reversal_window
        if recent_flips >= 2:
            return False, "reversal_budget"
    return True, "ok"


def _candidate_moves(verdict: FitVerdict) -> List[Tuple[str, int]]:
    if verdict.state == "overfitting":
        if verdict.subtype == "instability":
            return [("lr", -1), ("steps", -1)]
        return [("reuse", -1), ("lr", -1), ("steps", -1), ("wd", 1)]
    if verdict.state == "underfitting":
        return [("lr", 1), ("steps", 1), ("wd", -1)]
    return []


def controller_step(
    state: ControllerState,
    obs: RoundObs,
    verdict: FitVerdict,
    recent_valid_tests: Sequence[float],
    worse_streak_fired: bool,
    cfg: FitConfig,
    now_utc: Optional[str] = None,
) -> Tuple[ControllerState, Decision]:
    """Advance the bounded 3-phase controller by one round (idempotent on obs.round)."""
    ts = now_utc or _utc_now()
    if obs.round <= state.last_processed_round:
        return state, Decision(levers=hyperparams_from_state(state, cfg), restore_best=False, event=None)

    # Partial rounds never advance controller phase, trial, cooldown, or streaks
    if not obs.valid:
        nxt = replace(state, last_processed_round=obs.round)
        return nxt, Decision(levers=hyperparams_from_state(nxt, cfg), restore_best=False, event=None)

    # Update streak and prune expired bans / reversal history
    new_streak = (state.streak_len + 1) if verdict.state == state.streak_state else 1
    pruned_bans = _prune_bans(state.bans, obs.round)
    pruned_revs = _prune_rev_history(state.rev_history, obs.round, cfg.reversal_window)
    base_state = replace(
        state,
        bans=pruned_bans,
        rev_history=pruned_revs,
        streak_state=verdict.state,
        streak_len=new_streak,
        last_verdict_state=verdict.state,
        last_verdict_conf=verdict.confidence,
        last_processed_round=obs.round,
    )

    # Observe mode: publish verdicts & track streaks, never mutate levers
    if cfg.mode != "act" or obs.is_baseline:
        return base_state, Decision(levers=hyperparams_from_state(base_state, cfg), restore_best=False, event=None)

    # 1. Trial resolution
    if base_state.phase == "trial" and base_state.trial is not None:
        tr = base_state.trial
        if obs.round < tr.effective_round:
            # Pre-effective round: never abort or ban an un-run lever
            ev = None
            if worse_streak_fired:
                cur_val = cfg.ladder("lr")[base_state.lever_index("lr")]
                ev = ControlEvent(
                    round=obs.round,
                    kind="worse_streak",
                    lever="lr",
                    from_value=cur_val,
                    to_value=cur_val,
                    reason="pre_effective_restore",
                    verdict_state=verdict.state,
                    confidence=verdict.confidence,
                    effective_round=obs.round + 1,
                    timestamp_utc=ts,
                )
            return base_state, Decision(levers=hyperparams_from_state(base_state, cfg), restore_best=worse_streak_fired, event=ev)

        new_seen = tr.rounds_seen + (obs.test_loss,)
        early_abort = (obs.test_loss > tr.ref_test + 4.0 * tr.sigma) or worse_streak_fired
        completed = len(new_seen) >= cfg.trial_rounds
        failed_end = completed and (min(new_seen) > tr.ref_test + 2.0 * tr.sigma)

        if early_abort or failed_end:
            ladder = cfg.ladder(tr.lever)
            from_v = ladder[tr.to_idx]
            to_v = ladder[tr.from_idx]
            reverted_state = base_state.with_lever(tr.lever, tr.from_idx, cfg)
            new_bans = reverted_state.bans + ((tr.lever, tr.direction, obs.round + cfg.ban_rounds),)
            new_ld, new_lr, new_rh = _record_mutation_dir(reverted_state, tr.lever, -tr.direction, obs.round, cfg)
            reverted_state = replace(
                reverted_state,
                phase="cooldown",
                trial=None,
                cooldown_left=cfg.cooldown_rounds,
                bans=new_bans,
                last_dir=new_ld,
                last_reversal=new_lr,
                rev_history=new_rh,
            )
            ev = ControlEvent(
                round=obs.round,
                kind="revert",
                lever=tr.lever,
                from_value=from_v,
                to_value=to_v,
                reason="trial_early_abort" if early_abort else "trial_worse",
                verdict_state=verdict.state,
                confidence=verdict.confidence,
                effective_round=obs.round + 1,
                timestamp_utc=ts,
            )
            return reverted_state, Decision(levers=hyperparams_from_state(reverted_state, cfg), restore_best=True, event=ev)

        if completed:
            ladder = cfg.ladder(tr.lever)
            kept_val = ladder[tr.to_idx]
            kept_state = replace(
                base_state,
                phase="cooldown",
                trial=None,
                cooldown_left=cfg.cooldown_rounds,
            )
            ev = ControlEvent(
                round=obs.round,
                kind="keep",
                lever=tr.lever,
                from_value=ladder[tr.from_idx],
                to_value=kept_val,
                reason=tr.reason,
                verdict_state=verdict.state,
                confidence=verdict.confidence,
                effective_round=obs.round + 1,
                timestamp_utc=ts,
            )
            return kept_state, Decision(levers=hyperparams_from_state(kept_state, cfg), restore_best=False, event=ev)

        # Still accumulating trial rounds
        prog_state = replace(base_state, trial=replace(tr, rounds_seen=new_seen))
        return prog_state, Decision(levers=hyperparams_from_state(prog_state, cfg), restore_best=False, event=None)

    # 2. Cooldown phase
    if base_state.phase == "cooldown":
        rem = base_state.cooldown_left - 1
        next_phase: ControllerPhase = "idle" if rem <= 0 else "cooldown"
        cd_state = replace(base_state, phase=next_phase, cooldown_left=max(0, rem))
        ev = None
        if worse_streak_fired:
            cur_val = cfg.ladder("lr")[cd_state.lever_index("lr")]
            ev = ControlEvent(
                round=obs.round,
                kind="worse_streak",
                lever="lr",
                from_value=cur_val,
                to_value=cur_val,
                reason="cooldown_restore_only",
                verdict_state=verdict.state,
                confidence=verdict.confidence,
                effective_round=obs.round + 1,
                timestamp_utc=ts,
            )
        return cd_state, Decision(levers=hyperparams_from_state(cd_state, cfg), restore_best=worse_streak_fired, event=ev)

    # 3. Idle phase: handle worseStreak first (single LR owner), then actionable verdicts
    ref_window = list(recent_valid_tests[-3:]) if recent_valid_tests else [obs.test_loss]
    ref_test = min(ref_window)
    frozen_sigma = max(cfg.sigma_floor, verdict.signals.sigma)

    if worse_streak_fired:
        ok, block_reason = _move_allowed(base_state, "lr", -1, obs, max(new_streak, 4), cfg)
        cur_idx = base_state.lever_index("lr")
        ladder = cfg.ladder("lr")
        if ok:
            nxt_idx = cur_idx - 1
            new_ld, new_lr, new_rh = _record_mutation_dir(base_state, "lr", -1, obs.round, cfg)
            tr = Trial(
                lever="lr",
                from_idx=cur_idx,
                to_idx=nxt_idx,
                direction=-1,
                decided_round=obs.round,
                effective_round=obs.round + 1,
                ref_test=ref_test,
                sigma=frozen_sigma,
                reason="worse_streak",
            )
            moved = replace(
                base_state.with_lever("lr", nxt_idx, cfg),
                phase="trial",
                trial=tr,
                last_dir=new_ld,
                last_reversal=new_lr,
                rev_history=new_rh,
            )
            ev = ControlEvent(
                round=obs.round,
                kind="worse_streak",
                lever="lr",
                from_value=ladder[cur_idx],
                to_value=ladder[nxt_idx],
                reason="worse_streak",
                verdict_state=verdict.state,
                confidence=verdict.confidence,
                effective_round=obs.round + 1,
                timestamp_utc=ts,
            )
            return moved, Decision(levers=hyperparams_from_state(moved, cfg), restore_best=True, event=ev)
        ev = ControlEvent(
            round=obs.round,
            kind="worse_streak",
            lever="lr",
            from_value=ladder[cur_idx],
            to_value=ladder[cur_idx],
            reason=f"restore_only:{block_reason}",
            verdict_state=verdict.state,
            confidence=verdict.confidence,
            effective_round=obs.round + 1,
            timestamp_utc=ts,
        )
        return base_state, Decision(levers=hyperparams_from_state(base_state, cfg), restore_best=True, event=ev)

    if verdict.actionable:
        candidates = _candidate_moves(verdict)
        block_reasons: List[str] = []
        for lever, direction in candidates:
            ok, why = _move_allowed(base_state, lever, direction, obs, new_streak, cfg)
            if ok:
                cur_idx = base_state.lever_index(lever)
                nxt_idx = cur_idx + direction
                ladder = cfg.ladder(lever)
                new_ld, new_lr, new_rh = _record_mutation_dir(base_state, lever, direction, obs.round, cfg)
                tr = Trial(
                    lever=lever,
                    from_idx=cur_idx,
                    to_idx=nxt_idx,
                    direction=direction,
                    decided_round=obs.round,
                    effective_round=obs.round + 1,
                    ref_test=ref_test,
                    sigma=frozen_sigma,
                    reason=f"{verdict.state}/{verdict.subtype}" if verdict.subtype else verdict.state,
                )
                moved = replace(
                    base_state.with_lever(lever, nxt_idx, cfg),
                    phase="trial",
                    trial=tr,
                    last_dir=new_ld,
                    last_reversal=new_lr,
                    rev_history=new_rh,
                    last_blocked_streak_key="",
                )
                ev = ControlEvent(
                    round=obs.round,
                    kind="apply",
                    lever=lever,
                    from_value=ladder[cur_idx],
                    to_value=ladder[nxt_idx],
                    reason=tr.reason,
                    verdict_state=verdict.state,
                    confidence=verdict.confidence,
                    effective_round=obs.round + 1,
                    timestamp_utc=ts,
                )
                return moved, Decision(levers=hyperparams_from_state(moved, cfg), restore_best=False, event=ev)
            block_reasons.append(f"{lever}:{why}")

        if candidates:
            streak_key = f"{verdict.state}:{obs.round - new_streak}"
            if streak_key != base_state.last_blocked_streak_key:
                ev = ControlEvent(
                    round=obs.round,
                    kind="blocked",
                    lever=candidates[0][0],
                    from_value=cfg.ladder(candidates[0][0])[base_state.lever_index(candidates[0][0])],
                    to_value=cfg.ladder(candidates[0][0])[base_state.lever_index(candidates[0][0])],
                    reason=",".join(block_reasons[:3]),
                    verdict_state=verdict.state,
                    confidence=verdict.confidence,
                    effective_round=obs.round + 1,
                    timestamp_utc=ts,
                )
                blocked_state = replace(base_state, last_blocked_streak_key=streak_key)
                return blocked_state, Decision(levers=hyperparams_from_state(blocked_state, cfg), restore_best=False, event=ev)

    return base_state, Decision(levers=hyperparams_from_state(base_state, cfg), restore_best=False, event=None)


# --- Envelope Persistence & Status Projection ---

def load_fit_envelope(metrics: Dict[str, Any], cfg_raw: Dict[str, Any], cfg: FitConfig) -> Dict[str, Any]:
    raw_fit = metrics.get("fit")
    if isinstance(raw_fit, dict) and raw_fit.get("schema") == SCHEMA_VERSION:
        obs_list = [o for o in (RoundObs.from_dict(x) for x in (raw_fit.get("observations") or [])) if o is not None]
        ctrl = ControllerState.from_dict(raw_fit.get("controller"), cfg)
        events = [e for e in (ControlEvent.from_dict(x) for x in (raw_fit.get("events") or [])) if e is not None]
        timeline = [t for t in (raw_fit.get("timeline") or []) if isinstance(t, dict)]
        return {
            "schema": SCHEMA_VERSION,
            "observations": obs_list[-48:],
            "controller": ctrl,
            "events": events[-50:],
            "timeline": timeline[-200:],
        }
    return {
        "schema": SCHEMA_VERSION,
        "observations": [],
        "controller": migrate_controller_state(metrics, cfg_raw, cfg),
        "events": [],
        "timeline": [],
    }


def step_fit_envelope(
    envelope: Dict[str, Any],
    obs: RoundObs,
    worse_streak_fired: bool,
    cfg: FitConfig,
    now_utc: Optional[str] = None,
) -> Tuple[Dict[str, Any], FitVerdict, Decision]:
    """Idempotent end-of-round entry point for continuous_trainer.py."""
    ctrl: ControllerState = envelope["controller"]
    obs_list: List[RoundObs] = list(envelope["observations"])
    events: List[ControlEvent] = list(envelope["events"])
    timeline: List[Dict[str, Any]] = list(envelope["timeline"])

    if obs.round <= ctrl.last_processed_round:
        verdict, _ = detect(obs_list, ctrl, cfg)
        return envelope, verdict, Decision(levers=hyperparams_from_state(ctrl, cfg), restore_best=False, event=None)

    obs_list.append(obs)
    obs_list = obs_list[-48:]
    verdict, new_gap_ref = detect(obs_list, ctrl, cfg)
    ctrl_with_ref = replace(ctrl, gap_ref=new_gap_ref)
    recent_valid_tests = [o.test_loss for o in obs_list if o.valid]
    new_ctrl, decision = controller_step(
        ctrl_with_ref,
        obs,
        verdict,
        recent_valid_tests,
        worse_streak_fired,
        cfg,
        now_utc=now_utc,
    )
    if decision.event is not None:
        events.append(decision.event)
        events = events[-50:]

    if not obs.is_baseline:
        timeline.append({
            "round": obs.round,
            "stepStart": obs.step_start,
            "stepEnd": obs.step_end,
            "state": verdict.state,
            "subtype": verdict.subtype,
            "confidence": verdict.confidence,
            "isPartial": verdict.is_partial,
            "explanation": verdict.explanation,
            "correctionLabel": decision.event.label() if decision.event is not None else None,
            "correctionKind": decision.event.kind if decision.event is not None else None,
        })
        timeline = timeline[-200:]

    new_env = {
        "schema": SCHEMA_VERSION,
        "observations": obs_list,
        "controller": new_ctrl,
        "events": events,
        "timeline": timeline,
    }
    return new_env, verdict, decision


def serialize_fit_envelope(envelope: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "schema": SCHEMA_VERSION,
        "observations": [o.to_dict() for o in envelope["observations"]],
        "controller": envelope["controller"].to_dict(),
        "events": [e.to_dict() for e in envelope["events"]],
        "timeline": list(envelope["timeline"]),
    }


def build_status_payload(
    envelope: Dict[str, Any],
    verdict: FitVerdict,
    cfg: FitConfig,
) -> Dict[str, Any]:
    """Build compact status JSON block mirrored to training-status.json for LocalAideMonitor."""
    ctrl: ControllerState = envelope["controller"]
    events: List[ControlEvent] = envelope["events"]
    levers = hyperparams_from_state(ctrl, cfg)
    trial_prog = None
    if ctrl.phase == "trial" and ctrl.trial is not None:
        trial_prog = f"{len(ctrl.trial.rounds_seen)}/{cfg.trial_rounds}"
    return {
        "round": verdict.round,
        "state": verdict.state,
        "subtype": verdict.subtype,
        "severity": verdict.severity(),
        "confidence": verdict.confidence,
        "nValid": verdict.n_valid,
        "warmupTarget": cfg.warmup,
        "isPartial": verdict.is_partial,
        "actionable": verdict.actionable,
        "explanation": verdict.explanation,
        "signals": verdict.signals.to_dict(),
        "controller": {
            "mode": cfg.mode,
            "phase": ctrl.phase,
            "trialProgress": trial_prog,
            "cooldownLeft": ctrl.cooldown_left,
            "levers": {
                "lr": levers["lr"],
                "wd": levers["wd"],
                "roundSteps": levers["round_steps"],
                "reuseFraction": levers["reuse"],
            },
            "lastEvent": events[-1].to_dict() if events else None,
        },
    }


def subsample_gold_rows(
    rows: List[Dict[str, Any]],
    reuse_fraction: float,
    round_num: int,
) -> List[Dict[str, Any]]:
    """Deterministically subsample repeated gold_distilled rows on a loaded chunk.

    Preserves all non-gold rows (HF streams + new local_inbox) untouched so a controller
    reuse adjustment takes effect immediately even on already-prefetched chunks.
    """
    frac = _clamp(float(reuse_fraction), 0.0, 1.0)
    if frac >= 0.999 or not rows:
        return list(rows)
    gold_indices = [i for i, r in enumerate(rows) if str(r.get("source", "")).strip() == "gold_distilled"]
    if not gold_indices:
        return list(rows)
    keep_n = 0 if frac <= 0.0 else max(1, int(round(len(gold_indices) * frac)))
    rng = random.Random(int(round_num) * 31337)
    kept_gold = set(rng.sample(gold_indices, min(keep_n, len(gold_indices))))
    return [r for i, r in enumerate(rows) if (i not in gold_indices) or (i in kept_gold)]
