"""
Configurable Threshold-Based Congestion Classification Service.

Strictly distinguishes rule-based threshold classification (`Low`, `Moderate`, `High`)
from a trained probabilistic classifier:
  - `is_trained_classifier` is ALWAYS `False`
  - `probability_score` is ALWAYS `None` (no invented confidence/probability numbers)
  - `physical_speed_used` is ALWAYS `False` (no uncalibrated speed claims)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "congestion_thresholds.yaml"

LEVEL_ORDER = {"Low": 0, "Moderate": 1, "High": 2}
ORDER_TO_LEVEL = {0: "Low", 1: "Moderate", 2: "High"}


class CongestionConfigError(ValueError):
    """Raised when congestion threshold configuration is invalid or inconsistent."""


@dataclass
class CongestionThresholds:
    moderate_volume_per_min: float = 25.0
    high_volume_per_min: float = 55.0
    moderate_active_vehicles: float = 6.0
    high_active_vehicles: float = 14.0
    moderate_bbox_occupancy: float = 0.08
    high_bbox_occupancy: float = 0.20
    aggregation_rule: str = "any"  # "any" | "majority"

    def validate(self) -> None:
        pairs = [
            ("volume_per_min", self.moderate_volume_per_min, self.high_volume_per_min),
            ("mean_active_vehicles", self.moderate_active_vehicles, self.high_active_vehicles),
            ("mean_bbox_occupancy", self.moderate_bbox_occupancy, self.high_bbox_occupancy),
        ]
        for name, mod_v, high_v in pairs:
            if not (math.isfinite(mod_v) and math.isfinite(high_v)):
                raise CongestionConfigError(f"Threshold '{name}' must be finite numbers.")
            if mod_v < 0 or high_v <= 0:
                raise CongestionConfigError(f"Threshold '{name}' must be non-negative with high > 0.")
            if mod_v >= high_v:
                raise CongestionConfigError(
                    f"Threshold '{name}' invalid: moderate ({mod_v}) must be strictly less than high ({high_v})."
                )
        if self.high_bbox_occupancy > 1.0:
            raise CongestionConfigError("mean_bbox_occupancy high threshold must be <= 1.0.")
        if self.aggregation_rule not in ("any", "majority"):
            raise CongestionConfigError(f"Unsupported aggregation_rule '{self.aggregation_rule}'. Use 'any' or 'majority'.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "aggregation_rule": self.aggregation_rule,
            "volume_per_min": {"moderate": self.moderate_volume_per_min, "high": self.high_volume_per_min},
            "mean_active_vehicles": {"moderate": self.moderate_active_vehicles, "high": self.high_active_vehicles},
            "mean_bbox_occupancy": {"moderate": self.moderate_bbox_occupancy, "high": self.high_bbox_occupancy},
        }


def load_congestion_thresholds(config_path: Optional[str | Path] = None) -> CongestionThresholds:
    p = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not p.exists():
        raise CongestionConfigError(f"Congestion threshold config not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "thresholds" not in raw:
        raise CongestionConfigError(f"Invalid congestion config schema in {p}")
    th = raw["thresholds"]
    try:
        cfg = CongestionThresholds(
            moderate_volume_per_min=float(th["volume_per_min"]["moderate"]),
            high_volume_per_min=float(th["volume_per_min"]["high"]),
            moderate_active_vehicles=float(th["mean_active_vehicles"]["moderate"]),
            high_active_vehicles=float(th["mean_active_vehicles"]["high"]),
            moderate_bbox_occupancy=float(th["mean_bbox_occupancy"]["moderate"]),
            high_bbox_occupancy=float(th["mean_bbox_occupancy"]["high"]),
            aggregation_rule=str(raw.get("aggregation_rule", "any")),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise CongestionConfigError(f"Malformed congestion threshold values in {p}: {exc}") from exc
    cfg.validate()
    return cfg


class CongestionEstimator:
    """Deterministic, configurable threshold-based congestion classifier."""

    def __init__(self, thresholds: Optional[CongestionThresholds] = None) -> None:
        self.thresholds = thresholds if thresholds is not None else load_congestion_thresholds()
        self.thresholds.validate()

    def _grade_metric(self, value: Optional[float], moderate_t: float, high_t: float) -> Optional[int]:
        if value is None:
            return None
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"Congestion feature value must be finite and >= 0, got {value}")
        if value >= high_t:
            return 2
        if value >= moderate_t:
            return 1
        return 0

    def classify(
        self,
        volume_per_min: Optional[float] = None,
        mean_active_vehicles: Optional[float] = None,
        mean_bbox_occupancy: Optional[float] = None,
    ) -> Dict[str, Any]:
        grades: Dict[str, int] = {}
        g_vol = self._grade_metric(volume_per_min, self.thresholds.moderate_volume_per_min, self.thresholds.high_volume_per_min)
        g_act = self._grade_metric(mean_active_vehicles, self.thresholds.moderate_active_vehicles, self.thresholds.high_active_vehicles)
        g_occ = self._grade_metric(mean_bbox_occupancy, self.thresholds.moderate_bbox_occupancy, self.thresholds.high_bbox_occupancy)

        if g_vol is not None:
            grades["volume_per_min"] = g_vol
        if g_act is not None:
            grades["mean_active_vehicles"] = g_act
        if g_occ is not None:
            grades["mean_bbox_occupancy"] = g_occ

        if not grades:
            raise ValueError("At least one measurable feature must be supplied for congestion estimation.")

        vals = list(grades.values())
        if self.thresholds.aggregation_rule == "majority":
            sorted_v = sorted(vals)
            final_ord = sorted_v[len(sorted_v) // 2]
        else:
            final_ord = max(vals)

        level = ORDER_TO_LEVEL[final_ord]
        triggered = [k for k, v in grades.items() if v == final_ord and v > 0]

        return {
            "level": level,
            "method": "configurable_threshold_rule",
            "is_trained_classifier": False,
            "probability_score": None,
            "physical_speed_used": False,
            "indicator_levels": {k: ORDER_TO_LEVEL[v] for k, v in grades.items()},
            "triggered_indicators": triggered,
            "measured_inputs": {
                "volume_per_min": round(float(volume_per_min), 2) if volume_per_min is not None else None,
                "mean_active_vehicles": round(float(mean_active_vehicles), 3) if mean_active_vehicles is not None else None,
                "mean_bbox_occupancy": round(float(mean_bbox_occupancy), 4) if mean_bbox_occupancy is not None else None,
            },
        }

    def classify_observed_intervals(self, intervals: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Classifies each observed interval and summarizes current congestion from the latest observed window."""
        if not intervals:
            return {
                "current_congestion": None,
                "per_interval": [],
                "level_distribution": {"Low": 0, "Moderate": 0, "High": 0},
                "method": "configurable_threshold_rule",
                "is_trained_classifier": False,
                "thresholds_used": self.thresholds.to_dict(),
            }

        per_iv = []
        dist = {"Low": 0, "Moderate": 0, "High": 0}
        for iv in intervals:
            res = self.classify(
                volume_per_min=float(iv.get("volume_per_min", 0.0)),
                mean_active_vehicles=float(iv.get("mean_active_vehicles", 0.0)),
                mean_bbox_occupancy=float(iv.get("mean_bbox_occupancy", 0.0)),
            )
            dist[res["level"]] += 1
            per_iv.append({
                "interval_idx": iv.get("interval_idx"),
                "start_sec": iv.get("start_sec"),
                "end_sec": iv.get("end_sec"),
                "level": res["level"],
                "triggered_indicators": res["triggered_indicators"],
            })

        # Current congestion reflects the latest observed trailing window (up to last 3 intervals)
        tail = intervals[-min(3, len(intervals)) :]
        avg_vol = sum(float(x.get("volume_per_min", 0.0)) for x in tail) / len(tail)
        avg_act = sum(float(x.get("mean_active_vehicles", 0.0)) for x in tail) / len(tail)
        avg_occ = sum(float(x.get("mean_bbox_occupancy", 0.0)) for x in tail) / len(tail)
        current = self.classify(
            volume_per_min=avg_vol,
            mean_active_vehicles=avg_act,
            mean_bbox_occupancy=avg_occ,
        )

        return {
            "current_congestion": current,
            "per_interval": per_iv,
            "level_distribution": dist,
            "method": "configurable_threshold_rule",
            "is_trained_classifier": False,
            "thresholds_used": self.thresholds.to_dict(),
        }

    def classify_forecast_horizon(self, predicted_steps: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Classifies each forecasted step using predicted volume_per_min & predicted mean_active_vehicles
        (occupancy is not predicted by VideoTrafficLSTM and is honestly omitted as None).
        """
        if not predicted_steps:
            return {
                "predicted_congestion": None,
                "per_step": [],
                "method": "configurable_threshold_rule",
                "is_trained_classifier": False,
            }

        per_step = []
        worst_ord = -1
        worst_res = None
        for step in predicted_steps:
            res = self.classify(
                volume_per_min=float(step["predicted_volume_per_min"]),
                mean_active_vehicles=float(step["predicted_active_vehicles"]),
                mean_bbox_occupancy=None,
            )
            per_step.append({
                "step": step["step"],
                "horizon_sec": step["horizon_sec"],
                "level": res["level"],
                "triggered_indicators": res["triggered_indicators"],
            })
            if LEVEL_ORDER[res["level"]] > worst_ord:
                worst_ord = LEVEL_ORDER[res["level"]]
                worst_res = res

        return {
            "predicted_congestion": worst_res,
            "per_step": per_step,
            "horizon_summary_rule": "worst_case_across_forecast_horizon",
            "method": "configurable_threshold_rule",
            "is_trained_classifier": False,
            "thresholds_used": self.thresholds.to_dict(),
        }
