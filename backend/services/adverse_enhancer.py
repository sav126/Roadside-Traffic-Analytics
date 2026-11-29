"""
(O3) — Luminance-Gated Adaptive Adverse-Condition Image Enhancement.

Implements ADR-004:
  - Evaluates frame luminance (Y/L-channel mean & contrast std) cheaply (~0.2 ms/frame).
  - Applies fast LUT gamma brightening + LAB-space L-channel CLAHE ONLY when
    mean luminance < `low_light_luma_threshold` (dark/night scenes) or optionally
    when low-contrast haze is detected (`enable_haze_gate=True` and std < threshold).
  - Clear sunny/cloudy daytime frames pass through untouched (zero copy, zero contrast distortion).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import cv2
import numpy as np


@dataclass
class AdverseEnhancementConfig:
    enabled: bool = True
    low_light_luma_threshold: float = 85.0
    clahe_clip_limit: float = 2.2
    clahe_tile_grid: Tuple[int, int] = (8, 8)
    gamma_dark: float = 1.35
    enable_haze_gate: bool = False
    haze_std_threshold: float = 36.0
    haze_luma_max: float = 165.0


class AdaptiveAdverseEnhancer:
    """Luminance-gated LAB-CLAHE + gamma enhancer targeting night/low-light and hazy roadside frames."""

    def __init__(self, cfg: AdverseEnhancementConfig | None = None) -> None:
        self.cfg = cfg or AdverseEnhancementConfig()
        self._clahe = cv2.createCLAHE(
            clipLimit=float(self.cfg.clahe_clip_limit),
            tileGridSize=(int(self.cfg.clahe_tile_grid[0]), int(self.cfg.clahe_tile_grid[1])),
        )
        # Precompute 256-entry inverse-gamma brightening LUT: out = (in/255)^(1/gamma) * 255
        inv_gamma = 1.0 / max(0.25, float(self.cfg.gamma_dark))
        self._gamma_lut = np.array(
            [min(255, max(0, int(round(((i / 255.0) ** inv_gamma) * 255.0)))) for i in range(256)],
            dtype=np.uint8,
        )
        self.reset_stats()

    def reset_stats(self) -> None:
        self.total_frames = 0
        self.enhanced_frames = 0
        self.low_light_triggers = 0
        self.haze_triggers = 0
        self.total_time_ms = 0.0
        self.luma_sum = 0.0

    def process_frame(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, bool, float]:
        """
        Conditionally enhances a BGR uint8 frame.

        Returns:
            (output_bgr, was_enhanced, mean_luma)
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return frame_bgr, False, 0.0

        t0 = time.perf_counter()
        self.total_frames += 1

        if not self.cfg.enabled:
            self.total_time_ms += (time.perf_counter() - t0) * 1000.0
            return frame_bgr, False, 0.0

        # Fast luminance check on 4x strided subsample (~0.1 ms)
        sub = frame_bgr[::4, ::4]
        gray_sub = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        mean_luma = float(gray_sub.mean())
        self.luma_sum += mean_luma

        trigger_dark = mean_luma < float(self.cfg.low_light_luma_threshold)
        trigger_haze = False
        if not trigger_dark and self.cfg.enable_haze_gate and mean_luma < float(self.cfg.haze_luma_max):
            std_luma = float(gray_sub.std())
            trigger_haze = std_luma < float(self.cfg.haze_std_threshold)

        if not (trigger_dark or trigger_haze):
            self.total_time_ms += (time.perf_counter() - t0) * 1000.0
            return frame_bgr, False, mean_luma

        # Apply luminance-space enhancement (preserves chromatic hue & suppresses glare blow-out)
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        if trigger_dark:
            l_chan = cv2.LUT(l_chan, self._gamma_lut)
            self.low_light_triggers += 1
        else:
            self.haze_triggers += 1
        l_enh = self._clahe.apply(l_chan)
        merged = cv2.merge((l_enh, a_chan, b_chan))
        out_bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

        self.enhanced_frames += 1
        self.total_time_ms += (time.perf_counter() - t0) * 1000.0
        return out_bgr, True, mean_luma

    def get_stats(self) -> Dict[str, Any]:
        tf = max(1, self.total_frames)
        return {
            "enabled": bool(self.cfg.enabled),
            "low_light_luma_threshold": float(self.cfg.low_light_luma_threshold),
            "clahe_clip_limit": float(self.cfg.clahe_clip_limit),
            "gamma_dark": float(self.cfg.gamma_dark),
            "enable_haze_gate": bool(self.cfg.enable_haze_gate),
            "total_frames": self.total_frames,
            "enhanced_frames": self.enhanced_frames,
            "enhancement_trigger_rate_pct": round(100.0 * self.enhanced_frames / tf, 2),
            "low_light_triggers": self.low_light_triggers,
            "haze_triggers": self.haze_triggers,
            "mean_frame_luma": round(self.luma_sum / tf, 2),
            "mean_overhead_ms": round(self.total_time_ms / tf, 3),
        }
