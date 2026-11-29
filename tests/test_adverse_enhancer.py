"""Portable tests for luminance-gated LAB-CLAHE + gamma adverse-condition image enhancer."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.adverse_enhancer import AdaptiveAdverseEnhancer, AdverseEnhancementConfig


def test_enhancer_triggers_on_dark_frame_and_skips_bright_frame():
    enh = AdaptiveAdverseEnhancer(AdverseEnhancementConfig(enabled=True, low_light_luma_threshold=85.0))

    bright = np.full((240, 320, 3), 170, dtype=np.uint8)
    out_b, was_enh_b, luma_b = enh.process_frame(bright)
    assert was_enh_b is False
    assert luma_b > 150.0
    assert np.array_equal(out_b, bright)

    rng = np.random.default_rng(42)
    dark = rng.integers(15, 55, size=(240, 320, 3), dtype=np.uint8)
    out_d, was_enh_d, luma_d = enh.process_frame(dark)
    assert was_enh_d is True
    assert luma_d < 85.0
    assert out_d.shape == dark.shape and out_d.dtype == np.uint8
    assert float(out_d.mean()) > float(dark.mean())

    stats = enh.get_stats()
    assert stats["total_frames"] == 2
    assert stats["enhanced_frames"] == 1
    assert stats["enhancement_trigger_rate_pct"] == 50.0
