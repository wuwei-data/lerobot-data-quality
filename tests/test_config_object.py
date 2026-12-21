"""QualityConfig 只读视图测试（P1-2 渐进对象化）。"""

from __future__ import annotations

from pipeline.config import QualityConfig


def test_from_merged_get_and_section():
    merged = {"version": "1.1", "thresholds": {"min_frames": 10}}
    cfg = QualityConfig.from_merged(merged)
    assert cfg.get("version") == "1.1"
    assert cfg.get("thresholds.min_frames") == 10
    assert cfg.get("missing.key", 7) == 7
    assert cfg.section("thresholds") == {"min_frames": 10}
    assert cfg.section("missing") == {}


def test_view_holds_deep_copy():
    merged = {"thresholds": {"min_frames": 10}}
    cfg = QualityConfig.from_merged(merged)
    merged["thresholds"]["min_frames"] = 999
    assert cfg.raw["thresholds"]["min_frames"] == 10