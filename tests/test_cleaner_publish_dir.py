# -*- coding: utf-8 -*-
"""published 目录的原子发布语义：失败必须退回完整旧产物，不能留半截。

这条路径是「清洗写盘」的最后一步，出错时最容易被忽略：Windows 不允许
os.replace 覆盖非空目录，所以用「旧目录改名为 .prev-* → 新目录改名到位 →
删旧」三步交换，任何一步失败都要能退回。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pipeline.cleaner.util import publish_dir, staging_dir


def _mk(root: Path, marker: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "marker.txt").write_text(marker, encoding="utf-8")
    return root


def test_staging_dir_is_sibling_and_not_dot_prefixed(tmp_path: Path):
    final = tmp_path / "dataset"
    stage = staging_dir(final)
    assert stage.parent == final.parent
    assert stage.name.startswith("dataset.tmp-")
    assert not stage.name.startswith(".")


def test_publish_dir_moves_stage_into_place(tmp_path: Path):
    stage = _mk(tmp_path / "stage", "new")
    dest = tmp_path / "dataset"

    publish_dir(stage, dest)

    assert (dest / "marker.txt").read_text(encoding="utf-8") == "new"
    assert not stage.exists()


def test_publish_dir_replaces_existing(tmp_path: Path):
    stage = _mk(tmp_path / "stage", "new")
    dest = _mk(tmp_path / "dataset", "old")

    publish_dir(stage, dest)

    assert (dest / "marker.txt").read_text(encoding="utf-8") == "new"
    assert not list(tmp_path.glob("dataset.prev-*"))   # 旧产物已清理


def test_publish_dir_rolls_back_when_final_rename_fails(tmp_path: Path, monkeypatch):
    stage = _mk(tmp_path / "stage", "new")
    dest = _mk(tmp_path / "dataset", "old")
    real_rename = Path.rename

    def flaky(self: Path, target: Path) -> Path:
        if self == stage and Path(target) == dest:
            raise OSError("simulated disk error")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", flaky)

    with pytest.raises(OSError):
        publish_dir(stage, dest)

    # 最终路径上必须是完整的旧产物，而不是空目录或半截新产物
    assert (dest / "marker.txt").read_text(encoding="utf-8") == "old"
    assert not list(tmp_path.glob("dataset.prev-*"))
