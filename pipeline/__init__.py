"""LeRobot v3 数据质量校验与清洗 Pipeline。

对外门面：暴露各阶段核心函数与编排所需符号，便于 notebook / 其他脚本单独复用某阶段，
也让 main.py 只依赖 ``pipeline`` 包接口、不再穿透内部子模块（``pipeline.xxx``）。
各子模块仍可直接 ``from pipeline import cleaner`` 取用。
"""

from __future__ import annotations

from .config import cfg_get, load_config
from .loader import DatasetFormatError, load_dataset
from .manifest import (
    MANIFEST_FILENAME,
    QualityManifest,
    cleaning_signature,
    config_digest,
)
from .validator import validate_dataset
from .validator.physics import write_metrics_csv

__version__ = "1.1.0"

__all__ = [
    # 子模块（from pipeline import cleaner 等）；main.py 取用的必须在此声明
    "loader", "validator", "config", "policy", "reporter", "cleaner",
    "visualizer", "pointcloud", "baseline", "lineage", "supply",
    # 门面符号（编排入口统一从此取，避免 main.py 穿透子模块）
    "cfg_get", "load_config", "DatasetFormatError", "load_dataset",
    "MANIFEST_FILENAME", "QualityManifest", "cleaning_signature", "config_digest",
    "validate_dataset", "write_metrics_csv",
]
