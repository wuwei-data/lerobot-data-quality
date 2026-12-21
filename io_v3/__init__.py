"""LeRobot v3 数据集写盘公共件（向量/索引列拼表、stats 计算、ffmpeg 编码）。

本层由原 ``tools/v3_writer.py`` 升格而来，是「数据构造 / 转换」域的中立库：
``tools.*``（合成采集包、演示集）与 ``adapters.*``（非 parquet 源转 v3）都依赖它，
从而避免 adapters 反向依赖 tools 工具层。主流程的清洗写盘在 ``pipeline.cleaner``，
不经过本模块。
"""

from __future__ import annotations

from .v3_writer import VEC_COLUMNS, VideoEncoder, compute_stats, frames_table

__all__ = ["VEC_COLUMNS", "VideoEncoder", "compute_stats", "frames_table"]