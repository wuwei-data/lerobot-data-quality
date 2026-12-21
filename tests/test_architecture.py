"""架构约束回归测试：固化分层依赖方向，防止解耦成果回退。

解耦方案落地的四条契约（P0/P1）：

1. ``pipeline`` 不得 import ``verticals``——通用层不反依赖垂直域，物理核心走中立层 ``physics_core``。
2. ``adapters`` 不得 import ``tools``——适配器不依赖工具脚本层，共用的 v3 写盘件在 ``io_v3``。
3. ``verticals`` 不得 import ``pipeline``——垂直域保持零耦合。
4. ``main.py`` 只能走 ``pipeline`` 包门面（``from pipeline import ...``），不得穿透 ``pipeline.子模块``。
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _imported_modules(path: Path) -> list[tuple[str, int, tuple[str, ...]]]:
    """收集一个 .py 文件里的导入：``(模块名, 行号, from 导入的符号名)``。

    符号名只对 ``from X import a, b`` 有意义；``import X.Y`` 记空元组。
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    mods: list[tuple[str, int, tuple[str, ...]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module:
                mods.append((node.module, node.lineno, tuple(a.name for a in node.names)))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                mods.append((alias.name, node.lineno, ()))
    return mods


def _pipeline_submodules() -> set[str]:
    """pipeline 包下真实存在的子模块名（.py 文件与子包），用于识别穿透导入。"""
    pkg = ROOT / "pipeline"
    names = {p.stem for p in pkg.glob("*.py") if p.stem != "__init__"}
    names |= {
        p.name for p in pkg.iterdir()
        if p.is_dir() and p.name != "__pycache__" and (p / "__init__.py").exists()
    }
    return names


def _py_files(pkg: str) -> list[Path]:
    return sorted((ROOT / pkg).rglob("*.py"))


def _assert_no_package_import(files: list[Path], forbidden: str, who: str) -> None:
    bad = []
    for f in files:
        for mod, line, _names in _imported_modules(f):
            if mod == forbidden or mod.startswith(forbidden + "."):
                bad.append(f"{f.relative_to(ROOT)}:{line} imports {mod}")
    assert not bad, f"{who} 违规依赖 {forbidden}：\n" + "\n".join(bad)


def test_pipeline_does_not_import_verticals():
    _assert_no_package_import(_py_files("pipeline"), "verticals", "pipeline")


def test_adapters_does_not_import_tools():
    _assert_no_package_import(_py_files("adapters"), "tools", "adapters")


def test_verticals_does_not_import_pipeline():
    _assert_no_package_import(_py_files("verticals"), "pipeline", "verticals")


def _facade_violations(path: Path) -> list[str]:
    """返回该文件里「绕过门面取子模块」的违规项（空列表表示合规）。"""
    import pipeline

    public = set(pipeline.__all__)
    submodules = _pipeline_submodules()
    bad = []
    for mod, line, names in _imported_modules(path):
        if mod.startswith("pipeline."):
            bad.append(f"{path.name}:{line} imports {mod}")
        elif mod == "pipeline":
            for name in names:
                if name in submodules and name not in public:
                    bad.append(f"{path.name}:{line} 取用了未在门面声明的子模块 {name}")
    return bad


def test_main_uses_pipeline_facade_only():
    """main.py 只能取门面声明过的符号。

    ``from pipeline import 子模块`` 与 ``from pipeline.子模块 import x`` 一样属于穿透，
    除非该子模块被 ``pipeline.__all__`` 显式列为公共接口。只拦后一种写法会漏掉前者。
    """
    bad = _facade_violations(ROOT / "main.py")
    assert not bad, "main.py 穿透了 pipeline 子模块（应走包门面）：\n" + "\n".join(bad)


def test_facade_guard_detects_bypass(tmp_path):
    """反向用例：契约本身必须能抓到违规，否则它只是一句注释。"""
    sample = tmp_path / "sample.py"
    sample.write_text("from pipeline import shard\nfrom pipeline.loader import load_dataset\n",
                      encoding="utf-8")
    bad = _facade_violations(sample)
    assert len(bad) == 2, f"应同时抓到两种穿透写法，实际: {bad}"