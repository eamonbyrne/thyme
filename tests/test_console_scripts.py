from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
THYME_SRC = ROOT / "pipelines" / "thyme" / "src"
G2P_SRC = ROOT / "pipelines" / "genome2proteome" / "src"

for path in (THYME_SRC, G2P_SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

if "hnswlib" not in sys.modules:
    sys.modules["hnswlib"] = types.SimpleNamespace(Index=object)
if "plotly" not in sys.modules:
    plotly_module = types.ModuleType("plotly")
    graph_objects_module = types.ModuleType("plotly.graph_objects")
    plotly_module.graph_objects = graph_objects_module
    sys.modules["plotly"] = plotly_module
    sys.modules["plotly.graph_objects"] = graph_objects_module


def test_console_script_targets_are_importable_package_modules():
    scripts: dict[str, str] = {}
    in_scripts = False
    for raw_line in (ROOT / "pyproject.toml").read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line == "[project.scripts]":
            in_scripts = True
            continue
        if in_scripts and line.startswith("["):
            break
        if in_scripts and line:
            name, target = line.split("=", 1)
            scripts[name.strip()] = target.strip().strip('"')

    assert scripts == {
        "thyme": "thyme.cli:main",
        "thyme-batch": "thyme.batch.cli:main",
        "genome2proteome": "genome2proteome.cli:main",
    }

    for target in scripts.values():
        module_name, function_name = target.split(":", 1)
        module = importlib.import_module(module_name)
        assert callable(getattr(module, function_name))
