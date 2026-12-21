"""The documentation in ``docs/``: its examples run, and the API reference is complete."""

import importlib
import inspect
import re
import warnings
from pathlib import Path

import pytest

import mcrisk
from mcrisk import models, portfolios

DOCS = Path(__file__).parents[1] / "docs"
PAGES = sorted(DOCS.rglob("*.md"))
BLOCK = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)

PUBLIC = [
    (module.__name__, name)
    for module in (mcrisk, models, portfolios)
    for name in module.__all__
    if name not in ("__version__", "models", "portfolios")
]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.relative_to(DOCS).as_posix())
def test_examples_run(page):
    """The ``python`` blocks of a page run in order, sharing one namespace."""
    namespace = {"__name__": "__docs__"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # some examples show a warning on purpose
        for i, code in enumerate(BLOCK.findall(page.read_text(encoding="utf-8"))):
            exec(compile(code, f"{page.name}[block {i}]", "exec"), namespace)


@pytest.mark.parametrize(("module", "name"), PUBLIC)
def test_api_reference(module, name):
    """Every public name has an entry, listing all of its parameters."""
    text = "\n".join(p.read_text(encoding="utf-8") for p in (DOCS / "api").glob("*.md"))
    entry = re.search(rf"^## `{module}\.{name}`.*?(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    assert entry, f"no '## `{module}.{name}`' heading in docs/api"
    obj = getattr(importlib.import_module(module), name)
    if name in ("Model", "Portfolio", "TailRiskWarning"):  # not built by users
        return
    for parameter in inspect.signature(obj).parameters:
        assert f"| `{parameter}` |" in entry[0], f"{name}: parameter {parameter} missing"
