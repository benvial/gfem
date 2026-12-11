"""The conda recipe's run requirements repeat pyproject's core dependencies."""

import re
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _normalise(spec):
    """(name, set of bound clauses) of a requirement string, PEP 508 or conda."""
    match = re.match(r"\s*([A-Za-z0-9_.-]+)\s*(.*)", spec)
    name = match.group(1).lower().replace("_", "-")
    clauses = {
        c.strip().replace(" ", "") for c in match.group(2).split(",") if c.strip()
    }
    return name, clauses


def test_run_requirements_match_pyproject():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    expected = dict(map(_normalise, pyproject["project"]["dependencies"]))
    recipe = yaml.safe_load((ROOT / "conda" / "recipe.yaml").read_text())
    run = dict(map(_normalise, recipe["requirements"]["run"]))
    # the interpreter floor is python_min, which must equal requires-python
    python_floor = run.pop("python")
    assert python_floor == {">=${{python_min}}"}
    assert (
        f">={recipe['context']['python_min']}"
        == pyproject["project"]["requires-python"]
    )
    assert run == expected
