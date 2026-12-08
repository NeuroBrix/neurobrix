"""A fact finding is a recomputation of the library's fact, not an equal name (ruling 07/12).

The fact rule matched NAMES: an engine function whose underscore-stripped name is a public function of a library fact
module was a finding, whatever it computed. Four engine functions were findings that way and compute nothing the
library computes: `run_timings.compute(t_open, t_begin, ...)` (a run's timings, beside the library's dtype policy
`compute()`), `prism/structure.has_native_bf16(self)` (a plan's own reading), `flow/audio._get_compute_dtype(self)`
(a plan string) and `sequence.set_activations_fp16_safe(self, safe)` (an instance flag). The ruling: a fact finding
needs the same name AND the same meaning, i.e. the engine body normalised equal to the library body (parameters and
locals renamed, no size floor: a one-line fact recomputed identically is still a recomputation), OR the pair declared
equivalent in `engine_slim_scan.DECLARED_FACT_EQUIVALENTS` (a recomputation written differently). An equal name with a
different body is a name collision, no finding.

Proven on a library and an engine written here. What would this file do if the rule were wrong? Names alone again: the
four collisions are fact findings (RED). The body compared with the duplicate floor: the one-line recomputation is no
longer found (RED). The declared table ignored: the declared pair is no longer found (RED)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("engine_slim_scan", REPO / "tools" / "engine_slim_scan.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

_POLICY = '''\
_STATE = {"dtype": "float16", "fp16_safe": False}


def compute():
    """The compute dtype the policy holds."""
    return _STATE["dtype"]


def has_native_bf16():
    return _STATE["dtype"] == "bfloat16" or bool(_STATE.get("bf16"))


def get_compute_dtype():
    return _STATE["dtype"]


def set_activations_fp16_safe(safe):
    _STATE["fp16_safe"] = bool(safe)


def rows_of(shape, width):
    total = 1
    for d in shape:
        total *= d
    if width <= 0:
        raise ValueError(width)
    return total // width, total % width


def tiny(n):
    return n + 1


def scaled(n, k):
    return n * k
'''

_COLLISIONS = {
    "src/neurobrix/core/runtime/run_timings.py": (
        "def compute(t_open, t_begin, t_end, steps):\n"
        "    ready = t_begin - t_open\n    run = t_end - t_begin\n"
        "    return {'ready_s': ready, 'run_s': run, 'step_s': run / max(steps, 1)}\n"),
    "src/neurobrix/pytorch/prism/structure.py": (
        "import nbxtensor\n\n\nclass Structure:\n"
        "    def has_native_bf16(self):\n        return 'bf16' in self.profile.get('dtypes', ())\n"),
    "src/neurobrix/triton/flow/audio.py": (
        "class AudioFlow:\n"
        "    def _get_compute_dtype(self):\n        return self.plan['compute_dtype'] or 'float32'\n"),
    "src/neurobrix/triton/sequence.py": (
        "class Sequence:\n"
        "    def set_activations_fp16_safe(self, safe):\n        self._fp16_safe = safe\n        self._dirty = True\n"),
}


def _write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def _facts(tmp_path: Path) -> set:
    lib, repo = tmp_path / "lib" / "nbxtensor", tmp_path / "repo"
    _write(lib, "__init__.py", "__version__ = '0'\n")
    _write(lib, "dtype/__init__.py", "")
    _write(lib, "dtype/policy.py", _POLICY)
    for rel, text in _COLLISIONS.items():
        _write(repo, rel, text)
    # a real recomputation: the library's body, its parameters and locals renamed
    _write(repo, "src/neurobrix/core/plan/rows.py",
           "def rows_of(dims, w):\n    acc = 1\n    for x in dims:\n        acc *= x\n"
           "    if w <= 0:\n        raise ValueError(w)\n    return acc // w, acc % w\n")
    # a one-line recomputation, below the duplicate floor
    _write(repo, "src/neurobrix/core/plan/tiny.py", "def _tiny(m):\n    return m + 1\n")
    # a recomputation written differently, declared
    _write(repo, "src/neurobrix/core/plan/scaled.py", "def scaled(a, b):\n    return b * a if b else 0\n")
    return {(p, s) for k, p, s, _ in S.scan(repo, lib) if k == "fact"}


def test_an_equal_name_with_another_body_is_a_collision(tmp_path):
    facts = _facts(tmp_path)
    for rel, sym in (("src/neurobrix/core/runtime/run_timings.py", "compute"),
                     ("src/neurobrix/pytorch/prism/structure.py", "has_native_bf16"),
                     ("src/neurobrix/triton/flow/audio.py", "_get_compute_dtype"),
                     ("src/neurobrix/triton/sequence.py", "set_activations_fp16_safe")):
        assert (rel, sym) not in facts, f"{rel} {sym}: an equal name with another body was read as the fact"


def test_an_identical_body_under_the_facts_name_is_a_fact(tmp_path):
    assert ("src/neurobrix/core/plan/rows.py", "rows_of") in _facts(tmp_path)


def test_a_one_line_recomputation_is_a_fact_without_a_size_floor(tmp_path):
    assert ("src/neurobrix/core/plan/tiny.py", "_tiny") in _facts(tmp_path)


def test_a_declared_equivalence_is_a_fact_whatever_its_body(tmp_path, monkeypatch):
    assert ("src/neurobrix/core/plan/scaled.py", "scaled") not in _facts(tmp_path / "undeclared")
    monkeypatch.setattr(S, "DECLARED_FACT_EQUIVALENTS",
                        {("src/neurobrix/core/plan/scaled.py", "scaled"): "nbxtensor.dtype.policy.scaled"},
                        raising=False)
    assert ("src/neurobrix/core/plan/scaled.py", "scaled") in _facts(tmp_path / "declared")
