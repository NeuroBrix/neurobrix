"""`tools/bucket_loss.py` could sweep a matmul, a batched GEMM and a convolution, never a row reduction: the sum that
combines a MoE layer's experts made 1 020 keys of one model in the Volta census, every one choosing the same setting
(certification r5, 2026-12-21, card 3702). Before a row reduction's batch takes a saturating top class, that class
must be MEASURED on each memory class, not assumed: the tool now sweeps `sum` over its rows (`--kernel sum --dim
batch --fixed feat=8`) and evaluates a ladder `sat:<N>` - the profile's ladder up to N, then one class.

The tool also found its kernels by the end of their old module path, which no longer exists since the library files
its autotuners by declared name (2026-12-08): every sweep stopped at that lookup. It now asks for the declared name.

What this test would do if the code were wrong: a `sat:` ladder that kept the profile's classes above N, or folded
sizes at or under N into the top class, fails the first case; a ladder name the tool does not know must stop the run
by name, not evaluate nothing.

No card: the ladders are read with no profile bound, where the profile's ladder answers a size exactly.
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[3]


def _tool():
    spec = importlib.util.spec_from_file_location("bucket_loss_under_test", REPO / "tools" / "bucket_loss.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_saturating_ladder_keeps_the_profile_up_to_its_bound_then_one_class():
    tool = _tool()
    sat = tool.ladder_named("sat:4194304")
    for v in (1, 64, 4194304):
        assert sat(v) == tool.ladder_profile(v), v
    tops = {sat(v) for v in (4194305, 100139008, 536870912)}
    assert len(tops) == 1 and next(iter(tops)) > 536870912, tops


def test_the_known_ladders_are_still_served_by_name():
    tool = _tool()
    assert tool.ladder_named("L16") is tool.LADDERS["L16"]


def test_an_unknown_ladder_stops_the_evaluation_by_name():
    tool = _tool()
    with pytest.raises(SystemExit, match="nor sat"):
        tool.ladder_named("quarter")


@pytest.mark.parametrize("name", ["matmul", "baddbmm", "conv2d.forward", "sum.forward"])
def test_every_kernel_the_tool_sweeps_is_found_under_its_declared_name(name):
    # the tool looked tuners up by the end of their old module path (".matmul_kernel"); since the library files them
    # by declared name (2026-12-08) that lookup ended every sweep in a bare StopIteration
    tuner = _tool()._tuner(name)
    from nbxtensor import tuning
    assert tuner is tuning.autotuners()[name] and len(tuner.configs) >= 1


def test_a_kernel_name_the_library_does_not_declare_stops_by_name():
    with pytest.raises(SystemExit, match="no autotuner declared"):
        _tool()._tuner(".matmul_kernel")


class _Tuner:
    """A tuner whose launch benches (`benched`) or finds its configuration already stored (None)."""

    def __init__(self, benched):
        self.cache, self.configs_timings, self.benched = {"old": "old"}, {"another size's": 1.0}, benched

    def run(self, *args, **kwargs):
        assert not self.cache, "the size was launched with a winner still held"
        self.cache["key"] = "winner"
        if self.benched:
            self.configs_timings = self.benched


def _swept(monkeypatch, tuner):
    from nbxtensor.ops import autotune_cache
    tool = _tool()
    monkeypatch.setattr(autotune_cache, "key_of", lambda at, args, kwargs: "key")
    monkeypatch.setattr(autotune_cache, "qual_of", lambda at: "sum.forward")
    monkeypatch.setattr(tool, "_key_text", str)
    monkeypatch.setattr(tool, "_cfg_repr", str)
    run = tuner.run
    try:
        return tool._swept(tuner, lambda: tuner.run())
    finally:
        assert tuner.run == run, "the tuner's launch was left replaced"


def test_a_sweep_writes_the_times_it_benched(monkeypatch):
    assert _swept(monkeypatch, _Tuner({"a": 2.0, "b": [3.0], "c": None})) == {
        "key": "key", "best": "winner", "timings_ms": {"a": 2.0, "b": 3.0}}


def test_a_size_served_by_a_stored_winner_is_refused_and_never_given_another_size_s_times(monkeypatch):
    with pytest.raises(SystemExit, match="sum.forward at key: nothing was benched.*NEUROBRIX_REPLAY_CACHE"):
        _swept(monkeypatch, _Tuner(None))
