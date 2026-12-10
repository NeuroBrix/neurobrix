"""Card-less tests for `triton/replay.py` device-RNG capture gate (Chantier F2b)."""
from __future__ import annotations

from types import SimpleNamespace


def test_replay_nondet_respects_is_rng_graph_capturable(monkeypatch):
    import nbxtensor
    from neurobrix.triton import replay

    seq = SimpleNamespace(
        _ops=[SimpleNamespace(op_type="aten::randn")],
        _arena=[],
        _input_slots=set(),
        _output_slots=set(),
        _invariant_inputs=None,
        _replay_has_nondet=None,
        _op_uid_interceptors={},
        _op_interceptors={},
        _num_weights=0,
        _num_inputs=0,
    )
    monkeypatch.setattr(nbxtensor, "is_rng_graph_capturable", lambda: False, raising=False)
    sig_false = replay.signature(seq)
    assert sig_false is None
    assert seq._replay_has_nondet is True

    seq._replay_has_nondet = None
    monkeypatch.setattr(nbxtensor, "is_rng_graph_capturable", lambda: True, raising=False)
    sig_true = replay.signature(seq)
    assert sig_true is not None
    assert seq._replay_has_nondet is False
