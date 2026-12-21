"""Each engine branch WRITES its measured records under its own branch's part of the engine store (A.3, #3657).

The read side is proven elsewhere (each Prism twin reads its own branch's routing curve). This file proves the write
side: an expert store of the PyTorch branch records its routing trace as "pytorch", the Triton one as "triton"; a
measured precision record is written under the branch of the engine that MEASURED it (`write_measured(engine=...)`),
never under the side the process happens to report. (`neurobrix calibrate` keys its store by `side_of(engine)` too;
its engine is chosen by `engine_choice.choose_engine`, which calls `branch_door.choose(mode)` with that same mode, so
the process side and the engine's side cannot differ there.)

What this test would do if the code were wrong: a twin writing its trace under the other branch, which the other
Prism twin would then read (red), a record written under the process side instead of the measuring engine's (red)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from neurobrix import branch_door
from neurobrix.core.dtype import calibration as cal
from neurobrix.core.runtime import routing_reuse as rr


class _Executor:
    @staticmethod
    def _registry_model_name():
        return "ModelM"


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_an_expert_store_records_its_routing_under_its_own_branch(branch, monkeypatch):
    if branch == "pytorch":
        pytest.importorskip("torch", reason="the PyTorch branch needs torch installed", exc_type=ModuleNotFoundError)
        from neurobrix.pytorch.strategies import expert_store as es
    else:
        from neurobrix.triton.strategies import expert_store as es
    monkeypatch.setattr(rr, "load", lambda model, component, branch=None: None)
    store = SimpleNamespace(trace=None)
    es._attach_routing_record("model", _Executor(), store, {"l0": ([0, 1, 2],)}, top_k=2)
    assert store.trace is not None and store.trace.branch == branch


@pytest.mark.parametrize("engine, other_side", [("compiled", "triton"), ("triton", "pytorch")])
def test_a_measured_record_is_written_under_the_measuring_engine_s_branch(engine, other_side, tmp_path, monkeypatch):
    written = []
    record = SimpleNamespace(observed_nothing=lambda: False, max_abs={"op": 1.0}, passes=1,
                             save=lambda path: written.append(path))
    monkeypatch.setattr(cal, "STORE_ROOT", tmp_path / "store")
    monkeypatch.setattr(cal, "record_of", lambda *a, **k: record)
    monkeypatch.setattr(branch_door, "side", lambda: other_side)          # the process reports the OTHER side
    import neurobrix.core.runtime.precision_contract as pc
    monkeypatch.setattr(pc, "registry_model_name", lambda container: "ModelM")
    census = SimpleNamespace(stimulus={}, decode_steps=0, settled=False)
    cal.write_measured("/x/ModelM", "model", census, engine=engine)
    assert written == [cal.store_path("ModelM", "model", branch_door.side_of(engine))]
    assert branch_door.side_of(engine) in written[0].parts
