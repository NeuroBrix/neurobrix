"""RED_LINES A.3: each Prism twin reads the routing reuse curve its OWN branch measured, never the branch the process
happens to run (`branch_door.side()`): a PrismSolver of the PyTorch twin called on a host whose side is Triton reads
the PyTorch record, and the reverse. The twin names its branch to `core/runtime/routing_reuse.load`. No card."""
import json

import pytest

import neurobrix.core.dtype.calibration as calibration
import neurobrix.core.runtime.precision_contract as pc
from neurobrix import branch_door


def _twin(branch):
    if branch == "pytorch":
        pytest.importorskip("torch")          # the PyTorch twin's package imports torch
        import neurobrix.pytorch.prism.expert_topology as ET
    else:
        import neurobrix.triton.prism.expert_topology as ET
    return ET


def _other(branch):
    return "triton" if branch == "pytorch" else "pytorch"


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_twin_reads_its_own_branch_record_whatever_side_the_process_runs(monkeypatch, tmp_path, branch):
    ET = _twin(branch)
    monkeypatch.setattr(calibration, "STORE_ROOT", tmp_path)
    monkeypatch.setattr(pc, "registry_model_name", lambda cache_path: "SomeMoE")
    monkeypatch.setattr(branch_door, "side", lambda: _other(branch))     # the process runs the OTHER branch
    art = tmp_path / "artifact"
    (art / "components" / "model").mkdir(parents=True)
    other = tmp_path / "SomeMoE" / _other(branch)
    other.mkdir(parents=True)
    (other / "model.routing_reuse.json").write_text(json.dumps({"curve": {"8": 0.5}}))
    assert ET.routing_reuse(art, "model") is None          # only the other branch measured: nothing for this twin
    own = tmp_path / "SomeMoE" / branch
    own.mkdir()
    (own / "model.routing_reuse.json").write_text(json.dumps({"curve": {"8": 0.3, "64": 0.93}}))
    assert ET.routing_reuse(art, "model") == [(8.0, 0.3), (64.0, 0.93)]
