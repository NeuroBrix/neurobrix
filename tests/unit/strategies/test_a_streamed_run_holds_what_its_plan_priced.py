"""Two figures a streamed run lives by, on both branches: zero3's window is the two largest blocks it streams, and a piece
run in swapped order parks everything between two pieces but the component's own outputs.

What each cell does if the code is wrong: a window of one, of three or of the first blocks gives another figure (red); an
output parked or released with the seams comes back from the host, or is refused as missing (red)."""
import importlib
from types import SimpleNamespace

import numpy as np
import pytest

BRANCHES = ["pytorch", "triton"]


@pytest.fixture(params=BRANCHES)
def strategies(request):
    if request.param == "pytorch":
        pytest.importorskip("torch")
    return lambda name: importlib.import_module(f"neurobrix.{request.param}.strategies.{name}")


@pytest.mark.parametrize("resident, window", [(set(), 90), ({1}, 70), ({1, 3}, 30), ({0, 1, 3}, 10), ({0, 1, 2, 3}, 0)])
def test_the_window_is_the_two_largest_streamed_blocks(strategies, resident, window):
    sizes = {0: (15, 5), 1: (40,), 2: (10,), 3: (25, 25)}
    blocks = {b: {"weight_tensor_ids": [f"{b}.{i}" for i in range(len(parts))]} for b, parts in sizes.items()}
    held = {f"{b}.{i}": SimpleNamespace(nbytes=n) for b, parts in sizes.items() for i, n in enumerate(parts)}
    assert strategies("zero3")._two_largest_streamed_bytes(blocks, resident, held) == window


class _Piece:
    device = "card"

    def __init__(self, index, reads, makes):
        self._dag = {"segment_index": index, "segment_input_names": reads, "output_tensor_ids": [makes],
                     "ops": {f"op{index}": {"output_tensor_ids": [makes]}}}
        self.makes = makes

    def run(self, feed, *args, **kwargs):
        return {self.makes: sum(feed.values()) + 1}

    protect_tensor_id = load_weights = lambda self, *a, **k: None
    unload_weights = lambda self: None
    peak_memory_bytes = lambda self: 0
    tensors_of_last_run = lambda self, tids: {}


@pytest.mark.parametrize("swapped", [False, True])
def test_an_output_made_early_and_read_on_the_way_is_returned_from_its_device(strategies, monkeypatch, swapped):
    module, parked = strategies("layer_streaming"), []
    parking = strategies("value_parking")
    monkeypatch.setattr(parking, "to_host", lambda value: parked.append(float(value.sum())) or value)
    monkeypatch.setattr(parking, "to_device", lambda value, device: value)
    context = SimpleNamespace(get_device=lambda _c: "cpu", component_executors={}, layer_segments={}, layer_graphs={}, layer_moe={}, layer_chunks={},
                              layer_swapped={"c"} if swapped else set())
    strategy = module.LayerStreamingStrategy(context, "layer_streaming")
    strategy._nbx_path = lambda component: "<no container>"
    strategy._load_piece = lambda *a, **k: None
    monkeypatch.setattr(module, "_segment_memory_line", lambda piece: "")
    base = SimpleNamespace(_dag={"tensors": {}, "output_tensor_ids": ["early", "last"]}, _persistent_tensor_ids=set())
    pieces = [_Piece(0, ["x"], "early"), _Piece(1, ["early"], "seam"), _Piece(2, ["x"], "between"),
              _Piece(3, ["seam", "between"], "last")]
    out = strategy._run_pieces("c", base, pieces, {"x": np.zeros(1, np.float32)})
    assert {k: float(v[0]) for k, v in out.items()} == {"early": 1.0, "last": 4.0}
    assert parked == ([0.0, 2.0] if swapped else []), "the input and the seam wait on the host, the output does not"
