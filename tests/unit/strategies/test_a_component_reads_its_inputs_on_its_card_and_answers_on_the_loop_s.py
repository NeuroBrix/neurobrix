"""A plan changed inside a request can put the denoiser on another card than the loop's: the latent and the conditioning
stay where the loop began, and the strategy brings them to the component and its output back (Wan2.2-I2V, two 16 GB
cards: `binary: other is on cuda:1 and input on cuda:0`). Where everything is on one card already, nothing is copied and
nothing is waited for: the component receives the caller's own tensors."""
import types

import pytest

from neurobrix import branch_door

STRATEGIES = ("single_gpu", "layer_streaming", "component_placement")


class Card:
    """A card by its ordinal, the host where there is none."""

    def __init__(self, index):
        self.index, self.kind = index, "cpu" if index is None else "cuda"

    def __str__(self):
        return self.kind if self.index is None else f"cuda:{self.index}"


class Value:
    """A tensor's address, on the doors both branches move one by."""

    def __init__(self, index, moved_from=None):
        self.device, self.moved_from = Card(index), moved_from

    def to_device(self, index):
        return self if index == self.device.index else Value(index, self)

    def to_host(self):
        raise AssertionError("nothing here goes to the host")


class Component:
    _persistent, _weights_loaded = False, True

    def __init__(self, index):
        self.device, self.received = f"cuda:{index}", []

    def load_weights(self, *_a, **_k):
        pass

    unload_weights = load_weights

    def run(self, inputs):
        self.received.append(inputs)
        return Value(int(self.device[-1]))


@pytest.fixture(params=["compiled", "triton"])
def run_on(request, monkeypatch):
    branch_door.choose(request.param)
    if request.param == "compiled":
        from neurobrix.pytorch.core.runtime import card_handoff
        from neurobrix.pytorch.strategies import base
        monkeypatch.setattr(base, "is_torch_tensor", lambda v: isinstance(v, Value))
        monkeypatch.setattr(card_handoff, "to_card", lambda v, device, _nb=False: v.to_device(int(str(device)[-1])))
    strategies = branch_door.module("strategies")
    runtime = branch_door.module("core.runtime", "executor").RuntimeExecutor

    def make(strategy, card, encoder_card=0):
        executors = {"text_encoder": Component(encoder_card), "transformer": Component(card)}
        context = strategies.StrategyContext(
            strategy_name=strategy, allocations={c: (e.device, None) for c, e in executors.items()},
            component_executors=executors, mode=request.param)
        ex = runtime.__new__(runtime)
        ex.strategy, ex.executors, ex.mode = strategies.get_strategy(strategy, context), executors, request.param
        ex.waited = []
        ex.strategy.synchronize_device = ex.waited.append
        ex._is_tp_component = ex._component_manages_own_residency = lambda _c: False
        ex._is_hybrid_strategy = lambda: False
        ex.denoise = lambda inputs: ex._execute_component_inputs("transformer", "loop", executors["transformer"], inputs)
        return ex
    return make


def _inputs(card=0):
    return {"hidden_states": Value(card), "guidance": 5.0, "added": {"image": Value(card)}}


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_on_one_card_the_component_receives_the_caller_s_own_tensors(run_on, strategy):
    ex, inputs = run_on(strategy, card=0), _inputs()
    out = ex.denoise(inputs)
    got = ex.executors["transformer"].received
    assert len(got) == 1 and got[0]["guidance"] == 5.0
    assert got[0]["hidden_states"] is inputs["hidden_states"] and got[0]["added"]["image"] is inputs["added"]["image"]
    assert ex.strategy.transfer_model_output(out, inputs["hidden_states"]) is out
    assert ex.waited == []


@pytest.mark.parametrize("strategy", ["layer_streaming", "component_placement"])
def test_the_latent_and_the_output_meet_on_the_loop_s_card(run_on, strategy):
    ex, inputs = run_on(strategy, card=1), _inputs()
    out = ex.denoise(inputs)
    got = ex.executors["transformer"].received[0]
    assert got["hidden_states"].moved_from is inputs["hidden_states"]
    assert got["added"]["image"].moved_from is inputs["added"]["image"]
    assert {str(got["hidden_states"].device), str(got["added"]["image"].device), str(out.device)} == {"cuda:1"}
    assert str(inputs["hidden_states"].device) == "cuda:0"
    back = ex.strategy.transfer_model_output(out, inputs["hidden_states"])
    assert back.moved_from is out and str(back.device) == "cuda:0"


@pytest.mark.parametrize("strategy", ["single_gpu", "lazy_sequential"])
def test_a_plan_that_moves_every_component_leaves_the_loop_where_it_is(run_on, strategy):
    ex, inputs = run_on(strategy, card=1, encoder_card=1), _inputs()
    out = ex.denoise(inputs)
    assert str(ex.executors["transformer"].received[0]["hidden_states"].device) == "cuda:1"
    assert str(ex.strategy.transfer_model_output(out, inputs["hidden_states"]).device) == "cuda:0"


def test_a_move_is_waited_for_nested_or_not(run_on):
    ex = run_on("component_placement", card=1)
    ex.denoise({"hidden_states": Value(1), "added": {"image": Value(0)}})
    assert ex.waited == ["cuda:1"]
    ex.denoise(_inputs(card=1))
    assert ex.waited == ["cuda:1"]


def test_a_streamed_component_s_pieces_read_its_inputs_on_its_card(run_on, monkeypatch):
    ex, inputs = run_on("layer_streaming", card=1), _inputs()
    monkeypatch.setattr(ex.strategy, "_nbx_path", lambda _c: "")
    brought = []
    prepare = ex.strategy.prepare_inputs
    ex.strategy.prepare_inputs = lambda c, i: brought.append(prepare(c, i)) or brought[-1]
    ex.strategy._run_pieces("transformer", ex.executors["transformer"], [], inputs)
    assert len(brought) == 1 and str(brought[0]["hidden_states"].device) == "cuda:1"


def test_a_component_streamed_whole_reads_its_inputs_on_its_card(run_on):
    ex, inputs = run_on("layer_streaming", card=1), _inputs()
    ex.strategy.execute_component("transformer", "loop", inputs)
    got = ex.executors["transformer"].received[0]
    assert got["hidden_states"].moved_from is inputs["hidden_states"]
    assert got["added"]["image"].moved_from is inputs["added"]["image"]


class Parked(Value):
    """A value that may wait on the host, and says every place it was."""

    def __init__(self, index, been=()):
        self.device = Card(index)
        self.been = (*been, str(self.device))

    def to_device(self, card):
        index = int(str(card)[-1])
        return self if index == self.device.index else Parked(index, self.been)

    def to_host(self, pinned=False):
        return Parked(None, self.been)

    def to(self, _host):
        return self.to_host()


class Piece:
    device = "cuda:1"

    def __init__(self, index, reads, makes, by_slice=()):
        self._dag = {"segment_index": index, "segment_input_names": reads, "output_tensor_ids": [makes],
                     "ops": {"op": {"output_tensor_ids": [makes]}}}
        self.sliced_input_names, self.makes, self.fed = lambda: set(by_slice), makes, {}

    def load_weights(self, *_a, **_k):
        pass

    unload_weights = release_run_tensors = protect_tensor_id = load_weights

    def tensors_of_last_run(self, _tids):
        return {}

    def run(self, feed, *_a, **_k):
        self.fed = feed
        return {self.makes: Parked(1)}


def test_what_prism_leaves_on_the_host_is_not_brought_whole_to_the_card(run_on, monkeypatch):
    from neurobrix.core.runtime import tensor_compat
    monkeypatch.setattr(tensor_compat, "is_torch_tensor", lambda v: isinstance(v, Value))
    ex = run_on("layer_streaming", card=1)
    ex.strategy.context.layer_swapped = frozenset({"transformer"})
    monkeypatch.setattr(ex.strategy, "_nbx_path", lambda _c: "")
    module = branch_door.module("strategies", "layer_streaming")
    for reads_the_card in ("_reset_segment_peak", "_segment_memory_line"):      # the log's line, no card in this test
        monkeypatch.setattr(module, reads_the_card, lambda _piece: "")
    base = types.SimpleNamespace(_dag={"tensors": {}, "output_tensor_ids": ["out"]}, _persistent_tensor_ids=set(), _weights={})
    pieces = [Piece(0, ["latent"], "seam"), Piece(1, ["seam", "late", "slab"], "out", by_slice=["slab"])]
    ex.strategy._run_pieces("transformer", base, pieces,
                            {"latent": Parked(0), "late": Parked(None), "slab": Parked(None), "added": {"image": Value(0)}})
    assert pieces[0].fed["latent"].been == ("cuda:0", "cuda:1")          # from the loop's card, straight to the piece's
    assert pieces[1].fed["late"].been == ("cpu", "cuda:1")               # when the piece that reads it runs
    assert pieces[1].fed["slab"].been == ("cpu",)
