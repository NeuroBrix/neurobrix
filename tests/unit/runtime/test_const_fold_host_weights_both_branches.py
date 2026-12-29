"""The const_fold partition runs once at bind, in a nested sequence no strategy primes. With the weights on the host
(zero3) or on several cards, its ops run on the component's card, or on their weight's, in both branches.

The case that failed: Qwen3-Omni-30B-A3B `code2wav`, Triton, zero3 (2026-12-29). `param::...alpha -> unsqueeze ->
unsqueeze -> exp` is a partition whose weights are all on the host: `aten.exp::0` got a tensor of the host.

No card is used. Triton: a tensor says where it is, a move is recorded and a kernel refuses what the library refuses
(an operand of the host, operands of two cards). PyTorch: the "meta" device stands for the card; torch refuses a mix."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import neurobrix.triton.sequence as seq_mod
from neurobrix.triton.multi_device_align import align_slow_op

ALPHA, BETA = "param::decoder.1.block.0.alpha", "param::decoder.1.block.0.beta"
FRONTIER = "aten.exp::0::out_0"


# the graph

def _ref(tid):
    return {"type": "tensor", "tensor_id": tid}


def _scalar(value):
    return {"type": "scalar", "value": value}


def _op(uid, args, dims, tensors, ops):
    out = f"{uid}::out_0"
    tensors[out] = {"shape": dims, "symbolic_shape": {"dims": dims}, "dtype": "float32"}
    ops[uid] = {"op_uid": uid, "op_type": uid.split("::")[0].replace(".", "::"),
                "attributes": {"args": [_ref(a) if isinstance(a, str) else a for a in args], "kwargs": {}},
                "input_tensor_ids": [a for a in args if isinstance(a, str)], "output_tensor_ids": [out]}
    return out


def _dag(beta=False, **of_beta):
    """x * exp(unsqueeze(unsqueeze(alpha))); with `beta`, alpha's second view is first multiplied by beta (`of_beta`: more
    of its tensor entry, `constant=True` for a graph constant)."""
    def leaf(dims, **extra):
        return {"shape": dims, "symbolic_shape": {"dims": dims}, "dtype": "float32", **extra}
    tensors, ops = {"input::x": leaf([1, 4, 1], is_input=True, input_name="x"),
                    ALPHA: leaf([4], is_parameter=True, weight_name="alpha")}, {}
    one = _op("aten.unsqueeze::0", [ALPHA, _scalar(0)], [1, 4], tensors, ops)
    two = _op("aten.unsqueeze::1", [one, _scalar(-1)], [1, 4, 1], tensors, ops)
    if beta:
        tensors[BETA] = leaf([1, 4, 1], is_parameter=True, weight_name="beta", **of_beta)
        two = _op("aten.mul::0", [two, BETA], [1, 4, 1], tensors, ops)
    folded = _op("aten.exp::0", [two], [1, 4, 1], tensors, ops)
    out = _op("aten.mul::9", ["input::x", folded], [1, 4, 1], tensors, ops)
    tensors[out].update(is_output=True, output_name="out")
    return {"format": "tensor_dag", "version": "0.1", "component_name": "code2wav_toy", "torch_dtype": "float32",
            "input_tensor_ids": ["input::x"], "output_tensor_ids": [out], "tensors": tensors, "ops": ops,
            "execution_order": list(ops), "symbolic_context": {"symbols": {}}}


@pytest.fixture
def folds(monkeypatch):
    """The component name of every partition run, in order."""
    from neurobrix.core.runtime.sequence_steps import SequenceSteps
    names, run = [], SequenceSteps.run_the_fold
    monkeypatch.setattr(SequenceSteps, "run_the_fold",
                        lambda self, card: (names.append(self.dag.get("component_name")), run(self, card))[1])
    return names


# the Triton branch without a card

class _Placed(seq_mod.Tensor):
    """A tensor that only says where it is. On the host its index is the library's placeholder, 0."""

    def __init__(self, label, kind, index=0, numel=4):
        self._label, self._device, self._device_idx, self._count = label, kind, index, numel

    device = property(lambda self: SimpleNamespace(kind=self._device, index=self._device_idx))
    where = property(lambda self: (self._device, self._device_idx))

    def numel(self):
        return self._count

    def nbytes(self):
        return 4 * self._count

    def __del__(self):
        pass


class _Frees:
    nbytes = 0

    def __init__(self, *args, **kwargs):
        pass

    def add(self, obj):
        pass

    maybe_drain = step = release = flush = finish = lambda self, *args, **kwargs: False


@pytest.fixture
def triton(monkeypatch):
    """`SimpleNamespace(moves, ran)`: every transfer `(label, target)`, every kernel run `(op type, where)`."""
    seen = SimpleNamespace(moves=[], ran=[])

    def kernel_of(op_type, attrs=None):
        def kernel(*args, **kwargs):
            places = {a.where for a in args if isinstance(a, _Placed)}
            if len(places) != 1 or next(iter(places))[0] == "cpu":
                raise ValueError(f"{op_type} got a tensor of the host or of two cards: {sorted(places)}")
            seen.ran.append((op_type, *places))
            return _Placed(op_type, *next(iter(places)))
        return kernel

    def transfer(tensor, target):
        seen.moves.append((tensor._label, target))
        return _Placed(tensor._label, "cuda", target)

    monkeypatch.setattr(seq_mod, "_kernel_for", kernel_of)
    monkeypatch.setattr(seq_mod, "needs_move", lambda t, target: t.where != ("cuda", target))
    monkeypatch.setattr(seq_mod, "transfer_tensor", transfer)
    monkeypatch.setattr(seq_mod, "DeferredFrees", _Frees)
    monkeypatch.setattr(seq_mod, "resolve_drain_policy", lambda planned=None: (64 << 20, 16 << 20, 256 << 20, 16, 64))
    monkeypatch.setattr(seq_mod._nbx_device, "select", lambda index: None)
    monkeypatch.setattr(seq_mod._nbx_device, "select_for_launch", lambda index: None)
    return seen


def _triton_sequence(dag, device_idx, **options):
    seq = seq_mod.TritonSequence(dag, device_idx, seq_mod.DType.float32, stores_fp64=False, **options)
    seq.compile()
    assert FRONTIER in seq._const_fold_plan["frontier_tids"], "the chain is no longer a const_fold partition"
    return seq


@pytest.mark.parametrize("home", [0, 3])
def test_a_partition_of_host_weights_runs_on_the_components_card_triton(triton, folds, home):
    """Card 0 too: a host tensor's placeholder index is 0, and that is not "already on card 0". Other host tensors at a
    second bind (new identities) fold again, there too; the same ones do not."""
    seq = _triton_sequence(_dag(), home)
    seq.bind_weights({"alpha": _Placed("alpha", "cpu")})

    card = ("cuda", home)
    assert triton.moves == [("alpha", home)]
    assert triton.ran == [("aten::unsqueeze", card), ("aten::unsqueeze", card), ("aten::exp", card)]
    first = seq._arena[seq._tid_to_slot[FRONTIER]]
    assert first.where == card and folds == ["code2wav_toy::const_fold"]

    reloaded = {"alpha": _Placed("alpha", "cpu")}
    seq.bind_weights(reloaded)
    second = seq._arena[seq._tid_to_slot[FRONTIER]]
    assert second is not first and second.where == card and len(folds) == 2 and triton.moves == [("alpha", home)] * 2
    seq.bind_weights(reloaded)
    assert len(folds) == 2


@pytest.mark.parametrize("home", [0, 3])
def test_a_host_weight_read_outside_any_partition_comes_to_the_card_triton(triton, home):
    """`w -> unsqueeze -> exp`, exp returned: nothing is folded and no strategy primes the sequence."""
    dag = _dag()
    dag["execution_order"] = ["aten.unsqueeze::0", "aten.exp::0"]
    dag["ops"] = {uid: dag["ops"][uid] for uid in dag["execution_order"]}
    exp = dag["ops"]["aten.exp::0"]
    exp["input_tensor_ids"], exp["attributes"]["args"] = ["aten.unsqueeze::0::out_0"], [_ref("aten.unsqueeze::0::out_0")]
    dag["input_tensor_ids"], dag["output_tensor_ids"] = [], [FRONTIER]
    del dag["tensors"]["input::x"]
    seq = seq_mod.TritonSequence(dag, home, seq_mod.DType.float32, stores_fp64=False)
    seq.compile()
    assert not seq._const_fold_plan
    seq.bind_weights({"alpha": _Placed("alpha", "cpu")})
    seq.compute_op_devices()

    unsqueeze = seq._ops[0]
    assert (unsqueeze.op_type, unsqueeze.device_idx, unsqueeze.needs_transfer) == ("aten::unsqueeze", home, True)
    seq.run()
    assert triton.moves == [("alpha", home)]
    assert triton.ran == [("aten::unsqueeze", ("cuda", home)), ("aten::exp", ("cuda", home))]


def test_the_partition_of_a_graph_without_a_name_has_none(triton, folds):
    dag = _dag()
    del dag["component_name"]
    _triton_sequence(dag, 3).bind_weights({"alpha": _Placed("alpha", "cpu")})
    assert folds == [None]


def test_a_partition_with_one_weight_on_the_host_and_one_on_another_card_triton(triton):
    """`mul` runs on card 1, where beta is; `exp`, which reads no weight, runs on the component's card."""
    seq = _triton_sequence(_dag(beta=True), 3)
    seq.bind_weights({"alpha": _Placed("alpha", "cpu"), "beta": _Placed("beta", "cuda", 1)})

    assert ("alpha", 3) in triton.moves
    home, other = ("cuda", 3), ("cuda", 1)
    assert triton.ran == [("aten::unsqueeze", home), ("aten::unsqueeze", home), ("aten::mul", other), ("aten::exp", home)]
    assert seq._arena[seq._tid_to_slot[FRONTIER]].where == home


def test_a_host_constant_read_by_an_op_without_weight_is_moved_triton(triton):
    """A graph constant is no weight slot: only "every op aligns its operands" brings it to the card."""
    seq = _triton_sequence(_dag(beta=True, constant=True), 3)
    seq.bind_weights({"alpha": _Placed("alpha", "cpu"), "beta": _Placed("beta", "cpu")})
    assert dict(triton.ran)["aten::mul"] == ("cuda", 3) and ("beta", 3) in triton.moves


def test_a_partition_of_weights_on_two_cards_triton(triton):
    """No host weight: nothing is primed, each op runs on its weight's card and the operands follow it."""
    seq = _triton_sequence(_dag(beta=True), 0)
    seq.bind_weights({"alpha": _Placed("alpha", "cuda", 0), "beta": _Placed("beta", "cuda", 1)})

    assert dict(triton.ran)["aten::mul"] == ("cuda", 1)
    assert dict(triton.ran)["aten::unsqueeze"] == ("cuda", 0)


def test_a_partition_on_the_components_own_card_moves_nothing_triton(triton):
    seq = _triton_sequence(_dag(), 3)
    seq.bind_weights({"alpha": _Placed("alpha", "cuda", 3)})
    assert triton.moves == [] and seq._arena[seq._tid_to_slot[FRONTIER]].where == ("cuda", 3)


@pytest.mark.parametrize("on_host", [True, False])
def test_a_component_on_the_host_sends_none_of_its_weights_to_card_0_triton(triton, monkeypatch, on_host):
    """An executor opened on the host gives its sequence the index 0 too: only `on_host` tells it from card 0."""
    monkeypatch.setattr(seq_mod, "_kernel_for", lambda op_type, attrs=None: lambda *args, **kwargs: _Placed(
        op_type, *args[0].where))
    seq = _triton_sequence(_dag(beta=True), 0, on_host=on_host)
    seq.bind_weights({"alpha": _Placed("alpha", "cpu"), "beta": _Placed("beta", "cpu")})
    assert (triton.moves == []) is on_host
    assert seq._arena[seq._tid_to_slot[FRONTIER]].where == ("cpu" if on_host else "cuda", 0)


@pytest.mark.parametrize("device, on_host", [("cpu", True), ("cuda:0", False), ("zero3:cuda:0", False)])
def test_the_executor_tells_its_sequence_that_the_component_is_on_the_host(monkeypatch, device, on_host):
    from neurobrix.triton.core.runtime import graph_executor_triton as mod

    class Told(Exception):
        pass

    def built(*args, **kwargs):
        raise Told(kwargs["on_host"])
    monkeypatch.setattr(seq_mod, "TritonSequence", built)
    monkeypatch.setattr(mod._nbx_device, "select", lambda index: None)
    monkeypatch.setattr(mod._nbx_device, "select_for_launch", lambda index: None)
    executor = SimpleNamespace(
        device=device, dtype="float32", _dag={}, _persistent_tensor_ids=set(), _triton_seq=None,
        _resolve_config_constants=lambda: None, _triton_stores_fp64=lambda: False, _deferred_drain_cliff_bytes=None)
    with pytest.raises(Told) as told:
        mod._ensure_triton_compiled(executor, 0)
    assert told.value.args == (on_host,)


# the PyTorch branch without a card

def _pytorch_sequence(monkeypatch, dag, device):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.runtime.graph import compiled_sequence as mod
    monkeypatch.setattr(mod, "_set_torch_device", lambda device: None)
    seq = mod.CompiledSequence(dag, torch.device(device), torch.float32)
    seq.compile()
    assert FRONTIER in seq._const_fold_plan["frontier_tids"], "the chain is no longer a const_fold partition"
    ran, build = [], mod.CompiledSequence.compile

    def compile_and_watch(self):
        built = build(self)
        for op in self._ops:
            def watched(*args, _func=op.func, _type=op.op_type, **kwargs):
                ran.append((_type, {a.device.type for a in args if isinstance(a, torch.Tensor)}))
                return _func(*args, **kwargs)
            op.func = watched
        return built
    monkeypatch.setattr(mod.CompiledSequence, "compile", compile_and_watch)      # the nested sequence's ops only
    return torch, seq, ran


def test_a_partition_of_host_weights_runs_on_the_components_card_pytorch(monkeypatch, folds):
    torch, seq, ran = _pytorch_sequence(monkeypatch, _dag(), "meta")
    seq.bind_weights({ALPHA: torch.ones(4)})
    assert ran == [("aten::unsqueeze", {"meta"}), ("aten::unsqueeze", {"meta"}), ("aten::exp", {"meta"})]
    first = seq._arena[seq._tensor_id_to_slot[FRONTIER]]
    assert first.device.type == "meta" and folds == ["code2wav_toy::const_fold"]
    seq.bind_weights({ALPHA: torch.ones(4)})
    second = seq._arena[seq._tensor_id_to_slot[FRONTIER]]
    assert second is not first and second.device.type == "meta" and len(folds) == 2


@pytest.mark.parametrize("home, alpha, beta", [("meta", "cpu", "meta"), ("meta", "meta", "cpu"), ("cpu", "cpu", "meta")])
def test_a_partition_of_weights_on_two_devices_aligns_its_operands_pytorch(monkeypatch, home, alpha, beta):
    """The last case has the host as home: no op is primed, the op that reads the weight held elsewhere aligns."""
    torch, seq, ran = _pytorch_sequence(monkeypatch, _dag(beta=True), home)
    seq.bind_weights({ALPHA: torch.ones(4, device=alpha), BETA: torch.ones(1, 4, 1, device=beta)})
    assert [op for op, _ in ran] == ["aten::unsqueeze", "aten::unsqueeze", "aten::mul", "aten::exp"]
    assert dict(ran)["aten::mul"] == {"meta"}


def test_a_host_constant_read_by_an_op_without_weight_is_moved_pytorch(monkeypatch):
    torch, seq, ran = _pytorch_sequence(monkeypatch, _dag(beta=True, constant=True), "meta")
    seq.bind_weights({ALPHA: torch.ones(4), BETA: torch.ones(1, 4, 1)})
    assert dict(ran)["aten::mul"] == {"meta"}


def test_a_partition_on_the_host_stays_there_pytorch(monkeypatch):
    torch, seq, ran = _pytorch_sequence(monkeypatch, _dag(), "cpu")
    seq.bind_weights({ALPHA: torch.zeros(4)})
    assert {place for _, places in ran for place in places} == {"cpu"}
    assert torch.equal(seq._arena[seq._tensor_id_to_slot[FRONTIER]], torch.ones(1, 4, 1))


# the slots an op's card is read from

def _bare(ops, arena, device_idx, num_weights):
    seq = object.__new__(seq_mod.TritonSequence)
    seq.dag, seq.device_idx, seq._ops, seq._arena = {}, device_idx, ops, arena
    seq._num_weights, seq._num_inputs = num_weights, 0
    return seq


def test_the_weight_slots_are_read_in_a_list_and_by_keyword_without_the_constants():
    seq = object.__new__(seq_mod.TritonSequence)
    seq.dag = {"tensors": {"param::a": {}, "param::b": {}, "buffer::c": {}, "param::k": {"constant": True}, "x": {}}}
    seq._tid_to_slot = {"param::a": 0, "param::b": 1, "buffer::c": 2, "param::k": 3, "x": 4}
    stack = {"attributes": {"args": [{"type": "list", "value": [_ref("param::b"), _ref("param::a"), _ref("param::k"),
                                                                _ref("x")]}, _scalar(0)],
                            "kwargs": {"other": _ref("buffer::c")}},
             "input_tensor_ids": ["param::b", "param::a", "param::k", "x"]}
    assert seq._extract_weight_slots(stack) == [1, 0, 2]        # each once, in the op's input order
    assert seq._extract_weight_slots({"attributes": {"args": [_ref("param::a"), _ref("param::k")]}}) == [0]


def _compiled(weights, reads, output, op_type="aten::mul"):
    return SimpleNamespace(op_type=op_type, weight_input_slots=weights, all_input_slots=reads, output_slots=(output,),
                           device_idx=None, needs_transfer=False)


def test_a_host_weight_beside_an_activation_of_card_0_is_moved():
    """Slot 0: a weight on card 0. Slot 1: a host weight, whose placeholder index is 0 too."""
    first, second, third = _compiled((0,), (0,), 2), _compiled((1,), (1, 2), 3), _compiled((), (3,), 4)
    seq = _bare([first, second, third], [_Placed("w", "cuda", 0), _Placed("h", "cpu"), None, None, None], 0, 2)
    seq.compute_op_devices()
    assert second.needs_transfer and second.device_idx == 0
    assert not third.needs_transfer
    assert seq._has_host_weights and not seq._several_cards


def test_a_host_weight_never_places_its_op_on_card_0():
    """Component on card 3: the host weight, the larger, names no card; its op follows the activation, on card 3."""
    dense, host = _compiled((0,), (0,), 3), _compiled((1,), (1, 3), 4)
    mixed = _compiled((1, 2), (1, 2, 4), 5)
    arena = [_Placed("w", "cuda", 3), _Placed("h", "cpu", numel=400), _Placed("b", "cuda", 3), None, None, None]
    seq = _bare([dense, host, mixed], arena, 3, 3)
    seq.compute_op_devices()
    assert [op.device_idx for op in seq._ops] == [3, 3, 3]
    assert host.needs_transfer and mixed.needs_transfer
    assert seq._is_multi_device and seq._has_host_weights and not seq._several_cards


def test_an_op_of_host_weights_only_runs_on_the_sequences_card():
    """Its activation is on card 1, the component on card 3: the host weight's op is the component's."""
    dense, host = _compiled((0,), (0,), 2), _compiled((1,), (1, 2), 3)
    seq = _bare([dense, host], [_Placed("w", "cuda", 1), _Placed("h", "cpu"), None, None], 3, 2)
    seq.compute_op_devices()
    assert (host.device_idx, host.needs_transfer) == (3, True)


def test_an_op_runs_on_the_card_of_its_largest_weight_whatever_their_order():
    """The matrix is read first, then its bias on another card. Going to card 1 aligns the operands, staying there does not."""
    linear, there, stays = _compiled((0, 1), (0, 1), 3), _compiled((2,), (2, 3), 4), _compiled((2,), (2, 4), 5)
    arena = [_Placed("w", "cuda", 3, numel=400), _Placed("b", "cuda", 1), _Placed("o", "cuda", 1), None, None, None]
    seq = _bare([linear, there, stays], arena, 3, 3)
    seq.compute_op_devices()
    assert (linear.device_idx, linear.needs_transfer) == (3, True)
    assert (there.device_idx, there.needs_transfer) == (1, True)
    assert (stays.device_idx, stays.needs_transfer) == (1, False)


def test_a_host_constant_read_by_an_op_of_card_0_is_moved_there():
    """Slot 1 is a graph constant of the host (no weight slot), read by an op without weight on card 0."""
    dense, reader = _compiled((0,), (0,), 2), _compiled((), (2, 1), 3)
    host = _compiled((3,), (3,), 4)
    arena = [_Placed("w", "cuda", 0), _Placed("k", "cpu"), None, _Placed("h", "cpu"), None]
    seq = _bare([dense, reader, host], arena, 0, 2)
    seq.compute_op_devices()
    assert (reader.device_idx, reader.needs_transfer) == (0, True)


def test_a_host_tensor_that_only_its_public_device_names_is_a_host_weight():
    host = SimpleNamespace(device=SimpleNamespace(kind="cpu", index=0))
    op, other = _compiled((0,), (0,), 2), _compiled((1,), (1,), 3)
    seq = _bare([op, other], [host, _Placed("w", "cuda", 3), None, None], 3, 2)
    assert seq.mark_cpu_weighted_ops_for_transfer(3) == 1
    assert (op.device_idx, op.needs_transfer) == (3, True) and not other.needs_transfer


# the operands of one op

def _align(card, args, kwargs):
    moved = []

    def transfer(tensor, target):
        moved.append(target)
        return _Placed("moved", "cuda", target)
    done = align_slow_op(card, args, kwargs, needs_move_fn=lambda t, target: t.where != ("cuda", target),
                         transfer_fn=transfer)
    return (*done, moved)


@pytest.mark.parametrize("card", [0, 3])
def test_an_op_with_a_card_brings_its_host_operands_there(card):
    host = _Placed("h", "cpu")
    target, args, _, moved = _align(card, [host], {})
    assert (target, args[0].where, moved) == (card, ("cuda", card), [card])
    _, args, kwargs, moved = _align(card, [[host, host]], {"other": host})
    assert [t.where for t in (*args[0], kwargs["other"])] == [("cuda", card)] * 3 and moved == [card] * 3


def test_an_op_without_a_card_whose_operands_are_all_on_the_host_stays_there():
    host = _Placed("h", "cpu")
    target, args, _, moved = _align(None, [host], {})
    assert target is None and args[0] is host and moved == []
