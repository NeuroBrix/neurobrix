"""A flow's token rows come from the table the container declares, times the scale it declares; its logits from the head
component it names, run as that component's own graph. One brick each, one per branch: `TokenRows`, `LogitsHead`.

What these tests do if the code is wrong: a table held from before a plan was made again, a scale rounded or left out,
a table looked for under another name, a head projected by the flow itself, at the decoder's dtype or on the decoder's
card: each is one cell, red in the branch that does it."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.lm_facts import TokenTable, token_table
from tests.unit.decoder_facts import TABLE, Executor, decoding, table

SCALE = 50.5          # sqrt(2560) at the creator's float16; the square root itself is 50.596


def _value(vocab=8, width=4):
    return (np.arange(vocab * width).reshape(vocab, width) / 7).astype(np.float32)


class _Array(np.ndarray):
    """A numpy array under the few names the Triton bricks read of a tensor: they run here without a card."""

    kind = property(lambda self: SimpleNamespace(kind="cuda", index=getattr(self, "place", 0)))
    device = kind

    def __array_finalize__(self, source):
        self.place = getattr(source, "place", 0)

    def to(self, dtype):
        return self.astype(dtype, copy=False)

    def contiguous(self):
        return _array(np.ascontiguousarray(self), self.dtype, self.place)


def _array(values, dtype=np.float32, place=0):
    out = np.asarray(values, dtype=dtype).view(_Array)
    out.place = place
    return out


@pytest.fixture(params=["pytorch", "triton"])
def branch(request, monkeypatch):
    """One branch's two bricks, with how it makes a tensor, reads it back, asks rows and moves a tensor."""
    if request.param == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow import logits_head, table_gather
        return SimpleNamespace(
            name="pytorch", rows=table_gather.TokenRows, head=logits_head.LogitsHead,
            tensor=lambda values, dtype="float32": torch.tensor(np.asarray(values), dtype=getattr(torch, dtype)),
            back=lambda t: t.to(torch.float32).numpy(), dtype=lambda name: getattr(torch, name),
            ask=lambda rows, ids, dtype=None: rows(ids, device="cpu", dtype=dtype), moved=[])
    from neurobrix.triton.flow import logits_head, table_gather
    moved = []
    monkeypatch.setattr(table_gather.Tensor, "from_numpy", staticmethod(lambda a, device=None: _array(a, a.dtype, device)))
    monkeypatch.setattr(table_gather.nbxtensor.nn.functional, "embedding", lambda index, weight: weight[np.asarray(index)])
    monkeypatch.setattr(logits_head, "parse_device_idx", lambda device: int(str(device).rpartition(":")[2]))
    monkeypatch.setattr(logits_head, "transfer_tensor", lambda t, place: moved.append(place) or _array(t, t.dtype, place))
    return SimpleNamespace(
        name="triton", rows=table_gather.TokenRows, head=logits_head.LogitsHead,
        tensor=lambda values, dtype="float32": _array(values, dtype), back=lambda t: np.asarray(t, dtype=np.float32),
        dtype=np.dtype, ask=lambda rows, ids, dtype=None: rows(ids, dtype=dtype), moved=moved)


def _context(executors, **component_dtypes):
    return SimpleNamespace(executors=executors, persistent_mode=False, compute_dtype=component_dtypes.get)


def _holds(**weights):
    return Executor(_weights=weights, device="cuda:0", dtype="float32")


# ---- the rows ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_the_rows_are_the_table_s_times_the_scale_as_it_is_written(branch, dtype):
    held = branch.tensor(_value(), dtype)
    rows = branch.rows(_context({"lm": _holds(**{TABLE: held})}), pytest.fail, TokenTable("lm", TABLE, SCALE))
    got = branch.ask(rows, [[3, 0, 5]])
    assert tuple(got.shape) == (1, 3, 4) and got.dtype == held.dtype
    want = _value().astype(dtype)[[3, 0, 5]] * np.asarray(SCALE, dtype=dtype)
    assert np.array_equal(branch.back(got)[0], want.astype(np.float32))


def test_the_rows_are_scaled_in_the_dtype_the_flow_asks(branch):
    held = branch.tensor(_value(), "float16")
    rows = branch.rows(_context({"lm": _holds(**{TABLE: held})}), pytest.fail, TokenTable("lm", TABLE, SCALE))
    got = branch.ask(rows, [[3]], branch.dtype("float32"))
    assert np.array_equal(branch.back(got)[0, 0], _value().astype(np.float16)[3].astype(np.float32) * np.float32(SCALE))


def test_a_table_is_found_again_at_each_lookup(branch):
    """A plan made again in the middle of a request frees every table and loads it again."""
    executor = _holds()
    loads = []

    def load(component):
        loads.append(component)
        executor._weights = {TABLE: branch.tensor(_value() + len(loads))}
    rows = branch.rows(_context({"embedder": executor}), load, TokenTable("embedder", TABLE, 1.0))
    first = branch.back(branch.ask(rows, [[2]]))
    assert np.array_equal(branch.back(branch.ask(rows, [[2]])), first) and loads == ["embedder"]
    executor._weights = None                                        # freed
    assert np.array_equal(branch.back(branch.ask(rows, [[2]])), first + 1) and loads == ["embedder", "embedder"]


def test_a_table_its_component_does_not_hold_is_refused_by_both_names(branch):
    rows = branch.rows(_context({"lm": _holds(**{"positions.weight": branch.tensor(_value())})}), lambda name: None,
                       TokenTable("lm", TABLE, 1.0))
    with pytest.raises(RuntimeError, match=rf"'{TABLE}'.*component 'lm'"):
        branch.ask(rows, [[0]])


def test_a_table_the_plan_streams_gives_the_rows_asked_scaled(branch):
    executor, asked = _holds(), []
    executor.disk_stream_specs = {TABLE: {"kind": "embed"}, "other": {}}
    handle = SimpleNamespace(stream_ids=lambda ids: asked.append(ids) or branch.tensor(_value()[ids]).reshape(1, len(ids), 4))
    executor.disk_stream_strategy = SimpleNamespace(
        make_disk_stream_embed_ref=lambda specs, *, device, compute_dtype: asked.append((specs, device, compute_dtype)) or handle)
    got = branch.ask(branch.rows(_context({"lm": executor}), pytest.fail, TokenTable("lm", TABLE, 2.0)), [[6, 1]])
    assert asked == [({TABLE: {"kind": "embed"}}, "cuda:0", "float32"), [6, 1]]
    assert np.array_equal(branch.back(got), _value()[[[6, 1]]] * 2)


def test_a_container_without_the_block_gives_no_rows():
    topology = decoding("vlm", "lm", rows=table("lm"))
    del topology["components"]["lm"]["token_embedding"]
    with pytest.raises(ContractRefusal, match="token_embedding"):
        token_table(topology, "lm")


# ---- the logits -------------------------------------------------------------------------------------------------

def _head(branch, weight, device="cuda:0", inputs=("input::hidden",), outputs=("logits",), **attributes):
    """A head component whose graph multiplies its one input by `weight`; `fed` keeps what it received."""
    fed = []

    def run(given):
        fed.append(given)
        hidden = next(iter(given.values()))
        return {name: hidden @ weight.T for name in outputs}
    return SimpleNamespace(dag={"input_tensor_ids": list(inputs)}, run=run, device=device, dtype="float16", fed=fed,
                           _dtype_engine=SimpleNamespace(amp_enabled=True), **attributes)


def test_a_flow_whose_decoder_gives_its_logits_runs_no_head(branch):
    hidden = branch.tensor(_value()[None])
    assert branch.head(_context({}), pytest.fail, None)(hidden) is hidden


def test_the_logits_are_the_head_s_graph_at_its_own_dtype_every_row(branch):
    weight = branch.tensor(_value(16, 4), "float16")
    executor, loaded = _head(branch, weight), []
    head = branch.head(_context({"lm_head": executor}, lm_head=branch.dtype("float16")), loaded.append, "lm_head")
    hidden = branch.tensor(_value(3, 4)[None])
    logits = head(hidden)
    assert loaded == ["lm_head"] and tuple(logits.shape) == (1, 3, 16)
    (given,) = executor.fed
    assert list(given) == ["hidden"] and given["hidden"].dtype == weight.dtype and hidden.dtype != weight.dtype
    assert np.array_equal(branch.back(logits), branch.back(given["hidden"] @ weight.T))


def test_the_head_is_found_again_at_each_token(branch):
    first, second = (_head(branch, branch.tensor(_value(16, 4) + k)) for k in (0, 1))
    context = _context({"lm_head": first}, lm_head=branch.dtype("float32"))
    head = branch.head(context, lambda name: None, "lm_head")
    hidden = branch.tensor(_value(1, 4)[None])
    head(hidden)
    context.executors["lm_head"] = second
    head(hidden)
    assert len(first.fed) == len(second.fed) == 1


@pytest.mark.parametrize("wrong", [{"inputs": ("input::hidden", "input::mask")}, {"outputs": ("logits", "aux")}])
def test_a_head_of_two_inputs_or_two_outputs_is_refused(branch, wrong):
    executor = _head(branch, branch.tensor(_value(16, 4)), **wrong)
    head = branch.head(_context({"lm_head": executor}, lm_head=branch.dtype("float32")), lambda name: None, "lm_head")
    with pytest.raises(RuntimeError, match="a head's graph"):
        head(branch.tensor(_value(1, 4)[None]))


def test_a_head_the_plan_streams_is_multiplied_slice_by_slice(branch):
    weight, asked = branch.tensor(_value(16, 4)), []

    def product(component, given, *, device, compute_dtype):
        asked.append((component, tuple(given["input"].shape), str(device), compute_dtype))
        return {"weight": given["input"] @ weight.T}
    executor = _head(branch, weight, device="cpu" if branch.name == "pytorch" else "cuda:0",
                     disk_stream_specs={"weight": {"kind": "lm_head"}},
                     disk_stream_strategy=SimpleNamespace(run_disk_stream_tensors=product))
    hidden = branch.tensor(_value(6, 4).reshape(2, 3, 4))
    logits = branch.head(_context({"lm_head": executor}, lm_head=branch.dtype("float32")), lambda n: None, "lm_head")(hidden)
    assert asked == [("lm_head", (6, 4), executor.device, "float16")] and not executor.fed
    assert np.array_equal(branch.back(logits), branch.back((hidden.reshape(6, 4) @ weight.T).reshape(2, 3, 16)))


def test_a_head_that_holds_a_table_the_plan_streams_still_runs_its_graph(branch):
    executor = _head(branch, branch.tensor(_value(16, 4)), disk_stream_specs={TABLE: {"kind": "embed"}})
    branch.head(_context({"lm_head": executor}, lm_head=branch.dtype("float32")), lambda n: None, "lm_head")(
        branch.tensor(_value(1, 4)[None]))
    assert len(executor.fed) == 1


def test_the_triton_head_receives_the_last_row_of_several_sequences_packed(branch):
    if branch.name == "pytorch":
        pytest.skip("torch's kernels take a strided view")
    executor = _head(branch, branch.tensor(_value(16, 4)))
    hidden = branch.tensor(_value(6, 4).reshape(2, 3, 4))
    branch.head(_context({"lm_head": executor}, lm_head=np.dtype("float32")), lambda n: None, "lm_head")(hidden[:, -1:, :])
    (given,) = executor.fed
    assert not hidden[:, -1:, :].flags.c_contiguous and given["hidden"].flags.c_contiguous


def test_the_triton_head_receives_the_row_on_its_own_card(branch):
    if branch.name == "pytorch":
        pytest.skip("the compiled executor places its inputs itself")
    for device, moved in (("cuda:0", []), ("cuda:1", [1])):
        executor = _head(branch, branch.tensor(_value(16, 4)), device=device)
        branch.head(_context({"lm_head": executor}, lm_head=np.dtype("float32")), lambda n: None, "lm_head")(
            branch.tensor(_value(1, 4)[None]))
        assert branch.moved == moved, device


def test_the_compiled_head_copies_no_weight_to_fp32_and_stays_between_two_requests(branch):
    if branch.name == "triton":
        pytest.skip("the Triton executor has no autocast and keeps its heads by its own residency")
    for persistent in (False, True):
        executor = _head(branch, branch.tensor(_value(16, 4)))
        context = _context({"lm_head": executor}, lm_head=branch.dtype("float32"))
        context.persistent_mode = persistent
        branch.head(context, lambda n: None, "lm_head")(branch.tensor(_value(1, 4)[None]))
        assert executor._dtype_engine.amp_enabled is False
        assert getattr(executor, "_persistent", False) is persistent


@pytest.mark.usefixtures("needs_device")
@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_on_a_card_the_triton_rows_are_the_library_s(dtype):
    import nbxtensor
    from nbxtensor import DType, Tensor
    from neurobrix.triton.flow.table_gather import TokenRows
    held = Tensor.from_numpy(_value().astype(dtype)).to("cuda:0")
    rows = TokenRows(_context({"lm": _holds(**{TABLE: held})}), pytest.fail, TokenTable("lm", TABLE, SCALE))
    got = rows([[3, 0, 5]])
    assert tuple(got.shape) == (1, 3, 4) and got.dtype == held.dtype and isinstance(got, nbxtensor.Tensor)
    want = _value().astype(dtype)[[3, 0, 5]] * np.asarray(SCALE, dtype=dtype)
    assert np.array_equal(got.to(DType.float32).numpy()[0], want.astype(np.float32))
