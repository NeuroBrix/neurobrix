"""An attention is priced at the dtype its operands run at, never at the component's compute dtype.

Before a component's magnitudes are measured its precision contract is conservative: its operations store fp32, and its
attentions reach the wrapper in fp32 where the calibrated component runs them in fp16. The dtype decides what the
attention holds beside its inputs and its output: the route (the matrix unit takes the flash by dtype and head dim), the
casts of the math route, and the keys and values a served chunk gathers.

Shapes, and why they have these values (a V100-32GB's vendor file, scores budget 2 GiB):
- 16 heads x 1 562 rows, head dim 128: Qwen3-Omni-30B-A3B-Instruct's talker, 148.9 MiB of fp32 scores. Under the budget:
  the math route in both dtypes, which writes them whole;
- 6 000 rows, head dim 192: 2.1 GiB of scores, over the budget. The unit's flash takes 192 in fp16 and stops at 160 in
  fp32: the fp16 attention writes no scores, the fp32 one writes the math route's in chunks.

What this file does if the code is wrong:
1. the walk prices the fp32 attention at the component's fp16 - no scores at the second shape, red;
2. an attention pinned fp32 over fp16 operands, or one whose operands disagree, is priced at its first input's dtype
   instead of the dtype the wrapper runs - red;
3. the partitioner's per-op extra (`add_attention_scratch`) or the served chunk's price drops the dtype - red;
4. the calibrated attention, or widths that state no dtype, move - red;
5. the Windows tier installs another nbxtensor than the engine pins - red.

No card. Run: python -m pytest tests/unit/prism/test_triton_scratch_prices_conservative_fp32_attention.py
"""
from pathlib import Path
from types import SimpleNamespace
import re

import pytest

from neurobrix import branch_door
from tests.unit.prism._pinned_machine import V100_32GB, profile

MIB = 2 ** 20
H = 16
TALKER = (1562, 128)                              # (rows, head dim): under the scores budget
OVER = (6000, 192)                                # over it, at a head dim the unit's flash takes in fp16 alone
SDPA = "aten.sdpa::0"
OPERANDS = {"q": "aten.layer_norm::q", "k": "aten.layer_norm::k", "v": "aten.layer_norm::v"}


@pytest.fixture(autouse=True)
def _triton_process():
    branch_door._CHOSEN[0] = "triton"             # its vendor files read on its side (tests/conftest.py resets)


def _graph(shape):
    """Three norms store the query, key and value the attention reads."""
    def t(**more):
        return {"shape": [1, H, *shape], "dtype": "float16", **more}
    ops = {uid: {"op_type": "aten::layer_norm", "input_tensor_ids": ["x"], "output_tensor_ids": [tid],
                 "attributes": {"args": []}} for tid, uid in OPERANDS.items()}
    ops[SDPA] = {"op_type": "aten::scaled_dot_product_attention", "input_tensor_ids": ["q", "k", "v"],
                 "output_tensor_ids": ["o"], "attributes": {"args": []}}
    return {"tensors": {"x": t(is_input=True), "o": t(producer_op_uid=SDPA),
                        **{tid: t(producer_op_uid=uid) for tid, uid in OPERANDS.items()}},
            "ops": ops, "execution_order": [*OPERANDS.values(), SDPA],
            "input_tensor_ids": ["x"], "output_tensor_ids": ["o"]}


def _widths(shape, safe, pins=(), alignment="narrowest"):
    from neurobrix.triton.prism.runtime_widths import PrecisionContract, runtime_widths
    return runtime_widths(_graph(shape), "float16", "triton", has_native_bf16=False, attention_operands=alignment,
                          contract=PrecisionContract(safe, frozenset(pins), frozenset()), stores_fp64=True)


def _scratch():
    from neurobrix.triton.prism.solver import PrismSolver
    s = PrismSolver()
    s._mode = "triton"
    return s._attention_scratch(profile(V100_32GB), "float16")


def _priced(shape, widths, **kw):
    """What the walk adds at the attention for the scores its route writes."""
    from neurobrix.triton.prism.profiler import ActivationProfiler, InputConfig

    def peak(scratch):
        return ActivationProfiler(_graph(shape)).estimate_peak_memory(
            input_config=InputConfig(batch_size=1, seq_len=shape[0]), dtype_bytes=2, attention_scratch=scratch,
            mode="triton", widths=widths, **kw).peak_bytes
    seen = []

    def recording(*a, **k):
        seen.append(_scratch()(*a, **k))
        return seen[-1]
    with_scores, without = peak(recording), peak(lambda *a, **k: 0)
    assert len(seen) == 1 and with_scores - without <= seen[0]
    assert seen[0] == 0 or with_scores > without, "the scores are part of the walked peak"
    return seen[0]


def _dtypes(widths):
    return [widths.dtypes[t] for t in ("q", "k", "v")]


def _scores(shape):
    return H * shape[0] * shape[0] * 4


def test_the_talker_s_conservative_attention_is_priced_with_its_fp32_scores():
    widths = _widths(TALKER, safe=False)
    assert _dtypes(widths) == ["float32"] * 3
    rows, dim = TALKER
    # the math route at fp32: the scores and their softmax, less the output the walk already counts - none of the casts
    # the component's fp16 price holds
    assert _scores(TALKER) > 148 * MIB
    assert _priced(TALKER, widths) == 2 * _scores(TALKER) - H * rows * dim * 4 != _scratch()(1, H, rows, rows, D=dim, Dv=dim)


def test_a_conservative_attention_the_unit_s_flash_does_not_take_is_priced_with_its_chunks():
    widths = _widths(OVER, safe=False)
    assert _dtypes(widths) == ["float32"] * 3
    assert _priced(OVER, widths) > _scores(OVER)


def test_a_calibrated_attention_the_unit_s_flash_takes_writes_no_scores():
    widths = _widths(OVER, safe=True)
    assert _dtypes(widths) == ["float16"] * 3
    assert _priced(OVER, widths) == 0


def test_an_attention_pinned_fp32_over_fp16_operands_is_priced_in_fp32():
    widths = _widths(OVER, safe=True, pins=[SDPA])
    assert _dtypes(widths) == ["float16"] * 3
    assert _priced(OVER, widths) == _priced(OVER, _widths(OVER, safe=False)) > 0


@pytest.mark.parametrize("alignment, writes", [("narrowest", False), ("widest", True)])
@pytest.mark.parametrize("wide", ("q", "v"))
def test_operands_that_disagree_are_priced_at_the_dtype_the_wrapper_aligns_them_to(wide, alignment, writes):
    widths = _widths(OVER, safe=True, pins=[OPERANDS[wide]], alignment=alignment)
    assert _dtypes(widths) == ["float32" if t == wide else "float16" for t in ("q", "k", "v")]
    assert (_priced(OVER, widths) > 0) is writes


def test_the_partitioner_s_extra_carries_the_same_price():
    from neurobrix.triton.prism.profiler import ActivationProfiler
    for safe in (False, True):
        extra, widths = {}, _widths(OVER, safe)
        ActivationProfiler(_graph(OVER)).add_attention_scratch(extra, {}, _scratch(), widths=widths)
        assert extra.get(SDPA, 0) == _priced(OVER, widths)


def test_a_streamed_cut_prices_its_attentions_at_the_widths_of_the_request(monkeypatch):
    """The solver hands the per-op extra the widths the request was sized at, the ones it hands the partitioner."""
    from neurobrix.triton.prism import profiler, solver
    from tests.unit.prism.test_normalized_graph_cut_memo import _build_chain_graph

    class Asked(BaseException):
        """Stops the solve at the question this test is about."""

    def asked(self, extra, symbol_map, scratch, cached_keys=None, key_dtype=None, widths=None):
        raise Asked(widths)
    monkeypatch.setattr(profiler.ActivationProfiler, "add_attention_scratch", asked)
    name, widths = "talker", _widths(OVER, safe=False)
    graph, sizes = _build_chain_graph([60] * 10)
    s = solver.PrismSolver()
    s._mode, s._serve_mode, s._needs_kv_cache = "triton", False, False
    s._input_config = profiler.InputConfig(batch_size=1, seq_len=16)
    s._request_sizing = {name: ({}, 2, widths)}
    s._component_graphs = lambda c: {name: graph}
    s._attention_scratch = lambda *a, **k: _scratch()
    s._run_dtype = lambda n: "float16"
    s._resolve_component_dtypes = lambda *a, **k: {name: "float16"}
    memory = {name: solver.ComponentMemory(component_name=name, weight_bytes=sum(sizes.values()),
                                           activation_bytes=12 * MIB, overhead_bytes=0)}
    container = SimpleNamespace(
        get_manifest=lambda: {"model_name": "fake", "family": "video", "components": {name: {}}},
        get_topology=lambda: {"flow": {"type": "forward_pass"}, "components": {name: {}}},
        get_shard_sizes=lambda: {name: sizes}, cache_path=None,
        get_neural_components=lambda: [SimpleNamespace(name=name, graph=graph)])
    card = profile(V100_32GB)
    device = solver.DeviceState(spec=card.devices[0], device_string="cuda:0", capacity_mb=500.0, budget_mb=500.0)
    with pytest.raises(Asked) as question:
        s._try_layer_streaming_against([(name, memory[name])], memory, [device], {name: sizes}, card, container,
                                       usable_mb=500.0)
    assert question.value.args[0] is widths


def test_a_served_chunk_prices_its_gathered_keys_at_the_operands_dtype():
    """One scratch prices both dtypes: neither answer is served for the other."""
    scratch, (rows, dim), reach = _scratch(), OVER, OVER[0] + 64
    shape = dict(D=dim, Dv=dim, Hk=H, mask=True, keys_upto=reach, key_dtype="float16")
    half = scratch(1, H, rows, rows, **shape)
    wide = scratch(1, H, rows, rows, **shape, operand_dtype="float32")
    ungathered = scratch(1, H, rows, reach, D=dim, Dv=dim, Hk=H, mask=True, operand_dtype="float32")
    assert half == 2 * H * reach * dim * 2                 # the flash: the gathered pages alone
    assert ungathered > 0 and wide == ungathered + 2 * H * reach * dim * 4     # fp32 pages beside the scores' chunks
    assert _priced(OVER, _widths(OVER, safe=False), cached_keys=reach) == wide


def test_widths_that_state_no_dtype_price_at_the_component_s():
    assert _priced(OVER, dict(_widths(OVER, safe=False))) == 0


def test_the_windows_tier_installs_the_nbxtensor_the_engine_pins():
    root = Path(__file__).resolve().parents[3]
    # the two forms tools/library_pin.py reads: a library commit between releases, a floor on the published one at a release
    form = r'"(nbxtensor(?: @ git\+https://[^"\s]+@[0-9a-f]{40}|>=\d+\.\d+\.\d+))"'
    pins = [re.findall(form, (root / f).read_text(encoding="utf-8"))
            for f in ("pyproject.toml", ".github/workflows/windows-host-tier.yml")]
    assert len(pins[0]) == 1 and pins[0] == pins[1]
