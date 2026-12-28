"""A request that quantizes its weights is planned at the width the run holds them in.

Seen on the rack (2026-12-15, serve on one V100 16 GB, `--quantize-weights int8`): Prism declined operation split
because "the weights resident while model runs (14974 MB) do not fit the room (12773 MB)", planned zero3 /
lazy_sequential, and only afterwards RuntimeQuant cast 196 tensors and saved 6 217.7 MB: the model then held 7 268 MB
and its head 520 MB, 7 788 MB that fit the card whole. Prism priced the fp16 bytes; the request's quantization never
reached the plan (`InputConfig` had no field for it), so a 7B int8 was never planned single_gpu on 16 GB and its long
request timed out at 900 s behind a streamed decode.

The cells: the arithmetic of the held width (`core.state.price.quantized_weight_bytes`, both branches' one rule); each
twin's pricing (`prism/quant_price.py`) takes the weights its own loader casts (its GEMM weights, of the stored dtypes
it casts) at that width and every other weight at its own; each twin's planner pass (`_compute_memory`) prices a toy
int8 request at that width, and the Triton arena leaves the cast weights out; the request's quantization reaches the
plan on the run and the serve paths (the daemon's load driven to its plan); and the container cell plans the rack's
Qwen2.5-Coder-7B int8 whole on the 16 GB profile on both engines.

Run: CUDA_VISIBLE_DEVICES= PYTHONPATH=src:. python -m pytest -q \\
     tests/unit/prism/test_a_quantized_request_is_priced_at_the_width_it_holds.py
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.core.state.price import QUANT_SCALE_BYTES, quantized_weight_bytes, requested_weight_quant

ROOT = Path(__file__).resolve().parents[3]
MB = 1024 * 1024


# ───────────────────────────── the held width ─────────────────────────────

def test_int8_holds_one_byte_an_element_and_one_scale_a_row():
    assert quantized_weight_bytes([152064, 3584], "int8", 64) == 152064 * 3584 + 152064 * QUANT_SCALE_BYTES
    # the rack's lm_head: 520 MB held (the run's `[Compiled] 'lm_head': holds 1 tensors, 520 MB`)
    assert round(quantized_weight_bytes([152064, 3584], "int8", 64) / MB) == 520


@pytest.mark.parametrize("mode", ["int4", "int4_hadamard"])
def test_int4_holds_half_a_byte_an_element_and_one_scale_a_group(mode):
    assert quantized_weight_bytes([4096, 512], mode, 64) == 4096 * 512 // 2 + 4096 * (512 // 64) * QUANT_SCALE_BYTES


def test_a_weight_the_cast_cannot_take_has_no_held_width():
    assert quantized_weight_bytes([4096, 100], "int4", 64) is None, "input columns that do not divide by the group"
    assert quantized_weight_bytes([4096], "int8", 64) is None, "not 2D"
    assert quantized_weight_bytes(["s0", 4096], "int8", 64) is None, "a symbolic dimension"
    assert quantized_weight_bytes(None, "int8", 64) is None
    with pytest.raises(ValueError, match="quantized mode"):
        quantized_weight_bytes([2, 2], "none", 64)


def test_the_request_names_none_or_its_mode():
    assert requested_weight_quant(None) is None
    assert requested_weight_quant("none") is None
    assert requested_weight_quant("INT8") == "int8"
    with pytest.raises(ValueError, match="2-bit"):
        requested_weight_quant("int2")


# ───────────────────────────── each twin's planner ─────────────────────────────

N, K = 1024, 512          # a linear weight, read by aten::t then aten::mm (what both loaders cast)
VOCAB = 2000              # an embedding table, read by aten::embedding (what neither casts)


def _component():
    tensors = {
        "param::proj.weight": {"is_parameter": True, "weight_name": "proj.weight", "shape": [N, K], "dtype": "float16"},
        "param::embed.weight": {"is_parameter": True, "weight_name": "embed.weight", "shape": [VOCAB, K],
                                "dtype": "float16"},
        "param::odd.weight": {"is_parameter": True, "weight_name": "odd.weight", "shape": [N, 100], "dtype": "float16"},
    }
    ops = {
        "e": {"op_type": "aten::embedding", "input_tensor_ids": ["param::embed.weight", "ids"],
              "output_tensor_ids": ["h"]},
        "t": {"op_type": "aten::t", "input_tensor_ids": ["param::proj.weight"], "output_tensor_ids": ["wt"]},
        "m": {"op_type": "aten::mm", "input_tensor_ids": ["h", "wt"], "output_tensor_ids": ["y"]},
        "t2": {"op_type": "aten::t", "input_tensor_ids": ["param::odd.weight"], "output_tensor_ids": ["ot"]},
        "m2": {"op_type": "aten::mm", "input_tensor_ids": ["z", "ot"], "output_tensor_ids": ["y2"]},
    }
    index = {"tensors": {t["weight_name"]: {"size_bytes": t["shape"][0] * t["shape"][1] * 2, "shape": t["shape"],
                                            "dtype": "float16"} for t in tensors.values()}}
    for tid, shape, dtype in (("ids", [2], "int64"), ("h", [2, K], "float16"), ("wt", [K, N], "float16"),
                              ("y", [2, N], "float16"), ("z", [2, 100], "float16"), ("ot", [100, N], "float16"),
                              ("y2", [2, N], "float16")):
        tensors[tid] = {"is_parameter": False, "shape": shape, "dtype": dtype}
    graph = {"tensors": tensors, "ops": ops, "execution_order": ["e", "t", "m", "t2", "m2"],
             "inputs": ["ids", "z"], "outputs": ["y", "y2"]}
    return SimpleNamespace(graph=graph, weights_index=index)


def _twin(branch):
    """(solver, quant_price) of a twin."""
    if branch == "triton":
        from neurobrix.triton.prism import quant_price, solver
    else:
        from neurobrix.pytorch.prism import quant_price, solver
    return solver, quant_price


def _asks(mode):
    return SimpleNamespace(quantize_weights=mode)


def _loader_group(branch):
    """The input columns one int4 scale covers where each loader casts: the PyTorch twin's `quantize_tensor` default,
    the library's `quantize_weight_2d` default on the Triton side."""
    import inspect
    if branch == "pytorch":
        from neurobrix.pytorch.core.dtype.weight_quant import quantize_tensor
        return inspect.signature(quantize_tensor).parameters["group_size"].default
    from nbxtensor.weight_quant import quantize_weight_2d
    return inspect.signature(quantize_weight_2d).parameters["group_size"].default


STORED = {"proj.weight": N * K * 2, "embed.weight": VOCAB * K * 2, "odd.weight": N * 100 * 2}


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("mode", [None, "none"])
def test_an_unquantized_request_prices_every_weight_at_its_own_width(branch, mode):
    S, QP = _twin(branch)
    comp = _component()
    assert QP.weight_quant(comp, _asks(mode), "float16") is None
    assert S._consumed_weight_bytes(comp, 1.0, None) == sum(STORED.values())


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_an_int8_request_prices_the_linear_weights_its_loader_casts_at_int8(branch):
    S, QP = _twin(branch)
    comp = _component()
    q = QP.weight_quant(comp, _asks("INT8"), "float16")
    held = N * K + N * QUANT_SCALE_BYTES + N * 100 + N * QUANT_SCALE_BYTES
    assert S._consumed_weight_bytes(comp, 1.0, q) == STORED["embed.weight"] + held, \
        "the two GEMM weights at int8, the embedding table at its own width"
    # a dtype factor (stored bf16 run in fp32, say) scales the weights the cast does not take, never the held int8
    assert S._consumed_weight_bytes(comp, 2.0, q) == 2 * STORED["embed.weight"] + held


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_an_int4_request_keeps_a_weight_whose_columns_do_not_divide_by_the_group(branch):
    S, QP = _twin(branch)
    comp = _component()
    q = QP.weight_quant(comp, _asks("int4"), "float16")
    g = q.group_size
    assert g == _loader_group(branch), "the group the loader casts int4 with"
    assert K % g == 0 and 100 % g, "the cell's shapes: proj divides by the group, odd does not"
    taken = S._consumed_weight_bytes(comp, 1.0, q) - STORED["embed.weight"] - STORED["odd.weight"]
    assert taken == N * K // 2 + N * (K // g) * q.group_bytes


# Which stored dtypes each loader casts is its own rule, read and never restated: the Triton loader keeps an fp64
# weight fp64 (`stored_dtype_in_compute`) and its cast refuses it (`QUANTIZABLE_DTYPES`); the PyTorch loader converts
# every floating weight, fp64 and fp8 included, to the compute dtype (`compiled_weight_dtype`) and casts it.
CASTS = {
    "pytorch": {"float16": True, "bfloat16": True, "float32": True, "F16": True, "float64": True,
                "float8_e4m3fn": True, "int64": False, "bool": False},
    "triton": {"float16": True, "bfloat16": True, "float32": True, "F16": True, "float64": False, "int64": False},
}


@pytest.mark.parametrize("branch,stored,taken", [(b, d, t) for b, row in CASTS.items() for d, t in row.items()])
def test_each_twin_casts_the_stored_dtypes_its_loader_casts(branch, stored, taken):
    _, QP = _twin(branch)
    assert QP.casts_dtype(stored, "float16") is taken


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_weight_that_states_no_dtype_is_priced_at_its_stored_width(branch):
    """A weight the index gives no dtype is never counted as cast: priced at its stored bytes (the safe direction)."""
    S, QP = _twin(branch)
    assert QP.casts_dtype(None, "float16") is False
    comp = _component_of(None, 2)
    assert S._consumed_weight_bytes(comp, 1.0, QP.weight_quant(comp, _asks("int8"), "float16")) == N * K * 2


def _component_of(dtype, itemsize, n=N):
    """One GEMM weight [n, K] stored in `dtype`."""
    tensors = {"param::w": {"is_parameter": True, "weight_name": "w", "shape": [n, K], "dtype": dtype}}
    ops = {"t": {"op_type": "aten::t", "input_tensor_ids": ["param::w"], "output_tensor_ids": ["wt"]},
           "m": {"op_type": "aten::mm", "input_tensor_ids": ["h", "wt"], "output_tensor_ids": ["y"]}}
    graph = {"tensors": tensors, "ops": ops, "execution_order": ["t", "m"]}
    index = {"tensors": {"w": {"size_bytes": n * K * itemsize, "shape": [n, K], "dtype": dtype}}}
    return SimpleNamespace(graph=graph, weights_index=index)


def test_a_triton_fp64_weight_is_priced_at_the_width_it_is_held_dense():
    """qa probe: a 128x256 fp64 weight priced int8 (33 KB) while the Triton run holds it dense (262 KB)."""
    S, QP = _twin("triton")
    comp = _component_of("float64", 8)
    assert S._consumed_weight_bytes(comp, 1.0, QP.weight_quant(comp, _asks("int8"), "float16")) == N * K * 8


def test_a_pytorch_fp8_weight_is_priced_at_the_width_its_cast_holds():
    S, QP = _twin("pytorch")
    comp = _component_of("float8_e4m3fn", 1)
    assert S._consumed_weight_bytes(comp, 2.0, QP.weight_quant(comp, _asks("int8"), "float16")) == \
        N * K + N * QUANT_SCALE_BYTES


def test_the_pytorch_int4_rows_divide_by_every_admitted_kernel_s_tile():
    from neurobrix.pytorch.core.dtype.weight_quant import INT4_GEMMS, INT4_ROW_MULTIPLE
    tiles = {s.n_multiple for s in INT4_GEMMS.values()}
    assert tiles and all(INT4_ROW_MULTIPLE % t == 0 for t in tiles)
    assert INT4_ROW_MULTIPLE == 16, "the CPU kernel tiles 16 rows, the CUDA and MPS kernels 8"


@pytest.mark.parametrize("mode", ["int4", "int4_hadamard"])
def test_a_pytorch_int4_weight_whose_rows_the_kernel_cannot_tile_is_priced_dense(mode):
    """The runtime keeps it dense (`runtime_quant._is_eligible_linear`, CodeRabbit's [4097, 512] case)."""
    S, QP = _twin("pytorch")
    comp = _component_of("float16", 2, n=4097)
    assert S._consumed_weight_bytes(comp, 1.0, QP.weight_quant(comp, _asks(mode), "float16")) == 4097 * K * 2
    comp = _component_of("float16", 2, n=4096)
    assert S._consumed_weight_bytes(comp, 1.0, QP.weight_quant(comp, _asks(mode), "float16")) < 4096 * K * 2


@pytest.mark.parametrize("branch,compute,group_bytes", [("pytorch", "float32", 8), ("pytorch", "float16", 8),
                                                         ("pytorch", "bfloat16", 8), ("triton", "float32", 4),
                                                         ("triton", "float16", 4)])
def test_an_int4_group_is_priced_at_the_metadata_its_loader_keeps(branch, compute, group_bytes):
    """PyTorch packs a float32 scale and a float32 zero a group beside its codes; the library keeps one float32 scale."""
    S, QP = _twin(branch)
    comp = _component_of("float32", 4)
    q = QP.weight_quant(comp, _asks("int4"), compute)
    priced = S._consumed_weight_bytes(comp, 1.0, q)
    assert priced == N * K // 2 + N * (K // q.group_size) * group_bytes


UNREAD = 2 * MB      # a block weight the shards hold and the graph never reads (the loaders skip it)


def _blocks():
    """`parse_blocks`' answer for `_component`: proj and an unread weight are block 0, the embedding and odd are
    non-block (MB on disk; the parser reads every key of the shards)."""
    return {"blocks": {0: ["proj.weight", "layers.0.unread.weight"]},
            "block_sizes": {0: (STORED["proj.weight"] + UNREAD) / MB},
            "kv_layers": {0: 1},
            "non_block_keys": ["embed.weight", "odd.weight"],
            "non_block_mb": (STORED["embed.weight"] + STORED["odd.weight"]) / MB}


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_each_card_of_a_block_scatter_holds_its_own_weights_at_their_held_width(branch, monkeypatch):
    """One ratio over a component that mixes cast and dense weights priced the dense embedding below its width; an
    unread weight left in the parsed blocks diluted every card's share."""
    S, QP = _twin(branch)
    comp = _component()
    q = QP.weight_quant(comp, _asks("int8"), "float16")
    mem = S.ComponentMemory(component_name="lm", weight_bytes=S._consumed_weight_bytes(comp, 1.0, q),
                            activation_bytes=0, overhead_bytes=0, weight_quant=q)
    solver = S.PrismSolver()
    monkeypatch.setattr(solver, "_parse_blocks", lambda container, name: _blocks())
    shard_map = {"proj.weight": "cuda:1", "embed.weight": "cuda:0", "odd.weight": "cuda:0"}
    by_card, _ = solver._fgp_per_card_weights_bytes(object(), "lm", mem, shard_map)
    assert abs(by_card["cuda:1"] - (N * K + N * QUANT_SCALE_BYTES)) <= 1, "the cast block at int8"
    assert abs(by_card["cuda:0"] - (STORED["embed.weight"] + N * 100 + N * QUANT_SCALE_BYTES)) <= 1, \
        "the embedding at its own width beside the cast odd weight"
    assert QP.blocks_at_held_width(_blocks(), None) == _blocks()


class _Placed(Exception):
    pass


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_pipeline_fill_reads_the_component_s_blocks_at_their_held_width(branch, monkeypatch):
    """The pipeline fill scales the blocks it places by one ratio: it must read them through `blocks_at_held_width`
    with the component's cast (seam: the first read raises, carrying what it was handed)."""
    S, QP = _twin(branch)
    q = QP.weight_quant(_component(), _asks("int8"), "float16")
    mem = S.ComponentMemory(component_name="lm", weight_bytes=64 * 1024 * MB, activation_bytes=0, overhead_bytes=0,
                            weight_quant=q)
    solver = S.PrismSolver()
    monkeypatch.setattr(solver, "_parse_blocks", lambda container, name: _blocks())

    def seen(blocks, quant):
        raise _Placed(blocks, quant)
    monkeypatch.setattr(QP, "blocks_at_held_width", seen)
    cards = [SimpleNamespace(device_string=f"cuda:{i}", capacity_mb=16000.0, external_used_mb=0.0, spec=None)
             for i in range(2)]
    with pytest.raises(_Placed) as hit:
        solver._try_pipeline_parallel([("lm", mem)], {"lm": mem}, cards, {}, None, object())
    assert hit.value.args == (_blocks(), q)


def test_the_triton_arena_lays_out_only_the_weights_the_cast_leaves_dense():
    """A quantized weight is held in its own buffers (NBXQ1), not in the component's arena."""
    S, QP = _twin("triton")
    comp = _component()
    q = QP.weight_quant(comp, _asks("int8"), "float16")
    assert set(QP.quantized_held_bytes(S._consumed_weights(comp), q)) == {"proj.weight", "odd.weight"}
    assert S._held_weight_sizes(comp, "float16", quant=q) == [VOCAB * K * 2], "the arena holds the embedding alone"
    assert len(S._held_weight_sizes(comp, "float16", quant=None)) == 3


# ───────────────────────────── the planner prices the request (card-free) ─────────────────────────────

def _container(comp):
    from unittest.mock import MagicMock
    container = MagicMock()
    container.cache_path = None
    container.get_shard_sizes.return_value = {}
    container.get_manifest.return_value = {"model_name": "a toy", "family": "llm",
                                           "components": {comp.name: {"role": "language_model"}}}
    container.get_components.return_value = [comp]
    return container


def _priced(branch, mode, solver_mode, monkeypatch=None, routed=()):
    """The planner's own memory pass (`PrismSolver._compute_memory`, what `solve_smart` prices each rung with) on a
    toy component, for a request that asks `mode`."""
    S, _ = _twin(branch)
    if branch == "triton":
        from neurobrix.triton.prism.loader import load_profile
        from neurobrix.triton.prism.profiler import InputConfig
    else:
        from neurobrix.pytorch.prism.loader import load_profile
        from neurobrix.pytorch.prism.profiler import InputConfig
    comp = _component()
    comp.name = "lm"
    if routed:      # an expert store's routed experts, as `read_expert_topology` names them
        import neurobrix.triton.prism.expert_topology as ET
        topo = SimpleNamespace(layers=[SimpleNamespace(expert_weight_names=tuple(routed))])
        monkeypatch.setattr(ET, "read_expert_topology", lambda *a, **k: topo)
    solver = S.PrismSolver()
    solver._mode = solver_mode
    container = _container(comp)
    request = InputConfig(batch_size=1, seq_len=2, quantize_weights=mode)
    return solver._compute_memory(container, [comp], request, load_profile("v100-16g"),
                                  component_dtypes={"lm": "float16"})["lm"]


@pytest.fixture
def cuda_mm_dtype(monkeypatch):
    """Pin the registrations the PyTorch int8 route reads to a CUDA torch with `aten::mm.dtype` (torch 2.14's), so a
    cell's route never depends on the torch build it runs under; the routes read under it are cleared after."""
    from neurobrix.pytorch.core.dtype import weight_quant as wq

    def _answer(op, device, overload="default"):
        return device == "cuda" and (overload == "default" or f"{op}.{overload}" == "mm.dtype")
    monkeypatch.setattr(wq, "_registered", _answer)
    wq.int8_gemm_route.cache_clear()
    yield
    wq.int8_gemm_route.cache_clear()


@pytest.mark.parametrize("branch,solver_mode", [
    pytest.param("pytorch", "compiled", marks=pytest.mark.branch_side("pytorch")),
    pytest.param("triton", "triton", marks=pytest.mark.branch_side("triton"))])
@pytest.mark.usefixtures("branch_side")
def test_the_planner_prices_an_int8_request_at_the_held_width(branch, solver_mode, request):
    if branch == "pytorch":
        request.getfixturevalue("cuda_mm_dtype")
    dense = _priced(branch, None, solver_mode)
    int8 = _priced(branch, "int8", solver_mode)
    held = N * K + N * QUANT_SCALE_BYTES + N * 100 + N * QUANT_SCALE_BYTES
    # on a CUDA card at fp16 (this torch registering aten::mm.dtype for CUDA) the PyTorch int8 GEMM casts one whole
    # weight to fp16 and, as a GEMV of at most 4 rows, stores its product in fp32 ("cast_fp32_out"); a larger GEMM
    # scales the weight in fp32 in three slices ("dequantize"): the route of the largest one (`proj` [N, K]) that
    # holds most is priced once beside the held ones, whatever the request's tokens
    transient = max(N * K * 2 + N * 4 * 4, -(-N // 3) * K * 6) if branch == "pytorch" else 0
    assert dense.weight_bytes == sum(STORED.values())
    assert int8.weight_bytes == STORED["embed.weight"] + held + transient, \
        f"[{branch}] the plan priced {int8.weight_bytes} B"
    # the planner's memory carries the cast it priced, so a block placement reads each cast weight at its held width
    _, QP = _twin(branch)
    assert dense.weight_quant is None and int8.weight_quant.mode == "int8"
    assert QP.blocks_at_held_width(_blocks(), int8.weight_quant)["block_sizes"][0] * MB == pytest.approx(N * K + N * 4)


@pytest.mark.usefixtures("branch_side")
@pytest.mark.branch_side("pytorch")
@pytest.mark.parametrize("compute, transients", [
    ("float16", ((1, 2, 16), (3, 6, 0))), ("bfloat16", ((1, 2, 16), (3, 6, 0))), ("float32", ((2, 4, 0),))])
@pytest.mark.parametrize("rows", [N, N + 1])
def test_the_pytorch_gpt_fast_transient_is_priced_at_its_largest_row_slice(compute, transients, rows, cuda_mm_dtype):
    """On a CUDA card the int8 GEMM casts its weight in `cast_slices` row slices, one held at a time, and a half GEMV
    stores its at most 4 rows in fp32: the plan prices the route of the largest cast weight that holds most, its
    largest slice (the last partial slice rounded up) and its widened output."""
    from neurobrix.pytorch.prism import quant_price as QP
    comp = _component()
    comp.graph["tensors"]["param::proj.weight"]["shape"] = [rows, K]
    quant = QP.weight_quant(comp, _asks("int8"), compute, device_type="cuda")
    assert quant.transients == transients
    entries = [("proj.weight", rows * K * 2, (rows, K), "float16"), ("odd.weight", N * 100 * 2, (N, 100), "float16")]
    held = {"proj.weight": rows * K, "odd.weight": N * 100}
    assert QP.gemm_transient_bytes(entries, quant, held) == max(-(-rows // s) * K * b + rows * o
                                                               for s, b, o in transients)


@pytest.mark.usefixtures("branch_side")
@pytest.mark.branch_side("triton")
def test_the_triton_planner_s_arena_leaves_out_the_cast_weights():
    from nbxtensor.memory import arena_layout
    dense = _priced("triton", None, "triton")
    int8 = _priced("triton", "int8", "triton")
    assert dense.arena_bytes == arena_layout(list(STORED.values())).total_bytes
    assert int8.arena_bytes == arena_layout([STORED["embed.weight"]]).total_bytes
    if dense.held_peak_bytes is not None:
        cast = N * K + N * QUANT_SCALE_BYTES + N * 100 + N * QUANT_SCALE_BYTES
        assert int8.held_peak_bytes - int8.arena_bytes - cast == dense.held_peak_bytes - dense.arena_bytes, \
            "the allocator's peak keeps the cast weights held apart from the arena"


@pytest.mark.usefixtures("branch_side")
@pytest.mark.branch_side("triton")
def test_the_triton_planner_s_dense_arena_beside_an_expert_store_leaves_out_the_cast_weights(monkeypatch):
    from nbxtensor.memory import arena_layout
    int8 = _priced("triton", "int8", "triton", monkeypatch, routed=("odd.weight",))
    assert int8.dense_arena_bytes == arena_layout([STORED["embed.weight"]]).total_bytes, \
        "the dense part less the routed experts and less the cast weights"


# ───────────────────────────── the request reaches the plan ─────────────────────────────

@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_input_config_carries_the_request_s_weight_quantization(branch):
    if branch == "triton":
        from neurobrix.triton.prism.profiler import InputConfig
    else:
        from neurobrix.pytorch.prism.profiler import InputConfig
    assert InputConfig().quantize_weights is None
    assert InputConfig(quantize_weights="int8").quantize_weights == "int8"


@pytest.mark.usefixtures("branch_side")
@pytest.mark.branch_side("pytorch")
@pytest.mark.parametrize("flag,expect", [([], None), (["--quantize-weights", "int8"], "int8")])
def test_a_run_request_s_input_config_reads_its_quantize_weights_flag(tmp_path, flag, expect):
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import request_input_config
    from neurobrix.pytorch.prism import quant_price as QP
    args = create_parser().parse_args(["run", "--model", "m", "--prompt", "hi", "--compiled", *flag])
    (tmp_path / "topology.json").write_text('{"flow": {"type": "a flow of one pass"}}')
    cfg = request_input_config(args, {"model_name": "m", "family": "llm", "dtype": "float16"}, "llm", tmp_path)
    q = QP.weight_quant(_component(), cfg, "float16")
    assert (q.mode if q else None) == expect


class _Stop(Exception):
    pass


def _served_config(tmp_path, monkeypatch, quantize_weights):
    """The InputConfig `InferenceEngine.load` plans with: the model lookup, the container, the profile and the declared
    sub-components are stand-ins, and `solve_served` records the config and stops the load there."""
    import json
    (tmp_path / "components").mkdir()
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps({"dtype": "float16", "max_tokens": 32}))
    (tmp_path / "topology.json").write_text('{"flow": {"type": "a flow of one pass"}}')
    import neurobrix.cli.utils as U
    import neurobrix.nbx as NBX
    import neurobrix.pytorch.prism.loader as L
    import neurobrix.pytorch.prism.served_prefill as SP
    monkeypatch.setattr(U, "find_model", lambda name: tmp_path)
    monkeypatch.setattr(NBX.NBXContainer, "load", staticmethod(lambda p: SimpleNamespace(
        _cache_path=tmp_path, cache_path=tmp_path, has_preloaded_plan_metadata=False,
        get_manifest=lambda: {"family": "llm", "model_name": "a model"}, get_neural_components=lambda: [])))
    monkeypatch.setattr("neurobrix.core.runtime.loader.NBXRuntimeLoader.load", lambda self, path: SimpleNamespace())
    monkeypatch.setattr(L, "launch_profile", lambda *a, **k: SimpleNamespace())
    seen = []

    def record(container, hw, input_config, mode):
        seen.append(input_config)
        raise _Stop()
    monkeypatch.setattr(SP, "solve_served", record)
    from neurobrix.serving.engine import InferenceEngine
    with pytest.raises(_Stop):
        InferenceEngine("a model", "any-profile", "compiled", quantize_weights=quantize_weights).load()
    return seen[0]


@pytest.mark.usefixtures("branch_side")
@pytest.mark.branch_side("pytorch")
@pytest.mark.parametrize("asked,expect", [("none", None), ("int8", "int8"), ("int4", "int4")])
def test_a_served_model_is_planned_with_the_daemon_s_weight_quantization(tmp_path, monkeypatch, asked, expect):
    from neurobrix.pytorch.prism import quant_price as QP
    cfg = _served_config(tmp_path, monkeypatch, asked)
    q = QP.weight_quant(_component(), cfg, "float16")
    assert (q.mode if q else None) == expect, f"the served plan was handed {cfg.quantize_weights!r}"


# ───────────────────────────── the rack's model, on the rack's card ─────────────────────────────

MODEL = "Qwen2.5-Coder-7B-Instruct"


def _plan(mode, monkeypatch):
    from neurobrix.nbx import NBXContainer
    from tests.unit.prism._pinned_machine import (V100_16GB, container_root, no_door, pin_dedicated_card, pin_host,
                                                  pin_no_calibration, profile)
    root = container_root(MODEL)
    if not (root / "topology.json").exists():
        pytest.skip(f"{MODEL} is not installed here")
    no_door(monkeypatch)
    pin_host(monkeypatch, 257530, 200000, "the rack's host, idle")
    pin_dedicated_card(monkeypatch, 16151, 306, "the rack's 16 GB card, the cell's own")
    pin_no_calibration(monkeypatch)
    if mode == "triton":
        from neurobrix.triton.prism import PrismSolver
        import neurobrix.triton.prism.loader as loader
    else:
        from neurobrix.pytorch.prism import PrismSolver
        import neurobrix.pytorch.prism.loader as loader
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import request_input_config
    c = NBXContainer.load(str(root))
    man = c.get_manifest() or {}
    flag = {"triton": "--triton", "compiled": "--compiled"}[mode]
    args = create_parser().parse_args(["run", "--model", MODEL, "--prompt", "hi", "--max-tokens", "96",
                                       "--quantize-weights", "int8", flag])
    cfg = request_input_config(args, man, man.get("family"), c.cache_path)
    return PrismSolver().solve_smart(c, profile(V100_16GB, loader), cfg, mode=mode)


@pytest.mark.parametrize("mode", [pytest.param("compiled", marks=pytest.mark.branch_side("pytorch")),
                                  pytest.param("triton", marks=pytest.mark.branch_side("triton"))])
@pytest.mark.usefixtures("branch_side")
def test_the_rack_s_7b_int8_is_planned_whole_on_a_16_gb_card(monkeypatch, mode):
    plan = _plan(mode, monkeypatch)
    weights_mb = sum(m.weight_mb for m in plan.component_memory.values())
    # the run holds 7 788 MB (model 7 268 + head 520); the plan adds the 56 rotary tables (448 MB) the compiled loader
    # does not hold, an over-estimate in the safe direction and the same with or without quantization. At fp16 the
    # plan priced 14 974 MB. On the compiled branch a V100 at fp16 runs the int8 GEMM by casting one whole weight to
    # fp16 (the gpt-fast route): each component prices its largest cast weight once, the head's 152064 x 3584
    # (1 040 MB) and the model's largest MLP weight 18944 x 3584 (130 MB).
    transient_mb = {"compiled": 1040 + 130, "triton": 0}[mode]
    assert weights_mb < 8300 + transient_mb, \
        f"[{mode}] the plan priced {weights_mb:.0f} MB of weights; the run holds 7 788 MB + {transient_mb} MB transient"
    assert plan.strategy in {"single_gpu", "single_gpu_lifecycle"}, f"[{mode}] planned {plan.strategy!r}"


HALF_ROUTES = ((1, 2, 16), (3, 6, 0))     # the GEMV's one fp16 slice and 4 fp32 rows a column; "dequantize"'s three


@pytest.mark.parametrize("device_type, compute, keys, transients", [
    ("cuda", "float16", {"CUDA", "mm.dtype@CUDA"}, HALF_ROUTES), ("cuda", "bfloat16", {"CUDA", "mm.dtype@CUDA"}, HALF_ROUTES),
    ("cuda", "float32", {"CUDA", "mm.dtype@CUDA"}, ((2, 4, 0),)), ("cuda", "float16", {"CUDA"}, ((3, 6, 0),)),
    ("cpu", "bfloat16", {"CPU"}, ()), ("mps", "bfloat16", {"MPS"}, ()), ("mps", "float16", set(), ((3, 6, 0),)),
    ("cpu", "float16", {"CPU"}, ((3, 6, 0),)), ("mps", "float16", {"MPS"}, ((3, 6, 0),)),
    (None, "float16", {"CUDA"}, ()),
])
@pytest.mark.parametrize("tokens", [2, 1024])
def test_a_pytorch_int8_gemm_that_casts_its_weight_prices_the_largest_cast_weight_beside_the_held_ones(
        device_type, compute, keys, transients, tokens, monkeypatch):
    """A gpt-fast route (`weight_quant.int8_gemm_route`) holds its weight cast in row slices while it runs, and on
    "cast_fp32_out" (a GEMV, at most 4 rows) its product in fp32: the route of the largest GEMM (here `odd` [N, 100]
    and `proj` [N, K]: proj) that holds most is priced once beside the held int8 weights, where the planned device
    takes it, and nowhere else. The request's tokens never widen it: a 1024-token prefill takes "dequantize"."""
    from neurobrix.pytorch.core.dtype import weight_quant as wq
    from neurobrix.pytorch.core.dtype.weight_quant import int8_gemm_route

    def _answer(op, device, overload="default"):
        key = wq._DISPATCH_KEYS.get(device)
        return (key in keys) if overload == "default" else (f"{op}.{overload}@{key}" in keys)
    monkeypatch.setattr(wq, "_registered", _answer)
    int8_gemm_route.cache_clear()
    try:
        S, QP = _twin("pytorch")
        comp = _component()
        q = QP.weight_quant(comp, SimpleNamespace(quantize_weights="int8", batch_size=1, seq_len=tokens), compute,
                            device_type)
        assert q.transients == transients
        held = N * K + N * QUANT_SCALE_BYTES + N * 100 + N * QUANT_SCALE_BYTES
        transient = max((-(-N // s) * K * b + N * o for s, b, o in transients), default=0)
        assert S._consumed_weight_bytes(comp, 1.0, q) == STORED["embed.weight"] + held + transient
    finally:
        int8_gemm_route.cache_clear()


@pytest.mark.parametrize("mode, device_type, compute, transients", [
    ("int4", "cpu", "float16", ((2, 1, 0),)), ("int4", "mps", "float16", ((2, 1, 0),)), ("int4", "cpu", "bfloat16", ()),
    ("int4", "cpu", "float32", ()), ("int4", "cuda", "bfloat16", ()), ("int4", None, "float16", ()),
    ("int4_hadamard", "cpu", "bfloat16", ((2, 1, 0),)), ("int4_hadamard", "cpu", "float32", ((2, 1, 0),)),
    ("int4_hadamard", "cuda", "bfloat16", ((2, 1, 0),)), ("int4_hadamard", None, "bfloat16", ()),
])
def test_a_pytorch_int4_gemm_run_in_row_blocks_prices_a_row_block_beside_the_held_weights(
        mode, device_type, compute, transients):
    """An int4 GEMM whose activation the cpu/mps kernel runs in fp32 (fp16), or that is rotated first (int4_hadamard),
    runs in row blocks (`weight_quant.int4_gemm_transients`): each block's copies hold at most the packed codes' bytes,
    ceil(N / 2) x K, priced once beside the held int4 weight; an activation the kernel reads unrotated holds none."""
    S, QP = _twin("pytorch")
    comp = _component_of("float16", 2)
    q = QP.weight_quant(comp, SimpleNamespace(quantize_weights=mode, batch_size=1, seq_len=1024), compute,
                        device_type)
    assert q.transients == transients
    held = quantized_weight_bytes([N, K], "int4", q.group_size, q.group_bytes)
    block = -(-N // 2) * K if transients else 0
    assert S._consumed_weight_bytes(comp, 1.0, q) == held + block


def test_a_short_weight_is_priced_at_the_route_past_the_cut_where_that_route_holds_more_than_the_gemv(monkeypatch):
    """A weight of 4 output rows (N 4, K 512) under fp16 with `aten::mm.dtype`: the GEMV casts one slice of 4 rows (4 x
    512 x 2 bytes) and widens 4 rows of 4 fp32 bytes a column (64 bytes), 4160 bytes; "dequantize" casts ceil(4 / 3) =
    2 rows at 6 bytes an element, 6144 bytes. The second entry holds more, and is the one priced: a price read from
    the GEMV entry alone is short."""
    from neurobrix.pytorch.core.dtype import weight_quant as wq
    from neurobrix.pytorch.core.dtype.weight_quant import int8_gemm_route

    keys = {"CUDA", "mm.dtype@CUDA"}
    monkeypatch.setattr(wq, "_registered", lambda op, device, overload="default": (
        wq._DISPATCH_KEYS.get(device) in keys if overload == "default" else f"{op}.{overload}@CUDA" in keys))
    int8_gemm_route.cache_clear()
    try:
        S, QP = _twin("pytorch")
        comp = _component_of("float16", 2, n=4)
        q = QP.weight_quant(comp, SimpleNamespace(quantize_weights="int8", batch_size=1, seq_len=2), "float16", "cuda")
        assert q.transients == HALF_ROUTES
        gemv, past = (-(-4 // s) * K * b + 4 * o for s, b, o in HALF_ROUTES)
        assert (gemv, past) == (4160, 6144)
        assert S._consumed_weight_bytes(comp, 1.0, q) == 4 * K + 4 * QUANT_SCALE_BYTES + past
    finally:
        int8_gemm_route.cache_clear()


def test_the_planned_device_type_is_read_from_the_profile_s_smallest_device():
    _, QP = _twin("pytorch")
    dev = lambda brand, mb: SimpleNamespace(brand=brand, memory_mb=mb)  # noqa: E731
    assert QP.planned_device_type(None) is None
    assert QP.planned_device_type(SimpleNamespace(devices=[])) == "cpu"
    assert QP.planned_device_type(SimpleNamespace(devices=[dev("nvidia", 32000), dev("amd", 16000)])) == "cuda"
    assert QP.planned_device_type(SimpleNamespace(devices=[dev("apple", 48000)])) == "mps"
