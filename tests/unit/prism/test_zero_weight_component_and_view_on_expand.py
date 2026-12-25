"""A component whose graph reads no weight is planned and loaded at none, and a view taken on an `expand` or a view the
engine copies is counted as the engine holds it - both branches of Prism and the executor.

CogVideoX-2b (main 3a6a4fa50): `vae_encoder_tail` runs 9 ops that read no parameter, its graph names the 436 parameters
of the VAE whose index (822.4 MB) it shares, every key outside a block. `_consumed_weights` answered None for \"no weight
read\" (the same answer as \"cannot say\"), so the Triton plan carried no `arena_bytes` and was refused on Metal (`ZERO
FALLBACK: 'vae_encoder_tail' carries no arena_bytes`), and `GraphExecutor.consumed_weight_names` answered None (\"load
everything\"). Answering the empty set alone was not enough: both readers added every non-block key of the index, the
token table and head a flow reads by name, to EVERY component - the whole VAE for a tail that reads none, the decoder's
weights for the encoder. They are added now only for a component the container declares the flow reads
(`flow_reads.components_read_by_the_flow`), one rule for the plan and the load; a container without a flow keeps the
whole-executor rule.

The walks of a value's buffer (`LayerPartitioner._value_intervals`, `ActivationProfiler._check_op_overflow`) take the
rule of `liveness.ViewStorage.made`: a view or a stride-0 broadcast (`STORAGE_SHARERS`) of a live value lives in its
root's buffer, unless the engine copies what it shows (`OperandLayouts.is_copied_by`). Before, an `expand` held a
0-byte buffer of its own, a view on it extended the expand's life and not its root's, and a view the library copies
(an expand on the last axis seen flat) counted no bytes.

SEEN RED (2026-12-24, each mutant on this tree): `_consumed_weights` back to `if not seen: return None` (both twins),
its non-block loop without `flow_reads`, `consumed_weight_names` back to `if not consumed: return None`,
`_consumed_in_loader_space` passing `self._flow_reads_weights`, `_stage_weights` without the speech models,
`_value_intervals` back to `VIEW_OP_TYPES` alone or without `is_copied_by`, and `_check_op_overflow` counting no view.

Run: CUDA_VISIBLE_DEVICES= PYTHONPATH=src:. python -m pytest -q tests/unit/prism/test_zero_weight_component_and_view_on_expand.py
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from neurobrix.core.runtime.flow_reads import index_of, read_by_the_flow
from neurobrix.core.runtime.graph_executor import GraphExecutor

MB = 1024 * 1024
BRANCHES = ("pytorch", "triton")

# the VAE's index, shared by its decoder, its encoder and the encoder's tail: every key outside a block
VAE = {"decoder.conv_in.weight": 300, "decoder.conv_in.bias": 20, "encoder.conv_in.weight": 500,
       "encoder.conv_in.bias": 40}


def _solver(branch):
    if branch == "triton":
        from neurobrix.triton.prism import solver
    else:
        from neurobrix.pytorch.prism import solver
    return solver


def _vae_component(name, reads=(), named=True):
    """A component of the VAE: its graph names every VAE parameter and its ops read `reads` of them."""
    tid_of = (lambda k: f"param::{k}") if named else (lambda k: f"w::{k}")
    tensors = {tid_of(k): {"is_parameter": True, "shape": [b // 2], "dtype": "float16",
                           **({"weight_name": k} if named else {})} for k, b in VAE.items()}
    tensors["input::x"] = {"is_parameter": False, "shape": [4, 8], "dtype": "float16"}
    tensors["y"] = {"is_parameter": False, "shape": [4, 8], "dtype": "float16"}
    ops = {"neg": {"op_type": "aten::neg", "input_tensor_ids": ["input::x"], "output_tensor_ids": ["y"]}}
    order = ["neg"]
    for i, k in enumerate(reads):
        tensors[f"o{i}"] = {"is_parameter": False, "shape": [4, 8], "dtype": "float16"}
        ops[f"mul{i}"] = {"op_type": "aten::mul", "input_tensor_ids": ["y", tid_of(k)], "output_tensor_ids": [f"o{i}"]}
        order.append(f"mul{i}")
    graph = {"tensors": tensors, "ops": ops, "execution_order": order, "input_tensor_ids": ["input::x"],
             "output_tensor_ids": ["y"], "component_name": name}
    index = {"tensors": {k: {"size_bytes": b, "shape": [b // 2], "dtype": "float16"} for k, b in VAE.items()}}
    return SimpleNamespace(name=name, graph=graph, weights_index=index)


# ───────────────────────────── Prism: no weight read is not "unknown" ─────────────────────────────

@pytest.mark.parametrize("branch", BRANCHES)
def test_a_graph_that_reads_no_weight_consumes_none_unless_a_flow_reads_its_component(branch):
    S = _solver(branch)
    tail = _vae_component("vae_encoder_tail")
    assert S._consumed_weights(tail, flow_reads=False) == []
    assert S._consumed_weight_bytes(tail, 1.0, flow_reads=False) == 0
    # a component a flow reads by name keeps the whole-executor rule: every non-block key
    assert S._consumed_weight_bytes(tail, 1.0) == sum(VAE.values())


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_component_the_flow_does_not_read_is_priced_at_what_its_graph_reads(branch):
    S = _solver(branch)
    vae = _vae_component("vae", reads=("decoder.conv_in.weight", "decoder.conv_in.bias"))
    assert {e[0] for e in S._consumed_weights(vae, flow_reads=False)} == {"decoder.conv_in.weight",
                                                                           "decoder.conv_in.bias"}
    assert S._consumed_weight_bytes(vae, 1.0, flow_reads=False) == 320
    assert S._consumed_weight_bytes(vae, 1.0, flow_reads=True) == sum(VAE.values())


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_parameter_the_graph_does_not_name_cannot_be_joined_to_the_index(branch):
    S = _solver(branch)
    unnamed = _vae_component("vae", reads=("decoder.conv_in.weight",), named=False)
    assert S._consumed_weights(unnamed) is None
    assert S._consumed_weight_bytes(unnamed, 1.0, flow_reads=False) is None
    # without an index, the graph's own shape sizes it, under the tensor id
    alone = SimpleNamespace(graph=unnamed.graph, weights_index=None)
    assert S._consumed_weights(alone) == [("w::decoder.conv_in.weight", 300, [150], "float16")]


def test_the_triton_arena_of_a_component_that_reads_no_weight_is_empty():
    from nbxtensor.memory import arena_layout
    S = _solver("triton")
    tail = _vae_component("vae_encoder_tail")
    held = S._held_weight_sizes(tail, "float16", flow_reads=False)
    assert held == [] and arena_layout(held).total_bytes == 0
    assert S.PrismSolver._arena_mb_of("vae_encoder_tail", SimpleNamespace(arena_bytes=0), "arena_bytes") == 0.0
    assert len(S._held_weight_sizes(tail, "float16")) == len(VAE)
    assert S._held_weight_sizes(_vae_component("vae", named=False, reads=("encoder.conv_in.weight",)),
                                "float16") is None


# ───────────────────────────── the container says which components a flow reads ─────────────────────────────

def _container_dir(root, topology, components):
    root.mkdir(parents=True, exist_ok=True)
    if topology is not None:
        (root / "topology.json").write_text(json.dumps(topology))
    for comp in components:
        d = root / "components" / comp.name
        d.mkdir(parents=True, exist_ok=True)
        (d / "weights_index.json").write_text(json.dumps(comp.weights_index))
        (d / "graph.json").write_text(json.dumps(comp.graph))
    return root


DIFFUSION = {"flow": {"type": "iterative_process"},
             "components": {"vae": {}, "vae_encoder": {}, "vae_encoder_tail": {}}}
DECODER = {"flow": {"type": "autoregressive_generation", "generation": {"lm_component": "lm", "head_component": None}},
           "components": {"lm": {"token_embedding": {"component": "lm", "weight": "decoder.conv_in.weight",
                                                "scale": 1.0}}}}


def _toy_container(comp, cache_path):
    container = MagicMock()
    container.cache_path = cache_path
    container.get_shard_sizes.return_value = {comp.name: {"shard_0.safetensors": 10 ** 9}}
    container.get_manifest.return_value = {"model_name": "a toy", "family": "video",
                                           "components": {comp.name: {"role": "vae"}}}
    container.get_components.return_value = [comp]
    return container


def _planned(branch, comp, cache_path):
    """The planner's own memory pass (`PrismSolver._compute_memory`) on `comp`, Triton engine."""
    S = _solver(branch)
    if branch == "triton":
        from neurobrix.triton.prism.loader import load_profile
        from neurobrix.triton.prism.profiler import InputConfig
    else:
        from neurobrix.pytorch.prism.loader import load_profile
        from neurobrix.pytorch.prism.profiler import InputConfig
    solver = S.PrismSolver()
    solver._mode = "triton" if branch == "triton" else "compiled"
    return solver, solver._compute_memory(_toy_container(comp, cache_path), [comp], InputConfig(batch_size=1),
                                          load_profile("v100-16g"), component_dtypes={comp.name: "float16"})[comp.name]


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_plan_prices_a_tail_that_reads_no_weight_at_none(branch, tmp_path):
    tail = _vae_component("vae_encoder_tail")
    root = _container_dir(tmp_path, DIFFUSION, [tail])
    solver, mem = _planned(branch, tail, root)
    assert read_by_the_flow(DIFFUSION, index_of(root)) == frozenset()
    assert mem.weight_bytes == 0, "the tail reads no weight and no flow reads it"
    if branch == "triton":
        assert mem.arena_bytes == 0
        assert solver._arena_mb_of("vae_encoder_tail", mem, "arena_bytes") == 0.0


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_plan_keeps_the_non_block_weights_where_the_flow_reads_them_or_no_flow_is_declared(branch, tmp_path):
    lm = _vae_component("lm")
    read = _container_dir(tmp_path / "read", DECODER, [lm])
    solver, mem = _planned(branch, lm, read)
    assert read_by_the_flow(DECODER, index_of(read)) == frozenset({"lm"})
    assert mem.weight_bytes == sum(VAE.values())
    # no topology: the whole-executor rule
    solver, mem = _planned(branch, lm, None)
    assert read_by_the_flow({"components": {"lm": {}}}, index_of(read)) is None
    assert mem.weight_bytes == sum(VAE.values())


def test_every_speech_model_a_request_may_choose_reads_the_speech_stage_weights():
    """chatterbox: `t3_mtl23ls_v2` runs in `t3_cfg`'s place (`speech_model.as_asked`) and the flow reads the stage's
    `auxiliary_weights` from it; its executor must hold them."""
    from neurobrix.core.runtime.flow_reads import components_read_by_the_flow
    aux = {"text_emb": "text_token_embed.weight"}
    topology = {"flow": {"type": "tts_llm",
                         "generation": {"lm_component": "t3_cfg", "head_component": None},
                         "stages": [{"component": "ve", "role": "speaker_embedding"},
                                    {"component": "t3_cfg", "role": "speech_lm", "auxiliary_weights": aux}],
                         "audio": {"stages": [{"component": "t3_cfg", "auxiliary_weights": aux}]},
                         "multilingual": {"models": {"v2": {"speech_lm": "t3_mtl23ls_v2", "cond_encoder": "c2"}},
                                          "default_model": "v2", "tokenizer": "tok"}},
                "components": {"ve": {}, "t3_cfg": {}, "t3_mtl23ls_v2": {}, "c2": {}}}
    assert components_read_by_the_flow(topology, lambda name: {}) == frozenset({"t3_cfg", "t3_mtl23ls_v2"})


# ───────────────────────────── the executor loads what the plan priced ─────────────────────────────

def _executor(comp, root):
    ex = GraphExecutor.__new__(GraphExecutor)
    ex._dag = comp.graph
    ex._component_name, ex._cache_path = comp.name, None if root is None else str(root)
    return ex


def test_a_graph_that_reads_no_weight_consumes_the_empty_set_and_an_unnamed_one_is_unknown():
    assert _executor(_vae_component("vae_encoder_tail"), None).consumed_weight_names() == set()
    assert _executor(_vae_component("vae", reads=("decoder.conv_in.weight",)), None).consumed_weight_names() == \
        {"decoder.conv_in.weight"}
    assert _executor(_vae_component("vae", reads=("decoder.conv_in.weight",), named=False),
                     None).consumed_weight_names() is None


@pytest.mark.parametrize("branch", BRANCHES)
def test_param_prefix_and_source_weight_are_consumed_without_is_parameter(branch):
    """A graph that marks a weight via `source == 'weight'` or `param::*` (without `is_parameter: True`)
    is bound by the executor and must be counted by both `consumed_weight_names` and `_consumed_weights`;
    an inline `param::constant_T_0` with `constant: True` is not a stored weight."""
    S = _solver(branch)
    graph = {
        "tensors": {
            "input::x": {"shape": [2, 3], "dtype": "float32"},
            "param::block.0.attn.query.weight": {
                "source": "weight", "weight_name": "block.0.attn.query.weight", "shape": [3, 3], "dtype": "float32",
            },
            "param::block.0.attn.key.weight": {"shape": [3, 3], "dtype": "float32"},
            "w_val": {"source": "weight", "weight_name": "block.0.attn.value.weight", "shape": [3, 3], "dtype": "float32"},
            "param::constant_T_0": {"constant": True, "constant_data": "AA==", "shape": [3], "dtype": "float32"},
            "o0": {"shape": [2, 3], "dtype": "float32"},
            "o1": {"shape": [2, 3], "dtype": "float32"},
            "o2": {"shape": [2, 3], "dtype": "float32"},
            "o3": {"shape": [2, 3], "dtype": "float32"},
        },
        "ops": {
            "m0": {"op_type": "aten::mm", "input_tensor_ids": ["input::x", "param::block.0.attn.query.weight"], "output_tensor_ids": ["o0"]},
            "m1": {"op_type": "aten::mm", "input_tensor_ids": ["o0", "param::block.0.attn.key.weight"], "output_tensor_ids": ["o1"]},
            "m2": {"op_type": "aten::mm", "input_tensor_ids": ["o1", "w_val"], "output_tensor_ids": ["o2"]},
            "a3": {"op_type": "aten::add", "input_tensor_ids": ["o2", "param::constant_T_0"], "output_tensor_ids": ["o3"]},
        },
        "execution_order": ["m0", "m1", "m2", "a3"],
        "input_tensor_ids": ["input::x"],
        "output_tensor_ids": ["o3"],
        "component_name": "dit",
    }
    expected = {"block.0.attn.query.weight", "block.0.attn.key.weight", "block.0.attn.value.weight"}
    index = {"tensors": {k: {"size_bytes": 36, "shape": [3, 3], "dtype": "float32"} for k in expected}}
    comp = SimpleNamespace(name="dit", graph=graph, weights_index=index)
    assert _executor(comp, None).consumed_weight_names() == expected
    assert {e[0] for e in S._consumed_weights(comp, flow_reads=False)} == expected
    assert S._consumed_weight_bytes(comp, 1.0, flow_reads=False) == 3 * 36


def test_the_executor_loads_no_weight_of_a_tail_no_flow_reads(tmp_path):
    tail = _vae_component("vae_encoder_tail")
    vae = _vae_component("vae", reads=("decoder.conv_in.weight", "decoder.conv_in.bias"))
    root = _container_dir(tmp_path, DIFFUSION, [tail, vae])
    ex = _executor(tail, root)
    assert ex._consumed_in_loader_space(ex.consumed_weight_names(), str(root), "vae_encoder_tail") == set()
    ex = _executor(vae, root)
    assert ex._consumed_in_loader_space(ex.consumed_weight_names(), str(root), "vae") == \
        {"decoder.conv_in.weight", "decoder.conv_in.bias"}, "the decoder loads none of the encoder's weights"


def test_the_executor_keeps_the_non_block_weights_where_the_flow_reads_them_or_no_flow_is_declared(tmp_path):
    lm = _vae_component("lm")
    read = _container_dir(tmp_path / "read", DECODER, [lm])
    ex = _executor(lm, read)
    assert ex._consumed_in_loader_space(ex.consumed_weight_names(), str(read), "lm") == set(VAE)
    # a topology that declares no flow: the whole-executor rule
    bare = _container_dir(tmp_path / "bare", {"components": {"lm": {}}}, [lm])
    ex = _executor(lm, bare)
    assert ex._consumed_in_loader_space(ex.consumed_weight_names(), str(bare), "lm") == set(VAE)
    # a piece of a streamed component never loads them (its base holds them)
    ex = _executor(lm, read)
    ex._flow_reads_weights = False
    assert ex._consumed_in_loader_space(ex.consumed_weight_names(), str(read), "lm") == set()


def test_the_pytorch_loader_asked_for_no_weight_loads_none(tmp_path):
    torch = pytest.importorskip("torch")
    import struct
    from neurobrix.pytorch.core.io.weight_loader import load_component_weights
    root = tmp_path / "toy"
    comp = root / "components" / "vae_encoder_tail"
    (comp / "weights").mkdir(parents=True)
    t = torch.arange(4, dtype=torch.float16)
    blob = t.view(torch.uint8).numpy().tobytes()
    header = json.dumps({"encoder.conv_in.bias": {"dtype": "F16", "shape": [4], "data_offsets": [0, len(blob)]}}).encode()
    (comp / "weights" / "shard_0.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + blob)
    (comp / "weights_index.json").write_text(json.dumps({"tensors": {"encoder.conv_in.bias": {"shard": "shard_0.safetensors"}}}))
    (root / "manifest.json").write_text(json.dumps({"model_name": "toy", "components": {"vae_encoder_tail": {}}}))
    assert load_component_weights(str(root), "vae_encoder_tail", "cpu", torch.float16, only=set()) == {}
    assert set(load_component_weights(str(root), "vae_encoder_tail", "cpu", torch.float16)) == {"encoder.conv_in.bias"}


# ───────────────────────────── a view on an expand, a view the engine copies ─────────────────────────────

N = 2 * MB          # elements: 8 MB in float32


def _view_graph(view_type, view_args, view_shape):
    """neg (8 MB) -> expand on the last axis (24 MB shown, none held) -> a view of it -> neg -> mul."""
    def t(shape):
        return {"shape": list(shape), "dtype": "float32"}

    def args(*xs):
        return [{"type": "tensor", "tensor_id": x} if isinstance(x, str) else x for x in xs]

    def op(uid, kind, ins, outs, a=None):
        return {"op_uid": uid, "op_type": kind, "input_tensor_ids": ins, "output_tensor_ids": outs,
                "attributes": {"args": a if a is not None else args(*ins)}}
    T = {"input::x": t([1, N, 1]), "n": t([1, N, 1]), "e": t([1, N, 3]), "v": t(view_shape), "m": t(view_shape),
         "o": t(view_shape)}
    O = [op("aten.neg::0", "aten::neg", ["input::x"], ["n"]),
         op("aten.expand::0", "aten::expand", ["n"], ["e"], args("n", {"type": "list", "value": [1, N, 3]})),
         op("aten.view::0", view_type, ["e"], ["v"], args("e", *view_args)),
         op("aten.neg::1", "aten::neg", ["v"], ["m"]),
         op("aten.mul::0", "aten::mul", ["m", "v"], ["o"])]
    return {"tensors": T, "ops": {o["op_uid"]: o for o in O}, "execution_order": [o["op_uid"] for o in O],
            "input_tensor_ids": ["input::x"], "output_tensor_ids": ["o"]}


SHARED = _view_graph("aten::unsqueeze", [{"type": "scalar", "value": 0}], [1, 1, N, 3])     # a view the engines keep
FLAT = _view_graph("aten::view", [{"type": "list", "value": [3 * N]}], [3 * N])           # the library copies it


def _partitioner(branch, graph):
    if branch == "triton":
        from neurobrix.triton.prism.layer_partition import LayerPartitioner
    else:
        from neurobrix.pytorch.prism.layer_partition import LayerPartitioner
    return LayerPartitioner(graph, weight_sizes={}, compute_dtype_bytes=4, widths={k: 4 for k in graph["tensors"]},
                            swap_values=True)


@pytest.mark.parametrize("branch", BRANCHES)
def test_a_view_on_an_expand_extends_the_life_of_the_expand_s_root(branch):
    prod, last, size, root = _partitioner(branch, SHARED)._value_intervals()
    assert root == {"e": "n", "v": "n"}, "the expand and the view on it live in neg's buffer"
    assert size["e"] == size["v"] == 0 and size["n"] == 8 * MB
    assert last["n"] == 4, "neg's buffer lives to the mul, the view's last reader"


def test_a_view_the_library_copies_is_a_buffer_of_its_own():
    p = _partitioner("triton", FLAT)
    prod, last, size, root = p._value_intervals()
    assert root == {"e": "n"} and size["v"] == 24 * MB, "the flat view of a broadcast is a copy: 24 MB of its own"
    assert last["n"] == 2, "neg's buffer is free once the copy is made"
    # parked between pieces, a piece starting at the second neg uploads the copy it reads: 24 MB, not the 0 of an
    # expand's buffer: the view op alone holds 56 MB (its input, its copy, the copy it makes), over a 50 MB budget the
    # old count (24 MB at the view, 48 at the mul) fitted
    piece = p._greedy_swapped(80 * MB)
    assert piece.fits, piece.refusal
    refused = p._greedy_swapped(50 * MB)
    assert not refused.fits and "'aten.view::0' holds 56.0 MB" in refused.refusal, refused.refusal


def test_the_overflow_scan_counts_the_bytes_of_a_view_the_library_copies():
    from neurobrix.triton.prism.profiler import ActivationProfiler
    p = ActivationProfiler(FLAT)
    prof = p.estimate_peak_memory(dtype_bytes=4, widths={k: 4 for k in FLAT["tensors"]},
                                  vram_per_gpu_bytes=40 * MB, resident_bytes=0)
    flagged = {ov[0]: ov[2] for ov in prof.overflow_ops}
    assert flagged.get("aten.view::0") == 24 * MB, prof.overflow_ops
    kept = ActivationProfiler(SHARED).estimate_peak_memory(dtype_bytes=4, widths={k: 4 for k in SHARED["tensors"]},
                                                           vram_per_gpu_bytes=40 * MB, resident_bytes=0)
    assert all(ov[0] != "aten.view::0" or ov[2] == 0 for ov in kept.overflow_ops), kept.overflow_ops


# ── ORCH QA dues from #3987 (line 3508) ──────────────────────────────────────

RESHAPE_FLAT = _view_graph("aten::reshape", [{"type": "list", "value": [3 * N]}], [3 * N])


def test_pytorch_overflow_scan_counts_copied_view():
    """PyTorch profiler.py:1489 counts a view's output bytes when torch copies it (reshape of broadcast)."""
    from neurobrix.pytorch.prism.profiler import ActivationProfiler
    prof = ActivationProfiler(RESHAPE_FLAT).estimate_peak_memory(
        dtype_bytes=4, widths={k: 4 for k in RESHAPE_FLAT["tensors"]},
        vram_per_gpu_bytes=40 * MB, resident_bytes=0,
    )
    flagged = {ov[0]: ov[2] for ov in prof.overflow_ops}
    assert flagged.get("aten.view::0") == 24 * MB, prof.overflow_ops
    kept = ActivationProfiler(SHARED).estimate_peak_memory(
        dtype_bytes=4, widths={k: 4 for k in SHARED["tensors"]},
        vram_per_gpu_bytes=40 * MB, resident_bytes=0,
    )
    assert all(ov[0] != "aten.view::0" or ov[2] == 0 for ov in kept.overflow_ops), kept.overflow_ops


@pytest.mark.parametrize("branch", BRANCHES)
def test_copied_view_vs_zero_alloc_and_state_out_in_value_intervals(branch):
    """Both branches: a copied view gets its own buffer size (not 0), while a non-copied view
    shares its root (size 0); a state_out op is never aliased as zero-alloc."""
    p_flat = _partitioner(branch, RESHAPE_FLAT)
    _, _, size_flat, root_flat = p_flat._value_intervals()
    assert "v" not in root_flat and size_flat["v"] == 24 * MB
    assert root_flat["e"] == "n" and size_flat["e"] == 0

    import copy
    from neurobrix.core.runtime.liveness import STATE_OUT_PREFIX
    g_state = copy.deepcopy(SHARED)
    state_uid = f"{STATE_OUT_PREFIX}view"
    op_obj = g_state["ops"].pop("aten.view::0")
    op_obj["op_uid"] = state_uid
    g_state["ops"][state_uid] = op_obj
    g_state["execution_order"] = [state_uid if u == "aten.view::0" else u for u in g_state["execution_order"]]
    p_state = _partitioner(branch, g_state)
    _, _, size_state, root_state = p_state._value_intervals()
    assert "v" not in root_state


def test_missing_topology_json_falls_back_to_whole_executor_rule(tmp_path):
    """When topology.json is absent, flow_reads falls back to keeping all non-block weights."""
    from neurobrix.core.runtime.flow_reads import reads_beside_the_graph
    assert reads_beside_the_graph(tmp_path, "vae_encoder_tail") is True


def test_tied_weight_between_components_stays_counted(tmp_path):
    """A weight tied between components (topology.tied_weights) is kept in components_read_by_the_flow."""
    from neurobrix.core.runtime.flow_reads import components_read_by_the_flow
    topo = {
        "flow": {
            "type": "autoregressive_generation",
            "generation": {"lm_component": "language_model", "head_component": "lm_head"},
        },
        "components": {
            "embed_tokens": {},
            "language_model": {},
            "lm_head": {"tied_weights": [{"param": "lm_head.weight", "source_component": "embed_tokens", "source_weight": "embed.weight"}]},
        },
    }
    stored = lambda c: {"embed.weight"} if c == "embed_tokens" else set()
    comps = components_read_by_the_flow(topo, stored)
    assert "embed_tokens" in comps and "lm_head" in comps


@pytest.mark.parametrize("branch", BRANCHES)
def test_strategy_does_not_reload_zero_weight_component_when_weights_loaded_true(branch):
    """strategies/base.py and shared_steps.py read _weights_loaded so a zero-weight component
    (_weights_loaded=True, _weights={}) is not reloaded on every call."""
    import importlib
    base_mod = importlib.import_module(f"neurobrix.{branch}.strategies.base")
    shared_mod = importlib.import_module(f"neurobrix.{branch}.strategies.shared_steps")

    load_calls = []
    unload_calls = []

    class _ZeroWeightExec:
        def __init__(self):
            self._weights = {}
            self._weights_loaded = True

        def load_weights(self, *a, **kw):
            load_calls.append(a)

        def unload_weights(self):
            unload_calls.append(1)
            self._weights_loaded = False

    class _ConcreteStrategy(base_mod.ExecutionStrategy):
        def execute_component(self, *a, **kw):
            pass

        def prepare_inputs(self, *a, **kw):
            return {}

    ex = _ZeroWeightExec()
    ctx = SimpleNamespace(component_executors={"tail": ex}, _active_component=None)
    strat = _ConcreteStrategy.__new__(_ConcreteStrategy)
    strat.context = ctx
    strat.resolve_artifact_path = lambda name: "/fake"
    strat.get_shard_map = lambda name: None
    strat.get_component_devices = lambda name: []
    strat._loaded_components = {"tail"}
    strat.synchronize_device = lambda d: None
    strat._release_device_cache = lambda d: None

    strat.load_weights("tail")
    shared_mod._load_sharded_weights(strat, "tail")
    assert load_calls == [], "zero-weight component with _weights_loaded=True must not reload"

    strat.unload_weights("tail")
    assert len(unload_calls) == 1 and ex._weights_loaded is False
