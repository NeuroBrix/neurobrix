"""The consumed-weight filter is applied in the loader's key space, and it
knows BOTH readers of the weight dict.

2026-09-13: Wan2.2's text encoder rendered in compiled mode and died in triton
at aten.embedding::0 with a None weight. The graph names the embedding
`encoder.token_embed.weight`; the index stores `token_embed.weight`; the
`only=` filter compared the two by exact membership BEFORE the suffix
reconciliation that would have joined them, so the weight was never loaded.

Same day, the full suite on the fixed tree: ten triton cells (four VLMs, two
audio-LLMs, a TTS backbone, two int4 builds, one warm serve) failed with
"requires embed_tokens weight" or a None weight at `aten.mm::0`. The graph is
not the only reader of the weight dict. A language model whose graph takes
`inputs_embeds` never consumes its token embedding - the FLOW handler reads it
by name to build the context and the tied logits - and an int4 build stores a
consumed `X.weight` as three keys the graph never names, each of which the
index says it `encodes`. Register entry 50.

2026-12-22 (#3701): the suffix and prefix reconciliation is gone (red line 23). A read of the 64 served containers
found every parameter named as its graph names it, but one weight of four Wan text encoders, which the container
declares tied (`topology.json` tied_weights). The filter loads a consumed name's own key, or its declared tie's
stored weight, and nothing found by a suffix.

Run: PYTHONPATH=src python -m pytest tests/unit/runtime/test_consumed_weights_reach_the_loader_key_space.py
"""
import pytest

from neurobrix.core.runtime.graph_executor import GraphExecutor

filt = GraphExecutor.consumed_in_loader_space


def test_a_prefix_difference_is_not_joined_by_a_guess():
    # A graph that names `encoder.X` against an index holding `X`, with no declared tie: nothing consumed is
    # loaded by a suffix; the bind then refuses the names by name (`refuse_unbound_weights`).
    consumed = {"encoder.token_embed.weight", "encoder.block.0.attn.key.weight"}
    graph_params = consumed | {"encoder.block.1.attn.key.weight"}
    index = ["token_embed.weight", "block.0.attn.key.weight", "block.1.attn.key.weight"]
    assert filt(consumed, index, graph_params, flow_reads=False) == set()


def test_none_means_everything_as_before():
    assert filt(None, ["a", "b"], {"a"}) is None


def test_a_weight_the_flow_reads_outside_the_graph_is_loaded():
    # A VLM / audio-LLM language model: the graph takes inputs_embeds, so no
    # op consumes the token embedding; the flow handler reads it by name.
    # The same holds for the head a flow projects logits with. Neither is a
    # block weight, and every non-block weight is loaded, whatever the graph
    # says; an unrouted expert is a block weight no op consumes and stays out.
    consumed = {"block.0.attn.key.weight", "block.0.attn.out.weight"}
    index = ["token_embed.weight", "norm.weight", "lm_head.weight",
             "block.0.attn.key.weight", "block.0.attn.out.weight",
             "block.0.mlp.experts.7.down.weight"]
    graph_params = consumed | {"block.0.mlp.experts.3.down.weight"}
    wanted = filt(consumed, index, graph_params)
    assert {"token_embed.weight", "norm.weight", "lm_head.weight"} <= wanted, wanted
    assert "block.0.mlp.experts.7.down.weight" not in wanted, wanted


def test_an_encoded_weight_is_wanted_through_the_name_the_index_says_it_encodes():
    # int4-g128-asym: the graph names `X.weight`; the index holds three keys
    # per encoded weight, each carrying `encodes: X.weight`. The triplet of a
    # consumed name is wanted; the triplet of an unconsumed block name is not;
    # and a dense block parameter whose leaf happens to be `scales` is judged
    # by its own name, not by a leaf rule.
    consumed = {"block.0.attn.key.weight"}
    graph_params = consumed | {"block.3.attn.key.weight", "block.3.norm.scales"}
    index = ["block.0.attn.key.qweight", "block.0.attn.key.scales", "block.0.attn.key.qmins",
             "block.3.attn.key.qweight", "block.3.attn.key.scales", "block.3.attn.key.qmins",
             "block.3.norm.scales"]
    encodes = {k: k.rsplit(".", 1)[0] + ".weight" for k in index if "attn.key" in k}
    wanted = filt(consumed, index, graph_params, encodes)
    assert wanted == {"block.0.attn.key.qweight", "block.0.attn.key.scales",
                      "block.0.attn.key.qmins"}, wanted


def test_exact_names_are_the_identity_binding():
    # The served container: every index key IS a graph name.
    graph_params = {"block.0.attn.key.weight", "block.1.attn.key.weight", "token_embed.weight"}
    consumed = {"block.0.attn.key.weight"}
    assert filt(consumed, sorted(graph_params), graph_params) == \
        {"block.0.attn.key.weight", "token_embed.weight"}


def test_every_consumed_name_is_held_after_the_filtered_load():
    # What the filter keeps, held under its own name (an encoded triplet folded under the dense name it encodes),
    # covers every consumed name - on the exact and the encoded index shapes.
    cases = [
        ({"block.0.attn.key.weight"}, ["token_embed.weight", "block.0.attn.key.weight", "block.1.attn.key.weight"], {}),
        ({"block.0.attn.key.weight"},
         ["block.0.attn.key.qweight", "block.0.attn.key.scales", "block.0.attn.key.qmins",
          "block.3.attn.key.qweight"],
         {"block.0.attn.key.qweight": "block.0.attn.key.weight",
          "block.0.attn.key.scales": "block.0.attn.key.weight",
          "block.0.attn.key.qmins": "block.0.attn.key.weight",
          "block.3.attn.key.qweight": "block.3.attn.key.weight"}),
    ]
    for consumed, index, encodes in cases:
        loaded = [k for k in index if k in filt(consumed, index, consumed, encodes)]
        assert consumed <= {encodes.get(k, k) for k in loaded}, (consumed, loaded)


def _executor_with(graph_params, tmp_path, index_keys, consumed):
    import json
    ex = GraphExecutor.__new__(GraphExecutor)
    tensors = {f"param::{n}": {"is_parameter": True, "weight_name": n} for n in graph_params}
    ops = {"op0": {"input_tensor_ids": [f"param::{n}" for n in consumed]}}
    ex._dag = {"tensors": tensors, "ops": ops, "execution_order": ["op0"]}
    comp = tmp_path / "components" / "c"; comp.mkdir(parents=True)
    (comp / "weights_index.json").write_text(json.dumps({"tensors": {k: {} for k in index_keys}}))
    return ex


def test_the_run_holds_a_declared_tie_beside_its_stored_weight(tmp_path):
    # The container declares the tie (topology.json tied_weights); the load reads its stored weight and the run
    # holds the graph's name for it by reference - no copy, no suffix.
    import json
    consumed = {"encoder.token_embed.weight", "block.0.attn.key.weight"}
    graph_params = consumed | {"block.1.attn.key.weight"}
    index = ["token_embed.weight", "block.0.attn.key.weight", "block.1.attn.key.weight"]
    ex = _executor_with(graph_params, tmp_path, index, consumed)
    ex._dag["component_name"] = "c"
    ex._cache_path = str(tmp_path)
    (tmp_path / "topology.json").write_text(json.dumps({"components": {"c": {"tied_weights": [
        {"param": "encoder.token_embed.weight", "source_component": "c", "source_weight": "token_embed.weight"}]}}}))
    wanted = ex._consumed_in_loader_space(ex.consumed_weight_names(), tmp_path, "c")
    assert wanted == {"token_embed.weight", "block.0.attn.key.weight"}, wanted
    ex._weights = {k: object() for k in wanted}          # what the loader returns
    ex._bind_tied_weights()
    assert ex._weights["encoder.token_embed.weight"] is ex._weights["token_embed.weight"]
    assert getattr(ex, "_pending_weight_binding", None) is None, "spent once"


def test_an_unreadable_index_loads_everything(tmp_path):
    # The graph-space set handed to a loader that filters index keys by exact
    # membership is the Wan2.2 failure; without an index the answer is None.
    ex = GraphExecutor.__new__(GraphExecutor)
    ex._dag = {"tensors": {}, "ops": {}, "execution_order": []}
    assert ex._consumed_in_loader_space({"a.weight"}, tmp_path, "absent") is None


# ─────────── 2026-09-25: a layer_streaming piece is not a reader for the flow ───────────
#
# The flow reads its component's BASE executor by name; under `layer_streaming` the base holds
# every non-block weight resident (`load_flow_read_weights`) and a piece loads only what its own
# ops consume. Before, every piece loaded every non-block key with every run - granite-speech's
# 8 pieces loaded 48-53 weights each for ~46 they read, the embedding among them, in no plan's
# budget - while the base the flow reads held none (the Mac's 30 "requires embed_tokens weight").

def test_a_piece_loads_only_what_its_ops_consume():
    # A piece holding block 0 and the final norm; the embedding and the head are elsewhere.
    consumed = {"block.0.attn.key.weight", "norm.weight"}
    index = ["token_embed.weight", "norm.weight", "lm_head.weight",
             "block.0.attn.key.weight", "block.1.attn.key.weight"]
    graph_params = consumed
    wanted = filt(consumed, index, graph_params, flow_reads=False)
    assert wanted == {"block.0.attn.key.weight", "norm.weight"}, wanted


def test_a_whole_executor_still_serves_the_flow():
    consumed = {"block.0.attn.key.weight"}
    index = ["token_embed.weight", "norm.weight", "block.0.attn.key.weight"]
    assert filt(consumed, index, consumed) == {"token_embed.weight", "norm.weight",
                                                "block.0.attn.key.weight"}


def test_the_binding_follows_the_same_rule():
    consumed = {"block.0.attn.key.weight"}
    index = ["token_embed.weight", "block.0.attn.key.weight"]
    loaded = GraphExecutor.binding_of_the_loaded(consumed, index, consumed, flow_reads=False)
    assert set(loaded.values()) == {"block.0.attn.key.weight"}, loaded


def test_an_encoded_weight_is_held_and_borrowed_as_the_tensor_it_was_assembled_into():
    """An int4 build stores `head.weight` as `head.qweight`/`.scales`/`.qmins`, and the loader
    assembles them into ONE tensor under `head.weight` (`assemble_quantized`). A base that holds
    it must count the triplet as held (else every call reloads it, and the joined arenas grow),
    and a piece that consumes it must take the assembled tensor, not load a second copy - the
    guardian's review of 2026-09-25."""
    assembled = object()
    lender = {"head.weight": assembled, "norm.weight": object()}
    for leaf in ("qweight", "scales", "qmins"):
        assert GraphExecutor._held_as(f"head.{leaf}", lender, "triton") == "head.weight"
    assert GraphExecutor._held_as("block.0.w.qweight", lender, "triton") is None
    piece = GraphExecutor.__new__(GraphExecutor)
    piece.mode = "triton"                       # encoded builds run on the Triton engine only
    piece._borrow_from = type("Base", (), {"_weights": lender})()
    keep, taken = piece._borrow({"head.qweight", "head.scales", "head.qmins",
                                 "norm.weight", "block.0.w.weight"})
    assert keep == {"block.0.w.weight"}, keep
    assert taken == {"head.weight": assembled, "norm.weight": lender["norm.weight"]}, taken


def test_a_declared_tie_is_loaded_in_a_piece():
    # 2026-10-11, Wan2.1-T2V-1.3B native, layer_streaming: the text encoder's graph names the embedding
    # `encoder.token_embed.weight` (read by aten.embedding::0); the index holds only `token_embed.weight`, which
    # the container declares as its tie. A segment with no flow read that consumes the embedding loads that key.
    graph_params = {"encoder.token_embed.weight", "token_embed.weight",
                    "blocks.0.attn.q.weight", "blocks.1.attn.q.weight"}
    index = ["token_embed.weight", "blocks.0.attn.q.weight", "blocks.1.attn.q.weight"]
    consumed = {"encoder.token_embed.weight", "blocks.0.attn.q.weight"}
    ties = {"encoder.token_embed.weight": "token_embed.weight"}
    assert filt(consumed, index, graph_params, None, False, ties) == {"token_embed.weight", "blocks.0.attn.q.weight"}
    loaded = GraphExecutor.binding_of_the_loaded(consumed, index, graph_params, None, False, ties)
    assert loaded["encoder.token_embed.weight"] == "token_embed.weight"
    assert filt(consumed, index, graph_params, None, False) == {"blocks.0.attn.q.weight"}, "no tie, no suffix"


# ─────────── const_fold reload: folded ops keep their weights in consumed_weight_names ───────────


def _const_fold_reload_dag():
    """A DAG with a foldable parameter chain, a hot parameter, and an unconsumed dead block parameter."""
    def _ref(tid):
        return {"type": "tensor", "tensor_id": tid}

    def _scalar(v):
        return {"type": "scalar", "value": v}

    tensors = {
        "input::x": {"shape": [1, 4], "symbolic_shape": {"dims": [1, 4]}, "dtype": "float32",
                     "is_input": True, "input_name": "x"},
        "param::block.0.fold_w.weight": {"shape": [4, 4], "symbolic_shape": {"dims": [4, 4]}, "dtype": "float32",
                                         "is_parameter": True, "weight_name": "block.0.fold_w.weight"},
        "param::block.0.hot_w.weight": {"shape": [4], "symbolic_shape": {"dims": [4]}, "dtype": "float32",
                                        "is_parameter": True, "weight_name": "block.0.hot_w.weight"},
        "param::block.0.dead_expert.weight": {"shape": [4, 4], "symbolic_shape": {"dims": [4, 4]}, "dtype": "float32",
                                              "is_parameter": True, "weight_name": "block.0.dead_expert.weight"},
        "aten.mul::0::out": {"shape": [4, 4], "symbolic_shape": {"dims": [4, 4]}, "dtype": "float32"},
        "folded": {"shape": [4, 4], "symbolic_shape": {"dims": [4, 4]}, "dtype": "float32"},
        "hot_scaled": {"shape": [1, 4], "symbolic_shape": {"dims": [1, 4]}, "dtype": "float32"},
        "out": {"shape": [1, 4], "symbolic_shape": {"dims": [1, 4]}, "dtype": "float32",
                "is_output": True, "output_name": "out_0"},
    }
    ops = {
        "aten.mul::0": {
            "op_uid": "aten.mul::0", "op_type": "aten::mul",
            "attributes": {"args": [_ref("param::block.0.fold_w.weight"), _scalar(2.0)], "kwargs": {}},
            "input_tensor_ids": ["param::block.0.fold_w.weight"],
            "output_tensor_ids": ["aten.mul::0::out"],
        },
        "aten.add::1": {
            "op_uid": "aten.add::1", "op_type": "aten::add",
            "attributes": {"args": [_ref("aten.mul::0::out"), _ref("param::block.0.fold_w.weight")],
                           "kwargs": {"alpha": _scalar(1)}},
            "input_tensor_ids": ["aten.mul::0::out", "param::block.0.fold_w.weight"],
            "output_tensor_ids": ["folded"],
        },
        "aten.mul::2": {
            "op_uid": "aten.mul::2", "op_type": "aten::mul",
            "attributes": {"args": [_ref("input::x"), _ref("param::block.0.hot_w.weight")], "kwargs": {}},
            "input_tensor_ids": ["input::x", "param::block.0.hot_w.weight"],
            "output_tensor_ids": ["hot_scaled"],
        },
        "aten.matmul::3": {
            "op_uid": "aten.matmul::3", "op_type": "aten::matmul",
            "attributes": {"args": [_ref("hot_scaled"), _ref("folded")], "kwargs": {}},
            "input_tensor_ids": ["hot_scaled", "folded"],
            "output_tensor_ids": ["out"],
        },
    }
    return {
        "format": "tensor_dag", "version": "0.1", "component_name": "toy_const_fold_reload",
        "torch_dtype": "float32", "input_tensor_ids": ["input::x"], "output_tensor_ids": ["out"],
        "tensors": tensors, "ops": ops,
        "execution_order": ["aten.mul::0", "aten.add::1", "aten.mul::2", "aten.matmul::3"],
        "symbolic_context": {"symbols": {}},
    }


def _triton_host_kernels():
    import numpy as np
    from nbxtensor import Tensor

    def host(fn):
        def kernel(*args, contract_half=None, **kw):
            plain = [a.numpy() if isinstance(a, Tensor) else a for a in args]
            return Tensor.from_numpy(np.ascontiguousarray(fn(*plain, **kw)), device="cpu")
        return kernel

    return {
        "aten::mul": host(lambda a, b: a * np.float32(b) if np.isscalar(b) else a * b),
        "aten::add": host(lambda a, b, alpha=1: a + b),
        "aten::matmul": host(np.matmul),
    }


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("keep_compiled", [False, True])
def test_const_fold_reload_keeps_folded_weights_on_both_branches(branch, keep_compiled, monkeypatch):
    """Load -> compile (_extract_const_fold_partition) -> unload -> consumed_weight_names() ->
    filtered reload -> second bind_weights/_outside_inputs_of_the_fold succeeds and stays
    bit-identical on both PyTorch and Triton (including zero-torch Triton)."""
    import copy
    import types
    import numpy as np
    from neurobrix.core.optim.passes import const_fold

    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        def to_tensor(arr):
            return torch.from_numpy(arr.copy())

        def to_numpy(t):
            return t.detach().cpu().numpy()
    else:
        from nbxtensor import Tensor
        from nbxtensor.dtype import set_compute
        from neurobrix import branch_door
        from neurobrix.triton import sequence
        from neurobrix.triton.core.runtime import graph_executor_triton as door
        from tests.unit._compute_kept import keep_compute

        kernels = _triton_host_kernels()
        monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])
        keep_compute(monkeypatch)
        monkeypatch.setattr(door._nbx_device, "select", lambda _i: None)
        monkeypatch.setattr(door._nbx_device, "select_for_launch", lambda _i: None)
        monkeypatch.setattr(sequence, "_kernel_for", lambda op_type, attrs=None: kernels.get(op_type))
        card = types.SimpleNamespace(brand="nvidia", vendor="nvidia", architecture="volta", index=0)
        set_compute(hardware_profile=types.SimpleNamespace(devices=[card]), native_bf16=False)
        def to_tensor(arr):
            return Tensor.from_numpy(np.ascontiguousarray(arr.copy()), device="cpu")

        def to_numpy(t):
            return t.numpy()

    dag = _const_fold_reload_dag()
    rng = np.random.default_rng(42)
    raw_weights = {
        "block.0.fold_w.weight": rng.standard_normal((4, 4)).astype(np.float32),
        "block.0.hot_w.weight": rng.standard_normal((4,)).astype(np.float32),
        "block.0.dead_expert.weight": rng.standard_normal((4, 4)).astype(np.float32),
    }
    raw_x = rng.standard_normal((1, 4)).astype(np.float32)
    index_keys = sorted(raw_weights.keys())
    graph_params = set(index_keys)

    ex = GraphExecutor(family="tts", vendor="nvidia", arch="volta", device="cpu", dtype="float32",
                       mode="compiled" if branch == "pytorch" else "triton")
    ex.load_graph_from_dict(copy.deepcopy(dag))
    ex._component_name = "toy_const_fold_reload"

    before = ex.consumed_weight_names()
    assert before == {"block.0.fold_w.weight", "block.0.hot_w.weight"}, before
    assert "block.0.dead_expert.weight" not in before

    wanted_first = filt(before, index_keys, graph_params, flow_reads=False)
    assert wanted_first == before
    ex._weights = {k: to_tensor(raw_weights[k]) for k in wanted_first}
    fed1 = {"x": to_tensor(raw_x)}
    out1 = ex._run_triton(fed1) if branch == "triton" else ex.run(fed1)
    y1 = to_numpy(out1["out_0"]).copy()

    # Verify _extract_const_fold_partition actually folded and amputated execution_order.
    plan = ex._dag.get(const_fold.PLAN_KEY)
    assert isinstance(plan, dict) and set(plan["op_uids"]) == {"aten.mul::0", "aten.add::1"}, plan
    assert "aten.mul::0" not in ex._dag["execution_order"]
    assert "aten.add::1" not in ex._dag["execution_order"]

    # Unload weights (cold-serving eviction) and reload using consumed_weight_names() on the folded DAG.
    ex.unload_weights(keep_compiled=keep_compiled)
    after = ex.consumed_weight_names()
    assert after == before, (before, after)
    assert "block.0.dead_expert.weight" not in after

    wanted_second = filt(after, index_keys, graph_params, flow_reads=False)
    assert wanted_second == {"block.0.fold_w.weight", "block.0.hot_w.weight"}, wanted_second
    ex._weights = {k: to_tensor(raw_weights[k]) for k in wanted_second}
    fed2 = {"x": to_tensor(raw_x)}
    out2 = ex._run_triton(fed2) if branch == "triton" else ex.run(fed2)
    y2 = to_numpy(out2["out_0"]).copy()

    assert np.array_equal(y1, y2), (y1, y2)


def test_consumed_weight_names_when_entire_graph_is_const_folded():
    """When 100% of ops are folded (execution_order == []), consumed_weight_names() still returns
    the weights read by outside_inputs(plan) - neither None nor set()."""
    from neurobrix.core.optim.passes import const_fold

    ex = GraphExecutor.__new__(GraphExecutor)
    plan = {
        "pass": const_fold.PASS_NAME,
        "op_uids": ["aten.mul::0"],
        "hot_uids": [],
        "frontier_tids": ["folded_out"],
        "ops": {
            "aten.mul::0": {
                "op_uid": "aten.mul::0",
                "op_type": "aten::mul",
                "input_tensor_ids": ["param::block.0.only_folded.weight"],
                "output_tensor_ids": ["folded_out"],
                "attributes": {},
            }
        },
    }
    ex._dag = {
        "tensors": {
            "param::block.0.only_folded.weight": {"is_parameter": True, "weight_name": "block.0.only_folded.weight"},
            "param::block.0.unused.weight": {"is_parameter": True, "weight_name": "block.0.unused.weight"},
            "folded_out": {"folded_const": True},
        },
        "ops": {},
        "execution_order": [],
        const_fold.PLAN_KEY: plan,
    }
    assert ex.consumed_weight_names() == {"block.0.only_folded.weight"}

    # Non-list execution_order still returns None ("unknown -> load everything").
    ex._dag["execution_order"] = None
    assert ex.consumed_weight_names() is None

    # Empty execution_order with no fold plan still returns None.
    ex._dag["execution_order"] = []
    ex._dag[const_fold.PLAN_KEY] = None
    assert ex.consumed_weight_names() is None


def test_consumed_weight_names_returns_none_for_unnamed_param_in_fold_plan():
    """An unnamed parameter referenced only in const_fold.outside_inputs(plan) falls back to None
    ("load everything"), matching the safety invariant for execution_order."""
    from neurobrix.core.optim.passes import const_fold

    ex = GraphExecutor.__new__(GraphExecutor)
    ex._dag = {
        "tensors": {
            "param::block.0.hot.weight": {"is_parameter": True, "weight_name": "block.0.hot.weight"},
            "anon_fold_param": {"is_parameter": True},
            "folded_out": {"folded_const": True},
        },
        "ops": {
            "aten.add::1": {"input_tensor_ids": ["param::block.0.hot.weight", "folded_out"],
                            "output_tensor_ids": ["out"], "attributes": {}},
        },
        "execution_order": ["aten.add::1"],
        const_fold.PLAN_KEY: {
            "pass": const_fold.PASS_NAME,
            "op_uids": ["aten.mul::0"],
            "hot_uids": [],
            "frontier_tids": ["folded_out"],
            "ops": {
                "aten.mul::0": {
                    "op_uid": "aten.mul::0", "op_type": "aten::mul",
                    "input_tensor_ids": ["anon_fold_param"],
                    "output_tensor_ids": ["folded_out"],
                    "attributes": {},
                }
            },
        },
    }
    assert ex.consumed_weight_names() is None


def test_const_fold_outside_inputs_and_consumed_weights_include_attribute_tensor_ids():
    """A folded op (e.g. aten::cat) reading parameters via attributes tensor_ids / tensor_id keeps
    them in outside_inputs(plan) in deterministic order and in consumed_weight_names() before and
    after folding."""
    from neurobrix.core.optim.passes import const_fold

    dag = {
        "tensors": {
            "input::x": {"shape": [1, 8], "symbolic_shape": {"dims": [1, 8]}, "dtype": "float32", "is_input": True},
            "param::block.0.cat_b.weight": {"shape": [4], "symbolic_shape": {"dims": [4]}, "dtype": "float32",
                                            "is_parameter": True, "weight_name": "block.0.cat_b.weight"},
            "param::block.0.cat_a.weight": {"shape": [4], "symbolic_shape": {"dims": [4]}, "dtype": "float32",
                                            "is_parameter": True, "weight_name": "block.0.cat_a.weight"},
            "param::block.0.attr_single.weight": {"shape": [8], "symbolic_shape": {"dims": [8]}, "dtype": "float32",
                                                  "is_parameter": True, "weight_name": "block.0.attr_single.weight"},
            "param::block.0.dead.weight": {"shape": [4], "symbolic_shape": {"dims": [4]}, "dtype": "float32",
                                           "is_parameter": True, "weight_name": "block.0.dead.weight"},
            "cat_out": {"shape": [8], "symbolic_shape": {"dims": [8]}, "dtype": "float32"},
            "fold_sum": {"shape": [8], "symbolic_shape": {"dims": [8]}, "dtype": "float32"},
            "out": {"shape": [1, 8], "symbolic_shape": {"dims": [1, 8]}, "dtype": "float32", "is_output": True},
        },
        "ops": {
            "aten.cat::0": {
                "op_uid": "aten.cat::0", "op_type": "aten::cat",
                "input_tensor_ids": [],
                "output_tensor_ids": ["cat_out"],
                "attributes": {"args": [{"type": "tensor_list",
                                         "tensor_ids": ["param::block.0.cat_b.weight",
                                                        "param::block.0.cat_a.weight"]}]},
            },
            "aten.add::1": {
                "op_uid": "aten.add::1", "op_type": "aten::add",
                "input_tensor_ids": ["cat_out"],
                "output_tensor_ids": ["fold_sum"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "cat_out"},
                                        {"type": "tensor", "tensor_id": "param::block.0.attr_single.weight"}]},
            },
            "aten.add::2": {
                "op_uid": "aten.add::2", "op_type": "aten::add",
                "input_tensor_ids": ["input::x", "fold_sum"],
                "output_tensor_ids": ["out"],
                "attributes": {},
            },
        },
        "execution_order": ["aten.cat::0", "aten.add::1", "aten.add::2"],
        "output_tensor_ids": ["out"],
    }

    ex = GraphExecutor.__new__(GraphExecutor)
    ex._dag = dag
    expected = {"block.0.cat_a.weight", "block.0.cat_b.weight", "block.0.attr_single.weight"}
    assert ex.consumed_weight_names() == expected

    plan = const_fold.plan_const_fold(dag)
    assert plan is not None
    assert plan["op_uids"] == ["aten.cat::0", "aten.add::1"]
    assert const_fold.outside_inputs(plan) == [
        "param::block.0.cat_a.weight",
        "param::block.0.cat_b.weight",
        "param::block.0.attr_single.weight",
    ]

    # Simulate _extract_const_fold_partition amputating execution_order.
    dag[const_fold.PLAN_KEY] = plan
    folded = set(plan["op_uids"]) - set(plan["hot_uids"])
    dag["execution_order"] = [u for u in dag["execution_order"] if u not in folded]
    assert dag["execution_order"] == ["aten.add::2"]

    assert ex.consumed_weight_names() == expected
