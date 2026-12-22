"""Every component the engine asks about as "the decoder" or "its head" is the one the container names, never the first
one of the container: the executor's choice of flow, the decode session and its cache, the next-token-diffusion and
encoder-decoder flows, the planner's rows and uses. Both branches.

Each container here lists another component first. What a cell does if the code is wrong: a site that takes the first
component, or leaves the head out, asks about that one - the answer is then another, or a refusal."""
from __future__ import annotations

import importlib
import inspect
import json
from types import SimpleNamespace

import pytest

from tests.unit.decoder_facts import TABLE, decoding, table

BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])


def _module(branch, pytorch, triton):
    if branch == "pytorch":
        pytest.importorskip("torch")
    return importlib.import_module(f"neurobrix.{branch}.{pytorch if branch == 'pytorch' else triton}")


def _nothing(*_args, **_kwargs):
    return None


# ---- the executor ------------------------------------------------------------------------------------------------

def _runtime(branch, topology, **resolved):
    runtime = object.__new__(_module(branch, "core.runtime.executor", "core.runtime.executor").RuntimeExecutor)
    runtime.pkg = SimpleNamespace(topology=topology)
    runtime.variable_resolver = SimpleNamespace(resolved=resolved)
    return runtime


@BRANCHES
def test_a_text_request_takes_the_text_flow_unless_the_decoder_needs_the_vlm_s(branch):
    def flow_of(**facts):
        topology = decoding("vlm", "lm", components=("vision",), vlm={"image_variable": "global.image"}, **facts)
        topology["connections"] = connections
        return _runtime(branch, topology)._detect_flow_type()
    connections = [{"from": "vision.output_0", "to": "vision.vision_hidden_states"}]
    assert flow_of() == "autoregressive_generation", "a port of another component is not the decoder's"
    assert flow_of(layer_rows=table("lm", "layers")) == "vlm", "every layer reads rows: the vlm flow feeds them"
    connections = [{"from": "vision.output_0", "to": "lm.vision_hidden_states"}]
    assert flow_of() == "vlm", "the decoder's graph splices the image"


@BRANCHES
def test_a_component_is_loaded_with_the_weight_it_reads_in_another(branch):
    topology = {"components": {"decoder": {"tied_weights": [
        {"param": "head.weight", "source_component": "embedder", "source_weight": "tokens"}]}, "embedder": {}}}
    runtime, order = _runtime(branch, topology), []
    runtime.executors = {name: SimpleNamespace(_weights=None) for name in topology["components"]}

    def load(name, executor):
        order.append(name)
        executor._weights, executor._weights_loaded = {"tokens" if name == "embedder" else "block": name}, True
    runtime._load_component_weights_now = load
    runtime._ensure_weights_loaded("decoder")
    assert order == ["decoder", "embedder"]
    assert runtime.executors["decoder"]._weights == {"block": "decoder", "head.weight": "embedder"}


# ---- the decode session ------------------------------------------------------------------------------------------

def _handler(branch, topology, graph_inputs=("input_ids",), **context):
    module = _module(branch, "core.flow.autoregressive", "flow.autoregressive")
    handler = object.__new__(module.AutoregressiveHandler if branch == "pytorch" else module.TritonAutoregressiveHandler)
    dag = {"input_tensor_ids": [f"input::{name}" for name in graph_inputs], "tensors": {}, "ops": {}}
    executor = SimpleNamespace(dag=dag, _dag=dag, device="cuda:0")
    handler.ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology=topology, cache_path="/none", manifest={"family": "llm"},
                            defaults={"lm_config": {"hidden_size": 8, "num_heads": 2}}),
        executors={name: executor for name in topology["components"]}, primary_device="cuda:0", mode="compiled", persistent_mode=False,
        compute_dtype=lambda name: "float16", **context)
    handler._ensure_weights_loaded = _nothing
    return module, handler


@BRANCHES
@pytest.mark.parametrize("graph_inputs,rows", [(("inputs_embeds",), True), (("input_ids",), False)])
def test_a_session_holds_the_decoder_s_table_when_its_graph_is_fed_rows(branch, graph_inputs, rows, monkeypatch):
    topology = decoding("autoregressive_generation", "lm", components=("vision",), rows=table("vision", "tokens", 2.0))
    module, handler = _handler(branch, topology, graph_inputs)
    monkeypatch.setattr(module, "TokenRows", lambda ctx, load, declared: declared)
    handler._setup_kv_cache = lambda *a: (None, None)
    handler._setup_kv_interceptor = _nothing
    handler._finalize_session = lambda *a: a[-1]
    handler._parse_device = lambda: "cpu"
    assert handler._create_session() == (("vision", "tokens", 2.0) if rows else None)


@BRANCHES
def test_the_text_head_is_loaded_as_the_run_gets_ready(branch):
    _, handler = _handler(branch, decoding("autoregressive_generation", "lm", head="lm_head"))
    loaded = []
    handler._ensure_weights_loaded = loaded.append
    handler._create_strategy({"type": "autoregressive_text"}, None)
    assert loaded == ["lm_head"]
    _, whole = _handler(branch, decoding("autoregressive_generation", "lm"))
    whole._ensure_weights_loaded = pytest.fail
    whole._create_strategy({"type": "autoregressive_text"}, None)


@BRANCHES
@pytest.mark.parametrize("split", ["lm", "vision"])
def test_a_prefix_is_restored_by_where_the_decoder_is_placed(branch, split):
    """The decoder split over two cards has no single place to restore its pages to; another component split is no
    reason to give the prefix up."""
    placed = {name: SimpleNamespace(devices=["cuda:0", "cuda:1"] if name == split else ["cuda:0"])
              for name in ("vision", "lm")}
    _, handler = _handler(branch, decoding("autoregressive_generation", "lm", components=("vision",)),
                          plan=SimpleNamespace(components=placed))
    if branch == "pytorch":
        asked = []
        handler._can_restore_prefix(SimpleNamespace(placement_known=lambda *, split: asked.append(split) or True))
        assert asked == [split == "lm"]
        return
    handler._primary_kv_cache = None
    cache = SimpleNamespace(k_pools=[None])                 # its layer count is read once the decoder's card is known
    if split == "lm":
        assert handler._place_private_cache_for_restore(cache, handler.ctx.executors["lm"]) is False
    else:
        with pytest.raises(AttributeError, match="num_layers"):
            handler._place_private_cache_for_restore(cache, handler.ctx.executors["lm"])


# ---- the other flows ---------------------------------------------------------------------------------------------

def _diffusion_flow(branch, topology):
    module = _module(branch, "core.flow.next_token_diffusion", "flow.next_token_diffusion")
    flow = object.__new__(module.NextTokenDiffusionEngine if branch == "pytorch"
                          else module.TritonNextTokenDiffusionEngine)
    flow.ctx, flow._ensure_weights_loaded = SimpleNamespace(pkg=SimpleNamespace(topology=topology)), _nothing
    return module, flow


@BRANCHES
def test_a_next_token_diffusion_runs_the_text_head_the_container_names(branch):
    _, flow = _diffusion_flow(branch, decoding("next_token_diffusion", "lm", head="lm_head"))
    assert flow._components()[:2] == ["lm", "lm_head"] and flow._logits_head()._component == "lm_head"
    _, whole = _diffusion_flow(branch, decoding("next_token_diffusion", "lm"))
    assert whole._components() == ["lm", *flow._components()[2:]] and whole._logits_head()._component is None


@BRANCHES
def test_a_next_token_diffusion_takes_its_rows_from_the_decoder_s_table(branch, monkeypatch):
    topology = decoding("next_token_diffusion", "lm", components=("vision",), rows=table("vision", "tokens", 2.0))
    topology["components"]["vision"]["token_embedding"] = table("vision", "another", 3.0)
    module, flow = _diffusion_flow(branch, topology)
    decoder = _module(branch, "core.flow.autoregressive", "flow.autoregressive")
    handler = decoder.AutoregressiveHandler if branch == "pytorch" else decoder.TritonAutoregressiveHandler
    monkeypatch.setattr(handler, "__init__", _nothing)
    monkeypatch.setattr(handler, "_create_session", _nothing)
    flow._execute_component = flow._unload_component_weights = _nothing

    class Asked(Exception):
        pass

    def rows(ctx, load, declared):
        raise Asked(tuple(declared))
    monkeypatch.setattr(module, "TokenRows", rows)
    arguments = [None] * (len(inspect.signature(flow._generate_kv).parameters))
    with pytest.raises(Asked) as asked:
        flow._generate_kv(*arguments)
    assert asked.value.args == (("vision", "tokens", 2.0),)


@BRANCHES
def test_an_encoder_decoder_of_two_encoders_is_refused(branch, monkeypatch):
    module = _module(branch, "core.flow.encoder_decoder", "flow.encoder_decoder")
    door = _module(branch, "core.flow.audio_utils", "audio_frontend")
    monkeypatch.setattr(door, "preprocess_audio_input" + ("" if branch == "pytorch" else "_np"), _nothing)
    stages = [{"component": name, "execution": "forward"} for name in ("encoder", "projector")]
    topology = decoding("encoder_decoder", "decoder", components=("encoder", "projector"), audio={"stages": stages})
    engine = object.__new__(module.EncoderDecoderEngine if branch == "pytorch" else module.TritonEncoderDecoderEngine)
    engine.ctx = SimpleNamespace(pkg=SimpleNamespace(topology=topology, defaults={}))
    with pytest.raises(RuntimeError, match=r"one 'forward' stage.*'encoder', 'projector'"):
        engine.execute()


# ---- the planner -------------------------------------------------------------------------------------------------

IMAGE = decoding("autoregressive_generation", "lm", head="image_head", components=("vision", "text_head"),
                 generation={"type": "autoregressive_image"}, vlm={"head_component": "text_head"})


def _bindings(branch, topology, tmp_path):
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps({"prompt_margin": 40}), encoding="utf-8")
    return importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings").FlowBindings(topology, tmp_path, "m")


@BRANCHES
def test_the_decoder_is_priced_at_the_prompt_and_both_heads_at_one_row(branch, tmp_path):
    flow = _bindings(branch, IMAGE, tmp_path)
    assert {name: flow.prompt_prefill_length(name) for name in IMAGE["components"]} == {
        "vision": None, "text_head": None, "image_head": None, "lm": 40}
    assert {name: flow.head_rows(name) for name in IMAGE["components"]} == {
        "vision": None, "text_head": 1, "image_head": 1, "lm": None}
    assert {name for name in IMAGE["components"] if flow.head_runs_without_amp(name)} == {"text_head"}


@BRANCHES
def test_a_flow_that_decodes_nothing_has_no_head(branch, tmp_path):
    topology = {"components": {"transformer": {}},
                "flow": {"type": "iterative_process", "generation": {"lm_component": "transformer", "head_component": "transformer"}}}
    flow = _bindings(branch, topology, tmp_path)
    assert flow.head_runs_without_amp("transformer") is False and flow.head_rows("transformer") is None
    assert flow.prompt_prefill_length("transformer") is None


@BRANCHES
def test_the_decoder_and_both_heads_run_at_every_token(branch):
    uses = importlib.import_module(f"neurobrix.{branch}.prism.time_estimate").uses_per_request
    flow = {**IMAGE["flow"], "order": list(IMAGE["components"])}
    assert uses(flow, None, 8) == {"vision": ("once", 1), **{name: ("token", 8) for name in ("lm", "text_head", "image_head")}}
    # a flow that decodes nothing names no decoder, and none is asked of it
    assert uses({"type": "iterative_process", "order": ["vae"]}, None, None) == {"vae": ("once", 1)}


@BRANCHES
def test_a_streamed_component_asks_the_container_once_what_its_flow_reads(branch, tmp_path, monkeypatch):
    import neurobrix.core.runtime.flow_reads as flow_reads
    base = _module(branch, "strategies.base", "strategies.base")
    streaming = _module(branch, "strategies.layer_streaming", "strategies.layer_streaming")
    context = base.StrategyContext(strategy_name="layer_streaming", allocations={}, component_executors={},
                                   topology=decoding("vlm", "lm", head="lm_head", components=("talker",)),
                                   runtime_package=SimpleNamespace(cache_path=str(tmp_path)))
    strategy = streaming.LayerStreamingStrategy(context, "layer_streaming")
    asked, real = [], flow_reads.components_read_by_the_flow
    monkeypatch.setattr(flow_reads, "components_read_by_the_flow", lambda *a: asked.append(1) or real(*a))
    held = {}
    for name in ("lm", "talker", "lm_head", "lm"):
        executor = SimpleNamespace(
            _dag={"input_tensor_ids": ["input::inputs_embeds"]}, non_block_keys=lambda path, component: {TABLE},
            load_flow_read_weights=lambda path, component, keys, **_: held.setdefault(component, set(keys)))
        strategy._ensure_flow_reads(name, executor)
    assert held == {"lm": {TABLE}, "lm_head": {TABLE}}, "a talker fed rows of other components' tables lends none"
    assert asked == [1]
