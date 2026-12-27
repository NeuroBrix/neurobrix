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
def test_a_next_token_diffusion_denoises_with_the_head_the_container_names(branch):
    _, flow = _diffusion_flow(branch, decoding("next_token_diffusion", "lm"))
    fed, noise = [], SimpleNamespace(shape=(2, 64))
    flow.ctx.executors = {flow._parts.diffusion_head: SimpleNamespace(run=lambda inputs: fed.append(inputs) or {"eps": noise})}
    assert flow._head_forward("noisy", "when", "what") is noise
    assert fed == [{"noisy_images": "noisy", "timesteps": "when", "condition": "what"}]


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
    arguments = [SimpleNamespace(ids=[]), *[None] * (len(inspect.signature(flow._generate_kv).parameters) - 1)]
    with pytest.raises(Asked) as asked:
        flow._generate_kv(*arguments)
    assert asked.value.args == (("vision", "tokens", 2.0),)


@BRANCHES
def test_an_encoder_decoder_of_two_encoders_is_refused(branch):
    module = _module(branch, "core.flow.encoder_decoder", "flow.encoder_decoder")
    stages = [{"component": name, "execution": "forward"} for name in ("encoder", "projector")]
    topology = decoding("encoder_decoder", "decoder", components=("encoder", "projector"), audio={"stages": stages})
    engine = object.__new__(module.EncoderDecoderEngine if branch == "pytorch" else module.TritonEncoderDecoderEngine)
    engine.ctx = SimpleNamespace(pkg=SimpleNamespace(topology=topology, defaults={}),
                                 variable_resolver=SimpleNamespace(resolved={}))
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


# ---- the prefix a request reuses, and the end of a request ----------------------------------------------------------

GATES = [({}, 5), ({"gen_type": "autoregressive_image"}, 0), ({"batch": 2}, 0), ({"tier": False}, 0), ({"cache": None}, 0),
         ({"cache": SimpleNamespace(paged=False)}, 0), ({"placed": False}, 0)]


@BRANCHES
@pytest.mark.parametrize("given,start", GATES, ids=["restored", "image", "two sequences", "no tier", "no cache", "not paged", "split"])
def test_a_request_without_a_session_restores_its_prefix_when_nothing_forbids_it(branch, given, start):
    asked = {"gen_type": "autoregressive_text", "batch": 1, "tier": True, "cache": SimpleNamespace(paged=True, spilled=False, page_tokens=4), "placed": True, **given}
    _, handler = _handler(branch, decoding("autoregressive_generation", "lm"))
    handler.ctx.kv_tier = SimpleNamespace(restore_into=lambda cache, ids, state: len(ids), has_match=lambda *a, **kw: True, note_request=lambda *a: None) if asked["tier"] else None
    handler._can_restore_prefix = handler._place_private_cache_for_restore = lambda *_a: asked["placed"]
    session = SimpleNamespace(kv_wrapper=SimpleNamespace(cache=asked["cache"]), recurrent_state=None, executor=None)
    assert handler._restore_prefix(None, session, [1, 2, 3, 4, 5], asked["batch"], asked["gen_type"]) == start


@pytest.mark.parametrize("cache,tier,prepared", [("paged", True, True), ("paged", False, False), ("static", True, False)])
@pytest.mark.parametrize("held,start", [(4, 4), (3, 0)])
def test_a_session_reuses_what_its_cache_holds_once_its_parked_continuation_is_back(cache, tier, prepared, held, start):
    """The PyTorch session: the tier brings a parked continuation back into a cache that can take pages, then the
    prefix is what the session matches, none when the recurrent state stands elsewhere."""
    _, handler = _handler("pytorch", decoding("autoregressive_generation", "lm"))
    asked, state = [], SimpleNamespace(seq_len=held)
    handler.ctx.kv_tier = SimpleNamespace(prepare=lambda *given: asked.append(given)) if tier else None
    kv = SimpleNamespace(cache=SimpleNamespace(**({"tier_resume": None} if cache == "paged" else {})),
                         match=lambda ids: len(ids) - 1)
    session = SimpleNamespace(kv_wrapper=None, recurrent_state=state)
    assert handler._restore_prefix(kv, session, [1, 2, 3, 4, 5], 1, "autoregressive_text") == start
    assert asked == ([(kv, kv.cache, [1, 2, 3, 4, 5], state)] if prepared else [])


@BRANCHES
@pytest.mark.parametrize("persistent", [False, True])
def test_the_end_of_a_request_unloads_the_decoder_unless_the_next_one_needs_it(branch, persistent):
    module, handler = _handler(branch, decoding("autoregressive_generation", "lm", head="lm_head"), kv_tier=None)
    handler.ctx.persistent_mode, unloaded = persistent, []
    handler._unload_component_weights = unloaded.append
    handler._decode_audio_tokens = handler._unload_non_lm_weights = _nothing
    handler._resolved_with_the_prefilled_ids = lambda ids: {}
    session = SimpleNamespace(kv_wrapper=None, cleanup=_nothing, get_cache_len=lambda: 0)
    made = SimpleNamespace(process_output=_nothing, get_generated_tokens=lambda: [7])
    ids = SimpleNamespace(shape=(1, 3))
    handler._finalize_execute({"type": "autoregressive_text"}, session, made, made, ids, [1, 2, 3], None, 0)
    assert unloaded == ([] if persistent else ["lm"])


def test_an_image_decode_gives_the_decoder_s_memory_back_before_its_pictures_are_made():
    module, handler = _handler("triton", decoding("autoregressive_generation", "lm"), kv_tier=None)
    handler.ctx.persistent_mode, seen = True, []
    handler._unload_component_weights = lambda name: seen.append(("unload", name))
    handler._decode_audio_tokens, handler._resolved_with_the_prefilled_ids = _nothing, lambda ids: {}
    strategy = object.__new__(module.TritonImageStrategy)
    strategy.process_output = lambda *_a: seen.append("pictures")
    session = SimpleNamespace(kv_wrapper=None, cleanup=lambda **_k: seen.append("cleanup"), get_cache_len=lambda: 0)
    handler._finalize_execute({"type": "autoregressive_image"}, session, strategy, SimpleNamespace(get_generated_tokens=list),
                              SimpleNamespace(shape=(1, 3)), [1], None, 0)
    assert seen == ["cleanup", ("unload", "lm"), "pictures"]


@BRANCHES
def test_a_text_decode_reads_its_logits_through_the_head_the_container_names(branch):
    import numpy as np
    _, handler = _handler(branch, decoding("autoregressive_generation", "lm", head="lm_head"))
    strategy = handler._create_strategy({"type": "autoregressive_text"}, None)
    asked = []
    strategy._logits_of = lambda hidden: asked.append(hidden.tolist()) or "logits"
    rows = np.arange(6).reshape(1, 3, 2)
    assert strategy.get_logits(rows, 0) == "logits"
    assert asked == [[[[4, 5]]] if branch == "triton" else rows.tolist()]      # the compiled loop hands the last row over
    if branch == "triton":                                  # the scoring entry: every position
        assert strategy.get_logits_all(rows) == "logits" and asked[1:] == [rows.tolist()]


@BRANCHES
def test_a_generation_of_no_known_type_is_refused(branch):
    _, handler = _handler(branch, decoding("autoregressive_generation", "lm"))
    with pytest.raises(RuntimeError, match="'smell'"):
        handler._create_strategy({"type": "smell"}, None)


@BRANCHES
def test_an_encoder_decoder_gives_its_memory_back_on_its_card(branch, monkeypatch):
    module, given = _module(branch, "core.flow.encoder_decoder", "flow.encoder_decoder"), []
    monkeypatch.setattr(module, "release_flow_memory", given.append)
    engine = object.__new__(module.EncoderDecoderEngine if branch == "pytorch" else module.TritonEncoderDecoderEngine)
    engine.ctx = SimpleNamespace(primary_device="cuda:3")
    engine._release()
    assert given == ["cuda:3"]


# ---- what a request holds together, and never loads ------------------------------------------------------------------

def test_a_served_recording_holds_its_head_beside_the_sound_s_stages_when_it_has_one():
    from neurobrix.core.flow.base import resident_together
    stages = [{"component": "ears", "execution": "forward"}, {"component": "lm", "execution": "autoregressive"}]
    for head, served, first in (("lm_head", True, {"ears", "lm_head"}), ("lm_head", False, {"ears"}), (None, True, {"ears"})):
        held = decoding("audio_llm", "lm", head=head, audio={"stages": stages})
        assert resident_together(held, "triton", served=served) == [first, {"lm", head} - {None}]


def test_a_text_answer_keeps_what_its_eyes_share_with_the_image_generation():
    from neurobrix.core.flow.base import unloaded_by_request
    generation = {"type": "autoregressive_image", "head_component": "gen_head", "embed_component": "gen_embed",
                  "aligner_component": "shared", "decoder_component": "vq"}
    topology = decoding("autoregressive_generation", "lm", generation=generation,
                        vlm={"vision_component": "eyes", "vision_projection_component": "shared", "head_component": "lm_head"})
    never = unloaded_by_request(topology, "text", inputs=frozenset({"image"}))
    assert {"gen_head", "gen_embed", "vq"} <= never and "shared" not in never


def test_a_generation_whose_decoder_gives_its_logits_runs_the_decoder_alone_at_each_token():
    from neurobrix.core.runtime import request_runs
    flow = decoding("autoregressive_generation", "lm", generation={"type": "autoregressive_text"})["flow"]
    assert request_runs.repeated_components(flow) == ("token", ("lm",))


@pytest.mark.parametrize("stands,moved", [(("cpu", 0), True), (("cuda", 1), True), (("cuda", 0), False)])
def test_a_tensor_is_brought_to_the_card_of_the_component_that_reads_it(stands, moved, monkeypatch):
    """The host's memory carries number 0 like the first card: it is no card."""
    from neurobrix.triton.flow import logits_head
    monkeypatch.setattr(logits_head, "transfer_tensor", lambda tensor, place: ("moved", place))
    tensor = SimpleNamespace(device=SimpleNamespace(kind=stands[0], index=stands[1]))
    assert logits_head.beside(SimpleNamespace(device="cuda:0"), tensor) == (("moved", 0) if moved else tensor)
