"""The plan prices every decode cache the flow opens, from the facts the session builds it from.

`core.runtime.lm_facts` is the one reader: the LM facts (the package's `lm_config`, else the LM
component's extracted values), the component a flow decodes with, and how many sequences the
cache holds at once. Before it, Prism read `lm_config` alone and priced no cache for VibeVoice's
next-token diffusion, whose session opened two (the prompt context and the CFG negative one):
714 MiB unplanned (2026-09-29, the derived census). Janus's image generation decodes
[cond, uncond] as a batch of two and was priced for one.

Injections, each seen RED: `_read_lm_config` back to `defaults["lm_config"]` only -> the
VibeVoice plan case; `decode_sequences` returning 1 -> both pricing cases; the compiled session
reading `lm_config` directly -> the one-reader case; the solver reading the flow through
`container.get_topology()` (a deprecated alias of the graph, None on a real plan, since deleted from
NBXContainer) -> both Prism cases.
"""
import ast
import inspect
import json
import textwrap

from neurobrix.core.runtime import lm_facts as F

VIBEVOICE_TOPO = {
    "components": {"model.language_model": {}, "model.prediction_head": {}},
    "flow": {"type": "next_token_diffusion",
             "stages": [{"component": "model.language_model", "execution": "forward"},
                        {"component": "model.prediction_head", "execution": "diffusion",
                         "diffusion": {"condition_from": "model.language_model"}}]},
    "extracted_values": {"model.language_model": {"num_layers": 28, "num_heads": 12,
                                                  "hidden_size": 1536}},
}
# the state the build declares for each decoder (core/state/price.py): what Prism prices the cache from
VIBEVOICE_KV = {"kind": "kv", "layers": 28, "kv_heads": 12, "k_dim": 128, "v_dim": 128, "dtype": "bfloat16"}
JANUS_KV = {"kind": "kv", "layers": 30, "kv_heads": 32, "k_dim": 128, "v_dim": 128, "dtype": "bfloat16", "window": 16384}
JANUS_TOPO = {"components": {"language_model": {}, "gen_head": {}},
              "flow": {"type": "autoregressive_generation",
                       "generation": {"type": "autoregressive_image",
                                      "lm_component": "language_model", "head_component": "gen_head"}}}


def _guidance_facts(root):
    """The contract 2.2 guidance facts each guided component declares (amendment 14): VibeVoice's prediction head its
    formula, Janus' image head its guidance_mode and formula."""
    for comp, config in (("model.prediction_head", {"cfg_formula": "uncond_plus_scale_diff"}),
                         ("gen_head", {"guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff"})):
        (root / "components" / comp).mkdir(parents=True, exist_ok=True)
        (root / "components" / comp / "profile.json").write_text(json.dumps({"config": config}))
    return root


def test_the_lm_facts_are_the_packages_else_the_components_extracted_values():
    assert F.lm_config_of({"lm_config": {"num_layers": 3}}, VIBEVOICE_TOPO, "model.language_model") \
        == {"num_layers": 3}
    got = F.lm_config_of({}, VIBEVOICE_TOPO, "model.language_model")
    assert (got["num_layers"], got["num_heads"], got["hidden_size"], got["num_kv_heads"]) \
        == (28, 12, 1536, None)


def test_a_decoder_without_config_facts_takes_them_from_its_declared_state():
    """canary-qwen's llm and chatterbox's t3_cfg: no lm_config, extracted values without an architecture; the
    KV state the build declares (read from the graph) is the record the facts are read from."""
    topo = {"components": {"perception": {}, "llm": {}},
            "flow": {"type": "audio_llm", "audio": {"stages": [{"component": "perception", "execution": "forward"},
                                                               {"component": "llm", "execution": "autoregressive"}]}},
            "extracted_values": {"llm": {"dtype": "bfloat16"}},
            "state": {"llm": [{"kind": "kv", "layers": 28, "kv_heads": 16, "k_dim": 128, "v_dim": 128,
                               "dtype": "bfloat16", "window": 40960}]}}
    assert F.decode_lm_component(topo, topo["components"]) == "llm"
    facts = F.lm_config_of({}, topo, "llm")
    assert (facts["num_layers"], facts["num_kv_heads"], facts["head_dim"], facts["max_position_embeddings"]) == (28, 16, 128, 40960)
    assert facts["num_heads"] is None and facts["hidden_size"] is None
    import pytest
    with pytest.raises(RuntimeError, match="declares no KV state"):
        F.lm_config_of({}, {**topo, "state": {}}, "llm")


def test_the_decoder_is_named_by_the_flow():
    assert F.decode_lm_component(VIBEVOICE_TOPO, VIBEVOICE_TOPO["components"]) == "model.language_model"
    assert F.decode_lm_component(JANUS_TOPO, JANUS_TOPO["components"]) == "language_model"
    assert F.decode_lm_component({"flow": {"type": "iterative_process"}}, []) is None


def test_the_cache_holds_every_sequence_the_decoder_runs(tmp_path):
    root = _guidance_facts(tmp_path)
    assert F.decode_sequences(VIBEVOICE_TOPO, {"cfg_scale": 1.3}, None, root) == 2
    assert F.decode_sequences(VIBEVOICE_TOPO, {"cfg_scale": 1.0}, None, root) == 1   # the formula's neutral scale
    assert F.decode_sequences(VIBEVOICE_TOPO, {"cfg_scale": 1.3}, {"global.guidance_scale": 1.0}, root) == 1
    assert F.decode_sequences(JANUS_TOPO, {"guidance_scale": 5.0}, None, root) == 2
    assert F.decode_sequences(JANUS_TOPO, {"guidance_scale": 1.0}, None, root) == 1
    assert F.decode_sequences({"flow": {"type": "autoregressive_generation",
                                        "generation": {"type": "autoregressive"}}}, {}) == 1


class _Container:
    """As the plan's NBXContainer is: its topology on disk in the cache, and a `get_topology()` that
    answers None, as the deprecated alias of `get_graph()` did on every real plan (the alias is deleted). The first form of these tests gave the
    stub a working get_topology, and the solver's reads through it passed here while every real
    plan saw None (98/98 plans unchanged, 2026-09-29)."""
    def __init__(self, root, topology, defaults):
        self.cache_path = _guidance_facts(root)
        (root / "runtime").mkdir(parents=True, exist_ok=True)
        (root / "runtime" / "defaults.json").write_text(json.dumps(defaults))
        (root / "topology.json").write_text(json.dumps(topology))

    def get_topology(self):
        return None
    def get_manifest(self):
        return {"family": "test"}      # the family the TTS sequence count would read its cascade from


def test_prism_prices_the_next_token_diffusion_cache_for_both_contexts(tmp_path):
    from neurobrix.pytorch.prism.solver import PrismSolver
    from neurobrix.core.state.price import kv_token_bytes
    from neurobrix.pytorch.torch_dtypes import itemsize
    solver = PrismSolver()
    c = _Container(tmp_path, {**VIBEVOICE_TOPO, "state": {"model.language_model": [VIBEVOICE_KV]}},
                   {"cfg_scale": 1.3, "max_tokens": 2048})
    one = kv_token_bytes(VIBEVOICE_KV, "float16", 1, itemsize)
    assert one == 28 * 12 * (128 + 128) * 2
    assert solver._kv_token_bytes(c, "float16") == 2 * one


def test_prism_prices_the_image_generation_cache_at_the_guidance_batch(tmp_path):
    from neurobrix.pytorch.prism.solver import PrismSolver
    from neurobrix.core.state.price import kv_token_bytes
    from neurobrix.pytorch.torch_dtypes import itemsize
    solver = PrismSolver()
    c = _Container(tmp_path, {**JANUS_TOPO, "state": {"language_model": [JANUS_KV]}}, {"guidance_scale": 5.0})
    assert solver._kv_token_bytes(c, "float16") == 2 * kv_token_bytes(JANUS_KV, "float16", 1, itemsize)


def test_both_sessions_read_the_one_brick():
    from neurobrix.pytorch.core.flow import autoregressive as CA
    from neurobrix.triton.flow import autoregressive as TA
    assert TA.session_lm_config is F.lm_config_of
    src = textwrap.dedent(inspect.getsource(CA.AutoregressiveHandler._create_session)) \
        if hasattr(CA, "AutoregressiveHandler") else inspect.getsource(CA)
    calls = {n.func.id for n in ast.walk(ast.parse(src))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "lm_config_of" in calls


def test_both_sessions_refuse_a_plan_without_the_cache():
    """The constant-sized cache both sessions fell back on (22 layers, 32 heads, float16 in the
    Triton session; the request's budget in the compiled one) ran VibeVoice unplanned; a plan
    without a cache is refused by name in both engines now."""
    import pytest
    from types import SimpleNamespace
    from neurobrix.pytorch.core.module.cache.factory import StateCacheFactory
    from neurobrix.triton.flow.autoregressive import session_kv_params
    lmc = {"num_layers": 2, "num_heads": 2, "hidden_size": 16}
    with pytest.raises(RuntimeError, match="no KV cache"):
        session_kv_params(None, 0, 64)
    ctx = SimpleNamespace(plan=SimpleNamespace(kv_cache_plan=None))
    with pytest.raises(RuntimeError, match="no KV cache"):
        StateCacheFactory.create(ctx, lmc, "cuda", "float16")


def test_a_decoder_without_its_facts_is_refused_by_name():
    """No lm_config and no extracted values for the decoding component: refused, naming what is
    missing - never a dict of Nones that every `if not lm_config` gate lets through (review
    2026-09-29)."""
    import pytest
    with pytest.raises(RuntimeError, match="num_layers, num_heads, hidden_size"):
        F.lm_config_of({}, {"extracted_values": {}}, "model.language_model")


def test_serving_a_decoder_without_a_declared_window_is_refused_by_that_name(tmp_path):
    """Serve plans the full context window; VibeVoice's decoder declares none (its declared KV state carries no
    window). The plan said 'no strategy can fit model + KV cache' - a budget - where the cause is the missing window."""
    import pytest
    from neurobrix.pytorch.prism.solver import PrismSolver
    solver = PrismSolver()
    solver._serve_mode = True
    solver._serve_requested = True
    c = _Container(tmp_path, {**VIBEVOICE_TOPO, "state": {"model.language_model": [VIBEVOICE_KV]}},
                   {"cfg_scale": 1.3, "max_tokens": 2048})
    with pytest.raises(RuntimeError, match="whole window, and its KV state declares none"):
        solver._compute_kv_cache_plan(c, "float16", 16 * 2 ** 30)
