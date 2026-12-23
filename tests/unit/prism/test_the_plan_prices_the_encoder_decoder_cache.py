"""The plan prices the encoder-decoder decoder's KV cache, and both engines build it from the plan.

The encoder-decoder flow (whisper) built its decoder cache from the decoder's graph and max_tokens, and
the plan priced none (`kv_cache: null`) - VibeVoice's class, small here (whisper-large-v3-turbo: 11.8 MB).
Now `core.runtime.lm_facts.decode_lm_component` reads the decoder the flow names, so Prism prices
its cache as `topology.json` `state` declares it (equal to the graph's self-attention geometry on both whispers,
measured), and each flow takes the plan's cache
(`decoder_cache_from_plan`), refusing a plan without one, of another geometry than its graph's
(`decoder_cache_facts`, the flow's own reader), or shorter than the window it decodes.

Injections, each seen RED: decode_lm_component's encoder-decoder case removed -> the plan case; the
refusal on a missing cache removed -> the refusal case; a flow sizing from max_tokens again -> the
both-flows case.
"""
import ast
import inspect
import textwrap
from types import SimpleNamespace

import pytest

from neurobrix.core.runtime import lm_facts as F
from tests.unit.decoder_facts import decoding

MODEL = "whisper-large-v3-turbo"


def test_the_decoder_is_the_one_the_flow_names():
    topo = decoding("encoder_decoder", "model.decoder", head="proj_out", components=["model.encoder"], stages=[
        {"component": "model.encoder", "execution": "forward"},
        {"component": "model.decoder", "execution": "autoregressive", "cross_attention_from": "model.encoder"}])
    assert F.decode_lm_component(topo) == "model.decoder"


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_an_encoder_decoder_is_planned_without_an_lm_config(branch, monkeypatch):
    """Contract 2.7.2 gives `lm_config` to the families whose decoder is a language model: speech recognition carries
    none, its decoder's facts are its graph's. Any other decoding flow without one is refused by name."""
    import importlib
    from neurobrix.core.config.container_contract import ContractRefusal
    solver = object.__new__(importlib.import_module(f"neurobrix.{branch}.prism.solver").PrismSolver)
    monkeypatch.setattr(solver, "_read_defaults", lambda container: {"max_tokens": 448}, raising=False)
    monkeypatch.setattr(solver, "_flow_topology", lambda container: container, raising=False)
    whisper = decoding("encoder_decoder", "model.decoder")
    assert solver._read_lm_config(whisper) is None
    assert F.declared_context({"max_tokens": 448}, whisper) is None
    assert F.decoder_masks(SimpleNamespace(topology=whisper, defaults={}), "model.decoder", 2) == F.decoder_masks(
        SimpleNamespace(topology={}, defaults={}), "model.decoder", 2)
    with pytest.raises(ContractRefusal, match="the decode cache of 'lm'"):
        solver._read_lm_config(decoding("audio_llm", "lm"))


def test_the_plan_prices_the_decoders_cache_at_its_graphs_geometry(monkeypatch):
    from neurobrix.pytorch.prism.profiler import InputConfig
    from neurobrix.pytorch.prism.solver import PrismSolver
    from neurobrix.nbx.container import NBXContainer
    from tests.unit.prism._pinned_machine import V100_16GB, container_root, impose_rung, pin_dedicated_card, profile
    pin_dedicated_card(monkeypatch, 16151, 267, "the rack's card 0, 2026-09-29")
    impose_rung(monkeypatch, 16384)
    monkeypatch.delenv("NBX_FORCE_STRATEGY", raising=False)
    c = NBXContainer.load(str(container_root(MODEL)))
    plan = PrismSolver().solve_smart(c, profile(V100_16GB), InputConfig(batch_size=1), mode="triton")
    kv = plan.kv_cache_plan
    assert kv is not None, "the plan priced no cache for the decoder its flow decodes with"
    dec = next(x for x in c.get_neural_components() if x.name == "model.decoder")
    facts = F.decoder_cache_facts(dec.graph)
    assert (kv.num_layers, kv.num_kv_heads, kv.k_head_dim, kv.v_head_dim) == \
        (facts["num_layers"], facts["num_heads"], facts["head_dim"], facts["head_dim"])
    assert F.decoder_cache_from_plan(kv, facts, 448, "model.decoder") is kv


def test_a_plan_without_the_cache_or_of_another_geometry_is_refused():
    facts = {"num_layers": 4, "num_heads": 20, "head_dim": 64}
    with pytest.raises(RuntimeError, match="carries no KV cache"):
        F.decoder_cache_from_plan(None, facts, 448, "model.decoder")
    other = SimpleNamespace(num_layers=4, num_kv_heads=8, k_head_dim=64, v_head_dim=64, max_cache_len=576)
    with pytest.raises(RuntimeError, match="priced another decoder"):
        F.decoder_cache_from_plan(other, facts, 448, "model.decoder")
    short = SimpleNamespace(num_layers=4, num_kv_heads=20, k_head_dim=64, v_head_dim=64, max_cache_len=100)
    with pytest.raises(RuntimeError, match="holds 100 positions"):
        F.decoder_cache_from_plan(short, facts, 448, "model.decoder")


def test_both_engines_build_the_cache_from_the_plan():
    """One opener per engine (core/flow/decoder_cache.py, triton/flow/decoder_cache.py) sizes the cache from
    the plan, and the encoder-decoder flows ask it (step 3, 2026-10-18: every decoding flow does)."""
    from neurobrix.core.flow import decoder_cache as CD
    from neurobrix.pytorch.core.flow import encoder_decoder as CE
    from neurobrix.triton.flow import decoder_cache as TD, encoder_decoder as TE
    for mod in (CD, TD):
        src = textwrap.dedent(inspect.getsource(mod.open_decoder_cache))
        calls = {n.func.id for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        assert "decoder_cache_from_plan" in calls, f"{mod.__name__} sizes its cache itself"
        assert "max_cache_len=int(max_tokens)" not in src, f"{mod.__name__} sizes from max_tokens"
    for mod, cls, fn in ((CE, CE.EncoderDecoderEngine, "_open_cache"), (TE, TE.TritonEncoderDecoderEngine, "_open_cache")):
        src = textwrap.dedent(inspect.getsource(getattr(cls, fn)))
        calls = {n.func.id for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        assert "open_decoder_cache" in calls, f"{mod.__name__}.{fn} opens its cache beside the shared opener"
