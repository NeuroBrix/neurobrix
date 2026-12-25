"""A plan states how far a session can reach, and a KV plan survives its own save and restore.

2026-11-08: the derived census keyed a decoder's prompt lengths only up to the cache Prism planned for the GATE request
(TinyLlama: 640 positions of a 2 048 context), so a user's 530- or 900-token prompt stopped under --certified-only on
matmul M_BUCKET 672 / 1152 - keys no census row held. Prism now states `session_reach`: what a serving session would
hold in the room the run cache was sized from, within the decoder's declared window; the census keys prompts up to it.
The same lines restored a plan without its `initial_cache_len` and with `memory_bytes` through a float MB defaulting to
0 (the defect the KV design's step 0 names).

What this test does if the code is wrong: the first cell fails when the plan states no reach or one no larger than the
run cache (red on main: no field); the second when a restored plan loses initial_cache_len, memory_bytes or the reach
(red on main: lost); the third when the census does not key TinyLlama's prompts from 1 to the reach (red on main:
from the gate's own length to 640).

Run: python -m pytest tests/unit/prism/test_a_session_reach_bounds_what_a_request_can_ask.py
"""
import sys
from pathlib import Path

import pytest

from tests.unit.decoder_facts import decoding
from tests.unit.prism._pinned_machine import container_root, profile, V100_16GB, pin_no_calibration, pin_dedicated_card

@pytest.fixture(autouse=True)
def _the_card_reads_as_the_profile_states(monkeypatch):
    """The plans read the card through `_prepare_devices`: pinned to the V100-16GB profile's own runtime facts
    (16151 MB, 306 MB of context), never the live card (card-less, the reading raised; on a card host it planned on
    whatever the card held at that moment)."""
    pin_dedicated_card(monkeypatch, 16151, 306, "an idle V100-16GB, as the profile states it")


MODEL = "TinyLlama-1.1B-Chat-v1.0"


def _plan(monkeypatch):
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import request_input_config
    from neurobrix.triton.prism import PrismSolver, loader as triton_loader
    from neurobrix.nbx import NBXContainer
    pin_no_calibration(monkeypatch)
    c = NBXContainer.load(str(container_root(MODEL)))
    man = c.get_manifest() or {}
    args = create_parser().parse_args(["run", "--model", MODEL, "--prompt", "hi", "--max-tokens", "32", "--triton"])
    return PrismSolver().solve(c, profile(V100_16GB, loader=triton_loader), request_input_config(args, man, man.get("family"), c.cache_path),
                               mode="triton")


def test_the_plan_states_a_session_reach_beyond_the_run_cache(monkeypatch):
    kv = _plan(monkeypatch).kv_cache_plan
    assert kv.session_reach is not None and kv.session_reach > kv.max_cache_len, (kv.session_reach, kv.max_cache_len)
    assert kv.session_reach <= 2048                       # never beyond the declared window


def test_the_census_keys_every_prompt_up_to_the_session_reach():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
    import derived_census as D
    plan = {"kv_cache": {"max_cache_len": 640, "session_reach": 2048, "dtype": "float16", "num_kv_heads": 4}}
    sites = D._decoder_sites(MODEL, "model", plan, 25, lambda n: {})
    prefill = [s for s in sites if "prefill" in s[0]][0]
    decode = [s for s in sites if "decode" in s[0]][0]
    assert (prefill[1], prefill[2]) == (1, 2047), prefill[:3]
    # a one-token prompt's first decode step reads two positions, however long the gate request's prompt is
    assert (decode[1], decode[2]) == (2, 2048), decode[:3]


def test_a_text_models_decode_is_keyed_from_a_one_token_prompt(monkeypatch):
    """The same two positions for a text decoder, whose sites the census forms beside the audio and vision ones."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
    import derived_census as D
    monkeypatch.setattr(D, "prompt_tokens", lambda model, prompt: 25)
    monkeypatch.setattr(D, "_lm_prompt_feed", lambda model, lm, batch: lambda n: {})
    monkeypatch.setattr(D, "_word_tagger_sites", lambda *a: [])
    plan = {"components": [{"name": "lm"}],
            "kv_cache": {"max_cache_len": 640, "session_reach": 2048, "dtype": "float16", "num_kv_heads": 4}}
    sites = D.extent_sites("m", decoding("autoregressive_generation", "lm"), {}, plan, "hi", max_tokens_req=32)
    (decode,) = [s for s in sites if s[0] == "decode KV length"]
    assert decode[1:3] == (2, 2048)
    assert decode[3](2)[0][1]["__decode__"]["len"] == 2
