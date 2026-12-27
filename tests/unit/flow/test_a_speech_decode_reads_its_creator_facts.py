"""Contract amendment 7: the speech decoders read their creator facts from the container, never a literal.

VibeVoice (next-token diffusion) took its speech control ids from token names the engine spelled
(`<|vision_start|>` ...) and its prompt texts from strings written in both flows; s1-mini (dual AR) penalized
only its semantic head on a window of 32 written in the code, drew 1024 residual codes and 4096 semantic ids
from literals, and both bounded their decode by a container number the creator never fixes (the creator
decodes to the window). Each is now a container fact (contract 2.7.3, 2.7.5), refused by name when absent.

Mutations proved RED: the literal token names put back, the window or the residual size written in a flow,
the residual draw without its penalty, a null max_tokens turned into a number.
"""
import ast
from pathlib import Path

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow import audio_utils as AU
from neurobrix.core.runtime_values import MissingRuntimeValue, max_tokens_of, require_max_tokens, window_bound

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"
NTD_TWINS = (SRC / "pytorch/core/flow/next_token_diffusion.py", SRC / "triton/flow/next_token_diffusion.py")
DUAL_AR_TWINS = (SRC / "pytorch/core/flow/dual_ar.py", SRC / "triton/flow/dual_ar.py")

VV = {"speech_start_id": 151652, "speech_end_id": 151653, "speech_diffusion_id": 151654,
      "max_length_times": 2, "lm_config": {"max_position_embeddings": 64},
      "tts_system_prompt": " System says.\n", "tts_text_header": " Text input:\n",
      "tts_speaker_line": " Speaker {speaker}:{text}\n", "tts_speech_header": " Speech output:\n", "max_tokens": None}
S1 = {"temperature": 0.7, "top_p": 0.7, "repetition_penalty": 1.2, "repetition_window": 16,
      "residual_codebook_size": 1024}


# -- max_tokens null: the window the prompt leaves ---------------------------------------------------------------

def test_a_null_bound_is_the_window_the_prompt_leaves():
    assert window_bound(VV, 10) == 54
    assert max_tokens_of({}, VV, open_bound=lambda: window_bound(VV, 10)) == 54


def test_the_creator_prompt_multiple_tightens_the_window():
    assert window_bound(VV, 10, times=2) == 20          # min(64 - 10, 2 * 10)
    assert window_bound(VV, 40, times=2) == 24          # min(64 - 40, 80)


def test_the_request_bound_comes_first():
    assert max_tokens_of({"global.max_tokens": 7}, VV, open_bound=lambda: pytest.fail("asked the window")) == 7


def test_a_null_bound_without_a_window_rule_is_refused_by_name():
    with pytest.raises(MissingRuntimeValue, match="'max_tokens' is null"):
        require_max_tokens(VV)


def test_an_absent_bound_stays_a_named_refusal():
    with pytest.raises(MissingRuntimeValue, match="max_tokens"):
        require_max_tokens({}, open_bound=lambda: 5)


def test_a_window_nobody_declares_is_refused():
    with pytest.raises(ContractRefusal, match="lm_config"):
        window_bound({"max_tokens": None}, 10)
    with pytest.raises(ContractRefusal, match="max_position_embeddings"):
        window_bound({"lm_config": {}}, 10)


def test_a_prompt_that_fills_the_window_is_refused():
    with pytest.raises(MissingRuntimeValue, match="no room"):
        window_bound(VV, 64)


# -- VibeVoice: control ids ---------------------------------------------------------------------

def test_the_speech_ids_are_the_containers():
    assert AU.speech_diffusion_ids(VV, "vv") == (151652, 151653, 151654)
    for key in AU.SPEECH_DIFFUSION_ID_KEYS:
        with pytest.raises(ContractRefusal, match=key):
            AU.speech_diffusion_ids({k: v for k, v in VV.items() if k != key}, "vv")


# -- s1-mini: sampling, window, sizes ----------------------------------------------------------------------------

def test_the_dual_ar_sampling_is_the_containers_and_the_requests():
    got = AU.dual_ar_sampling({}, S1)
    assert got == {**S1, "temperature": 0.7, "top_p": 0.7}
    assert "codebook_size" not in got
    assert AU.dual_ar_sampling({"global.temperature": 0, "global.top_p": 0.5}, S1)["temperature"] == 0.0
    for key in S1:
        with pytest.raises(ContractRefusal, match=key):
            AU.dual_ar_sampling({}, {k: v for k, v in S1.items() if k != key})


def test_the_penalty_window_is_the_creators_zero_filled_one():
    assert AU.creator_penalty_window([], 16) == [0]
    assert AU.creator_penalty_window([5, 6], 16) == [5, 6, 0]
    h = list(range(1, 21))
    assert AU.creator_penalty_window(h, 16) == h[-16:]


def test_a_speaker_tag_is_the_containers():
    with pytest.raises(ContractRefusal, match="speaker_tag_template"):
        AU.dual_ar_prompt_ids([1, 2], None, 9, None, defaults={})


# -- both twins read them, no literal stands in their place ------------------------------------------------------

def _calls(path):
    tree = ast.parse(path.read_text())
    return {n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", None)
            for n in ast.walk(tree) if isinstance(n, ast.Call)}


@pytest.mark.parametrize("path", NTD_TWINS, ids=lambda p: p.parts[-3])
def test_each_speech_diffusion_twin_reads_the_facts(path):
    text = path.read_text()
    for spelled in ("<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "Speaker 0", "Speech output"):
        assert spelled not in text, spelled
    calls = _calls(path)
    assert {"speech_diffusion_ids", "spoken_script", "most_spoken_steps"} <= calls


@pytest.mark.parametrize("path", DUAL_AR_TWINS, ids=lambda p: p.parts[-3])
def test_each_dual_ar_twin_reads_the_facts(path):
    text = path.read_text()
    for literal in ("rep_window = 32", "acoustic_cb_size = 1024", "= 32, 1024", "+ 4096", '"temperature", 0.7',
                    '"top_p", 0.8', '"repetition_penalty", 1.2', "n_rows = 11", "n_codebooks = 11"):
        assert literal not in text, literal
    calls = _calls(path)
    assert {"dual_ar_sampling", "creator_penalty_window", "creator_slow_penalty_window",
            "creator_nucleus_mask", "apply_repetition_penalty", "window_bound"} <= calls
    # Both slow and fast draws penalize first, mask the unscaled nucleus, then call draw_from_probabilities(..., top_p=1.0).
    tree = ast.parse(text)
    penalties = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and getattr(n.func, "id", getattr(n.func, "attr", None)) == "apply_repetition_penalty"]
    assert len(penalties) >= 2
    draws = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "id", getattr(n.func, "attr", None)) in ("draw_from_probabilities", "_sample_token_np")]
    assert len(draws) >= 2
    for d in draws:
        kw = {k.arg: k.value for k in d.keywords}
        assert "top_p" in kw and isinstance(kw["top_p"], ast.Constant) and kw["top_p"].value == 1.0, ast.unparse(d)
        assert "seen_ids" in kw and isinstance(kw["seen_ids"], ast.Constant) and kw["seen_ids"].value is None, ast.unparse(d)
        assert "repetition_penalty" in kw and isinstance(kw["repetition_penalty"], ast.Constant) and kw["repetition_penalty"].value == 1.0, ast.unparse(d)
        assert isinstance(d.args[0], ast.Call) and getattr(d.args[0].func, "id", None) == "creator_nucleus_mask", ast.unparse(d)


def test_a_spoken_decode_stops_at_the_request_s_bound_else_the_creator_s_multiple_of_its_prompt_or_the_window():
    assert AU.most_spoken_steps({"global.max_tokens": 5}, {**VV, "max_tokens": None}, 10) == 5
    assert AU.most_spoken_steps({}, {**VV, "max_tokens": 7}, 10) == 7
    assert AU.most_spoken_steps({}, {**VV, "max_tokens": None}, 10) == 20, "twice its prompt"
    assert AU.most_spoken_steps({}, {**VV, "max_tokens": None}, 50) == 14, "what the window leaves"
    with pytest.raises(ContractRefusal, match="max_length_times"):
        AU.most_spoken_steps({}, {**{k: v for k, v in VV.items() if k != "max_length_times"}, "max_tokens": None}, 10)


def _fast_logits(num_codebooks: int, size: int):
    """Fast-head logits [1, num_codebooks, size] whose best code is 5 at every depth."""
    import numpy as np
    out = np.zeros((1, num_codebooks, size), dtype=np.float32)
    out[..., 5] = 4.0
    return out


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_each_residual_draw_joins_its_own_codebooks_history(branch, monkeypatch):
    """The creator penalizes each residual codebook on ITS OWN last codes (fish-speech inference.py:154-164): every
    draw joins the history of the codebook it was drawn for, so the next frame's window holds it."""
    import numpy as np
    n, size = 4, 16
    sampling = {"repetition_penalty": 1.1, "repetition_window": 16, "residual_codebook_size": size}
    history = [[] for _ in range(n)]
    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow.dual_ar import DualAREngine as Flow

        class Fast:
            def run(self, _inputs):
                return {"output": torch.from_numpy(_fast_logits(n, size))}
        draw = lambda: Flow._run_fast_codebooks(Fast(), torch.zeros(1, 8), 107, 100, n, 0.0, 1.0,  # noqa: E731
                                                np.random.RandomState(0), 1, "cpu", sampling=sampling,
                                                residual_history=history)
    else:
        from types import SimpleNamespace
        from neurobrix.triton.flow import dual_ar as triton_dual_ar
        Flow = triton_dual_ar.TritonDualAREngine
        # host arrays stand for the library's tensors: no card is read (the draw is host numpy either way)
        monkeypatch.setattr(triton_dual_ar, "Tensor", SimpleNamespace(from_numpy=lambda a: a))

        class Fast:
            def run(self, _inputs):
                return {"output": _fast_logits(n, size)}
        draw = lambda: Flow._run_fast_codebooks(Fast(), np.zeros((1, 8), np.float32), 107, 100, n, 0.0, 1.0,  # noqa: E731
                                                np.random.RandomState(0), 1, sampling=sampling,
                                                residual_history=history)
    first, second = draw(), draw()
    assert first[0] == second[0] == 7                           # codebook 0 is the semantic token's offset
    assert history[0] == []                                     # it is derived, never drawn
    assert history[1:] == [[first[k], second[k]] for k in range(1, n)]


# -- s1-mini: the five creator sampling rules (fish-speech d3df5050 inference.py:50-78,120-230,317-345) ----------

def _creator_logits_to_probs(logits_np, temperature: float, top_p: float, repetition_penalty: float,
                             previous_tokens=None):
    """Verbatim fp64 translation of fish_speech/models/text2semantic/inference.py:50-78 (commit d3df5050)."""
    import numpy as np
    torch = pytest.importorskip("torch")
    logits = torch.tensor(logits_np, dtype=torch.float64)
    if previous_tokens is not None:
        prev = torch.tensor(list(previous_tokens), dtype=torch.long)
        score = torch.gather(logits, dim=-1, index=prev)
        score = torch.where(score < 0, score * repetition_penalty, score / repetition_penalty)
        logits.scatter_(dim=-1, index=prev, src=score)
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cum_probs = torch.cumsum(torch.nn.functional.softmax(sorted_logits, dim=-1), dim=-1)
    sorted_indices_to_remove = cum_probs > top_p
    sorted_indices_to_remove[0] = False
    indices_to_remove = sorted_indices_to_remove.scatter(dim=-1, index=sorted_indices, src=sorted_indices_to_remove)
    logits = logits.masked_fill(indices_to_remove, -float("Inf"))
    logits = logits / max(temperature, 1e-5)
    return torch.nn.functional.softmax(logits, dim=-1).numpy()


def _engine_probs(branch: str, logits_np, temperature: float, top_p: float, repetition_penalty: float, seen_ids):
    """Run the branch's exact penalty -> creator_nucleus_mask -> temperature softmax chain and return probs."""
    import numpy as np
    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.seeded_draw import apply_repetition_penalty
    else:
        from nbxtensor.random import apply_repetition_penalty
    z = np.array(logits_np, dtype=np.float64, copy=True)
    apply_repetition_penalty(z, seen_ids, repetition_penalty)
    masked = AU.creator_nucleus_mask(z, top_p)
    scaled = masked / temperature
    exp_z = np.exp(scaled - scaled.max())
    return exp_z / exp_z.sum()


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("temperature, top_p, penalty, seen", [
    (0.7, 0.7, 1.2, None),
    (0.7, 0.7, 1.2, [0]),
    (0.7, 0.7, 1.2, [0, 2, 5, 2, 9]),
    (0.3, 0.5, 1.5, [1, 3, 4]),
    (1.3, 0.9, 1.1, [0, 7, 11]),
    (0.8, 0.01, 1.2, [0, 1]),       # tiny top_p: only the argmax survives
    (0.7, 0.99, 1.2, [2, 6]),
])
def test_dual_ar_sampling_probabilities_match_creator_to_1e12(branch, temperature, top_p, penalty, seen):
    import numpy as np
    rng = np.random.default_rng(42)
    for _ in range(5):
        logits = rng.standard_normal(64) * 2.0
        expected = _creator_logits_to_probs(logits, temperature, top_p, penalty, seen)
        got = _engine_probs(branch, logits, temperature, top_p, penalty, seen)
        assert np.allclose(got, expected, atol=1e-12, rtol=0.0)
        assert int(np.count_nonzero(got)) == int(np.count_nonzero(expected))


def test_creator_nucleus_mask_cuts_before_temperature_and_drops_crossing_candidate():
    import numpy as np
    # Unscaled softmax of [log(0.5), log(0.3), log(0.2)] is [0.5, 0.3, 0.2], cumsum [0.5, 0.8, 1.0].
    # At top_p=0.7, candidate 1 crosses 0.7 (0.8 > 0.7) and MUST be removed, leaving only candidate 0.
    logits = np.log(np.array([0.5, 0.3, 0.2], dtype=np.float64))
    masked = AU.creator_nucleus_mask(logits, 0.7)
    assert np.isfinite(masked[0]) and np.isneginf(masked[1]) and np.isneginf(masked[2])
    # Exact tie cum_probs == top_p is kept (strict >).
    logits_tie = np.log(np.array([0.5, 0.25, 0.25], dtype=np.float64))
    masked_tie = AU.creator_nucleus_mask(logits_tie, 0.75)
    assert np.isfinite(masked_tie[0]) and np.isfinite(masked_tie[1]) and np.isneginf(masked_tie[2])
    # Order matters: scaling by temperature=0.5 before top_p would sharpen probs to [0.658, 0.237, 0.105]
    # vs unscaled [0.5, 0.3, 0.2]; at top_p=0.85 unscaled keeps 2 candidates (0.8 <= 0.85), scaled keeps 1 (0.895 > 0.85).
    masked_order = AU.creator_nucleus_mask(logits, 0.85)
    assert int(np.sum(np.isfinite(masked_order))) == 2
    # top_p >= 1.0 leaves every logit unmasked (no fp rounding drop at 1.0).
    assert np.array_equal(AU.creator_nucleus_mask(logits, 1.0), logits)


def test_creator_slow_penalty_window_matches_column_zero_of_active_window():
    assert AU.creator_slow_penalty_window([], 4) == [0]
    f0, f1, f2, f3, f4 = [10, 0, 1], [11, 1, 2], [12, 2, 3], [13, 3, 4], [14, 4, 5]
    assert AU.creator_slow_penalty_window([f0], 4) == f0
    assert AU.creator_slow_penalty_window([f0, f1, f2], 4) == f0
    assert AU.creator_slow_penalty_window([f0, f1, f2, f3], 4) == f0
    assert AU.creator_slow_penalty_window([f0, f1, f2, f3, f4], 4) == f1


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_dual_ar_temperature_zero_is_argmax_and_slow_head_is_unmasked(branch):
    import numpy as np
    sampling = {"repetition_penalty": 1.2, "repetition_window": 4}
    logits_np = np.full(20, -2.0, dtype=np.float64)
    logits_np[7] = 5.0          # neither semantic [10..14) nor stop (3, 4): unmasked slow head draws 7
    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow.dual_ar import DualAREngine as Flow
        tok = Flow._draw_slow_token(torch.from_numpy(logits_np).unsqueeze(0), 0.0, 0.5, sampling,
                                    None, np.random.RandomState(0))
    else:
        from neurobrix.triton.flow.dual_ar import TritonDualAREngine as Flow
        tok = Flow._draw_slow_token(logits_np, 0.0, 0.5, sampling, None, np.random.RandomState(0))
    assert tok == 7


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_dual_ar_loop_prefill_is_unpenalized_and_never_enters_history(branch, monkeypatch):
    """Fake-model end-to-end check on both twins: prefill gets None penalty and never enters decode_frames or
    residual_history; subsequent steps i=0..window+1 see the exact creator slow column and residual rows;
    max_tokens=1 stops after the prefill step."""
    import numpy as np
    from types import SimpleNamespace
    window, num_codebooks, sem_begin = 3, 3, 10
    # Prefill draws slow=5 (non-semantic -> code0=0!), then decode steps draw slow=11, 12, 13, 14, 15.
    slow_seq = [5, 11, 12, 13, 14, 15]
    fast_seq = [
        [2, 3], [4, 5], [6, 7], [1, 2], [3, 4], [5, 6],
    ]
    sampling = {"temperature": 0.0, "top_p": 0.7, "repetition_penalty": 1.2,
                "repetition_window": window, "codebook_size": 8, "residual_codebook_size": 10}
    recorded_slow_seen = []
    recorded_res_hist = []

    class _NoCache:
        def __init__(self, _): pass
        def passes(self, total): yield 0, total
        def feed(self, full, last, axis): return full
        def __enter__(self): return self
        def __exit__(self, *a): return False

    if branch == "pytorch":
        pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow import dual_ar as _mod
        _orig_slow, _orig_fast = _mod.DualAREngine._draw_slow_token, _mod.DualAREngine._run_fast_codebooks
    else:
        from neurobrix.triton.flow import dual_ar as _mod
        _orig_slow, _orig_fast = _mod.TritonDualAREngine._draw_slow_token, _mod.TritonDualAREngine._run_fast_codebooks

    def _run(max_tokens: int):
        recorded_slow_seen.clear()
        recorded_res_hist.clear()
        step = {"slow": 0, "fast": 0}
        if branch == "pytorch":
            import torch
            from neurobrix.core.flow import decoder_cache
            from neurobrix.pytorch.core.flow import decode_topk, dual_ar as mod
            monkeypatch.setattr(decoder_cache, "open_decoder_cache", lambda *a: None)
            monkeypatch.setattr(decoder_cache, "DecodeSteps", _NoCache)
            monkeypatch.setattr(decode_topk, "log_topk", lambda *a, **k: None)
            orig_slow, orig_fast = _orig_slow, _orig_fast
            monkeypatch.setattr(mod.DualAREngine, "_draw_slow_token", staticmethod(
                lambda logits, t, p, s, seen, rng: (recorded_slow_seen.append(None if seen is None else list(seen)),
                                                    orig_slow(logits, t, p, s, seen, rng))[1]))
            monkeypatch.setattr(mod.DualAREngine, "_run_fast_codebooks", staticmethod(
                lambda *a, **k: (recorded_res_hist.append(
                    None if k["residual_history"] is None else [list(h) for h in k["residual_history"]]),
                    orig_fast(*a, **k))[1]))

            class _Slow:
                def run(self, inp):
                    idx = step["slow"]; step["slow"] += 1
                    t = inp["inp"].shape[2]
                    lg = torch.full((1, t, 20), -5.0)
                    lg[0, -1, slow_seq[idx]] = 10.0
                    return {"logits": lg, "hidden_states": torch.zeros((1, t, 4))}

            class _Fast:
                def run(self, inp):
                    s = step["slow"] - 1
                    lg = torch.full((1, num_codebooks, 10), -5.0)
                    for k, code in enumerate(fast_seq[s], start=1):
                        lg[0, k, code] = 10.0
                    return {"output": lg}

            eng = mod.DualAREngine.__new__(mod.DualAREngine)
            eng._unload_component_weights = lambda *a: None
            eng.ctx = SimpleNamespace(
                persistent_mode=True,
                variable_resolver=SimpleNamespace(resolved={"global.seed": 0}),
            )
            return eng._run_dual_ar_loop(
                "model", _Slow(), _Fast(), [[1, 0, 0, 0]], num_codebooks + 1, num_codebooks,
                sem_begin, (99,), max_tokens, 0.0, 0.7, sampling, "cpu",
            )
        else:
            from neurobrix.triton.core.flow import audio_utils as tr_au
            from neurobrix.triton.flow import decode_topk, decoder_cache, dual_ar as mod
            monkeypatch.setattr(tr_au, "preprocess_text_input", lambda ctx: None)
            monkeypatch.setattr(decoder_cache, "open_decoder_cache", lambda *a: None)
            monkeypatch.setattr(decoder_cache, "DecodeSteps", _NoCache)
            monkeypatch.setattr(decode_topk, "log_topk", lambda *a, **k: None)
            monkeypatch.setattr(mod, "float32_host", np.asarray)
            monkeypatch.setattr(mod, "Tensor", SimpleNamespace(from_numpy=lambda a: a))
            monkeypatch.setattr(mod._nbx_device, "select", lambda i: None)
            monkeypatch.setattr(mod._triton_census, "pace", lambda n: 0)
            orig_slow, orig_fast = _orig_slow, _orig_fast
            monkeypatch.setattr(mod.TritonDualAREngine, "_draw_slow_token", staticmethod(
                lambda logits, t, p, s, seen, rng: (recorded_slow_seen.append(None if seen is None else list(seen)),
                                                    orig_slow(logits, t, p, s, seen, rng))[1]))
            monkeypatch.setattr(mod.TritonDualAREngine, "_run_fast_codebooks", staticmethod(
                lambda *a, **k: (recorded_res_hist.append(
                    None if k["residual_history"] is None else [list(h) for h in k["residual_history"]]),
                    orig_fast(*a, **k))[1]))

            class _Slow:
                _dag = {"tensors": {"0": {"input_name": "inp", "shape": [1, num_codebooks + 1, "T"]}}}
                def run(self, inp):
                    idx = step["slow"]; step["slow"] += 1
                    t = inp["inp"].shape[2]
                    lg = np.full((1, t, 20), -5.0, dtype=np.float32)
                    lg[0, -1, slow_seq[idx]] = 10.0
                    return {"logits": lg, "hidden_states": np.zeros((1, t, 4), dtype=np.float32)}

            class _Fast:
                def run(self, inp):
                    s = step["slow"] - 1
                    lg = np.full((1, num_codebooks, 10), -5.0, dtype=np.float32)
                    for k, code in enumerate(fast_seq[s], start=1):
                        lg[0, k, code] = 10.0
                    return {"output": lg}

            captured = {}
            eng = mod.TritonDualAREngine.__new__(mod.TritonDualAREngine)
            eng._ensure_weights_loaded = lambda *a: None
            eng._decode_codes = lambda codes, *a: captured.setdefault("codes", codes[0].T.tolist())
            eng._resolved_with_the_prefilled_ids = lambda ids: ids
            from tests.unit.tokenizer_facts import facts
            tok = SimpleNamespace(facts=facts(), encode=lambda text, **k: [2])
            eng.ctx = SimpleNamespace(
                persistent_mode=True, primary_device="cuda:0",
                pkg=SimpleNamespace(
                    topology={"flow": {"type": "dual_ar", "audio": {"stages": [{"component": "model"}]},
                                       "dual_ar": {"semantic_begin_id": sem_begin, "modality_id": 1, "max_prompt_tokens": 90}}},
                    defaults={**sampling, "stop_token_ids": [99], "speaker_tag_template": "<|speaker:0|>"},
                ),
                executors={"model": _Slow(), "model.fast": _Fast(), "codec.quantizer": None},
                modules={"tokenizer": tok},
                variable_resolver=SimpleNamespace(resolved={
                    "global.input_ids": np.array([[2, 3]]), "global.seed": 0,
                    "global.max_tokens": max_tokens, "model.output_0": "wav",
                }),
            )
            eng.execute()
            return captured["codes"]

    # max_tokens=1 stops right after prefill, with no penalty on slow or fast.
    codes_one = _run(1)
    assert codes_one == [[0, 2, 3]]     # non-semantic slow=5 clamped to code0=0
    assert recorded_slow_seen == [None]
    assert recorded_res_hist == [None]

    # 6 steps (prefill + 5 post-prefill, window=3): check every step's exact window.
    codes = _run(6)
    assert codes[0] == [0, 2, 3]        # prefill frame
    assert codes[1] == [1, 4, 5]        # decode i=0 -> frame 0 in previous_tokens: [11, 1, 4, 5]
    assert codes[2] == [2, 6, 7]        # decode i=1 -> frame 1 in previous_tokens: [12, 2, 6, 7]
    assert recorded_slow_seen == [
        None,                           # prefill: no penalty
        [0],                            # i=0: previous_tokens[:, 0] is all zeros (prefill never entered!)
        [11, 1, 4, 5],                  # i=1 (<3): column 0
        [11, 1, 4, 5],                  # i=2 (<3): column 0
        [11, 1, 4, 5],                  # i=3 (==3): column 3-3=0
        [12, 2, 6, 7],                  # i=4 (>3): column 4-3=1
    ]
    assert recorded_res_hist == [
        None,                           # prefill: no penalty, never recorded
        [[], [], []],                   # i=0
        [[], [4], [5]],                 # i=1
        [[], [4, 6], [5, 7]],           # i=2
        [[], [4, 6, 1], [5, 7, 2]],     # i=3
        [[], [4, 6, 1, 3], [5, 7, 2, 4]],  # i=4
    ]


# -- direct anti-mutant tests on _draw_slow_token and _run_fast_codebooks (both branches, #4088) -----------------

def _dual_ar_entry(branch: str, monkeypatch):
    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow import dual_ar as mod
        from neurobrix.pytorch.core.flow import decode_topk
        monkeypatch.setattr(decode_topk, "log_topk", lambda *a, **k: None)
        return mod.DualAREngine, torch
    from types import SimpleNamespace
    from neurobrix.triton.flow import dual_ar as mod
    from neurobrix.triton.flow import decode_topk
    import numpy as np
    monkeypatch.setattr(decode_topk, "log_topk", lambda *a, **k: None)
    monkeypatch.setattr(mod, "float32_host", np.asarray)
    monkeypatch.setattr(mod, "Tensor", SimpleNamespace(from_numpy=lambda a: a))
    return mod.TritonDualAREngine, None


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_draw_slow_token_applies_repetition_penalty_directly(branch, monkeypatch):
    """Mutant 1 (both branches): removing apply_repetition_penalty in _draw_slow_token draws token 2 instead of 3."""
    import numpy as np
    Flow, torch = _dual_ar_entry(branch, monkeypatch)
    logits_np = np.array([1.0, 2.0, 10.0, 8.0, 0.0], dtype=np.float32)
    sampling = {"repetition_penalty": 2.0, "repetition_window": 4, "residual_codebook_size": 8}
    inp = torch.from_numpy(logits_np[None, :]) if torch is not None else logits_np
    # Without seen_ids (prefill): highest logit (token 2) wins.
    assert Flow._draw_slow_token(inp, 0.0, 1.0, sampling, None, np.random.RandomState(0)) == 2
    # With seen_ids=[2]: 10.0 / 2.0 = 5.0 < 8.0, so token 3 MUST win.
    assert Flow._draw_slow_token(inp, 0.0, 1.0, sampling, [2], np.random.RandomState(0)) == 3


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_run_fast_codebooks_applies_repetition_penalty_truncates_and_isolates_history(branch, monkeypatch):
    """Mutants 2, 3, 4 (both branches) tested directly on _run_fast_codebooks:
    - Mutant 2: removing repetition penalty on residual codebooks;
    - Mutant 3: removing :sampling["residual_codebook_size"] truncation when fast_exec vocab > residual_codebook_size;
    - Mutant 4: reading a shared history (e.g. residual_history[0] or [1]) instead of residual_history[read_pos]."""
    import numpy as np
    Flow, torch = _dual_ar_entry(branch, monkeypatch)
    num_codebooks = 4
    residual_size = 8
    fast_vocab = 16  # strictly wider than residual_codebook_size (Mutant 3)
    sampling = {"repetition_penalty": 2.0, "repetition_window": 4, "residual_codebook_size": residual_size}

    # Build logits [1, num_codebooks, fast_vocab]:
    # - Index 12 (>= residual_size) has huge logit 50.0 at every depth -> MUST be truncated out (Mutant 3).
    # - Inside [0..7]:
    #   depth 1: code 2 = 10.0, code 3 = 8.0, others 0.0 (history[1]=[2] penalizes 2 -> 5.0, so 3 wins)
    #   depth 2: code 3 = 10.0, code 2 = 8.0, others 0.0 (history[2]=[3] penalizes 3 -> 5.0, so 2 wins)
    #   depth 3: code 4 = 10.0, code 5 = 8.0, others 0.0 (history[3]=[4] penalizes 4 -> 5.0, so 5 wins)
    logits = np.zeros((1, num_codebooks, fast_vocab), dtype=np.float32)
    logits[:, :, 12] = 50.0
    logits[0, 1, 2], logits[0, 1, 3] = 10.0, 8.0
    logits[0, 2, 3], logits[0, 2, 2] = 10.0, 8.0
    logits[0, 3, 4], logits[0, 3, 5] = 10.0, 8.0

    class _Fast:
        def run(self, _inputs):
            return {"output": torch.from_numpy(logits.copy()) if torch is not None else logits.copy()}

    def _call(history):
        if torch is not None:
            return Flow._run_fast_codebooks(
                _Fast(), torch.zeros(1, 4), 107, 100, num_codebooks, 0.0, 1.0,
                np.random.RandomState(0), 1, "cpu", sampling=sampling, residual_history=history,
            )
        return Flow._run_fast_codebooks(
            _Fast(), np.zeros((1, 4), np.float32), 107, 100, num_codebooks, 0.0, 1.0,
            np.random.RandomState(0), 1, sampling=sampling, residual_history=history,
        )

    # Prefill (residual_history=None): no penalty, but truncation still blocks index 12 -> [7, 2, 3, 4].
    assert _call(None) == [7, 2, 3, 4]

    # Post-prefill with distinct per-codebook histories: each depth penalizes its OWN top code -> [7, 3, 2, 5].
    history = [[], [2], [3], [4]]
    got = _call(history)
    assert got == [7, 3, 2, 5], f"{branch}: expected [7, 3, 2, 5], got {got}"
    assert history == [[], [2, 3], [3, 2], [4, 5]]
