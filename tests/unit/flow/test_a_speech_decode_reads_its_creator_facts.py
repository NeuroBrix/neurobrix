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
      "codebook_size": 4096, "residual_codebook_size": 1024}


def _words(text, add_special):
    """One id per whitespace word (its length), a BOS 0 first when the specials are asked for."""
    return ([0] if add_special else []) + [len(w) for w in text.split()]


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


# -- VibeVoice: control ids and prompt texts ---------------------------------------------------------------------

def test_the_speech_ids_are_the_containers():
    assert AU.speech_diffusion_ids(VV, "vv") == (151652, 151653, 151654)
    for key in AU.SPEECH_DIFFUSION_ID_KEYS:
        with pytest.raises(ContractRefusal, match=key):
            AU.speech_diffusion_ids({k: v for k, v in VV.items() if k != key}, "vv")


def test_the_prompt_is_the_creators_processor():
    ids = AU.speech_diffusion_prompt_ids(_words, VV, "  a bb  ", "vv")
    # system WITH the specials (BOS 0), then the headers and the speaker line without; text stripped; speaker 0
    assert ids == [0, 6, 5] + [4, 6] + [7, 3, 2] + [6, 7] + [151652]
    for key in ("tts_system_prompt", "tts_text_header", "tts_speaker_line", "tts_speech_header"):
        with pytest.raises(ContractRefusal, match=key):
            AU.speech_diffusion_prompt_ids(_words, {k: v for k, v in VV.items() if k != key}, "a", "vv")


def test_a_speaker_line_without_its_text_place_is_refused():
    with pytest.raises(RuntimeError, match="tts_speaker_line"):
        AU.speech_diffusion_prompt_ids(_words, dict(VV, tts_speaker_line=" Speaker 0:\n"), "a", "vv")


# -- s1-mini: sampling, window, sizes ----------------------------------------------------------------------------

def test_the_dual_ar_sampling_is_the_containers_and_the_requests():
    got = AU.dual_ar_sampling({}, S1)
    assert got == {**S1, "temperature": 0.7, "top_p": 0.7}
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
    assert {"speech_diffusion_ids", "speaker_prompt_ids", "most_spoken_steps"} <= calls


@pytest.mark.parametrize("path", DUAL_AR_TWINS, ids=lambda p: p.parts[-3])
def test_each_dual_ar_twin_reads_the_facts(path):
    text = path.read_text()
    for literal in ("rep_window = 32", "acoustic_cb_size = 1024", "= 32, 1024", "+ 4096", '"temperature", 0.7',
                    '"top_p", 0.8', '"repetition_penalty", 1.2', "n_rows = 11", "n_codebooks = 11"):
        assert literal not in text, literal
    calls = _calls(path)
    assert {"dual_ar_sampling", "creator_penalty_window", "window_bound"} <= calls
    # the residual draws are penalized: every draw call inside the fast loop passes seen_ids
    tree = ast.parse(text)
    draws = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "id", getattr(n.func, "attr", None)) in ("draw_from_probabilities", "_sample_token_np")]
    assert len(draws) >= 2
    for d in draws:
        assert {"seen_ids", "repetition_penalty"} <= {k.arg for k in d.keywords}, ast.unparse(d)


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
