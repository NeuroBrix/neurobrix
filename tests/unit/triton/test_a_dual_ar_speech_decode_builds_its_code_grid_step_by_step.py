"""The dual-AR speech decode of the Triton branch, driven whole: each step feeds the grid so far, draws one semantic
token and its residual codes, and appends them as one column, until a stop id or the bound. The two networks are
numpy stand-ins; the loop, the draws and the grid are the engine's. Device-free."""
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.triton.flow import dual_ar as D
from tests.unit.tokenizer_facts import facts

ROWS, STOP, BEGIN = 4, 3, 10
DEFAULTS = {"temperature": 0.0, "top_p": 1.0, "repetition_penalty": 1.0, "repetition_window": 4, "codebook_size": 4,
            "residual_codebook_size": 6, "stop_token_ids": [STOP], "speaker_tag_template": "<s>"}
TOPOLOGY = {"flow": {"audio": {"stages": [{"component": "model"}]},
                     "dual_ar": {"semantic_begin_id": BEGIN, "modality_id": 2, "max_prompt_tokens": 90}}}
PROMPT = [2, 7, 5, 6]                       # the modality id, the speaker tag, the text


class _Slow:
    """The slow network: at its n-th run its last position peaks on `tokens[n]`."""
    _dag = {"tensors": {"x": {"input_name": "inp", "shape": [1, ROWS, 9]}}}

    def __init__(self, tokens, without=()):
        self.tokens, self.fed, self.without = list(tokens), [], without

    def run(self, inputs):
        grid = inputs["inp"]
        n, self.fed = len(self.fed), self.fed + [grid.copy()]
        logits = np.zeros((1, grid.shape[2], 20), np.float32)
        logits[0, -1, self.tokens[n]] = 9.0
        hidden = np.full((1, grid.shape[2], 2), -1.0, np.float32)
        hidden[0, -1] = n
        return {k: v for k, v in (("logits", logits), ("hidden_states", hidden)) if k not in self.without}


class _Fast:
    """The fast network: at the n-th slow step, codebook k peaks on n + k."""

    def run(self, inputs):
        out = np.zeros((1, ROWS, 6), np.float32)
        for k in range(ROWS):
            out[0, k, int(inputs["hidden"][0, 0]) + k] = 9.0
        return {"output": out}


class _Steps:
    log = None

    def __init__(self, _cache):
        _Steps.log = []

    def passes(self, total):
        yield 0, total

    def feed(self, whole, new, axis):
        assert axis == 2
        self.log.append("feed")
        assert np.array_equal(whole[:, :, -1:], new)
        return whole

    def before_run(self):
        self.log.append("before")

    def after_run(self):
        self.log.append("after")

    def __enter__(self):
        self.before_run()
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.after_run()
        return False


def _speak(monkeypatch, tokens, max_tokens, pace=0, without=()):
    from neurobrix.triton.core.flow import audio_utils
    from neurobrix.triton.flow import decode_topk, decoder_cache
    seen = SimpleNamespace(histories=[], residuals=[], codes=None, ranked=[])
    monkeypatch.setattr(audio_utils, "preprocess_text_input", lambda ctx: None)
    monkeypatch.setattr(decoder_cache, "open_decoder_cache", lambda *a: None)
    monkeypatch.setattr(decoder_cache, "DecodeSteps", _Steps)
    monkeypatch.setattr(decode_topk, "log_topk", lambda row, step, tag=None: tag or seen.ranked.append(step))
    monkeypatch.setattr(D, "float32_host", np.asarray)
    monkeypatch.setattr(D, "Tensor", SimpleNamespace(from_numpy=lambda a: a))
    monkeypatch.setattr(D._nbx_device, "select", lambda i: None)
    monkeypatch.setattr(D._triton_census, "pace", lambda n: pace)
    draw, codebooks = D.TritonDualAREngine._draw_slow_token, D.TritonDualAREngine._run_fast_codebooks

    def slow_token(*a):
        seen.histories.append(None if a[4] is None else list(a[4]))
        return draw(*a)

    def residual(*a, **k):
        rh = k["residual_history"]
        seen.residuals.append(None if rh is None else [list(h) for h in rh])
        return codebooks(*a, **k)
    monkeypatch.setattr(D.TritonDualAREngine, "_draw_slow_token", staticmethod(slow_token))
    monkeypatch.setattr(D.TritonDualAREngine, "_run_fast_codebooks", staticmethod(residual))
    slow = _Slow(tokens, without)
    engine = D.TritonDualAREngine.__new__(D.TritonDualAREngine)
    engine._ensure_weights_loaded = lambda name: None
    engine._decode_codes = lambda codes, *a: setattr(seen, "codes", codes[0].tolist())
    engine._resolved_with_the_prefilled_ids = lambda ids: ids
    engine.ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology=TOPOLOGY, defaults=DEFAULTS), primary_device="cuda:0",
        executors={"model": slow, "model.fast": _Fast(), "codec.quantizer": None},
        modules={"tokenizer": SimpleNamespace(facts=facts(), encode=lambda text, **k: [7])},
        variable_resolver=SimpleNamespace(resolved={"global.input_ids": np.array([[5, 6]]), "global.seed": 0,
                                                    "global.max_tokens": max_tokens, "model.output_0": "the sound"}))
    seen.prompt, seen.fed = D.TritonDualAREngine.execute(engine), slow.fed
    assert engine.ctx.variable_resolver.resolved["global.output_audio"] == "the sound"
    return seen


def test_each_step_appends_one_column_and_a_stop_id_ends_the_turn(monkeypatch):
    seen = _speak(monkeypatch, [11, 13, STOP], 12)
    assert seen.prompt == PROMPT
    assert [g.shape[2] for g in seen.fed] == [4, 5, 6]
    assert seen.fed[-1][0].tolist() == [PROMPT + [11, 13], [0] * 4 + [1, 3], [0] * 4 + [1, 2], [0] * 4 + [2, 3]]
    assert seen.codes == [[1, 3], [1, 2], [2, 3]]                # semantic less its first id, then the residuals
    assert seen.histories == [None, [0], [13, 3, 2, 3]] and seen.ranked == [0, 1, 2]
    assert _Steps.log == ["feed", "before", "after"] * 3


def test_the_bound_ends_a_turn_no_stop_id_ended(monkeypatch):
    assert seen_width(_speak(monkeypatch, [11, 12, 13], 2)) == 2


def seen_width(seen):
    return len(seen.codes[0])


def test_a_census_walk_repeats_the_column_up_to_the_next_size_class(monkeypatch):
    seen = _speak(monkeypatch, [11, 13, STOP], 12, pace=1)
    assert [g.shape[2] for g in seen.fed] == [4, 6, 8]
    assert seen.fed[-1][0].tolist() == [PROMPT + [11, 11, 13, 13], [0] * 4 + [1, 1, 3, 3], [0] * 4 + [1, 1, 2, 2],
                                        [0] * 4 + [2, 2, 3, 3]]
    assert seen.codes == [[1, 1, 3, 3], [1, 1, 2, 2], [2, 2, 3, 3]]
    assert seen.histories == [None, [11, 1, 1, 2], [11, 1, 1, 2]] and seen.residuals == [None, [[], [1], [2]]]


def test_a_census_walk_never_goes_past_the_bound(monkeypatch):
    """The bound counts what the model writes, as a run does: the prompt is not part of it."""
    seen = _speak(monkeypatch, [11], 10, pace=50)
    assert seen_width(seen) == 10 and len(seen.fed) == 1         # 1 drawn, 9 repeated
    seen = _speak(monkeypatch, [11, 13], 5, pace=2)
    assert [g.shape[2] for g in seen.fed] == [4, 7] and seen_width(seen) == 5
    assert seen.histories == [None, [11, 1, 1, 2]] and seen.residuals == [None, [[], [1, 1], [2, 2]]]


@pytest.mark.parametrize("missing", ["logits", "hidden_states"])
def test_a_slow_network_without_one_of_its_two_outputs_is_refused(missing, monkeypatch):
    with pytest.raises(RuntimeError, match="must output logits"):
        _speak(monkeypatch, [11], 4, without=(missing,))


def test_a_turn_that_ends_at_once_is_refused(monkeypatch):
    with pytest.raises(RuntimeError, match="no audio frames"):
        _speak(monkeypatch, [STOP], 4)
