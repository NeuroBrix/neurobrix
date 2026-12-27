"""A question longer than the card's share of the decoder cache, in the flows that hear and speak, both branches: a sound
language model (sampled, and by beams), a speech language model (plain, and guided), a slow and fast speech decoder, and
the decoder of a transcription. Each reads it in parts, once, and goes on as after one pass.

`PagedCache` refuses a run past the card's pages, `BranchedCache` for each of its sequences."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tests.unit.decoder_facts import TABLE, Executor
from tests.unit.flow import test_a_model_that_hears_answers_a_sound_a_text_or_both as hears
from tests.unit.flow import test_a_speech_decoder_starts_with_its_creators_tokens as speaks
from tests.unit.flow._component_dtypes import SIDES, Side
from tests.unit.flow._vlm_walk import BranchedCache, PagedCache

SHARES = pytest.mark.parametrize("page,pages", [(1, 1), (2, 2), (3, 1)])


def _open(side, monkeypatch, cache):
    """The flow of `side` is given `cache`; the module of its steps."""
    if side.name == "pytorch":
        from neurobrix.core.flow import decoder_cache as steps
    else:
        from neurobrix.triton.flow import decoder_cache as steps
    monkeypatch.setattr(steps, "open_decoder_cache", lambda *a, **k: cache)
    return steps


def _follow(chunks, total, share):
    """Whether `chunks` are `total` positions, in order, each within the card's share, in more than one part."""
    assert len(chunks) > 1 and all(rows <= share for _, rows in chunks)
    assert [start for start, _ in chunks] == [sum(rows for _, rows in chunks[:i]) for i in range(len(chunks))]
    assert sum(rows for _, rows in chunks) == total
    return True


@SIDES
@SHARES
def test_a_sound_is_heard_in_parts(side, page, pages, tmp_path, monkeypatch):
    model, cache = hears._Asked(side, tmp_path, monkeypatch), PagedCache(page, pages)
    _open(model.side, monkeypatch, cache)
    passes, _ = model.ask(hears.SOUND)
    count, rows = len(cache.chunks), [ids for ids, *_ in passes]
    assert _follow(cache.chunks, 10, page * pages)
    assert sum(rows[:count], []) == [5, 6, *[-1] * 6, 7, 8] and rows[count:] == [[11], [12]]
    assert sum(model.places, []) == list(range(12)), "each row at its own position"
    assert all(scale == [[2.0], [2.0]] for _, scale, _ in passes), "each part is heard with the adapter"


@SIDES
@SHARES
def test_beams_read_a_sound_in_parts_and_then_a_token_each(side, page, pages, tmp_path, monkeypatch):
    """The first beam reads the question; the others go on from a copy of what it read."""
    model = hears._Asked(side, tmp_path, monkeypatch, plan={hears.LM: "float32", "ear": "float32"}, length_penalty=1.0)
    cache, rows, places, resolved = BranchedCache(page, pages), [], [], {**hears.SOUND, "global.beam_size": 2}
    _open(model.side, monkeypatch, cache)
    ctx = model.side.context(tmp_path, model.plan, model.topology, {}, resolved,
                             hears.defaults_of_the_request(model.facts, model.topology, resolved), {hears.LM: {TABLE: model.table}})
    hears._front_end(tmp_path, part_separator="")
    ctx.modules["tokenizer"], ctx.executors["ear"] = hears._tokenizer(), Executor(_dag=None)
    flow = object.__new__(model.engine)
    flow.ctx = ctx

    def execute(component, *_):
        if component == "ear":
            resolved["ear.output_0"] = model.side.tensor(np.full((1, 6, 4), -1.0, np.float32), "float32")
            return
        rows.append(model._host(resolved["inputs_embeds"])[0, :, 0].astype(int).tolist())
        places.append(np.asarray(resolved["position_ids"].numpy()).reshape(-1).tolist())
        end = [0, 0, 9, 5] if rows[-1][-1] == 8 else [0, 0, 5, 9]           # the last row of the question alone draws 2
        table = np.array([[0, 9, 0, 0]] * (len(rows[-1]) - 1) + [end], np.float32)[None]     # an earlier row would end
        resolved[f"{hears.LM}.output_0"] = model.side.tensor(table, "float32")
    flow._execute_component = execute
    flow._ensure_weights_loaded = flow._unload_component_weights = lambda component: None
    flow.execute()
    count = len(cache.branches[0].chunks)
    assert _follow(cache.branches[0].chunks, 10, page * pages)
    assert sum(rows[:count], []) == [5, 6, *[-1] * 6, 7, 8] and sum(places[:count], []) == list(range(10))
    assert rows[count:] and all(len(row) == 1 for row in rows[count:]), "no beam reads the question again"
    assert places[count] == [10] and resolved["global.generated_token_ids"][0] == 2


@SIDES
@pytest.mark.parametrize("page,pages", [(1, 1), (2, 1), (1, 3)])
@pytest.mark.parametrize("guided", [False, True])
def test_a_text_is_spoken_from_its_parts(side, page, pages, guided, tmp_path, monkeypatch):
    """A guided decode reads two contexts, each in parts, on its own sequence of the cache."""
    side, runs, places = Side(side, monkeypatch), [], []
    for name, cache in (("whole", None), ("parts", BranchedCache(page, pages))):
        root = tmp_path / name
        root.mkdir()
        if guided:
            monkeypatch.setattr("neurobrix.core.guidance_cascade.guidance_cascade", lambda *a: (0.5, True))
            monkeypatch.setattr("neurobrix.core.cfg_steps.cfg_formula_of", lambda *a: "cond + scale * (cond - uncond)")
            engine = "pytorch.core.cfg.engine.CFGEngine" if side.name == "pytorch" else "triton.cfg.engine.TritonCFGEngine"
            monkeypatch.setattr(f"neurobrix.{engine}.apply_guidance", staticmethod(lambda cond, uncond, *a: cond))
        _open(side, monkeypatch, cache)
        runs.append(speaks._spoken(side, root, monkeypatch, [3, 8], 5, places=places if cache else None))
    (said, whole), (again, parts) = runs
    contexts = whole[:1 + guided]
    assert said == again == [3, 8]
    count = [len(branch.chunks) for branch in cache.branches[:1 + guided]]
    at = 0
    for n, context in zip(count, contexts):
        assert n > 1 and sum(parts[at:at + n], []) == context
        assert sum(places[at:at + n], []) == list(range(len(context))), "each row at its own position"
        at += n
    assert parts[at:] == [context[-1:] for context in whole[1 + guided:]]


def _dual_ar(side, monkeypatch, ids, drawn, cache):
    """[the grid of each run of the slow decoder], [(logits, hidden) each frame is drawn from] of a decode over `cache`."""
    fed, read = [], []
    _open(side, monkeypatch, cache)

    def rows(grid):
        """A row of logits and one of hidden state per position, told apart by the ids of its column."""
        grid = np.asarray(grid)
        fed.append(grid[0].T.tolist())
        mark = grid.sum(axis=1).astype(np.float32)[..., None]
        return {"logits": np.repeat(mark, 4, 2), "hidden_states": np.repeat(mark * 10, 4, 2)}

    draws = iter(drawn)
    slow = staticmethod(lambda logits, *a: read.append([float(np.asarray(logits).reshape(-1)[0])]) or next(draws))
    fast = staticmethod(lambda _exec, hidden, *a, **k: read[-1].append(float(np.asarray(hidden).reshape(-1)[0])) or [1, 2, 3])
    if side.name == "pytorch":
        import torch
        from neurobrix.pytorch.core.flow import decode_topk, dual_ar as module
        engine = module.DualAREngine
        slow_run = SimpleNamespace(run=lambda inp: {k: torch.from_numpy(v) for k, v in rows(inp["inp"]).items()})
    else:
        from neurobrix.triton.core.flow import audio_utils
        from neurobrix.triton.flow import decode_topk, dual_ar as module
        engine = module.TritonDualAREngine
        monkeypatch.setattr(audio_utils, "preprocess_text_input", lambda ctx: None)
        monkeypatch.setattr(module, "float32_host", np.asarray)
        monkeypatch.setattr(module, "Tensor", SimpleNamespace(from_numpy=lambda a: a))
        monkeypatch.setattr(module._nbx_device, "select", lambda i: None)
        monkeypatch.setattr(module._triton_census, "pace", lambda n: 0)
        slow_run = SimpleNamespace(run=lambda inp: rows(inp["inp"]), _dag={"tensors": {"0": {"input_name": "inp", "shape": [1, 4, "T"]}}})
    monkeypatch.setattr(decode_topk, "log_topk", lambda *a, **k: None)
    monkeypatch.setattr(engine, "_draw_slow_token", slow)
    monkeypatch.setattr(engine, "_run_fast_codebooks", fast)
    sampling = {"temperature": 0.0, "top_p": 0.7, "repetition_penalty": 1.2, "repetition_window": 3, "codebook_size": 8,
                "residual_codebook_size": 10}
    flow = object.__new__(engine)
    flow._ensure_weights_loaded = flow._unload_component_weights = lambda *a: None
    if side.name == "pytorch":
        flow.ctx = SimpleNamespace(persistent_mode=True, variable_resolver=SimpleNamespace(resolved={"global.seed": 0}))
        flow._run_dual_ar_loop("model", slow_run, None, [[i, 0, 0, 0] for i in ids], 4, 3, 10, (99,), 6, 0.0, 0.7, sampling, "cpu")
        return fed, read
    from tests.unit.tokenizer_facts import facts
    flow._decode_codes = lambda *a: None
    flow._resolved_with_the_prefilled_ids = lambda given: given
    said = {"semantic_begin_id": 10, "modality_id": 1, "max_prompt_tokens": 90}
    flow.ctx = SimpleNamespace(
        persistent_mode=True, primary_device="cuda:0",
        pkg=SimpleNamespace(topology={"flow": {"type": "dual_ar", "audio": {"stages": [{"component": "model"}]}, "dual_ar": said}},
                            defaults={**sampling, "stop_token_ids": [99], "speaker_tag_template": "<|speaker:0|>"}),
        executors={"model": slow_run, "model.fast": SimpleNamespace(run=None), "codec.quantizer": None},
        modules={"tokenizer": SimpleNamespace(facts=facts(), encode=lambda text, **k: [2])},
        variable_resolver=SimpleNamespace(resolved={"global.input_ids": np.array([ids]), "global.seed": 0, "global.max_tokens": 6,
                                                    "model.output_0": "wav"}))
    flow.execute()
    return fed, read


@SIDES
@SHARES
def test_a_grid_of_codes_is_read_in_parts(side, page, pages, tmp_path, monkeypatch):
    """The first frame is drawn from the last position of the last part, the grid's last."""
    side, cache = Side(side, monkeypatch), PagedCache(page, pages)
    ids, drawn = [2, 3, 5, 7, 11, 13, 17], [21, 22, 99]
    whole, read = _dual_ar(side, monkeypatch, ids, drawn, None)
    parts, again = _dual_ar(side, monkeypatch, ids, drawn, cache)
    count = len(cache.chunks)
    assert _follow(cache.chunks, len(whole[0]), page * pages) and sum(parts[:count], []) == whole[0]
    assert parts[count:] == [grid[-1:] for grid in whole[1:]] and len(whole) == 3
    assert again == read and len({row[0] for row in read}) == 3


@SIDES
@SHARES
def test_a_transcription_reads_every_row_asked_of_its_prompt_in_parts(side, page, pages, monkeypatch):
    """The rules read the row of the last position, and that of the start of the transcript, wherever its part is."""
    side = Side(side, monkeypatch)
    if side.name == "pytorch":
        from neurobrix.pytorch.core.flow.encoder_decoder import EncoderDecoderEngine as engine
    else:
        from neurobrix.triton.flow.encoder_decoder import TritonEncoderDecoderEngine as engine
    cache, fed, bound = PagedCache(page, pages), [], {}
    flow = object.__new__(engine)
    flow._decoder, flow._beam_steps = "decoder", [engine._steps(cache)]
    flow._place_ids, flow._row = lambda ids: ids, lambda logits: logits[0, -1]
    flow._bind, flow._logits_of = bound.__setitem__, lambda hidden: hidden * 2
    flow._run = lambda _component: fed.append(bound["global.input_ids"][0].tolist())
    flow._output = lambda _component: np.array([[[i, i + 1] for i in fed[-1]]], np.float32)
    ids = [3, 5, 7, 11, 13, 17, 19]
    for at in ([6], [2, 6], [6, 0], [0, 1, 2, 3, 4, 5, 6]):
        cache.length, cache.decoding, cache.chunks, fed[:], flow._beam_steps = 0, False, [], [], [engine._steps(cache)]
        assert flow.logits(ids, at).tolist() == [[2 * ids[i], 2 * ids[i] + 2] for i in at]
        assert _follow(cache.chunks, 7, page * pages) and sum(fed, []) == ids
        assert flow.logits([*ids, 23], [7]).tolist() == [[46, 48]] and fed[-1] == [23]
