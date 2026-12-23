"""After a device out-of-memory re-plan (`RuntimeExecutor._replan_after_oom`: every component unloaded, the loaded ones
loaded again under the new plan, the failed call run again from the same frame), a decoder reads its rows in the
RELOADED table, never the one it read before the call: that one pointed into an arena the re-plan freed (the alias
hazard reading of 2026-11-24). The table is found by its declared name at every lookup (`TokenRows`). Both branches,
the audio_llm flow walked over a decode whose first call re-plans. No card."""
from types import SimpleNamespace

import numpy as np
import pytest

from tests.unit.decoder_facts import TABLE, Executor, decoding
from tests.unit.tokenizer_facts import runner


class T:
    """A host stand-in for a Tensor: shape, narrow, cast, cat - what the Triton decode loops touch."""

    def __init__(self, shape=(1, 1, 4)):
        self.shape = shape

    def to(self, *a, **k):
        """A cast keeps the stand-in as it is."""
        return self

    def narrow(self, dim, start, length):
        """A slice of the context: one position wide."""
        return T((1, length, 4))

    def __getitem__(self, cut):
        """A range of positions of the sequence, `[:, a:b]`."""
        return T((1, len(range(self.shape[1])[cut[1]]), 4))

    @classmethod
    def cat(cls, parts, dim=1):
        """A concatenation along the sequence: the positions add up."""
        return T((1, sum(p.shape[1] for p in parts), 4))

    @classmethod
    def from_numpy(cls, a):
        """An id or position array, wrapped."""
        return T(tuple(np.asarray(a).shape))


class Run:
    """The LM executor and its re-plan: the first call re-plans (the plan replaced, the table loaded again)."""

    def __init__(self, ctx, name, old, new, output):
        self.ctx, self.name, self.new, self.output = ctx, name, new, output
        ctx.executors[name] = Executor(_weights={TABLE: old})
        self.calls, self.read = 0, []

    def execute(self, comp, phase, t):
        """The component call: the first one ran out of memory, re-planned and ran again under the new plan."""
        assert comp == self.name
        self.calls += 1
        if self.calls == 1:
            self.ctx.plan = SimpleNamespace(strategy="re-planned")
            self.ctx.executors[self.name]._weights = {TABLE: self.new}
        self.ctx.variable_resolver.resolved[f"{self.name}.output_0"] = self.output


def _ctx(kind, lm, stages, defaults, dtype=None):
    """A `kind` flow's ctx with the stages and defaults given, its decoder `lm` planned in `dtype`, persistent so the flow keeps its components."""
    return SimpleNamespace(
        constraint=None, pkg=SimpleNamespace(topology=decoding(kind, lm, head="lm_head", components=("proj",), audio={"stages": stages}), defaults=defaults),
        plan=SimpleNamespace(strategy="first"), executors={}, modules={"tokenizer": runner(eos_token_id=0)}, persistent_mode=True,
        primary_device="cpu", variable_resolver=SimpleNamespace(resolved={}, resolve_all=lambda: {}),
        compute_dtype={lm: dtype}.__getitem__)


def _sampling(monkeypatch, samplers, tokens):
    """The sampler stubbed to the token list given; the sampling rules accepted as is."""
    import neurobrix.core.module.sampling_contract as rules
    monkeypatch.setattr(rules, "sampler_config", lambda *a, **k: {})
    monkeypatch.setattr(rules, "enforce_sampling_support", lambda *a, **k: None)
    monkeypatch.setattr(samplers, "CombinedSampler", lambda cfg: None)
    monkeypatch.setattr(samplers, "sample_next_id", lambda s, logits, ids, **_: tokens[len(ids)])


def _record_head(monkeypatch, flow):
    """The flow's logits: what its head is, and the positions handed to it at each token."""
    seen = []
    monkeypatch.setattr(flow, "LogitsHead", lambda ctx, load, component: (
        lambda hidden: seen.append((component, hidden.shape[1])) or hidden))
    return seen


AUDIO_STAGES = [{"component": "proj", "execution": "forward", "length_output": None},
                {"component": "lm", "execution": "autoregressive"}]
AUDIO_DEFAULTS = {"max_tokens": 4, "stt_prefix_ids": [7], "stt_suffix_ids": [5, 6], "stt_language_text": None, "adapter": None,
                  "lm_config": {"audio_token_id": 8}}


def test_the_triton_audio_llm_decoder_reads_the_reloaded_embedding(monkeypatch):
    import neurobrix.triton.flow.audio_llm as flow
    import neurobrix.triton.flow.table_gather as table_gather
    import neurobrix.triton.audio_frontend as frontend
    import neurobrix.triton.samplers as samplers
    import neurobrix.triton.flow.decoder_cache as cache
    import neurobrix.triton.flow.decode_topk as topk
    monkeypatch.setattr(frontend, "preprocess_audio_input_np", lambda *a: None)
    monkeypatch.setattr(frontend, "postprocess_text_output_np", lambda *a: None)
    monkeypatch.setattr(cache, "open_decoder_cache", lambda *a: None)
    monkeypatch.setattr(topk, "log_topk", lambda *a: None)
    import nbxtensor
    monkeypatch.setattr(flow, "Tensor", T)
    monkeypatch.setattr(nbxtensor, "cat", lambda ts, dim=0: T((1, sum(t.shape[dim] for t in ts), ts[0].shape[-1])))
    monkeypatch.setattr(flow, "_effective_sampling", lambda ctx, d: ({}, set()))
    _sampling(monkeypatch, samplers, [1, 0])
    ctx = _ctx("audio_llm", "lm", AUDIO_STAGES, AUDIO_DEFAULTS)
    ctx.variable_resolver.resolved["global.audio_path"], ctx.variable_resolver.resolved["proj.output_0"] = "a.wav", T((1, 2, 4))
    old, new = SimpleNamespace(name="old"), SimpleNamespace(name="new")
    run = Run(ctx, "lm", old, new, T((1, 3, 4)))
    engine = flow.TritonAudioLLMEngine(ctx, run.execute, None, lambda n: None, lambda n: None)
    engine._get_component_output = lambda name: ctx.variable_resolver.resolved.get(f"{name}.output_0")
    monkeypatch.setattr(table_gather, "gather_rows", lambda w, ids, dtype: (run.read.append((w.name, ids)), T())[1])
    heads = _record_head(monkeypatch, flow)
    engine.execute()
    assert run.calls == 2 and run.read == [("old", [[7]]), ("old", [[5, 6]]), ("new", [[1]])], run.read
    assert heads == [("lm_head", 1)] * 2, "the last position alone, through the head the container names"


def test_the_compiled_audio_llm_decoder_reads_the_reloaded_embedding(monkeypatch):
    torch = pytest.importorskip("torch")
    import neurobrix.pytorch.core.flow.audio_llm as flow
    import neurobrix.pytorch.core.flow.table_gather as table_gather
    import neurobrix.pytorch.core.flow.audio_utils as utils
    import neurobrix.pytorch.core.module.autoregressive.samplers as samplers
    import neurobrix.core.flow.decoder_cache as cache
    import neurobrix.pytorch.core.flow.decode_topk as topk
    monkeypatch.setattr(utils, "preprocess_audio_input", lambda *a: None)
    monkeypatch.setattr(utils, "postprocess_text_output", lambda *a: None)
    monkeypatch.setattr(cache, "open_decoder_cache", lambda *a: None)
    monkeypatch.setattr(topk, "log_topk", lambda *a: None)
    monkeypatch.setattr(flow, "_effective_sampling", lambda ctx, d: ({}, set()))
    _sampling(monkeypatch, samplers, [1, 0])
    ctx = _ctx("audio_llm", "lm", AUDIO_STAGES, AUDIO_DEFAULTS, torch.float32)
    ctx.variable_resolver.resolved["global.audio_path"], ctx.variable_resolver.resolved["proj.output_0"] = "a.wav", torch.zeros(1, 2, 4)
    old, new = torch.zeros(8, 4), torch.ones(8, 4)
    names = {id(old): "old", id(new): "new"}
    run = Run(ctx, "lm", old, new, torch.zeros(1, 3, 4))
    monkeypatch.setattr(table_gather, "gather_rows", lambda w, ids, device, dtype: (
        run.read.append((names[id(w)], ids)), torch.zeros(1, len(ids[0]), 4))[1])
    heads = _record_head(monkeypatch, flow)
    engine = flow.AudioLLMEngine(ctx, run.execute, None, lambda n: None, lambda n: None)
    engine._get_component_output = lambda name: ctx.variable_resolver.resolved.get(f"{name}.output_0")
    engine.execute()
    assert run.calls == 2 and run.read == [("old", [[7]]), ("old", [[5, 6]]), ("new", [[1]])], run.read
    assert heads == [("lm_head", 1)] * 2, "the last position alone, through the head the container names"
