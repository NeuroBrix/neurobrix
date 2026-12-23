"""The next-token-diffusion flow's negative context, as the creator's generation loop runs it for one speaker
(`refresh_negative`, modeling_vibevoice_inference.py L547-588): it opens on `speech_start` alone, runs one pass on each
speech_diffusion step and on no other, takes there the embedding the step before fed the LM, and every new
`speech_start` empties it.

The control tokens are scripted and the LM is a session that writes down what each context is fed. If the code is wrong:
a pass on a control token, a context that keeps the segment before, an embedding of the wrong step or a condition read
from the wrong context changes the log or the conditions the head receives.

The two tokenizers are streams (L541-545): one latent, then its samples, run with the open segment's states, and both
restart on `speech_end`. A stream that restarts at another token, or a tokenizer fed another form than the creator's
([B, D, T] latents, [B, T, D] at the connectors) changes the streams' log. Both branches, no card."""
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.flow.speaker_voices import SpokenScript
from tests.unit import decoder_facts

START, END, DIFF, EOS = 1, 2, 3, 4
H = 8
LM = "decoder"                                    # its graph gives the scores itself: they are its hidden rows here
TABLE = np.eye(H, dtype=np.float32)               # token t's embedding is the axis t: a scripted hidden names its token


class _Session:
    """Two contexts of one scripted LM: the prompt context answers the script's next token, the negative one a hidden
    that counts its own positions (so the condition the head gets names the context's length)."""

    def __init__(self, script, up, read):
        self.script, self.up, self.read = list(script), up, read
        self.log, self.live, self.length = [], "pos", 0

    def branch_state(self):
        return "pos"

    def new_branch(self):
        return "neg"

    def use_branch(self, branch):
        self.live = branch

    def _hidden(self):
        if self.live == "neg":
            return self.up(np.full((1, 1, H), 100.0 + self.length, dtype=np.float32))
        return self.up(TABLE[[self.script.pop(0)]][None] if self.script else TABLE[[EOS]][None])

    def prefill(self, rows, batch, **_prompt):
        if self.live == "neg":
            self.length = 1
            self.log.append(("opens on", self.read(rows).astype(int).reshape(-1).tolist()))
        return self._hidden()

    def decode_step(self, _dummy, inputs_embeds):
        if self.live == "neg":
            self.length += 1
            self.log.append(("takes", self.read(inputs_embeds).reshape(-1).tolist()))
        return self._hidden()


class _Stream:
    """An open stream that writes down what it is handed, takes it over as an engine's run does (it blanks it), and
    answers `answer(the chunk's number in its segment)`."""

    def __init__(self, input_name, answer, read, log):
        self.input_name, self.answer, self.read, self.log, self.n = input_name, answer, read, log, 0

    def restart(self):
        self.n = 0
        self.log.append((self.input_name, "restart"))

    def step(self, inputs):
        (name, x), = inputs.items()
        inputs.clear()
        self.n += 1
        self.log.append((name, self.n, tuple(x.shape), float(self.read(x).reshape(-1)[0])))
        x[...] = -1.0
        return self.answer(self.n)


def _run(monkeypatch, side, script, scale=2.0, streams=None, fed=None):
    """(what the negative context was fed, the negative condition of each diffusion step, the tokens emitted);
    `streams` and `fed`, when given, take the two tokenizers' log and each connector's input shape."""
    streams, fed = [] if streams is None else streams, [] if fed is None else fed
    conditions, made = [], []
    if side == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler as Handler
        from neurobrix.pytorch.core.flow.next_token_diffusion import NextTokenDiffusionEngine as Engine
        up, read = torch.from_numpy, lambda t: t.numpy()
    else:
        import neurobrix.triton.flow.next_token_diffusion as NTD
        from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler as Handler
        Engine = NTD.TritonNextTokenDiffusionEngine
        up, read = _host(monkeypatch, NTD)
    session = _Session(script, up, read)
    monkeypatch.setattr(Handler, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(Handler, "_create_session", lambda self, **_kw: session)
    flow = Engine.__new__(Engine)
    flow.ctx = SimpleNamespace(
        primary_device="cpu", pkg=SimpleNamespace(topology=decoder_facts.decoding("next_token_diffusion", LM)),
        executors={LM: decoder_facts.Executor(_weights={decoder_facts.TABLE: up(TABLE.copy())})})
    flow._execute_component = flow._ensure_weights_loaded = flow._unload_component_weights = None
    monkeypatch.setattr(Engine, "_guidance_formula", lambda self: "uncond_plus_scale_diff")

    def sample(pos, neg, *_a, **_k):
        conditions.append((int(np.argmax(read(pos))), float(read(neg).reshape(-1)[0])))
        made.append(len(made) + 1)
        return up(np.full((1, 4), float(made[-1]), dtype=np.float32))

    flow._sample_speech_tokens = sample
    acoustic = _Stream("z", lambda n: up(np.full((1, 1, 16), 0.5 + n, dtype=np.float32)), read, streams)
    semantic = _Stream("samples", lambda _n: up(np.zeros((1, 1, 4), dtype=np.float32)), read, streams)

    def connector(name, x, *_a):
        x = np.asarray(read(x) if hasattr(x, "numpy") else x)
        fed.append((name, x.shape))
        return up(np.full((1, 1, H), float(x.reshape(-1)[0]) * 10, dtype=np.float32))
    flow._connector = connector
    head = [SpokenScript([START], None, (), []), START, END, DIFF, EOS, [START, END, DIFF, EOS], 32, 2, scale, 4, 1.0, 0.0]
    if side == "pytorch":
        flow.ctx.compute_dtype = lambda _component: torch.float32
        got = flow._generate_kv(*head, torch.float32, "cpu", acoustic, semantic)
    else:
        head[5] = np.asarray(head[5])
        got = flow._generate_kv(*head, acoustic, semantic)
    assert [float(read(a).reshape(-1)[0]) for a in got[1]] == [e[3] for e in streams if e[0] == "samples" and
                                                              e[1] != "restart"], "a chunk kept as audio changed"
    return session.log, conditions, got[0]


def _host(monkeypatch, NTD):
    """The Triton flow's few tensor calls outside its graphs, on numpy."""
    import neurobrix.triton.flow.table_gather as brick

    class Host(np.ndarray):
        device = SimpleNamespace(kind="cpu")

        @classmethod
        def from_numpy(cls, arr, device=None):
            return np.array(arr).view(cls)

        def to(self, *_a, **_k):
            return self

        def contiguous(self):
            return self.copy()

        def clone(self):
            return self.copy()

        def numpy(self):
            return np.asarray(self)

        def transpose(self, *axes):
            return np.swapaxes(np.asarray(self), *axes).view(Host)

        def select(self, dim, index):
            return np.take(np.asarray(self), index, axis=dim).view(Host)

        def view(self, *shape):
            return np.reshape(np.asarray(self), shape[0]).view(Host) if isinstance(shape[0], tuple) \
                else np.ndarray.view(self, *shape)

        def unsqueeze(self, dim):
            return np.expand_dims(np.asarray(self), dim).view(Host)

    monkeypatch.setattr(NTD, "Tensor", Host)
    monkeypatch.setattr(brick, "Tensor", Host)
    monkeypatch.setattr(brick, "nbxtensor", SimpleNamespace(nn=SimpleNamespace(functional=SimpleNamespace(
        embedding=lambda ids, table: np.asarray(table)[np.asarray(ids)].view(Host)))))
    monkeypatch.setattr(NTD, "_to_numpy", np.asarray)
    monkeypatch.setattr(NTD, "_nbx_device", SimpleNamespace(select=lambda _i: None))
    monkeypatch.setattr(NTD, "nbxtensor", SimpleNamespace(add=lambda a, b: a + b))
    return Host.from_numpy, np.asarray


def _token(t):
    return TABLE[t].tolist()


def _fed(n):
    return [n * 10.0] * H                         # the n-th latent through both connectors (the semantic one gives 0)


SIDES = pytest.mark.parametrize("side", ["pytorch", "triton"])


@SIDES
def test_each_speech_segment_opens_its_own_negative_context(monkeypatch, side):
    log, conditions, tokens = _run(monkeypatch, side, [DIFF, DIFF, DIFF, END, START, DIFF, DIFF, EOS])
    assert tokens == [DIFF, DIFF, DIFF, END, START, DIFF, DIFF, EOS]
    assert log == [("opens on", [START]), ("takes", _fed(1)), ("takes", _fed(2)),
                   ("opens on", [START]), ("takes", _fed(4))]
    assert conditions == [(DIFF, 101.0), (DIFF, 102.0), (DIFF, 103.0), (DIFF, 101.0), (DIFF, 102.0)]


@SIDES
def test_a_segment_resumed_without_a_start_takes_the_embedding_of_the_step_before(monkeypatch, side):
    log, conditions, _ = _run(monkeypatch, side, [DIFF, END, DIFF, EOS])
    assert log == [("opens on", [START]), ("takes", _token(END))]
    assert [neg for _pos, neg in conditions] == [101.0, 102.0]


@SIDES
def test_a_context_not_opened_yet_opens_on_the_token_before_the_first_diffusion(monkeypatch, side):
    assert _run(monkeypatch, side, [END, DIFF, EOS])[0] == [("opens on", [END])]


@SIDES
def test_a_start_that_follows_no_diffusion_opens_once(monkeypatch, side):
    assert _run(monkeypatch, side, [START, START, DIFF, DIFF, EOS])[0] == [("opens on", [START]), ("takes", _fed(1))]


@SIDES
def test_the_neutral_scale_opens_no_negative_context(monkeypatch, side):
    log, conditions, _ = _run(monkeypatch, side, [DIFF, DIFF, EOS], scale=1.0)
    assert log == [] and all(neg == 0.0 for _pos, neg in conditions)      # the condition is the prompt context's own


@SIDES
def test_each_speech_segment_is_one_stream_of_each_tokenizer(monkeypatch, side):
    streams, fed = [], []
    _run(monkeypatch, side, [DIFF, DIFF, END, START, DIFF, EOS], streams=streams, fed=fed)
    assert streams == [
        ("z", 1, (1, 4, 1), 1.0), ("samples", 1, (1, 1, 16), 1.5),
        ("z", 2, (1, 4, 1), 2.0), ("samples", 2, (1, 1, 16), 2.5),
        ("z", "restart"), ("samples", "restart"),
        ("z", 1, (1, 4, 1), 3.0), ("samples", 1, (1, 1, 16), 1.5)]
    assert fed == [("model.acoustic_connector", (1, 1, 4)), ("model.semantic_connector", (1, 1, 4))] * 3


@SIDES
def test_the_streams_restart_where_the_segment_closes_and_not_where_one_opens(monkeypatch, side):
    streams = []
    _run(monkeypatch, side, [DIFF, START, DIFF, END, DIFF, EOS], streams=streams)
    assert [e[1] for e in streams if e[0] == "z"] == [1, 2, "restart", 1]
    assert [e[1] for e in streams if e[0] == "samples"] == [1, 2, "restart", 1]


@SIDES
def test_the_flow_opens_both_streams_at_the_lengths_it_feeds_and_closes_them(monkeypatch, side):
    """One latent a step, first and later; the encoder's chunks are the samples the decoder gives of one latent, at
    the first step (4) and at a later one (3)."""
    from contextlib import contextmanager
    if side == "pytorch":
        pytest.importorskip("torch")
        import neurobrix.pytorch.core.flow.next_token_diffusion as NTD
        Engine = NTD.NextTokenDiffusionEngine
    else:
        import neurobrix.triton.flow.next_token_diffusion as NTD
        Engine = NTD.TritonNextTokenDiffusionEngine
        monkeypatch.setattr(NTD, "_nbx_device", SimpleNamespace(select=lambda _i: None))
        monkeypatch.setattr(NTD, "parse_device_idx", lambda _d: 0)
        monkeypatch.setattr(NTD, "control_token_ids", lambda *_a: (START, END, DIFF, EOS, [START, END, DIFF, EOS]))
    import neurobrix.core.module.tokenizer.contract as contract
    monkeypatch.setattr(contract, "facts_of", lambda *_a: SimpleNamespace(require_one=lambda _k: EOS, bos_token_id=None))
    monkeypatch.setattr(NTD, "speech_diffusion_ids", lambda *_a: (START, END, DIFF))
    monkeypatch.setattr(NTD, "spoken_script", lambda *_a: SpokenScript([START], None, (), []))
    monkeypatch.setattr(NTD, "speech_latent_facts", lambda *_a: (4, 1.0, 0.0))
    monkeypatch.setattr(NTD, "most_spoken_steps", lambda *_a, **_kw: 8)
    log = []

    @contextmanager
    def open_stream(component, lengths):
        log.append(("open", component, tuple(lengths)))
        try:
            yield SimpleNamespace(component=component, width=lambda kind, n: {"first": 4, "next": 3}[kind] * n)
        finally:
            log.append(("close", component))
    flow = Engine.__new__(Engine)
    flow.ctx = SimpleNamespace(
        primary_device="cpu", executors={}, modules={"tokenizer": object()}, persistent_mode=True, open_stream=open_stream,
        compute_dtype=lambda _c: None, variable_resolver=SimpleNamespace(resolved={"global.prompt": "a", "global.seed": 1}), plan=None,
        pkg=SimpleNamespace(cache_path="c", manifest={}, topology=decoder_facts.decoding("next_token_diffusion", LM),
                            defaults={"num_inference_steps": 2, "guidance_scale": 1.0}))
    flow._ensure_weights_loaded = lambda _c: None
    flow._resolved_with_the_prefilled_ids = lambda _ids: "done"

    def generate(*args):
        log.append(("generate", args[-2].component, args[-1].component))
        return [DIFF, EOS], ["wave"], 1, 1, 0.0
    monkeypatch.setattr(NTD, "torch" if side == "pytorch" else "nbxtensor", SimpleNamespace(
        cat=lambda chunks, *_a, **_k: SimpleNamespace(shape=(1, 1, len(chunks)))))
    flow._generate_kv = lambda *a: (generate(*a)[0], ["wave", "wave"], 1, 1, 0.0)
    assert flow.execute() == "done"
    dec, enc = flow._parts.acoustic_tokenizer, flow._parts.semantic_tokenizer
    assert log == [("open", dec, (1, 1)), ("open", enc, (4, 3)), ("generate", dec, enc), ("close", enc), ("close", dec)]
