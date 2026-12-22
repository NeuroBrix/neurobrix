"""The next-token-diffusion flow's negative context, as the creator's generation loop runs it for one speaker
(`refresh_negative`, modeling_vibevoice_inference.py L547-588): it opens on `speech_start` alone, runs one pass on each
speech_diffusion step and on no other, takes there the embedding the step before fed the LM, and every new
`speech_start` empties it.

The control tokens are scripted and the LM is a session that writes down what each context is fed. If the code is wrong:
a pass on a control token, a context that keeps the segment before, an embedding of the wrong step or a condition read
from the wrong context changes the log or the conditions the head receives. Both branches, no card."""
from types import SimpleNamespace

import numpy as np
import pytest

START, END, DIFF, EOS = 1, 2, 3, 4
H = 8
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

    def prefill(self, ids, batch):
        if self.live == "neg":
            self.length = 1
            self.log.append(("opens on", self.read(ids).astype(int).reshape(-1).tolist()))
        return self._hidden()

    def decode_step(self, _dummy, inputs_embeds):
        if self.live == "neg":
            self.length += 1
            self.log.append(("takes", self.read(inputs_embeds).reshape(-1).tolist()))
        return self._hidden()


def _run(monkeypatch, side, script, scale=2.0):
    """(what the negative context was fed, the negative condition of each diffusion step, the tokens emitted)."""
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
    monkeypatch.setattr(Handler, "_create_session", lambda self, _stage: session)
    flow = Engine.__new__(Engine)
    flow.ctx = SimpleNamespace(primary_device="cpu", executors={
        Engine.LM: SimpleNamespace(get_embed_tokens=lambda: up(TABLE.copy()))})
    flow._execute_component = flow._ensure_weights_loaded = flow._unload_component_weights = None
    monkeypatch.setattr(Engine, "_guidance_formula", lambda self: "uncond_plus_scale_diff")

    def sample(pos, neg, *_a, **_k):
        conditions.append((int(np.argmax(read(pos))), float(read(neg).reshape(-1)[0])))
        made.append(len(made) + 1)
        return up(np.full((1, 4), float(made[-1]), dtype=np.float32))

    flow._sample_speech_tokens = sample
    flow._acoustic_decode = lambda *_a: up(np.zeros((1, 1, 16), dtype=np.float32))
    flow._semantic_encode = lambda *_a: up(np.zeros((1, 1, 4), dtype=np.float32))
    flow._connector = lambda name, x, *_a: up(np.full(
        (1, H), float(np.asarray(read(x) if hasattr(x, "numpy") else x).reshape(-1)[0]) * 10, dtype=np.float32))
    head = [[START], START, END, DIFF, EOS, [START, END, DIFF, EOS], 32, 2, scale, 4, {}, 1.0, 0.0]
    if side == "pytorch":
        got = flow._generate_kv(*head, torch.float32, "cpu", None)
    else:
        head[5] = np.asarray(head[5])
        got = flow._generate_kv(*head)
    return session.log, conditions, got[0]


def _host(monkeypatch, NTD):
    """The Triton flow's few tensor calls outside its graphs, on numpy."""
    class Host(np.ndarray):
        @classmethod
        def from_numpy(cls, arr, device=None):
            return np.array(arr).view(cls)

        def to(self, *_a, **_k):
            return self

        def contiguous(self):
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

    monkeypatch.setattr(NTD, "Tensor", Host)
    monkeypatch.setattr(NTD, "_to_numpy", np.asarray)
    monkeypatch.setattr(NTD, "_nbx_device", SimpleNamespace(select=lambda _i: None))
    monkeypatch.setattr(NTD, "nbxtensor", SimpleNamespace(
        nn=SimpleNamespace(functional=SimpleNamespace(
            embedding=lambda ids, table: np.asarray(table)[np.asarray(ids)].view(Host))),
        matmul=lambda a, b, contract_half: np.matmul(np.asarray(a), np.asarray(b)).view(Host),
        argmax=lambda x, dim: np.argmax(np.asarray(x), axis=dim), add=lambda a, b: (a + b)))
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
