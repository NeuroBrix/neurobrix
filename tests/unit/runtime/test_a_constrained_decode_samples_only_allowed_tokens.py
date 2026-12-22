"""Both generators follow the request's decode constraint (core/state/constraint.py): before each step the tokens it
disallows are set to -inf (Triton: nbxtensor.ops.token_bitmask; compiled: its torch twin from the same words), so every
sampled token is one it allows - even when the model's best logit is a disallowed one - and each is reported back
(`advance`). Without a constraint nothing changes."""
import numpy as np
import pytest

def token_bitmask(allowed, vocab: int) -> np.ndarray:
    words = np.zeros((1, (vocab + 31) // 32), dtype=np.int32)
    for tok in allowed:
        words[0, tok // 32] |= 1 << (tok % 32)
    return words

V = 151936
ALLOWED = [5, 9, 77, 150000]


class Fake:
    def __init__(self):
        self.seen = []

    def mask(self, vocab):
        assert vocab == V
        return token_bitmask(ALLOWED, vocab)[0]

    def advance(self, token_id):
        self.seen.append(token_id)


def _config():
    return {"max_tokens": 64, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0,
            "eos_token_id": None, "pad_token_id": None}


def _logits(rng):
    x = rng.standard_normal((1, V)).astype(np.float32)
    x[0, 1234] = 50.0                                  # the model's choice, which the constraint forbids
    return x


def test_the_compiled_generator_samples_only_allowed_tokens():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.module.autoregressive.generator import AutoregressiveGenerator
    g = AutoregressiveGenerator(_config())
    g.constraint = Fake()
    rng = np.random.default_rng(0)
    toks = [int(g.step(torch.from_numpy(_logits(rng)), i)[0].reshape(-1)[0]) for i in range(20)]
    assert set(toks) <= set(ALLOWED) and g.constraint.seen == toks
    plain = AutoregressiveGenerator({**_config(), "temperature": 0.0})
    assert int(plain.step(torch.from_numpy(_logits(rng)), 0)[0].reshape(-1)[0]) == 1234


def test_the_triton_generator_samples_only_allowed_tokens():
    from nbxtensor import DType
    from nbxtensor import Tensor
    import nbxtensor
    from nbxtensor.memory.allocator import DeviceAllocator
    if DeviceAllocator.device_count() == 0:          # only a machine without an accelerator skips; any other error fails
        pytest.skip("no accelerator on this machine")
    nbxtensor.zeros((1,), dtype=DType.float32)
    from neurobrix.triton.generator import TritonGenerator
    g = TritonGenerator(_config())
    g.set_generation_params(device_idx=0)
    g.constraint = Fake()
    rng = np.random.default_rng(1)
    toks = [int(g.step(Tensor.from_numpy(_logits(rng)), i)[0].item()) for i in range(20)]
    assert set(toks) <= set(ALLOWED) and g.constraint.seen == toks
