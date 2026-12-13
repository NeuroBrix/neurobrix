"""A request's decode is a generator that yields after each token; run whole it makes the calls the loop made, in order.

The decode loop of both flows became `decode_steps` (a generator yielding after each token's step) so a scheduler can run
something between two tokens; a request that owns the device runs it whole (`core/runtime/steps.drain`).

What this test does if the code is wrong:
1. the generator does not yield once per token step: red;
2. a step that finishes the request still decodes one more token, or skips the next token's decode: red;
3. `drain` loses what the generator returns, or runs it twice: red.
No device and no model: the strategy, the generator and the session are stand-ins that record their calls.
Run: python -m pytest tests/unit/runtime/test_a_decode_run_as_steps_makes_the_calls_the_loop_made.py
"""
from types import SimpleNamespace

import pytest

from neurobrix.core.runtime.steps import drain


class Hidden:
    def __getitem__(self, key):                 # the PyTorch flow reads the last row: `hidden[:, -1:, :]`
        return self


class Calls:
    def __init__(self, steps):
        self.log = []
        self.steps = steps

    def __iter__(self):
        return iter(range(self.steps))

    # the token generator
    def step(self, logits, step_idx):
        self.log.append(("step", step_idx))
        return f"tok{step_idx}", step_idx == self.steps - 1

    # the strategy
    def get_logits(self, hidden, step_idx):
        self.log.append(("logits", step_idx))
        return f"logits{step_idx}"

    def embed_token(self, token, step_idx):
        self.log.append(("embed", step_idx))
        return "embed"

    def prepare_decode_input(self, token, embed, batch):
        return token, embed

    # the session
    def decode_step(self, ids, inputs_embeds=None):
        self.log.append(("decode", ids))
        return Hidden()


def handler_and_stand_in(path, steps):
    import importlib
    mod, cls = path.rsplit(".", 1)
    return object.__new__(getattr(importlib.import_module(mod), cls)), Calls(steps)


@pytest.mark.parametrize("handler", ["neurobrix.pytorch.core.flow.autoregressive.AutoregressiveHandler",
                                     "neurobrix.triton.flow.autoregressive.TritonAutoregressiveHandler"])
def test_the_steps_yield_once_per_token_and_make_the_loops_calls(handler):
    h, c = handler_and_stand_in(handler, 3)
    session = SimpleNamespace(decode_step=c.decode_step, kv_wrapper=None)
    method = h.decode_steps if "pytorch" in handler else h._decode_steps
    steps = method(session, c, c, Hidden(), 1)
    seen = list(steps)
    assert seen == [0, 1]                          # the last step ends the request before it decodes: two yields
    assert c.log == [("logits", 0), ("step", 0), ("embed", 0), ("decode", "tok0"),
                     ("logits", 1), ("step", 1), ("embed", 1), ("decode", "tok1"),
                     ("logits", 2), ("step", 2)]


def test_drain_returns_what_the_generator_returns_and_runs_it_once():
    ran = []

    def steps():
        for i in range(3):
            ran.append(i)
            yield i
        return "done"

    assert drain(steps()) == "done" and ran == [0, 1, 2]
