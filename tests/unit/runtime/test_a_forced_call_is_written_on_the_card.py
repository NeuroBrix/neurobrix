"""A forced tool call decoded by the Triton branch on a card: the envelope of each call format, compiled by our grammar
engine, holds the tokens drawn by both its paths (the text generator, the sampler of the flows that see and hear) from
logits whose best token is, at every step, one the call forbids. The parser of the format then reads the call back."""
import json

import numpy as np
import pytest

from neurobrix.core.state.constraint import GrammarConstraint, allowed_tokens, compile_description, step_mask
from neurobrix.serving.tool_calls.envelope import envelope
from tests.unit.agent.test_a_forced_tool_call_is_written_as_its_parser_reads_it import CASES, EOS, MARKERS, TOOLS, encode

WIDTH = 1536                                       # a head wider than its vocabulary
GREEDY = {"temperature": 0.0, "top_p": 1.0, "top_k": 0}
DRAWN = {"temperature": 0.7, "top_p": 0.9, "top_k": 20}


class Bytes:
    @staticmethod
    def token_bytes(i):
        return bytes([i]) if i < 256 else None


def _steps(text):
    while text:
        mark = next((m for m in MARKERS if text.startswith(m)), None)
        yield MARKERS[mark] if mark else ord(text[0])
        text = text[len(mark) if mark else 1:]
    yield EOS


def _drawer(path, given):
    """(the draw of one step's logits, whose constraint it follows)."""
    if path == "generator":
        from neurobrix.triton.generator import TritonGenerator
        generator = TritonGenerator({"max_tokens": 512, "repetition_penalty": 1.0, "eos_token_id": EOS, "pad_token_id": None, **given})
        generator.set_generation_params(device_idx=0)

        def draw(logits, drawn, constraint):
            generator.constraint = constraint
            return int(generator.step(logits, len(drawn))[0].item())
        return draw
    from neurobrix.triton.samplers import CombinedSampler, sample_next_id
    sampler = CombinedSampler({"min_tokens_to_keep": 1, "repetition_penalty": 1.0, "presence_penalty": 0.0, **given})
    return lambda logits, drawn, constraint: sample_next_id(sampler, logits, drawn, constraint=constraint)


@pytest.mark.parametrize("given", [GREEDY, DRAWN], ids=["greedy", "drawn"])
@pytest.mark.parametrize("half", [False, True], ids=["fp32", "fp16"])
@pytest.mark.parametrize("path", ["generator", "flow"])
@pytest.mark.parametrize("dialect", sorted(CASES))
def test_the_call_is_the_one_forced_whatever_the_model_prefers(dialect, path, half, given):
    from nbxtensor import DType, Tensor
    from nbxtensor.memory.allocator import DeviceAllocator
    if DeviceAllocator.device_count() == 0:          # only a machine without an accelerator skips; any other error fails
        pytest.skip("no accelerator on this machine")
    parser, text = CASES[dialect]
    constraint = GrammarConstraint(compile_description(json.dumps(envelope(parser, TOOLS, encode, only="get_weather"))), Bytes(), [EOS], {})
    draw, rng, drawn = _drawer(path, given), np.random.default_rng(3), []
    for wanted in _steps(text):
        allowed = allowed_tokens(step_mask(constraint, WIDTH), WIDTH)
        assert allowed[wanted] and not allowed.all()
        row = rng.uniform(-4.0, 4.0, WIDTH).astype(np.float32)
        row[wanted] = 20.0
        row[~allowed] += 40.0                        # what the model would say is never what the call may hold
        logits = Tensor.from_numpy(row.reshape(1, 1, -1))
        token = draw(logits.to(DType.float16) if half else logits, drawn, constraint)
        assert token == wanted, f"step {len(drawn)}: {token} drawn, {'allowed' if allowed[token] else 'forbidden'}"
        drawn.append(token)
    names = {i: mark for mark, i in MARKERS.items()}
    call, = parser.parse("".join(names.get(i) or chr(i) for i in drawn[:-1])).calls
    assert call.name == "get_weather" and {k: str(v) for k, v in call.arguments.items()} == {"city": "Paris", "days": "2"}
