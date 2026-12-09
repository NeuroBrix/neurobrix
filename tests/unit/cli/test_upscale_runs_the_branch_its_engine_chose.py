"""`neurobrix upscale` runs the upscale of the branch its engine flag chose, never the branch a run naming no mode
would take.

The engine is chosen inside the command (`cli/engine_choice.choose_engine`); the branch that runs it must be read
after that choice. When the command itself was read through the door before the choice, it came from `side()`, the
branch of the DEFAULT mode: on a host whose default is the PyTorch engine (no GPU in sight, Windows), `upscale --triton`
ran the PyTorch branch's upscale in a Triton mode (its executor and its device drain), and on a GPU host whose default
is the Triton engine, `upscale --compiled` ran the Triton branch's upscale in a PyTorch mode.

What this test does if the code is wrong: the first step the command takes after the engine choice (reading the
model argument) is stopped, and the file of the upscale that took it is named; a branch other than the chosen
mode's is red. No model, no card: the choice is recorded, not made by the library."""
from __future__ import annotations

import traceback

import pytest

from neurobrix import branch_door
from neurobrix.cli import create_parser


class _Reached(Exception):
    """The first step after the engine choice, stopped."""


@pytest.mark.parametrize("default, flag, chosen_side", [
    ("compiled", "--triton", "triton"),         # a host whose default is the PyTorch engine, the Triton engine asked
    ("triton", "--compiled", "pytorch"),        # a GPU host whose default is the Triton engine, PyTorch asked
    ("triton", "--sequential", "pytorch"),
    ("compiled", "--triton-sequential", "triton"),
])
def test_the_upscale_that_runs_is_the_chosen_engines_branch(monkeypatch, tmp_path, default, flag, chosen_side):
    if chosen_side == "pytorch":
        pytest.importorskip("torch")
    image = tmp_path / "in.png"
    image.write_bytes(b"")
    monkeypatch.setattr(branch_door, "_CHOSEN", [None])
    monkeypatch.setattr("neurobrix.core.runtime.engines.default_mode", lambda: (default, f"engine: {default}"))

    def choose_engine(args, log):               # the flag's mode, chosen as the door records it (no library start)
        mode = next(m for d, m in (("compiled", "compiled"), ("sequential", "sequential"), ("triton", "triton"),
                                   ("triton_sequential", "triton_sequential")) if getattr(args, d, False))
        branch_door._CHOSEN[0] = branch_door.side_of(mode)
        return mode

    def reached(*a, **k):
        raise _Reached()

    monkeypatch.setattr("neurobrix.cli.engine_choice.choose_engine", choose_engine)
    monkeypatch.setattr("neurobrix.cli.utils.resolve_model_arg", reached)
    args = create_parser().parse_args(["upscale", "--model", "m", "--input", str(image), "--output",
                                       str(tmp_path / "out.png"), flag])
    from neurobrix.cli.commands import upscale
    with pytest.raises(_Reached) as caught:
        upscale.cmd_upscale(args)
    ran = [f.f_code.co_filename for f, _ in traceback.walk_tb(caught.value.__traceback__)
           if f.f_code.co_filename.replace("\\", "/").endswith("/cli/commands/upscale.py")]
    assert ran and ran[-1].replace("\\", "/").endswith(f"/neurobrix/{chosen_side}/cli/commands/upscale.py"), \
        f"{flag} on a host whose default is {default}: the upscale that ran is {ran[-1:]}"
