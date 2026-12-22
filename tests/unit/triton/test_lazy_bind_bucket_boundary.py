"""Integration test - the lazy weight bind across a KV bucket boundary.

No row in the full-zoo gate crosses a bucket boundary (the LLM rows
generate 8-48 tokens from short prompts, staying inside the first
256-token bucket), so the lazy-bind skip (`18d8380`) had never crossed
one under proof. This test crosses at least one by construction - a
~200-token prompt plus 120 generated tokens passes 256 - and compares
the output BYTE FOR BYTE against the same generation with the skip
disabled (NBX_LAZY_BIND=0).

WHAT THE BOUNDARY EXERCISES - established by this test's own first
failure. The initial version asserted the stale-yes -> late-bind marker
and failed; reading `signature()` explained why: the signature is fully
determined by PRIOR-step state (the KV owner's bucket contribution
advances during the previous step's execution, before `would_replay`
runs), so in a single-process run `would_replay` and `maybe_run` always
agree and the late-bind guard cannot fire. It stays as defence in depth
(warm/serving paths, future signature changes) with its diagnostic
marker. What the boundary DOES exercise is the full cycle
skip -> eager re-bind -> re-record -> skip, which this test proves via
the double "plan frozen" recording plus the byte equality.

TinyLlama keeps it fast enough for the suite (~1.1B, greedy, bucket 256
like the canonical row). Runs a subprocess per arm (~2-3 min on a free
V100). The backend comes from the engine, not from `nvidia-smi`: a bucket
boundary is a bucket boundary on Metal too, and the CUDA-only device pin and
hardware profile are applied only on CUDA.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from tests.unit.child_env import the_callers_door, the_pinned_profile
import nbxtensor.backend.runtime as _nbx_runtime  # the module the moved names live in (M2 cut of tensor.py)

try:
    import pytest
except ModuleNotFoundError:  # script-mode under a pytest-less GPU venv
    class _NoPytest:  # pragma: no cover - shim
        @staticmethod
        def skip(*a, **k):
            raise SystemExit(0)

    pytest = _NoPytest()  # type: ignore[assignment]

REPO = Path(__file__).resolve().parents[3]

# ~200 tokens of prompt: 40 repetitions of a ~5-token sentence.
_PROMPT = ("The quick brown fox jumps over the lazy dog. " * 40
           + "\nContinue the story:")


def _backend() -> str | None:
    """Which GPU backend the ENGINE resolves, or None.

    This used to shell out to `nvidia-smi`, which is not a question about
    whether the engine has a GPU - it is a question about whether one vendor's
    tool is installed. On an Apple machine it did not return False, it raised
    FileNotFoundError, and the test failed rather than adapting.

    The engine already answers this, torch-free, for the allocator
    (`gpu_backend`), and that is the answer that decides what this
    test can run. What it cannot do is skip: a boundary crossing is a
    boundary crossing on every backend.
    """
    pytest.importorskip("nbxtensor.tensor")
    detect = _nbx_runtime.gpu_backend   # a renamed probe raises here, loudly
    try:
        return detect()
    except Exception:
        return None


def _arm_timeout(backend: str | None) -> int:
    """How long ONE arm may take, by backend - an environment fact, not this
    test's subject.

    The flat 1200 s was written for "~2-3 min on a free V100". It expired
    mid-arm on an M4 Pro, the subprocess was killed, and the last line it had
    printed was `[3/4] Loading runtime...`, which reads as a hang during load.
    It is not one. Measured 2026-09-17, same model, same prompt, no replay
    environment:

        --max-tokens 1      4.50 s    load + prefill, autotune misses 0
        --max-tokens 120  365.39 s    engine rc=0

    so 3.03 s/token, and the load the traceback appeared to blame costs 4.5 s
    of it. `[3/4]` is simply the last line printed before generation begins.
    An arm is therefore ~6 minutes here BEFORE the replay environment these
    arms add, against the 2-3 minutes the number was chosen for.

    Raising it rather than generating fewer tokens: the token count is what
    makes the crossing certain, and `frozen >= 2` below is what would catch it
    if it stopped crossing. Trading a guaranteed crossing for a shorter run
    would put the test's subject at risk to save wall-clock, which is the wrong
    trade - and the vacuity guard failing loudly is not a reason to walk toward
    it deliberately.

    7200 s and not 3600, because the arms were then run to completion and
    measured instead of estimated: the file passed in 6340.56 s, about 3170 s
    per arm, so 3600 left only 13% of headroom and a slightly busier machine
    would fail again - and fail in the way that reads as a hang. An arm costs
    ~8.5x its no-replay equivalent (365.39 s for the same model, prompt and
    token count), which is the price of a first RECORDING run; the replay this
    records is what makes later runs fast. The number below is meant as a bound
    a healthy arm cannot reach, not as an estimate of one.
    """
    return 1200 if backend == "cuda" else 7200


_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"      # the one name import records


def _run(arm_env: dict, tag: str, outdir: Path) -> tuple[str, str]:
    backend = _backend()
    env = dict(os.environ)
    env.update({
        # the replay's 'plan frozen' lines are developer lines since the clean-terminal lot: this test reads them
        "NBX_LOG": "debug",
        "NBX_TRITON_REPLAY": "1",
        "NBX_REPLAY_KV_DECODE": "1",
        "NBX_FORCE_RAND_SEED": "1234",
        "NBX_LAZY_BIND_DIAG": "1",
    })
    if backend == "cuda":
        # Device selection and the pinned profile are CUDA facts, not the
        # test's subject. Elsewhere Prism autodetects the hardware, which is
        # what it is for.
        env["CUDA_VISIBLE_DEVICES"] = env.get("NBX_TEST_GPU") or the_callers_door("2")
    env.update(arm_env)
    out = outdir / f"{tag}.txt"
    # The pinned profile travels with a card the test chose (NBX_TEST_GPU, or its default when
    # the caller set no door); on the caller's card the profile is read from the card.
    profile = "v100-32g" if os.environ.get("NBX_TEST_GPU") else the_pinned_profile("v100-32g")
    hardware = ["--hardware", profile] if backend == "cuda" and profile else []
    # THIS interpreter, not whichever `python3` the PATH offers. The arms are
    # a comparison against each other and against the parent process's engine;
    # a different interpreter is a different install, and here it was one
    # without the Metal Triton backend, so both arms refused before running
    # anything the test is about.
    r = subprocess.run(
        [sys.executable, "-u", "-m", "neurobrix", "run", *hardware,
         "--model", _MODEL,
         "--prompt", _PROMPT, "--max-tokens", "120",
         "--temperature", "0", "--triton", "--output", str(out)],
        env=env, cwd=str(REPO), capture_output=True, text=True,
        timeout=_arm_timeout(backend))
    assert r.returncode == 0, (
        f"{tag} failed rc={r.returncode}:\n{r.stdout[-800:]}\n{r.stderr[-400:]}")
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    return sha, r.stdout + r.stderr   # the developer lines go to stderr (the terminal rule)


def test_lazy_bind_is_byte_exact_across_a_bucket_boundary(real_home) -> None:
    """In the caller's own home (`real_home`): it runs an installed model, and says so where there is none."""
    if _backend() is None:
        pytest.skip("no GPU backend the engine can resolve")
    from neurobrix.cli.utils import find_model
    try:
        find_model(_MODEL)
    except FileNotFoundError:
        pytest.skip(f"needs {_MODEL} installed (neurobrix import {_MODEL})")
    _the_arms_agree()


def _the_arms_agree() -> None:
    with tempfile.TemporaryDirectory() as td:
        outdir = Path(td)
        sha_off, _ = _run({"NBX_LAZY_BIND": "0"}, "off", outdir)
        sha_on, log_on = _run({"NBX_LAZY_BIND": "1"}, "on", outdir)

        assert sha_on == sha_off, (
            f"outputs differ across a bucket boundary: lazy={sha_on[:12]} "
            f"vs eager={sha_off[:12]} - the parked-bind path corrupted "
            f"the op-by-op fallback")

        # ACTIVATION PROOF - what the boundary ACTUALLY exercises.
        #
        # First version asserted the late-bind marker here and FAILED,
        # and the failure was the finding: reading `signature()` shows it
        # is fully determined by PRIOR-step state (the KV owner's bucket
        # contribution advances during the previous step's execution,
        # before would_replay runs), so the stale-yes -> late-bind branch
        # cannot fire in a single-process run. It remains as defence in
        # depth for warm/serving paths and future signature changes, with
        # its diagnostic marker for the day it does.
        #
        # What a boundary crossing DOES exercise, and what this asserts:
        # skip (bucket-1 replays) -> would_replay False at the boundary
        # (new signature, no plan) -> EAGER re-bind -> re-record -> skip
        # again in bucket 2. The proof is at least two "plan frozen"
        # recordings in one run, which cannot happen without the
        # boundary, plus the byte equality above which proves the
        # skip/eager transitions corrupted nothing.
        frozen = log_on.count("plan frozen")
        assert frozen >= 2, (
            f"only {frozen} 'plan frozen' recording(s) in the run - the "
            f"generation did not cross a bucket boundary, so the "
            f"skip->eager->re-record->skip cycle was never exercised; "
            f"lengthen the prompt or the generation")


if __name__ == "__main__":
    if _backend() is None:
        raise SystemExit("no GPU backend the engine can resolve")
    _the_arms_agree()
    print("PASS: byte-exact across the boundary; skip->eager->re-record->skip cycle proven")
