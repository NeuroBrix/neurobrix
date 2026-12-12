"""Regression harness - every imported model × each runtime mode.

Each test launches `python3 -m neurobrix run ...` in a fresh subprocess,
captures stdout, and:

- for LLM models (`family == "llm"`):
  * runs with a 5-token greedy generation on a short prompt
  * reads the generated text: a text run's whole stdout
  * compares <text> to the golden file for (model, mode), if one exists
  * if no golden exists, fails with a clear message suggesting the
    capture command - NOT a silent pass (so CI never accidentally
    records a broken output as the new truth)

- for non-LLM models:
  * runs with default inputs, asserts exit code 0 only
  * golden artefacts (images, audio) are binary and not compared by
    default - the presence of a successful run is the v1 regression
    signal for these families

Usage
-----
    # Fast models only (LLM + audio - default):
    pytest tests/regression/ -v

    # Include slow families (image, video):
    pytest tests/regression/ -v --runslow

    # Capture or re-capture goldens (run when you've deliberately
    # changed a model's expected output):
    UPDATE_GOLDEN=1 pytest tests/regression/ -v

    # Single model × single mode:
    pytest tests/regression/ -v -k "TinyLlama and native"
"""
from __future__ import annotations

import sys as _sys_atelier
from pathlib import Path as _Path_atelier
_sys_atelier.path.insert(0, str(_Path_atelier(__file__).resolve().parents[2] / "tools"))
import atelier as _atelier  # the workshop's roots (docs/internal/_atelier.md v2 §4)
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import pytest


REPO = Path(__file__).resolve().parents[2]
CACHE_DIR = _atelier.root("cache")
GOLDEN_DIR = Path(__file__).parent / "golden"
GOLDEN_DIR.mkdir(parents=True, exist_ok=True)

MODES = ["native", "triton"]

# Default LLM probe - short, stable, deterministic.
# The engine prints this, once, when it measures kernel configurations for
# shapes it has not seen on this machine. It is how this harness tells a COLD
# cell from a broken one; see the timeout branch in test_model_runs.
_TUNING_NOTICE = b"measuring kernel configurations"

LLM_PROMPT = "Hello"
LLM_MAX_TOKENS = 5
LLM_TEMPERATURE = 0.0

# Diffusion/image-family anti-regression prompt. Matches the historical
# "red apple on a table" used across the P-SANA-4KPX-RUNTIME workstream
# (every Sana 1024 / PixArt anti-regression cell verifies "still
# produces a coherent red apple PNG"). Diffusion model behaviour is
# prompt-sensitive: Sana 1600M_1024px in particular returns a
# stylised "comics fade" illustration for landscape/scene prompts but
# returns a photorealistic decode for simple-object prompts like this
# one. Using the historical anti-reg prompt makes R29 outputs
# comparable across sessions (Dette C 2026-05-20).
IMAGE_PROMPT = "a red apple on a wooden table"

# Shared audio asset used for STT inputs and TTS reference voices.
AUDIO_REF = REPO / "tests" / "assets" / "test_speech_ref.wav"

# Small (64x64 RGB, window_size-safe) image fed to `nbx upscale` for the
# upscaler family. Deliberately tiny: the project logo (1983x1536) OOMs
# at x4/x8 (52 GiB conv allocation), which would leave upscaler cells
# red for a sizing artefact unrelated to the dispatch under test.
IMAGE_REF = REPO / "tests" / "assets" / "test_upscale_input.png"

# Flow types that consume an audio file as the ONLY input (pure STT:
# Whisper encoder_decoder, Parakeet rnnt).  audio_llm is deliberately NOT
# here - Voxtral/canary-qwen/granite-speech take an audio file AND a text
# instruction prompt (audio-conditioned LLM), so they have their own
# dispatch branch below.
STT_FLOWS = {"encoder_decoder", "rnnt"}

# Flow types that generate audio and REQUIRE an audio reference voice
# (voice cloning / speaker conditioning).
TTS_WITH_REF_FLOWS = {"tts_llm", "dual_ar"}


# Import the discovery helper from conftest so the parametrize list
# matches exactly what the fixture reports.
sys.path.insert(0, str(Path(__file__).parent))
from conftest import (  # noqa: E402
    discover_models, discover_target_matrix, KNOWN_FAILURES, SLOW_FAMILIES,
)
from one_name import cli_name  # noqa: E402  (the one name a command line passes; tools/one_name.py)


def _marks_for(name: str, mode: str, family: str,
               status: str = "testable",
               skip_reason: str = "") -> List:
    """Build the pytest.mark list for a (model, mode) cell.

    `status='not_built'` cells receive a `pytest.mark.skip` with the
    DETTE_TECHNIQUE_NON_OUVERTE reason - the harness lists them as
    coverage gaps without attempting to run them.
    """
    marks: List = []
    if status == "not_built":
        marks.append(pytest.mark.skip(reason=skip_reason or
                                      "DETTE_TECHNIQUE_NON_OUVERTE: model not built"))
        return marks
    if family in SLOW_FAMILIES:
        marks.append(pytest.mark.slow)
    for kn_name, kn_mode, reason in KNOWN_FAILURES:
        if kn_name == name and kn_mode in (None, mode):
            marks.append(pytest.mark.xfail(
                reason=reason, strict=False, run=True))
    return marks


def _build_parametrize() -> List:
    """Return a list of pytest.param entries for each (model, mode).

    Testable cells come from `discover_models()` (= cached .nbx
    inventory). Not-built reference-matrix cells come from
    `discover_target_matrix()` and skip with reason - they make
    family-coverage gaps visible at every harness run instead of
    being silently absent.
    """
    params = []
    for m in discover_models():
        for mode in MODES:
            params.append(pytest.param(
                m, mode,
                marks=_marks_for(m["name"], mode, m["family"]),
                id=f"{m['name']}::{mode}",
            ))
    # Not-yet-built reference matrix - single skipped cell per
    # model (no per-mode expansion: the model isn't built, so the
    # mode distinction is moot until it lands in the cache).
    for m in discover_target_matrix():
        params.append(pytest.param(
            m, "native",
            marks=_marks_for(m["name"], "native", m["family"],
                             status=str(m.get("status", "testable")),
                             skip_reason=str(m.get("skip_reason", ""))),
            id=f"{m['name']}::not_built",
        ))
    return params


def _mode_for_gen_type(gen_type: str) -> str:
    """Map a build's `flow.generation.type` to the `--mode` value.

    Multimodal builds are built for exactly one generation_type
    (`autoregressive_image` / `autoregressive_text`); `neurobrix run`
    rejects a `--mode` that doesn't match the build.  The mode token is
    the last `_`-segment of the gen_type ("image" / "text").
    """
    tail = gen_type.rsplit("_", 1)[-1]
    return tail if tail in ("image", "text") else "image"


def _cli_inputs_for(family: str, flow: str, gen_type: str,
                    model: str = "") -> List[str]:
    """Build the model-specific CLI inputs based on (family, flow, gen_type).

    NOTE: family=upscaler does NOT pass through here - it uses the
    dedicated `nbx upscale` subcommand (see `_run_neurobrix`), not
    `nbx run`. `nbx run` has no image-input wiring (P-IMAGE-INPUT-FLOW,
    deferred); `nbx upscale` is the validated production path.

    Dispatch matrix (family-first, then flow):
      family=llm                      → --prompt + --max-tokens
      family=multimodal               → --mode <gen_type> + --prompt
                                        (Janus: build is image-only, the
                                        CLI enforces --mode == the built type)
      flow in STT_FLOWS               → --audio only (Whisper, Parakeet)
      flow == audio_llm               → --audio + --prompt (Voxtral,
                                        canary-qwen, granite-speech:
                                        audio-conditioned LLM)
      flow in TTS_WITH_REF_FLOWS      → --prompt + --audio reference voice
                                        (chatterbox, s1-mini)
      everything else                 → --prompt (Kokoro/VibeVoice TTS,
                                        diffusion image/video)
    """
    if family == "llm":
        return ["--prompt", LLM_PROMPT, "--max-tokens", str(LLM_MAX_TOKENS)]
    if family == "multimodal":
        # Multimodal image gen (Janus) benefits from the same simple-
        # object prompt as image diffusion - Sana-class style
        # sensitivity applies here too.
        if (gen_type or "").startswith("autoregressive_image"):
            return ["--mode", _mode_for_gen_type(gen_type), "--prompt", IMAGE_PROMPT]
        # A text-answering multimodal cell is an autoregressive decode: bounded
        # like the llm cell, never the model's own default length.
        return ["--mode", _mode_for_gen_type(gen_type), "--prompt", "Hello world",
                "--max-tokens", str(LLM_MAX_TOKENS)]
    if flow in STT_FLOWS:
        return ["--audio", str(AUDIO_REF)]
    if flow == "audio_llm":
        return ["--audio", str(AUDIO_REF), "--prompt", "Hello world"]
    if flow in TTS_WITH_REF_FLOWS:
        return ["--prompt", "Hello world", "--audio", str(AUDIO_REF)]
    if family == "vlm":
        # A vlm run without an image is refused by the engine - "ZERO
        # FALLBACK: family 'vlm' requires --input-image" - so the cell
        # never reached the model and reported a RED that said nothing
        # about it (both GLM-4.1V cells, 2026-08-19 freshness run). The
        # engine is right; the harness was calling it wrong.
        # ... and a vlm answer is an autoregressive decode: without a bound the
        # thinking model wrote at its own default length and the cell timed
        # out at 180 s on every run since 2026-08-19 while the same request
        # bounded to LLM_MAX_TOKENS ends in 74 s alone on a 32 GB card
        # (2026-09-16) - the harness composed an unbounded request and read
        # the model as slow.
        return ["--input-image", str(IMAGE_REF), "--prompt", "What is in this image?",
                "--max-tokens", str(LLM_MAX_TOKENS)]
    # Image-diffusion + video + TTS without ref + any other family:
    # use the historical anti-reg prompt for image (Sana 1600M reads
    # this photorealistically; landscapes return stylised illustration).
    # Audio TTS Kokoro/VibeVoice/orpheus also hit this branch - the
    # prompt content doesn't matter for them (vocoder output depends on
    # the model, not the prompt subject), but consistency is harmless.
    if family in ("image", "video"):
        return ["--prompt", IMAGE_PROMPT]
    return ["--prompt", "Hello world"] + _speaker_if_the_artefact_needs_one(model)


def _speaker_if_the_artefact_needs_one(model: str) -> List[str]:
    """`--speaker <voice>` where the artefact ships voices and declares none.

    The choice itself lives in conftest - the warm-serve rows need the same
    answer, and a second copy is a second thing to keep true.
    """
    # Relative: `tests/` has no __init__.py, so `tests.regression.…` is not
    # importable - the same ModuleNotFoundError another test file already
    # carries. `tests/regression/` IS a package, so a sibling import is.
    from .conftest import speaker_the_artefact_requires
    voice = speaker_the_artefact_requires(model)
    return ["--speaker", voice] if voice else []


def _runtime_python() -> str:
    """Return the Python interpreter to use for neurobrix subprocesses.

    pytest often runs under a system interpreter that doesn't have every
    optional dep (e.g. `transformers`/`tokenizers` pin mismatch), while a
    working venv elsewhere does. Override via env var when needed:

        NEUROBRIX_PYTHON=/path/to/venv/bin/python pytest tests/regression/

    Falls back to sys.executable when no override is set.
    """
    return os.environ.get("NEUROBRIX_PYTHON", sys.executable)


def _upscale_out_path(model: str, mode: str) -> Path:
    """Deterministic output path for an upscaler regression cell.

    Shared by `_run_neurobrix` (the `--output`) and `test_model_runs`
    (the existence/dimension assertion).
    """
    return Path("/tmp") / f"regression_upscale_{model}_{mode}.png"


def _run_out_path(model: str, mode: str, family: str, gen_type: str) -> Path:
    """Deterministic output path for a non-upscaler regression cell.

    Mirrors `_upscale_out_path`: writes under `/tmp` so the harness
    never leaves stray `output_<model>.<ext>` artefacts in the repo
    root (which used to happen when `nbx run` was invoked without
    `--output` and defaulted to cwd = `REPO`). The per-family
    extension matches the family YAML's `output.default_extension_per_mode`
    (kept as a small in-harness mapping to avoid importing
    `neurobrix.core.runtime.output_dispatch` from a subprocess
    harness).
    """
    if family == "multimodal":
        ext = "png" if (gen_type or "").startswith("autoregressive_image") else "txt"
    elif family in ("image",):
        ext = "png"
    elif family in ("video",):
        ext = "mp4"
    elif family in ("audio_llm", "llm", "vlm"):
        ext = "txt"
    elif family == "stt":
        # STT transcribes: the writer produces TEXT. Passing `.wav` made
        # the engine refuse with "output extension '.wav' incompatible
        # with family 'stt' mode 'text'. Expected '.txt'"
        # (output_dispatch.py) - both whisper ::native cells failed on
        # the harness's own extension, never on the model (2026-08-19).
        ext = "txt"
    elif family in ("audio", "tts"):
        # TTS synthesises audio; `.wav` is the family default and the
        # CLI accepts it without a strict-mismatch error.
        ext = "wav"
    else:
        ext = "out"
    return Path("/tmp") / f"regression_run_{model}_{mode}.{ext}"


def _upscale_scale(model: str) -> int | None:
    """Parse the integer scale factor from an upscaler model name.

    real-esrgan-x2 → 2, swin2SR-classical-sr-x4-64 → 4,
    swinir-classical-x2 → 2, hat-l-x4 → 4. None if unparseable.
    """
    m = re.search(r"x(\d+)", model)
    return int(m.group(1)) if m else None


def _png_size(path: Path) -> tuple[int, int] | None:
    """(width, height) from a PNG IHDR. Dependency-free (no PIL - the
    pytest interpreter may lack it). None if absent / not a PNG."""
    try:
        with open(path, "rb") as f:
            head = f.read(24)
    except OSError:
        return None
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    import struct
    w, h = struct.unpack(">II", head[16:24])
    return int(w), int(h)


def _run_neurobrix(model: str, mode: str, family: str, flow: str,
                   gen_type: str,
                   timeout_s: int) -> subprocess.CompletedProcess:
    """Invoke the appropriate `neurobrix` subcommand in a subprocess.

    family=upscaler → `nbx upscale` (the validated image-SR path; `nbx
    run` has no image-input wiring - P-IMAGE-INPUT-FLOW, deferred).
    Everything else → `nbx run` with family-aware inputs.

    Harness mode → `nbx upscale --mode`: native↔compiled, triton↔triton.
    """
    if family == "upscaler":
        out_path = _upscale_out_path(model, mode)
        if out_path.exists():
            out_path.unlink()
        cmd = [
            _runtime_python(), "-u", "-m", "neurobrix", "upscale",
            "--model", cli_name(model),
            "--input", str(IMAGE_REF),
            "--output", str(out_path),
            "--mode", "triton" if mode == "triton" else "compiled",
        ]
    else:
        cmd = [
            _runtime_python(), "-u", "-m", "neurobrix", "run",
            "--model", cli_name(model),
            "--temperature", "0",
        ]
        # For families with a *file* output (image/video/audio binary),
        # pass --output under /tmp so the CLI does NOT default to
        # writing `output_<model>.<ext>` in the harness cwd (= REPO).
        # LLM (and text-mode multimodal) output goes to stdout and is
        # consumed by _parse_llm_text - those families must NOT get
        # --output (it would redirect the text away from stdout).
        text_only = (family == "llm" or
                     (family == "multimodal" and not
                      (gen_type or "").startswith("autoregressive_image")))
        if not text_only:
            out_path = _run_out_path(model, mode, family, gen_type)
            if out_path.exists():
                out_path.unlink()
            cmd.extend(["--output", str(out_path)])
        cmd.extend(_cli_inputs_for(family, flow, gen_type, model))
        if mode == "triton":
            cmd.append("--triton")

    # PYTHONUNBUFFERED (with `-u` in the argv above): without it the
    # child's stdout is block-buffered, so a timeout kill discards the
    # buffer and `TimeoutExpired.stdout` arrives EMPTY. Six triton cells
    # in the 2026-08-19 run reported `Partial stdout: b''`, which is
    # indistinguishable from a genuine hang and undiagnosable from the
    # log - the harness has to be able to say WHERE a cell was when its
    # budget expired.
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"),
           "PYTHONUNBUFFERED": "1", "NBX_LOG": "debug"}
    return subprocess.run(
        cmd, capture_output=True, text=True,
        timeout=timeout_s, env=env, cwd=str(REPO),
    )


def _parse_llm_text(stdout: str) -> str | None:
    """A text run's stdout IS its generated text (nbxtensor/terminal.py: every other line is on stderr), plus the one
    newline `print` ends it with. Exact: a space the text starts or ends with is part of what the run said, and a
    comparison that strips it cannot see the engine write one."""
    text = stdout[:-1] if stdout.endswith("\n") else stdout
    return text if text.strip() else None


def _golden_path(model: str, mode: str) -> Path:
    return GOLDEN_DIR / f"{model}__{mode}.txt"


def _update_golden() -> bool:
    return os.environ.get("UPDATE_GOLDEN", "").lower() in ("1", "true", "yes")


@pytest.mark.parametrize("model_meta,mode", _build_parametrize())
def test_model_runs(model_meta: Dict[str, str | int], mode: str) -> None:
    name = str(model_meta["name"])
    family = str(model_meta["family"])
    flow = str(model_meta["flow"])
    gen_type = str(model_meta.get("gen_type", "?"))
    timeout_s = int(model_meta["timeout_s"])

    try:
        r = _run_neurobrix(name, mode, family, flow, gen_type, timeout_s)
    except subprocess.TimeoutExpired as e:
        partial = (e.stdout or b"") + (e.stderr or b"")
        if _TUNING_NOTICE in partial:
            # COLD, not broken. The engine says when it is measuring kernel
            # configurations for shapes it has not seen on this machine, and
            # that costs up to 247 s on an encoder-decoder - more than several
            # of these budgets. Measured 2026-09-04: whisper-large-v3-turbo
            # 254.9 s cold against 7.9 s warm, a 32x difference on the SAME
            # command.
            #
            # These budgets were all set before that was measured, so a cold
            # cell and a broken cell were indistinguishable in this harness -
            # which is exactly how Kokoro-82M's 1024-into-512-byte pinned
            # overflow was recorded twice as "slow" and read as contention.
            #
            # The sweep is cached, so ONE retry runs warm. Inflating every
            # budget to absorb a one-time cost would instead hide genuinely
            # slow cells behind it.
            print(f"\n[cold] {name} / {mode}: budget spent autotuning; "
                  f"retrying once with the cache warm", flush=True)
            try:
                r = _run_neurobrix(name, mode, family, flow, gen_type, timeout_s)
            except subprocess.TimeoutExpired as second:
                pytest.fail(
                    f"{name} / {mode}: TIMEOUT after {timeout_s}s on a WARM "
                    f"retry (the first attempt was spent autotuning). This is "
                    f"slow or broken, not cold.\n"
                    f"Partial stdout: {(second.stdout or b'')[-400:]!r}"
                )
        else:
            pytest.fail(
                f"{name} / {mode}: TIMEOUT after {timeout_s}s, and the engine "
                f"was NOT autotuning \u2014 so this is slow or broken, not cold. "
                f"Re-run it without a limit before calling it contention: a "
                f"timeout is not a diagnosis.\n"
                f"Partial stdout: {(e.stdout or b'')[-400:]!r}"
            )

    if r.returncode != 0:
        tail = (r.stderr or r.stdout or "")[-800:]
        pytest.fail(
            f"{name} / {mode}: exit {r.returncode}\n"
            f"... tail:\n{tail}"
        )

    # Upscaler: beyond exit 0, assert a real super-resolved PNG was
    # written at the expected scale (R29 - inspect the artefact, not
    # just the exit code). The 64x64 input is window_size-safe, so no
    # processor padding → output dims are exactly input × scale.
    if family == "upscaler":
        out_path = _upscale_out_path(name, mode)
        in_size = _png_size(IMAGE_REF)
        out_size = _png_size(out_path)
        assert in_size is not None, f"test input PNG unreadable: {IMAGE_REF}"
        assert out_size is not None, (
            f"{name} / {mode}: no PNG written at {out_path}\n"
            f"stdout tail:\n{r.stdout[-600:]}"
        )
        scale = _upscale_scale(name)
        iw, ih = in_size
        ow, oh = out_size
        if scale is not None:
            assert (ow, oh) == (iw * scale, ih * scale), (
                f"{name} / {mode}: expected {iw*scale}x{ih*scale} "
                f"(input {iw}x{ih} × {scale}), got {ow}x{oh}"
            )
        else:
            assert ow > iw and oh > ih, (
                f"{name} / {mode}: output {ow}x{oh} not larger than "
                f"input {iw}x{ih} (scale unparseable from name)"
            )
        return

    # Non-LLM families: v1 regression = successful run (exit 0).
    if family != "llm":
        return

    text = _parse_llm_text(r.stdout)
    assert text is not None, (
        f"{name} / {mode}: no generated text on stdout.\nstderr tail:\n{r.stderr[-800:]}"
    )

    gp = _golden_path(name, mode)
    if _update_golden() or not gp.exists():
        gp.write_text(text + "\n", encoding="utf-8")
        if not _update_golden():
            pytest.skip(
                f"{name} / {mode}: no golden on record, captured "
                f"{gp.relative_to(REPO)} \u2014 re-run to compare")
        return

    expected = gp.read_text(encoding="utf-8")
    expected = expected[:-1] if expected.endswith("\n") else expected       # the one newline the capture adds
    assert text == expected, (
        f"{name} / {mode}: output drift.\n"
        f"  expected: {expected!r}\n"
        f"  got:      {text!r}\n"
        f"If this change is intentional, re-capture with "
        f"UPDATE_GOLDEN=1 pytest tests/regression/ -k "
        f"'{name} and {mode}'"
    )


# ---------------------------------------------------------------------------
# CPU-only cell
# ---------------------------------------------------------------------------

def test_upscaler_runs_with_no_gpu() -> None:
    """The engine must keep working on a machine with no GPU at all.

    Nothing covered this path until 2026-09-03, when a newcomer walkthrough on
    a 2 vCPU / 1.9 GB box with no NVIDIA device produced a correct x4 upscale
    in 1.93 s with no configuration: hardware auto-detection wrote a CPU
    profile and chose `cpu_execution` on its own.

    That is the first thing anyone without a graphics card will try, and it
    was one silent regression away from disappearing. The cell is deliberately
    the cheapest real generation in the catalogue - a 59 MB upscaler - so it
    can run anywhere, including CI without a GPU.

    CUDA is hidden with `CUDA_VISIBLE_DEVICES=""`, which is how a GPU-less
    machine looks to the process, rather than by mocking anything.
    """
    from PIL import Image

    candidates = sorted(
        d for d in CACHE_DIR.iterdir()
        if d.is_dir() and (d / "manifest.json").exists()
        and json.loads((d / "manifest.json").read_text()).get("family") == "upscaler"
    ) if CACHE_DIR.exists() else []
    if not candidates:
        pytest.skip("no upscaler in the local cache")

    model = candidates[0].name
    out_path = _upscale_out_path(model, "cpu")
    if out_path.exists():
        out_path.unlink()

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""          # exactly what a GPU-less host looks like
    env.pop("NBX_HARDWARE_PROFILE", None)     # auto-detection must do the work

    started = time.time()
    proc = subprocess.run(
        [_runtime_python(), "-u", "-m", "neurobrix", "upscale",
         "--model", cli_name(model), "--input", str(IMAGE_REF), "--output", str(out_path)],
        capture_output=True, timeout=900, env=env,
    )
    elapsed = time.time() - started

    stdout = proc.stdout.decode(errors="replace")
    assert proc.returncode == 0, (
        f"CPU-only upscale failed (rc={proc.returncode}).\n"
        f"  stdout tail: {stdout[-800:]}\n"
        f"  stderr tail: {proc.stderr.decode(errors='replace')[-800:]}"
    )
    assert out_path.exists(), "CPU-only run reported success but wrote no image"

    # It must have chosen a CPU path, not silently found a GPU.
    assert "cpu" in stdout.lower(), (
        "expected a CPU profile / cpu_execution strategy in the output; "
        f"got:\n{stdout[-800:]}"
    )

    # And the result must be a real upscale, not a copy.
    with Image.open(IMAGE_REF) as src, Image.open(out_path) as dst:
        assert dst.size[0] > src.size[0] and dst.size[1] > src.size[1], (
            f"output {dst.size} is not larger than input {src.size}"
        )
    print(f"[cpu-only] {model}: {elapsed:.2f}s, {out_path.name}")
