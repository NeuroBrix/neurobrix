"""The speech-token TTS flow hands its waveform to the output dispatch and writes no file of its own.

Both branches' `tts_llm` flows used to save a second, peak-normalised copy of every waveform as
`output_chatterbox.wav` in the process's current directory, whatever `--output` asked: it overwrote any file of
that name and left copies in every directory a run started from. The waveform is bound as `global.output_audio`
and written once, where the request asked, by the output dispatch.
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"
FLOWS = [SRC / "pytorch" / "core" / "flow" / "tts_llm.py", SRC / "triton" / "flow" / "tts_llm.py"]


def _writes_in_cwd(tree: ast.AST):
    """Every call in the module that reaches the working directory or writes audio itself."""
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
        owner = getattr(f.value, "id", "") if isinstance(f, ast.Attribute) else ""
        if (owner, name) in {("Path", "cwd"), ("os", "getcwd"), ("sf", "write"), ("soundfile", "write"), ("wave", "open")}:
            found.append(f"{owner}.{name} at line {node.lineno}")
    return found


@pytest.mark.parametrize("flow", FLOWS, ids=["pytorch", "triton"])
def test_neither_branch_s_tts_flow_writes_audio_or_reads_the_working_directory(flow):
    source = flow.read_text(encoding="utf-8")
    assert "output_chatterbox" not in source
    assert _writes_in_cwd(ast.parse(source)) == []


def test_the_pytorch_vocoder_step_binds_the_waveform_and_leaves_the_working_directory_empty(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.flow.tts_llm import TTSLLMEngine

    wave = torch.linspace(-2.0, 2.0, 480)                      # beyond [-1, 1]: the old copy was peak-normalised
    seen = {}

    class _Vocoder:
        _dag = {"tensors": {"t0": {"input_name": "speech_tokens", "shape": [1, 3], "dtype": "int64"},
                            "t1": {"input_name": "speech_token_lens", "shape": [1], "dtype": "int64"}}}

        def run(self, inputs):
            seen.update(inputs)
            return {"audio": wave}

    flow = object.__new__(TTSLLMEngine)
    flow.ctx = SimpleNamespace(executors={"s3gen": _Vocoder()}, persistent_mode=True,
                               variable_resolver=SimpleNamespace(resolved={}))
    flow._ensure_weights_loaded = lambda name: None
    flow._default_conditioning_cache = None                     # a build with no default voice
    monkeypatch.chdir(tmp_path)

    flow._run_tts_vocoder({"component": "s3gen"}, [5, 6, 7], torch.tensor([[5, 6, 7]]), "cpu")

    assert list(tmp_path.iterdir()) == []
    assert flow.ctx.variable_resolver.resolved["global.output_audio"] is wave
    assert seen["speech_tokens"].tolist() == [[5, 6, 7]] and seen["speech_token_lens"].tolist() == [3]
