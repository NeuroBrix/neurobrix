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


def test_the_pytorch_speech_step_binds_the_waveform_and_leaves_the_working_directory_empty(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import neurobrix.pytorch.core.flow.speech_cfm as speech_cfm
    from neurobrix.pytorch.core.flow.tts_llm import TTSLLMEngine

    wave = torch.linspace(-2.0, 2.0, 480)                      # beyond [-1, 1]: the old copy was peak-normalised
    seen = {}

    class _Leg:   # the speech leg's token2wav section binds its waveform for the output dispatch
        def __init__(self, engine):
            self.resolved = engine.ctx.variable_resolver.resolved

        def token2wav(self, codes, seed, device, dtype, span_ids):
            seen["codes"] = codes
            self.resolved["global.output_audio"] = wave

    monkeypatch.setattr(speech_cfm, "SpeechCFMLeg", _Leg)
    encoder = SimpleNamespace(_dag={"tensors": {"w": {"weight_name": "token_embed.weight", "shape": [8, 4]}}})
    flow = object.__new__(TTSLLMEngine)
    flow.ctx = SimpleNamespace(executors={"enc": encoder}, persistent_mode=True,
                               pkg=SimpleNamespace(defaults={}, topology={"flow": {"speech": {
                                   "components": {"flow_encoder": "enc"}}}}),
                               variable_resolver=SimpleNamespace(resolved={"global.seed": 0}))
    monkeypatch.chdir(tmp_path)

    flow._speak([5, 6, 7], [1], "cpu", torch.float32)

    assert list(tmp_path.iterdir()) == []
    assert flow.ctx.variable_resolver.resolved["global.output_audio"] is wave
    assert seen["codes"] == [5, 6, 7]
