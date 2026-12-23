"""The derived census feeds an audio language model what its flow feeds it: the front end the container declares, the
fixed windows of a long recording, the declared ids around the sound. It called two functions the audio lot had
removed, and assumed a prefix of one id where the container named none.

`test_every_name_the_census_imports_exists` is the guard: a function moved out of the engine under this tool is red
here, not at a census."""
import ast
import importlib
import json
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from tests.unit.sound_facts import SOXR, loading

TOOL = Path(__file__).resolve().parents[3] / "tools" / "derived_census.py"
sys.path.insert(0, str(TOOL.parent))
import derived_census as D  # noqa: E402

FRONT = {"type": "whisper_mel", "sample_rate": 1600, "n_fft": 40, "hop_length": 16, "n_mels": 8, "chunk_length": 1,
         "n_samples": 1600, "sound_loading": loading(SOXR)}
TOPO = {"components": {"tower": {}, "lm": {}},
        "flow": {"type": "audio_llm", "generation": {"lm_component": "lm", "head_component": None},
                 "audio": {"input": {"variable": "global.input_features"},
                           "stages": [{"component": "tower", "execution": "forward"},
                                      {"component": "lm", "execution": "autoregressive"}]}},
        "connections": [{"from": "global.input_features", "to": "tower.input_features"}]}
PLAN = {"components": [{"name": "tower", "dtype": "float16"}, {"name": "lm", "dtype": "float16"}],
        "kv_cache": {"max_cache_len": 640, "dtype": "float16", "num_kv_heads": 2}}


def test_every_name_the_census_imports_exists():
    tree, modules, gone = ast.parse(TOOL.read_text()), {}, []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or not (node.module or "").startswith("neurobrix"):
            continue
        home = importlib.import_module(node.module)
        for a in node.names:
            if not hasattr(home, a.name):
                try:
                    importlib.import_module(f"{node.module}.{a.name}")
                except ImportError:
                    gone.append(f"{node.module}.{a.name}")
                    continue
            found = getattr(home, a.name)
            if type(found).__name__ == "module":
                modules[a.asname or a.name] = found
    held = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    for node in ast.walk(tree):                       # an alias the tool also binds to a value elsewhere is not judged
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in modules.keys() - held
                and not hasattr(modules[node.value.id], node.attr)):
            gone.append(f"{node.value.id}.{node.attr} (line {node.lineno})")
    assert modules and not gone


@pytest.fixture
def container(tmp_path, monkeypatch):
    root = tmp_path / "m"
    (root / "modules" / "processor").mkdir(parents=True)
    (root / "modules" / "processor" / "preprocessor_config.json").write_text(json.dumps(FRONT))
    (root / "components" / "tower").mkdir(parents=True)
    (root / "components" / "tower" / "graph.json").write_text(json.dumps({"tensors": {
        "input::input_features": {"input_name": "input_features", "is_input": True, "shape": [1, 8, 100],
                                  "dtype": "float32"}}, "input_tensor_ids": ["input::input_features"]}))
    monkeypatch.setattr(D, "CACHE", tmp_path)
    fed = []

    def run(model, comp, dtype, mode, feed, *_a):
        fed.append((comp, dtype, feed))
        return {}, {"out": [1, 5, 24]}
    monkeypatch.setattr(D, "run_at_inputs", run)

    def sound(seconds):
        path = tmp_path / f"{seconds}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(1600)
            w.writeframes((np.sin(np.arange(int(1600 * seconds)) / 9.0) * 9000).astype("<i2").tobytes())
        return path
    return sound, fed


@pytest.mark.parametrize("seconds,windows", [(0.5, 1), (1.0, 1), (2.5, 3)])
def test_the_prompt_is_the_ids_and_every_window_s_vectors(container, seconds, windows):
    sound, fed = container
    defaults = {"stt_prefix_ids": [1, 3, 25], "stt_suffix_ids": [4, 7]}
    tower, prefill, decode = D._audio_llm_sites("m", TOPO, defaults, PLAN, sound(seconds))
    assert fed == [("tower", "float16", {"input_features": [1, 8, 100]})]
    assert tower[3](1) == [("tower", {"input_features": [1, 8, 100]})]
    prompt = 3 + 5 * windows + 2
    assert decode[1:3] == (prompt + 1, 640) and prefill[1:3] == (1, 639)
    assert prefill[3](9)[0][1]["inputs_embeds"] == [1, 9, 24]


def test_ids_the_container_does_not_name_are_refused(container):
    with pytest.raises(ContractRefusal, match="stt_prefix_ids"):
        D._audio_llm_sites("m", TOPO, {}, PLAN, container[0](0.5))


@pytest.mark.parametrize("declared,asked,times,bound", [
    ({"max_tokens": 40}, None, None, 40), ({"max_tokens": 40}, 7, None, 7), ({"max_tokens": None}, 7, None, 7),
    ({"max_tokens": None}, None, None, 90), ({"max_tokens": None}, None, 2, 20)])
def test_a_generation_with_no_number_is_bounded_by_its_window(declared, asked, times, bound, monkeypatch):
    monkeypatch.delenv("NBX_DECODE_BOUND", raising=False)
    assert D.generation_bound({**declared, "lm_config": {"max_position_embeddings": 100}}, asked, 10, times) == bound
