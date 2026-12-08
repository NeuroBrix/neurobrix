"""A faster-whisper snapshot without its tokenizer is refused by name, before any model is built.

faster-whisper reads `tokenizer.json` from the model directory; when the file is absent it calls
`tokenizers.Tokenizer.from_pretrained("openai/whisper-tiny...")`, which takes no local-only switch and fetches the
tokenizer into the Hugging Face hub cache (faster_whisper 1.2.1, transcribe.py `WhisperModel.__init__`). The two
drivers that load a vendor faster-whisper model — the speech bench's fwhisper arm and the vendor correctness cell —
resolve the snapshot in the snapshots root with local files only, require its tokenizer, and hand faster-whisper
the directory. Each driver runs here in a child interpreter against a stand-in `faster_whisper` package that records
what it was asked: no card, no network, no model, no hub cache.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]

STAND_IN_UTILS = '''
import json, os
def download_model(size_or_id, local_files_only=False, cache_dir=None, **kw):
    with open(os.environ["STAND_IN_LOG"], "a") as f:
        f.write(json.dumps({"download_model": size_or_id, "local_files_only": local_files_only,
                            "cache_dir": cache_dir}) + "\\n")
    return os.path.join(cache_dir, "models--org--whisper", "snapshots", "rev")
'''

STAND_IN_PACKAGE = '''
import json, os
class WhisperModel:
    def __init__(self, model_size_or_path, **kw):
        with open(os.environ["STAND_IN_LOG"], "a") as f:
            f.write(json.dumps({"WhisperModel": model_size_or_path}) + "\\n")
        raise SystemExit(0)      # what the driver does next needs a card; the construction is what is checked
'''


def _bench_stt_driver(root):
    from benchmarks.harness.bench_stt import _FW_SCRIPT
    return _FW_SCRIPT, ["org/whisper", "float16", "en", "clip.wav", str(root)]


def _vendor_cell_driver(root):
    sys.path.insert(0, str(REPO / "tools"))
    from vendor_correctness_cell import FWHISPER_DRIVER
    return FWHISPER_DRIVER, ["org/whisper", str(root), "clip.wav", "1"]


DRIVERS = pytest.mark.parametrize("driver", [_bench_stt_driver, _vendor_cell_driver], ids=["bench_stt", "vendor_cell"])


def _run(driver, tmp_path, with_tokenizer):
    stand_in = tmp_path / "stand_in" / "faster_whisper"
    stand_in.mkdir(parents=True)
    (stand_in / "__init__.py").write_text(STAND_IN_PACKAGE)
    (stand_in / "utils.py").write_text(STAND_IN_UTILS)
    root = tmp_path / "snapshots"
    snapshot = root / "models--org--whisper" / "snapshots" / "rev"
    snapshot.mkdir(parents=True)
    (snapshot / "model.bin").write_bytes(b"\0")
    if with_tokenizer:
        (snapshot / "tokenizer.json").write_text("{}")
    log = tmp_path / "asked.jsonl"
    script, argv = driver(root)
    p = subprocess.run([sys.executable, "-c", script, *argv], capture_output=True, text=True, timeout=120,
                       env={"PYTHONPATH": str(stand_in.parent), "STAND_IN_LOG": str(log), "HF_HUB_OFFLINE": "1"})
    asked = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return p, asked, snapshot


@DRIVERS
def test_a_snapshot_without_its_tokenizer_is_refused_before_any_model_is_built(driver, tmp_path):
    p, asked, snapshot = _run(driver, tmp_path, with_tokenizer=False)
    assert p.returncode != 0
    assert "tokenizer.json" in p.stderr and str(snapshot) in p.stderr
    assert not any("WhisperModel" in a for a in asked), asked
    assert all(a["local_files_only"] for a in asked if "download_model" in a), asked


@DRIVERS
def test_a_complete_snapshot_is_read_in_place(driver, tmp_path):
    p, asked, snapshot = _run(driver, tmp_path, with_tokenizer=True)
    assert p.returncode == 0, p.stderr
    assert asked[0] == {"download_model": "org/whisper", "local_files_only": True,
                        "cache_dir": str(tmp_path / "snapshots")}
    assert asked[-1] == {"WhisperModel": str(snapshot)}
