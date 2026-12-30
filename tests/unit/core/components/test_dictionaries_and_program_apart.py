"""Unit tests for `dictionaries.download` SSL certifi context, `misaki_process` short eSpeak data path,
and `ProgramApart` stderr diagnostics. Pure Python, zero Torch."""
from __future__ import annotations

import hashlib
import io
import os
import ssl
import sys
from importlib.metadata import distributions
from pathlib import Path

import certifi
import pytest

from neurobrix.core.components import dictionaries, misaki_process, program_apart as apart

needs_misaki = pytest.mark.skipif(
    "misaki-ng" not in {d.metadata["Name"] for d in distributions()},
    reason="misaki-ng is not installed here",
)


def test_dictionaries_download_passes_verified_certifi_ssl_context(tmp_path: Path, monkeypatch) -> None:
    payload = b"fake-unidic-archive-bytes"
    expected_sha = hashlib.sha256(payload).hexdigest()
    seen = {}
    real_create_default_context = ssl.create_default_context

    def spy_create_default_context(*args, **kwargs):
        seen["cafile"] = kwargs.get("cafile")
        return real_create_default_context(*args, **kwargs)

    def fake_urlopen(request, timeout=None, context=None):
        seen["url"] = request.full_url
        seen["timeout"] = timeout
        seen["context"] = context
        return io.BytesIO(payload)

    monkeypatch.setattr(dictionaries.ssl, "create_default_context", spy_create_default_context)
    monkeypatch.setattr(dictionaries.urllib.request, "urlopen", fake_urlopen)

    out_path = tmp_path / "unidic.zip"
    dictionaries.download("https://example.invalid/unidic.zip", out_path, expected_sha, None)

    assert out_path.read_bytes() == payload
    assert seen["url"] == "https://example.invalid/unidic.zip"
    assert seen["timeout"] == 120
    assert seen["cafile"] == certifi.where()
    assert isinstance(seen["context"], ssl.SSLContext)
    assert seen["context"].verify_mode == ssl.CERT_REQUIRED


def test_short_espeak_data_path_leaves_short_unchanged_and_shortens_long(tmp_path: Path, monkeypatch) -> None:
    short_dir = tmp_path / "espeak-ng-data"
    short_dir.mkdir()
    assert misaki_process._short_espeak_data_path(str(short_dir)) == str(short_dir)

    deep = tmp_path / ("a" * 50) / ("b" * 50) / ("c" * 50) / ("d" * 40) / "espeak-ng-data"
    deep.mkdir(parents=True)
    assert len(str(deep)) >= 180

    # Case 1: normal short tempdir -> symlink under tempdir
    short_tmp = tmp_path / "t"
    short_tmp.mkdir()
    monkeypatch.setattr(misaki_process.tempfile, "tempdir", str(short_tmp))
    shortened = misaki_process._short_espeak_data_path(str(deep))
    assert len(shortened.encode("utf-8")) < misaki_process._ESPEAK_DATA_PATH_LIMIT
    assert Path(shortened).is_symlink()
    assert os.readlink(shortened) == str(deep)

    # Case 2: long tempdir (>= 120 bytes) -> symlink falls back to short /tmp dir
    long_tmp = tmp_path / ("w" * 50) / ("x" * 50) / ("y" * 50)
    long_tmp.mkdir(parents=True)
    monkeypatch.setattr(misaki_process.tempfile, "tempdir", str(long_tmp))
    shortened_fallback = misaki_process._short_espeak_data_path(str(deep))
    assert len(shortened_fallback.encode("utf-8")) < misaki_process._ESPEAK_DATA_PATH_LIMIT
    assert Path(shortened_fallback).is_symlink()
    assert os.readlink(shortened_fallback) == str(deep)


@needs_misaki
def test_espeak_long_data_path_over_180_chars_phonemizes_via_misaki_process(tmp_path: Path, monkeypatch) -> None:
    import espeakng_loader
    import misaki.espeak as misaki_espeak
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    real_data = espeakng_loader.get_data_path()
    deep_parent = tmp_path / ("p" * 50) / ("q" * 50) / ("r" * 50) / ("s" * 40)
    deep_parent.mkdir(parents=True)
    long_data = deep_parent / "espeak-ng-data"
    os.symlink(real_data, long_data)
    assert len(str(long_data)) >= 180

    prev_path = getattr(EspeakWrapper, "_ESPEAK_DATA_PATH", None)
    prev_env = os.environ.get("ESPEAK_DATA_PATH")
    try:
        EspeakWrapper.set_data_path(str(long_data))
        short = misaki_process._configure_espeak_data_path()
        assert short is not None and len(short.encode("utf-8")) < misaki_process._ESPEAK_DATA_PATH_LIMIT
        assert getattr(EspeakWrapper, "_ESPEAK_DATA_PATH", None) == short
        assert os.environ.get("ESPEAK_DATA_PATH") == short
        assert EspeakWrapper().version
        phonemes, _ = misaki_espeak.EspeakG2P(language="fr-fr")("Bonjour")
        assert isinstance(phonemes, str) and phonemes.strip()
    finally:
        EspeakWrapper.set_data_path(prev_path)
        if prev_env is None:
            os.environ.pop("ESPEAK_DATA_PATH", None)
        else:
            os.environ["ESPEAK_DATA_PATH"] = prev_env


def test_program_apart_includes_stderr_on_crash_and_cleans_up(tmp_path: Path, monkeypatch) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    monkeypatch.setattr(apart.tempfile, "tempdir", str(shared))

    script = tmp_path / "crash_child.py"
    script.write_text(
        "import sys\n"
        "sys.stderr.write(\"boom-from-child-stderr: missing library\\n\")\n"
        "sys.stderr.flush()\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    proc = apart.ProgramApart([sys.executable, str(script)], "crash-child", "reinstall it", patience=5.0)
    with pytest.raises(RuntimeError) as exc_info:
        proc.ask({"ping": 1})

    msg = str(exc_info.value)
    assert "ended (exit code 1)" in msg
    assert "boom-from-child-stderr: missing library" in msg
    assert list(shared.iterdir()) == []


def test_program_apart_includes_stderr_on_timeout(tmp_path: Path, monkeypatch) -> None:
    shared = tmp_path / "shared_timeout"
    shared.mkdir()
    monkeypatch.setattr(apart.tempfile, "tempdir", str(shared))
    monkeypatch.setattr(apart, "FAREWELL", 0.2)

    script = tmp_path / "hang_child.py"
    script.write_text(
        "import sys, time\n"
        "sys.stderr.write(\"stuck-before-answer\\n\")\n"
        "sys.stderr.flush()\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    proc = apart.ProgramApart([sys.executable, str(script)], "hang-child", "reinstall it", patience=0.4)
    with pytest.raises(RuntimeError) as exc_info:
        proc.answer()

    msg = str(exc_info.value)
    assert "did not answer" in msg
    assert "stuck-before-answer" in msg
    assert list(shared.iterdir()) == []


def test_program_apart_truncates_large_stderr_to_tail_and_decodes_bad_utf8(tmp_path: Path) -> None:
    script = tmp_path / "noisy_child.py"
    script.write_text(
        "import sys\n"
        "sys.stderr.buffer.write(b\"HEAD_MARKER\" + b\"A\" * 4000 + b\"\\xff\\xfeTAIL_MARKER\\n\")\n"
        "sys.stderr.buffer.flush()\n"
        "sys.exit(2)\n",
        encoding="utf-8",
    )
    proc = apart.ProgramApart([sys.executable, str(script)], "noisy-child", "reinstall it", patience=5.0)
    with pytest.raises(RuntimeError) as exc_info:
        proc.answer()

    msg = str(exc_info.value)
    assert "ended (exit code 2)" in msg
    assert "TAIL_MARKER" in msg
    assert "HEAD_MARKER" not in msg
