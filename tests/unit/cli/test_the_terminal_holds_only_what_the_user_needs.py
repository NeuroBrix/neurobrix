"""A command's default terminal holds what its user needs, and nothing else.

The terminal-noise inventory of 0.6.2 (2026-11-08, every line of every command classed useful / developer / debris
with its emitter): a successful `run` printed 2-3 useful lines out of 45-50, an `import` 2 out of 36-38, `hub` and
`list` framed their table in banners and separators, `--explain-plan --json` printed its one record over 120 lines,
and Triton warned about our own kernel. The rule since: stdout carries the result (the text, the transcript, the
`SAVED:` path, the table, the JSON record on ONE line); stderr at most a few status lines (the engine, the time, a
first launch measuring the machine, a warning, an error and its remedy); every developer line is under `-v` /
`NBX_LOG=debug` (nbxtensor/terminal.py), every debris line removed at its source.

Each test launches the command through the entry point as the user types it, counts the lines on each stream and
fails if a developer or debris line of the inventory reappears. Card-bound tests (a model run, serve) run on the one
card the process sees and skip without one; they read the installed models where the user's run would.

What these tests would do if the code were wrong: a banner, a separator, an echo of the request, a `[n/4]` phase, a
plan line, a `[Timings]` / `[Peak]` / `[Replay]` / `[autotune]` line, a traceback after a stated error, the JSON on
several lines, a dev command in `--help`, Triton's non-boolean `tl.where` warning on the first compile of
`masked_fill` - each is a pattern below, and each fails its test (seen red on main caafe74c8, 2026-11-08)."""
from __future__ import annotations

import http.server
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
PY = sys.executable
ASSET_WAV = REPO / "tests" / "assets" / "test_speech_ref.wav"

#: Developer (D) and debris (X) lines of the inventory, by their text: none may reach a default terminal.
NOISE = [
    r"^=+$", r"^-{5,}$", r"^─{5,}$",                                  # separators
    r"NeuroBrix (Run|Import|Models|Hub|Remove)\b", r"IMPORT COMPLETE",  # banners
    r"^(Model|Hardware|Prompt|Audio|Registry|Search|Cache): ",         # echo of the request, registry URL
    r"^\s*\[\d/4\]", r"^Container: built", r"Components: \[",          # run / import phases
    r"\[Auto-detect\]", r"^\s*Profile: ", r"^\s*Strategy: ", r"^\s*Why: ", r"^\s*Devices: ", r"^\s*Host: ",
    r"^\s*\S+ → \S+$", r"CLI inputs:", r"Total inputs:", r"\[Execute\]", r"^\s*Engine: [A-Z]",
    r"\[(Triton|Compiled)\] '", r"\[Triton\] \d+ constant", r"no calibration record", r"precision contract from",
    r"\[Replay\]", r"\[StepSlab\]", r"\[autotune\] certified directory", r"\[Timings\]", r"\[Peak\]",
    r"\[RuntimeGrowth\]", r"\[Output\]", r"\[Success\]", r"declined \u2014", r"\[Allocator\]", r"global\.seed",
    r"\[Audio", r"\[model\.(encoder|decoder)\]", r"\[plan\] --explain-plan", r"memory budget \u2014",
    r"Traceback \(most recent call last\)", r"non-boolean condition", r"unified memory \u2014 planning against",
    r"^\s*(Category|Description|Size|Disk|Vendor|Saved|Extracted|Store): ", r"LICENSE NOTICE",
    r"License accepted via", r"Remove with:", r"Store usage:", r"^Compute environment$",
    r"^(Python|Version|Platform|Scripts dir|neurobrix found): ", r"GPU drivers: +NVIDIA", r"^\s*(PyTorch|built for|NVIDIA driver): ",
    r"\[Serve\] (Starting|Model:|Hardware:|Mode:|Idle timeout|Loading model|Log:)", r"\[Chat\] Disconnected",
    r"\[Stop\] Sending",
]


def _env(**extra) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("NBX_LOG", "NBX_DEBUG")}
    env.update(PYTHONNOUSERSITE="1",
               PYTHONPATH=str(REPO / "src"),
               PATH=os.pathsep.join([str(Path(PY).parent), env.get("PATH", "")]))
    env.update(extra)
    return env


def _neurobrix(*argv, env=None, timeout=900, stdin=None):
    p = subprocess.run([PY, "-m", "neurobrix", *argv], capture_output=True, text=True, env=env or _env(),
                       timeout=timeout, input=stdin, cwd=str(REPO))
    return p, p.stdout.splitlines(), p.stderr.splitlines()


def _no_noise(lines, where):
    found = [(pat, l) for l in lines for pat in NOISE if re.search(pat, l)]
    assert not found, f"{where}: developer or debris lines on the default terminal: {found[:6]}"


def _home(tmp_path) -> Path:
    home = tmp_path / "home"
    (home / "cache").mkdir(parents=True)
    (home / "store").mkdir()
    return home


def _fake_model(home: Path, name: str, family: str = "llm", license_id: str = "apache-2.0") -> None:
    d = home / "cache" / name
    (d / "components").mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"model_name": name, "family": family, "license": license_id}))
    (d / "topology.json").write_text(json.dumps({"components": {}}))


class _Registry(http.server.BaseHTTPRequestHandler):
    """The hub's model list, served locally: the table is the command's, the network is not under test."""
    MODELS = [{"slug": f"org{i}/model-with-a-rather-long-name-{i}", "name": f"model-with-a-rather-long-name-{i}",
               "category": "LLM", "fileSize": 2_100_000_000, "license": "apache-2.0", "downloadCount": i}
              for i in range(3)]

    def do_GET(self):  # noqa: N802
        body = json.dumps({"models": self.MODELS, "total": len(self.MODELS)}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def registry():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Registry)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


# ── cardless commands ─────────────────────────────────────────────────────────────────────────────────────────────

def test_importing_the_packages_prints_nothing():
    p = subprocess.run([PY, "-c", "import nbxtensor, neurobrix, neurobrix.cli"], capture_output=True, text=True,
                       env=_env(CUDA_VISIBLE_DEVICES=""), timeout=300)
    assert p.returncode == 0, p.stderr
    assert (p.stdout, p.stderr) == ("", "")


def test_help_lists_the_user_commands_only():
    p, out, err = _neurobrix("--help", env=_env(CUDA_VISIBLE_DEVICES=""))
    assert p.returncode == 0 and not err
    text = "\n".join(out)
    for dev in ("calibrate", "autotune", "drift", "coverage"):
        assert not re.search(rf"\b{dev}\b", text), f"--help lists the developer command {dev}"
    assert "c4140-v100x4-nvlink" not in text and "Flex.1-alpha/model.nbx" not in text
    assert "NBX_LOG=debug" in text and "-v, --verbose" in text
    assert len(out) <= 43, len(out)                    # one line per user command: 43 with `config` and `plan`
    _, out_v, _ = _neurobrix("--help", "-v", env=_env(CUDA_VISIBLE_DEVICES=""))
    assert all(re.search(rf"\b{dev}\b", "\n".join(out_v)) for dev in ("calibrate", "autotune", "drift", "coverage"))


def test_hub_is_the_table_and_one_summary_line(registry, tmp_path):
    p, out, err = _neurobrix("hub", "--registry", registry, env=_env(NEUROBRIX_HOME=str(_home(tmp_path)),
                                                                     CUDA_VISIBLE_DEVICES=""))
    assert p.returncode == 0 and not err, err
    _no_noise(out, "hub")
    assert len(out) == 1 + len(_Registry.MODELS) + 1, out          # header, rows, summary
    header, *rows, summary = out
    assert header.split() == ["MODEL", "CATEGORY", "SIZE", "LICENSE", "DL"]   # the empty STATUS column is dropped
    col = header.index("CATEGORY")
    assert all(r[col - 2:col] == "  " and r[col] != " " for r in rows), rows  # columns sized to the longest name
    assert summary.startswith(f"{len(_Registry.MODELS)} model(s)")


def test_hub_verbose_names_the_registry(registry, tmp_path):
    p, out, err = _neurobrix("hub", "--registry", registry, "-v",
                             env=_env(NEUROBRIX_HOME=str(_home(tmp_path)), CUDA_VISIBLE_DEVICES=""))
    assert p.returncode == 0 and f"Registry: {registry}" in err


def test_import_of_an_installed_model_is_one_line(tmp_path):
    home = _home(tmp_path)
    _fake_model(home, "TinyLlama-1.1B-Chat-v1.0")
    p, out, err = _neurobrix("import", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "--accept-license",
                             "--registry", "http://127.0.0.1:9", env=_env(NEUROBRIX_HOME=str(home),
                                                                         CUDA_VISIBLE_DEVICES=""))
    assert p.returncode == 0, err
    # installed before 0.6.3 (no name record) and the registry unreachable: one line, nothing recorded
    assert out == ["TinyLlama-1.1B-Chat-v1.0 is already installed; its name is not recorded yet: the registry at "
                   "http://127.0.0.1:9 is not reachable (import it again once it is)."] and not err


def test_list_is_the_table_and_one_summary_line(tmp_path):
    home = _home(tmp_path)
    for n in ("a-model", "another-model-with-a-long-name"):
        _fake_model(home, n)
    (home / "store" / "a-model.nbx").write_bytes(b"x" * 10)
    p, out, err = _neurobrix("list", env=_env(NEUROBRIX_HOME=str(home), CUDA_VISIBLE_DEVICES="",
                                              NEUROBRIX_REGISTRY="http://127.0.0.1:9"))
    assert p.returncode == 0 and not err, err
    _no_noise(out, "list")
    # header, the two rows, each entry's one-line migration note (installed with no name record), the summary
    assert len(out) == 1 + 2 + 2 + 1, out
    assert all("installed before 0.6.3" in line for line in out[3:5]), out
    assert out[-1].startswith("2 model(s) · ") and "neurobrix clean --store" in out[-1]


def test_chat_and_stop_without_a_daemon_say_one_line(tmp_path):
    env = _env(NEUROBRIX_HOME=str(_home(tmp_path)), CUDA_VISIBLE_DEVICES="")
    p, out, err = _neurobrix("chat", env=env, stdin="")
    assert p.returncode == 1 and not out and len(err) == 1 and err[0].startswith("Error: no daemon"), (out, err)
    p, out, err = _neurobrix("stop", env=env)
    assert p.returncode == 0 and out == ["No daemon is running."] and not err


def test_a_level_that_is_no_level_is_refused_by_name(tmp_path):
    p, out, err = _neurobrix("list", env=_env(NEUROBRIX_HOME=str(_home(tmp_path)), NBX_LOG="loud",
                                              CUDA_VISIBLE_DEVICES=""))
    assert p.returncode == 2 and not out and err == [
        "Error: NBX_LOG='loud' is not a level: use one of debug, info, warning, error"]
