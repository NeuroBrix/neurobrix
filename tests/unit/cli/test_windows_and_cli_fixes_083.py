"""Unit tests for Engine 0.8.3 CLI, Windows (BUG-WIN-1..7), /v1/plan, and capabilities fixes."""
from __future__ import annotations

import io
import json
import os
import ssl
import struct
import sys
import urllib.request
import zipfile
from pathlib import Path
from types import SimpleNamespace


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _write_minimal_safetensors(path: Path, tensor_names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {}
    offset = 0
    for name in tensor_names:
        header[name] = {"dtype": "I16", "shape": [2], "data_offsets": [offset, offset + 4]}
        offset += 4
    header_bytes = json.dumps(header).encode("utf-8")
    payload = struct.pack("<Q", len(header_bytes)) + header_bytes + (b"\x00" * offset)
    path.write_bytes(payload)


# ---------------------------------------------------------------------------
# 1. SSL certifi in win_vc_runtime.py and update_check.py
# ---------------------------------------------------------------------------

def test_win_vc_runtime_download_passes_certifi_ssl_context(tmp_path, monkeypatch):
    import certifi
    from neurobrix.core.runtime import win_vc_runtime

    seen = {}
    sentinel_ctx = object()

    def fake_create_default_context(*, cafile=None, **kw):
        seen["cafile"] = cafile
        return sentinel_ctx

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.close()

    def fake_urlopen(req, *, timeout=None, context=None):
        seen["timeout"] = timeout
        seen["context"] = context
        return _FakeResp(b"installer-bytes")

    monkeypatch.setattr(ssl, "create_default_context", fake_create_default_context)
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    dest = tmp_path / "VC_redist.exe"
    win_vc_runtime._download_official_installer("https://aka.ms/vs/17/release/vc_redist.x64.exe", dest)

    assert seen["cafile"] == certifi.where()
    assert seen["context"] is sentinel_ctx
    assert dest.read_bytes() == b"installer-bytes"


def test_update_check_fetch_index_passes_certifi_ssl_context(monkeypatch):
    import certifi
    from neurobrix.cli import update_check

    seen = {}
    sentinel_ctx = object()

    def fake_create_default_context(*, cafile=None, **kw):
        seen["cafile"] = cafile
        return sentinel_ctx

    class _FakeResp:
        def read(self):
            return b'{"info": {"version": "0.8.3"}}'

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return None

    def fake_urlopen(url, *, timeout=None, context=None):
        seen["url"] = url
        seen["timeout"] = timeout
        seen["context"] = context
        return _FakeResp()

    monkeypatch.setattr(ssl, "create_default_context", fake_create_default_context)
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    body = update_check.fetch_index("neurobrix", timeout=2.5)
    assert body["info"]["version"] == "0.8.3"
    assert seen["cafile"] == certifi.where()
    assert seen["context"] is sentinel_ctx
    assert seen["timeout"] == 2.5


# ---------------------------------------------------------------------------
# 2. BUG-WIN-5: no false ignored warning for --highlight-words/--citations/--hallucinations
# ---------------------------------------------------------------------------

def test_bug_win_5_store_true_flags_default_none_no_false_ignored(tmp_path):
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import _cli_documents_and_controls
    from neurobrix.core.runtime.request_options import model_of, settle

    parser = create_parser()
    args = parser.parse_args(["run", "--model", "acme/tiny", "--prompt", "hello"])
    assert args.highlight_words is None
    assert args.citations is None
    assert args.hallucinations is None
    assert _cli_documents_and_controls(args) == (None, None)

    manifest = {"family": "llm", "model_name": "acme/tiny", "components": {"model": {}}}
    topology = {
        "flow": {"type": "autoregressive_text", "lm_component": "model", "head_component": "lm_head"},
        "components": {"model": {}, "lm_head": {}},
    }
    model = model_of(tmp_path, manifest, topology, {"max_tokens": 64})

    settled_clean = settle(model, vars(args))
    assert settled_clean.unread == ()
    assert settled_clean.said is None

    # When actually passed on an LLM that does not read them, all 3 MUST still be flagged as ignored.
    args_explicit = parser.parse_args([
        "run", "--model", "acme/tiny", "--prompt", "hello",
        "--highlight-words", "--citations", "--hallucinations",
    ])
    assert args_explicit.highlight_words is True
    assert args_explicit.citations is True
    assert args_explicit.hallucinations is True
    settled_explicit = settle(model, vars(args_explicit))
    for opt in ("highlight_words", "citations", "hallucinations"):
        assert opt in settled_explicit.unread
    assert settled_explicit.said is not None


# ---------------------------------------------------------------------------
# 3. BUG-WIN-1: doctor.py when PyTorch absent and Triton unavailable
# ---------------------------------------------------------------------------

def test_bug_win_1_doctor_missing_torch_when_triton_unavailable(monkeypatch, capsys):
    from neurobrix.cli.commands import doctor

    monkeypatch.setattr(doctor, "_intel_mac_refusal", lambda: None)
    monkeypatch.setattr(doctor, "_triton_engine", lambda: (False, "not published on win32"))
    monkeypatch.setattr(doctor, "_report_gpu_drivers", lambda: None)
    monkeypatch.setattr(doctor, "_torch_present", lambda: False)

    problems = doctor.check_compute_environment()
    out = capsys.readouterr().out
    assert "optional; the Triton engine runs without it" not in out
    assert "not published on win32" in out
    assert "neurobrix setup --branch pytorch" in out
    assert len(problems) == 1
    assert "not published on win32" in problems[0]


def test_bug_win_1_doctor_missing_torch_when_triton_ready(monkeypatch, capsys):
    from neurobrix.cli.commands import doctor

    monkeypatch.setattr(doctor, "_intel_mac_refusal", lambda: None)
    monkeypatch.setattr(doctor, "_triton_engine", lambda: (True, "ready on cuda"))
    monkeypatch.setattr(doctor, "_report_gpu_drivers", lambda: None)
    monkeypatch.setattr(doctor, "_torch_present", lambda: False)

    problems = doctor.check_compute_environment()
    out = capsys.readouterr().out
    assert "optional; the Triton engine runs without it: --triton" in out
    assert problems == []


# ---------------------------------------------------------------------------
# 4. BUG-WIN-2 & BUG-WIN-3: detached serve --ready-file and UTF-8 / ASCII banner
# ---------------------------------------------------------------------------

def test_bug_win_2_detached_subprocess_forwards_ready_file_windows_and_macos(tmp_path, monkeypatch):
    import subprocess
    from neurobrix.serving import server

    caller_ready = tmp_path / "caller.ready"
    log_path = tmp_path / "daemon.log"
    default_ready = tmp_path / "default.ready"

    monkeypatch.setattr(server, "DAEMON_DIR", tmp_path)
    monkeypatch.setattr(server, "LOG_PATH", log_path)
    monkeypatch.setattr(server, "INSTANCE", SimpleNamespace(ready_path=default_ready))
    monkeypatch.setattr(server, "_announce", lambda rec: True)

    daemon = object.__new__(server.ServingDaemon)
    daemon._ready_file = str(caller_ready)
    daemon._settings = {"ready_poll_s": 0.01}
    daemon._foreground_command = lambda: [sys.executable, "-m", "neurobrix", "serve", "--model", "acme/tiny", "--foreground"]

    captured_cmds = []

    class _FakeProc:
        pid = 4321

        def poll(self):
            return None

        def wait(self):
            return 0

    # Windows branch: child receives --ready-file <caller_ready>, and wait_ready keeps caller_ready on disk
    def fake_popen_win(cmd, **kw):
        captured_cmds.append((list(cmd), kw))
        caller_ready.write_text(json.dumps({"state": "ready", "pid": 4321}) + "\n", encoding="utf-8")
        return _FakeProc()

    monkeypatch.setattr(server, "IS_WINDOWS", True)
    monkeypatch.setattr(subprocess, "Popen", fake_popen_win)
    daemon._daemonize_subprocess(exit_parent=False)

    win_cmd, win_kw = captured_cmds[-1]
    assert "--ready-file" in win_cmd
    assert win_cmd[win_cmd.index("--ready-file") + 1] == str(caller_ready)
    assert win_kw["env"]["PYTHONIOENCODING"] == "utf-8"
    assert caller_ready.exists(), "caller --ready-file must remain on disk after parent wait_ready"

    # Windows branch without caller --ready-file: INSTANCE.ready_path is unlinked after read
    daemon._ready_file = None

    def fake_popen_win_default(cmd, **kw):
        captured_cmds.append((list(cmd), kw))
        default_ready.write_text(json.dumps({"state": "ready", "pid": 4321}) + "\n", encoding="utf-8")
        return _FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen_win_default)
    daemon._daemonize_subprocess(exit_parent=False)
    assert not default_ready.exists(), "internal INSTANCE.ready_path must be unlinked after wait_ready"

    # macOS branch: child receives BOTH --ready-fd AND --ready-file <caller_ready>
    daemon._ready_file = str(caller_ready)
    monkeypatch.setattr(server, "IS_WINDOWS", False)

    def fake_popen_mac(cmd, **kw):
        captured_cmds.append((list(cmd), kw))
        fd = int(cmd[cmd.index("--ready-fd") + 1])
        os.write(fd, (json.dumps({"state": "ready", "pid": 4321}) + "\n").encode("utf-8"))
        return _FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen_mac)
    daemon._daemonize_subprocess(exit_parent=False)
    mac_cmd, _ = captured_cmds[-1]
    assert "--ready-fd" in mac_cmd
    assert "--ready-file" in mac_cmd
    assert mac_cmd[mac_cmd.index("--ready-file") + 1] == str(caller_ready)


def test_bug_win_3_serve_banner_has_no_middle_dot_and_log_is_utf8():
    serve_src = (Path(__file__).resolve().parents[3] / "src/neurobrix/cli/commands/serve.py").read_text(encoding="utf-8")
    for line in serve_src.splitlines():
        if "[Serve]" in line:
            assert "\u00b7" not in line, f"U+00B7 found in [Serve] line: {line}"
    server_src = (Path(__file__).resolve().parents[3] / "src/neurobrix/serving/server.py").read_text(encoding="utf-8")
    assert 'open(str(LOG_PATH), "w", encoding="utf-8")' in server_src


# ---------------------------------------------------------------------------
# 5. BUG-WIN-4 & /v1/plan: upscaler height/width & local short name on /v1/plan
# ---------------------------------------------------------------------------

def _make_synthetic_upscaler_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _write_json(root / "manifest.json", {
        "nbx_container_version": 2,
        "model_name": root.name,
        "family": "upscaler",
        "license": "MIT",
        "components": {"upscaler": {"category": "neural", "is_neural": True}},
    })
    _write_json(root / "topology.json", {
        "flow": {"type": "forward_pass", "component": "upscaler"},
        "components": {"upscaler": {"role": "upscaler"}},
        "connections": [],
    })
    _write_json(root / "runtime" / "defaults.json", {"scale": 2})
    _write_json(root / "modules" / "processor" / "preprocessor_config.json", {
        "type": "upscaler_image",
        "do_rescale": True,
        "rescale_factor": 1.0 / 255.0,
        "do_pad": False,
        "border_pad": 0,
        "exif_transpose": False,
        "patches": None,
    })
    _write_json(root / "components" / "upscaler" / "profile.json", {
        "name": "upscaler",
        "category": "neural",
        "dtype": "float16",
        "weight_bytes": 1024,
        "config": {},
    })
    _write_json(root / "components" / "upscaler" / "graph.json", {
        "format": "aten_dag",
        "input_tensor_ids": ["input::pixel_values"],
        "output_tensor_ids": ["output::0"],
        "symbols": {
            "s0": {"name": "batch", "source": "input::pixel_values::dim_0", "trace_value": 1},
            "s1": {"name": "height", "source": "input::pixel_values::dim_2", "trace_value": 64},
            "s2": {"name": "width", "source": "input::pixel_values::dim_3", "trace_value": 64},
        },
        "tensors": {
            "input::pixel_values": {"shape": ["s0", 3, "s1", "s2"], "dtype": "float16"},
            "output::0": {"shape": ["s0", 3, "s1", "s2"], "dtype": "float16"},
        },
        "operations": [],
    })
    return root


def test_bug_win_4_upscaler_plan_accepts_height_width_and_input_image(tmp_path, caplog):
    from PIL import Image
    from neurobrix.cli.commands.run import _UPSCALER_PLAN_EXPLICIT_HW, planned_size, settle_request
    from neurobrix.core.runtime.request_options import installed_model

    up_dir = _make_synthetic_upscaler_dir(tmp_path / "upscaler")
    defaults = json.loads((up_dir / "runtime" / "defaults.json").read_text(encoding="utf-8"))

    # 1. Explicit height/width without input_image is ignored by run/daemon planned_size,
    #    but resolves cleanly in dry-run neurobrix plan (_UPSCALER_PLAN_EXPLICIT_HW active)
    args_hw = SimpleNamespace(height=128, width=192, input_image=None, input_video=None)
    assert planned_size(args_hw, defaults, up_dir) == (None, None)
    tok = _UPSCALER_PLAN_EXPLICIT_HW.set(True)
    try:
        assert planned_size(args_hw, defaults, up_dir) == (128, 192)
    finally:
        _UPSCALER_PLAN_EXPLICIT_HW.reset(tok)

    # 2. --input-image resolves dimensions from the image file
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (80, 60)).save(img_path)
    args_img = SimpleNamespace(height=None, width=None, input_image=str(img_path), input_video=None)
    assert planned_size(args_img, defaults, up_dir) == (60, 80)

    # 3. In `run` mode (required=True), --height/--width on an upscaler are still flagged as ignored
    model = installed_model(up_dir, json.loads((up_dir / "manifest.json").read_text(encoding="utf-8")))
    args_run = SimpleNamespace(height=128, width=192, input_image=str(img_path), input=None)
    with caplog.at_level("INFO"):
        settle_request(args_run, model, required=True)
    assert args_run.height is None
    assert args_run.width is None


def test_http_v1_plan_accepts_local_installed_short_name(tmp_path, monkeypatch):
    from neurobrix import branch_door
    from neurobrix.nbx.names import record_name
    from neurobrix.serving.openai_api.door import HttpDoor
    from tests.unit.nbx.test_plan_inputs import _write_synthetic_llm_nbx
    from neurobrix.triton.prism.loader import load_profile
    from tests.unit.prism._pinned_machine import V100_16GB, pin_dedicated_card, pin_host, pin_no_calibration
    from tests.unit.serving.test_plan_route import _FakeDaemon, _http_call

    branch_door._CHOSEN[0] = None
    branch_door.choose("triton")
    pin_no_calibration(monkeypatch)
    pin_host(monkeypatch, 257530, 200000, "test")
    pin_dedicated_card(monkeypatch, 16151, 306, "test")
    hw = load_profile("v100-16g")

    cache_root = tmp_path / "cache"
    entry = cache_root / "tiny-local"
    nbx_path = tmp_path / "tiny-local.nbx"
    _write_synthetic_llm_nbx(nbx_path, weight_bytes=200_000, model_name="tiny-local")
    with zipfile.ZipFile(nbx_path, "r") as zf:
        zf.extractall(entry)
    record_name(entry, "acme/tiny-local")

    monkeypatch.setattr("neurobrix.cli.utils.get_cache_dir", lambda: cache_root)
    door = HttpDoor(_FakeDaemon("triton", hw_profile=hw), host="127.0.0.1", port=0)
    info = door.open()
    try:
        base = info["base_url"]
        st_short, body_short = _http_call(f"{base}/plan?target=tiny-local")
        assert st_short == 200, body_short
        assert body_short["source"] == "local_cache"

        st_full, body_full = _http_call(f"{base}/plan?target=acme/tiny-local")
        assert st_full == 200, body_full
        assert body_full["source"] == "local_cache"

        # Uninstalled bare name and traversal still rejected with 400
        for bad in ("not-installed-short", "../etc/passwd", "/etc/passwd"):
            st_bad, _ = _http_call(f"{base}/plan?target={urllib.request.quote(bad)}")
            assert st_bad == 400
    finally:
        door.close()


# ---------------------------------------------------------------------------
# 6. BUG-WIN-7, int4 < sm_80 capabilities, and MiniCPM-o 3 voices
# ---------------------------------------------------------------------------

def test_bug_win_7_info_excludes_internal_test_profiles_and_harmonizes_model_names(tmp_path, monkeypatch):
    from neurobrix.cli.commands import info, registry
    from neurobrix.nbx.names import record_name

    cache_root = tmp_path / "cache"
    store_root = tmp_path / "store"
    store_root.mkdir(parents=True)
    entry = cache_root / "Qwen_Qwen2.5-3B-Instruct"
    entry.mkdir(parents=True)
    _write_json(entry / "manifest.json", {
        "nbx_container_version": 2,
        "model_name": "Qwen/Qwen2.5-3B-Instruct",
        "family": "llm",
        "license": "Apache-2.0",
        "components": {"model": {}},
    })
    record_name(entry, "Qwen/Qwen2.5-3B-Instruct")

    monkeypatch.setattr(info, "get_cache_dir", lambda: cache_root)
    monkeypatch.setattr(info, "get_store_dir", lambda: store_root)
    monkeypatch.setattr(registry, "_cache_dir", lambda: cache_root)
    monkeypatch.setattr(registry, "_store_dir", lambda: store_root)
    monkeypatch.setattr(info, "_devices", lambda: [])

    info_rec = info.info_record(SimpleNamespace())
    list_rec = registry.list_record(SimpleNamespace())

    assert "test_profile" not in info_rec["hardware_profiles"]
    assert not any("-tight" in p for p in info_rec["hardware_profiles"])
    assert "v100-16g" in info_rec["hardware_profiles"]
    assert info_rec["models"][0]["name"] == list_rec["models"][0]["name"] == "Qwen/Qwen2.5-3B-Instruct"
    assert info_rec["models"][0]["entry"] == "Qwen_Qwen2.5-3B-Instruct"


def test_capabilities_weight_quant_int4_sm80_gate_pytorch_vs_triton(tmp_path):
    from neurobrix.core.runtime.capabilities import describe_container_capabilities

    root = tmp_path / "llm"
    _write_json(root / "manifest.json", {"family": "llm", "model_name": "acme/llm", "components": {"model": {}}})
    _write_json(root / "topology.json", {
        "flow": {"type": "autoregressive_text", "lm_component": "model", "head_component": "lm_head"},
        "components": {"model": {}, "lm_head": {}},
    })
    _write_json(root / "runtime" / "defaults.json", {"max_tokens": 64})

    v100_hw = SimpleNamespace(devices=[SimpleNamespace(brand="nvidia", compute_capability="7.0")])
    rtx3090_hw = SimpleNamespace(devices=[SimpleNamespace(brand="nvidia", compute_capability="8.6")])

    # V100 (sm_70) on PyTorch: int4 and int4_hadamard unavailable with explicit reason; Triton supports them
    caps_pt_v100 = describe_container_capabilities(root, execution_mode="compiled", hw_profile=v100_hw)
    wq = caps_pt_v100["serve_options"]["weight_quant"]
    assert wq["choices"] == ["none", "int8"]
    assert set(wq["unavailable"].keys()) == {"int4", "int4_hadamard"}
    assert "8.0" in wq["unavailable"]["int4"] and "7.0" in wq["unavailable"]["int4"]
    assert wq["branches"]["pytorch"]["choices"] == ["none", "int8"]
    assert wq["branches"]["triton"]["choices"] == ["none", "int8", "int4", "int4_hadamard"]
    assert wq["branches"]["triton"]["unavailable"] == {}

    # V100 (sm_70) on Triton: all 4 choices available at top level, while branches.pytorch still warns
    caps_tr_v100 = describe_container_capabilities(root, execution_mode="triton", hw_profile=v100_hw)
    wq_tr = caps_tr_v100["serve_options"]["weight_quant"]
    assert wq_tr["choices"] == ["none", "int8", "int4", "int4_hadamard"]
    assert wq_tr["unavailable"] == {}
    assert set(wq_tr["branches"]["pytorch"]["unavailable"].keys()) == {"int4", "int4_hadamard"}

    # RTX 3090 (sm_86) on PyTorch: all 4 choices supported
    caps_pt_3090 = describe_container_capabilities(root, execution_mode="compiled", hw_profile=rtx3090_hw)
    wq_3090 = caps_pt_3090["serve_options"]["weight_quant"]
    assert wq_3090["choices"] == ["none", "int8", "int4", "int4_hadamard"]
    assert wq_3090["unavailable"] == {}


def test_capabilities_exposes_minicpmo_three_voices_from_speech_constants(tmp_path):
    from neurobrix.core.runtime.capabilities import describe_container_capabilities

    root = tmp_path / "minicpmo"
    _write_json(root / "manifest.json", {
        "family": "multimodal",
        "model_name": "openbmb/MiniCPM-o-4_5",
        "components": {"llm": {}, "tts": {}},
    })
    _write_json(root / "topology.json", {
        "flow": {
            "type": "vlm",
            "speech": {"speaker_constants": "speakers"},
            "vlm": {"vision_component": "vision", "audio_component": "audio_enc", "lm_component": "llm", "head_component": "lm_head"},
        },
        "components": {"vision": {}, "llm": {}, "lm_head": {}, "tts": {}},
    })
    _write_json(root / "runtime" / "defaults.json", {"max_tokens": 128})
    _write_json(root / "modules" / "processor" / "preprocessor_config.json", {"video": None})
    _write_minimal_safetensors(
        root / "runtime" / "speech_constants.safetensors",
        ["speakers.female_en.sound", "speakers.male_en.sound", "speakers.female_zh.sound"],
    )

    caps = describe_container_capabilities(root)
    voices = caps["controls"]["voices"]
    assert voices["supported"] is True
    assert [v["id"] for v in voices["items"]] == ["female_en", "female_zh", "male_en"]
    assert caps["request_options"]["speaker"]["choices"] == ["female_en", "female_zh", "male_en"]
