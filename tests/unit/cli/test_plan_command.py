"""Red-first unit tests for `neurobrix plan <target> --json` and shared `run --explain-plan` brick."""
from __future__ import annotations

import ast
import contextlib
import io
import json
import pytest
import subprocess
import sys
import zipfile
from pathlib import Path

from neurobrix import branch_door
from neurobrix.cli import main
from neurobrix.cli.json_out import SCHEMAS
from neurobrix.nbx.plan_inputs import extract_plan_inputs
from tests.unit.child_env import child_env, pythonpath
from tests.unit.nbx.test_plan_inputs import _write_synthetic_llm_nbx


def _run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    rc = 0
    old_argv, old_out = sys.argv, sys.stdout
    sys.argv = ["neurobrix"] + argv
    try:
        with contextlib.redirect_stderr(err):
            sys.stdout = out
            try:
                r = main()
                rc = 0 if r is None else int(r)
            except SystemExit as e:
                rc = int(e.code or 0)
    finally:
        sys.argv, sys.stdout = old_argv, old_out
    return out.getvalue(), err.getvalue(), rc


def _plan_json(argv):
    out, err, rc = _run_cli(argv)
    assert rc == 0, f"exit {rc}; stderr={err}\nstdout={out}"
    rec = json.loads(out)
    assert rec["schema"] == f"neurobrix.plan/{SCHEMAS['plan']}"
    assert "engine" in rec
    return rec, err


def test_plan_local_nbx_both_branches_and_matches_explain_plan(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from tests.unit.prism._pinned_machine import V100_16GB, pin_dedicated_card, pin_host, pin_no_calibration, profile

    pin_no_calibration(monkeypatch)
    pin_host(monkeypatch, 257530, 200000, "test")
    pin_dedicated_card(monkeypatch, 16151, 306, "test")
    hw = profile(V100_16GB)
    monkeypatch.setattr("neurobrix.cli.commands.run._resolve_plan_hw_profile", lambda args, mode, cdir: hw)
    monkeypatch.setattr("neurobrix.cli.engine_choice.triton_backend_refusal", lambda: None)

    nbx_path = tmp_path / "Synthetic-Tiny-LLM.nbx"
    _write_synthetic_llm_nbx(nbx_path, weight_bytes=2_000_000_000, match_shard_bytes=False)

    for flag, expected_mode in [("--compiled", "compiled"), ("--triton", "triton")]:
        branch_door._CHOSEN[0] = None
        rec, _ = _plan_json(["plan", str(nbx_path), flag, "--json"])
        assert rec["model"] == "Synthetic-Tiny-LLM"
        assert rec["source"] == "local_nbx"
        assert rec["mode"] == expected_mode
        assert rec["download_size_bytes"] == nbx_path.stat().st_size
        assert rec["total_weights_bytes"] >= 2_000_016_384
        assert rec["memory_need_mb"] > 0
        assert rec["strategy"] == "single_gpu"
        assert rec["strategy_tier"] == "all_gpu"
        assert rec["needs_consent"] is False
        assert isinstance(rec["components"], list) and len(rec["components"]) == 2


def test_plan_never_refuses_huge_model_and_marks_slow_consent(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from tests.unit.prism._pinned_machine import V100_16GB, pin_dedicated_card, pin_host, pin_no_calibration, profile

    pin_no_calibration(monkeypatch)
    pin_host(monkeypatch, 257530, 200000, "test")
    pin_dedicated_card(monkeypatch, 16151, 306, "test")
    hw = profile(V100_16GB)
    monkeypatch.setattr("neurobrix.cli.commands.run._resolve_plan_hw_profile", lambda args, mode, cdir: hw)
    monkeypatch.setattr("neurobrix.cli.engine_choice.triton_backend_refusal", lambda: None)

    nbx_path = tmp_path / "Huge-LLM.nbx"
    _write_synthetic_llm_nbx(nbx_path, weight_bytes=40_000_000_000, model_name="Huge-LLM")

    branch_door._CHOSEN[0] = None
    rec, _ = _plan_json(["plan", str(nbx_path), "--compiled", "--json"])
    assert rec["strategy"] in ("zero3", "layer_streaming", "lazy_sequential", "cpu_execution", "cpu_streaming")
    assert rec["strategy_tier"] == "slow_consent"
    assert rec["needs_consent"] is True

    # the Triton engine computes on the card in every plan: forced, it names the PyTorch engine's CPU plan, as `run`
    branch_door._CHOSEN[0] = None
    out, err, rc = _run_cli(["plan", str(nbx_path), "--triton", "--json"])
    assert rc == 1, f"exit {rc}; stderr={err}\nstdout={out}"
    assert "The CPU plan runs under the PyTorch engine (`--compiled`)" in err


def test_plan_from_plan_inputs_file_and_hub_slug(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from tests.unit.prism._pinned_machine import V100_16GB, pin_dedicated_card, pin_host, pin_no_calibration, profile

    pin_no_calibration(monkeypatch)
    pin_host(monkeypatch, 257530, 200000, "test")
    pin_dedicated_card(monkeypatch, 16151, 306, "test")
    hw = profile(V100_16GB)
    monkeypatch.setattr("neurobrix.cli.commands.run._resolve_plan_hw_profile", lambda args, mode, cdir: hw)
    monkeypatch.setattr("neurobrix.cli.engine_choice.triton_backend_refusal", lambda: None)

    nbx_path = tmp_path / "Synthetic-Tiny-LLM.nbx"
    _write_synthetic_llm_nbx(nbx_path, weight_bytes=2_000_000_000)
    pi = extract_plan_inputs(nbx_path)
    pi_file = tmp_path / "plan_inputs.json"
    pi_file.write_text(json.dumps(pi))

    branch_door._CHOSEN[0] = None
    rec_file, _ = _plan_json(["plan", "--plan-inputs", str(pi_file), "--triton", "--json"])
    assert rec_file["source"] == "plan_inputs_file"
    assert rec_file["strategy"] == "single_gpu"

    import requests as _requests
    seen_urls = []
    payload_bytes = json.dumps({**pi, "fileSize": 2_123_456_789}).encode("utf-8")

    class _Resp:
        def __init__(self, raw, status=200):
            self._raw = raw
            self.status_code = status
            self.headers = {"Content-Length": str(len(raw))}

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=65536):
            yield self._raw

        def close(self):
            pass

    def fake_get(url, **kw):
        seen_urls.append(url)
        if url == "https://hub.example/api/models/acme/tiny/plan-inputs":
            return _Resp(payload_bytes)
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(_requests, "get", fake_get)
    branch_door._CHOSEN[0] = None
    rec_hub, _ = _plan_json(["plan", "acme/tiny", "--hub", "--registry", "https://hub.example", "--triton", "--json"])
    assert seen_urls == ["https://hub.example/api/models/acme/tiny/plan-inputs"]
    assert rec_hub["source"] == "hub"
    assert rec_hub["download_size_bytes"] == 2_123_456_789
    assert rec_hub["strategy"] == "single_gpu"


def test_b6_plan_reuses_run_gates_no_invented_defaults(tmp_path, monkeypatch):
    from tests.unit.prism._pinned_machine import V100_16GB, pin_dedicated_card, pin_host, pin_no_calibration, profile

    pin_no_calibration(monkeypatch)
    pin_host(monkeypatch, 257530, 200000, "test")
    pin_dedicated_card(monkeypatch, 16151, 306, "test")
    hw = profile(V100_16GB)
    monkeypatch.setattr("neurobrix.cli.commands.run._resolve_plan_hw_profile", lambda args, mode, cdir: hw)
    monkeypatch.setattr("neurobrix.cli.engine_choice.triton_backend_refusal", lambda: None)

    nbx_mm = tmp_path / "MM-Strict.nbx"
    _write_synthetic_llm_nbx(nbx_mm, weight_bytes=100_000, model_name="MM-Strict")
    pi_mm = extract_plan_inputs(nbx_mm)
    pi_mm["family"] = "multimodal"
    pi_mm["manifest"]["family"] = "multimodal"
    pi_mm["topology"]["flow"]["generation"]["type"] = "autoregressive_image"
    mm_file = tmp_path / "mm.json"
    mm_file.write_text(json.dumps(pi_mm))

    branch_door._CHOSEN[0] = None
    _, err, rc = _run_cli(["plan", "--plan-inputs", str(mm_file), "--triton", "--json"])
    assert rc == 1
    assert "--mode" in err

    branch_door._CHOSEN[0] = None
    _, err_mode, rc_mode = _run_cli(["plan", "--plan-inputs", str(mm_file), "--mode", "text", "--triton", "--json"])
    assert rc_mode == 1
    assert "autoregressive_image" in err_mode or "--mode image" in err_mode

    pi_up = extract_plan_inputs(nbx_mm)
    pi_up["family"] = "upscaler"
    pi_up["manifest"]["family"] = "upscaler"
    pi_up["runtime_defaults"] = {"dtype": "float32"}
    pi_up["topology"]["flow"] = {"type": "forward_pass", "order": ["model"]}
    up_file = tmp_path / "up.json"
    up_file.write_text(json.dumps(pi_up))
    branch_door._CHOSEN[0] = None
    out_up, err_up, rc_up = _run_cli(["plan", "--plan-inputs", str(up_file), "--triton", "--json"])
    # contract 2.8 (amendment 6): the batch is an engine setting, one item when the request states none; a container
    # without batch_size plans (one item), it is not refused; the dtype stays the container's to state
    assert rc_up == 0, err_up
    assert json.loads(out_up)["strategy"], out_up


def test_b6_run_explain_plan_and_plan_share_one_brick(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from neurobrix.cli.commands import run as run_cmd
    from tests.unit.prism._pinned_machine import V100_16GB, pin_dedicated_card, pin_host, pin_no_calibration, profile

    assert hasattr(run_cmd, "plan_container")
    pin_no_calibration(monkeypatch)
    pin_host(monkeypatch, 257530, 200000, "test")
    pin_dedicated_card(monkeypatch, 16151, 306, "test")
    hw = profile(V100_16GB)
    monkeypatch.setattr("neurobrix.cli.engine_choice.triton_backend_refusal", lambda: None)
    monkeypatch.setattr("neurobrix.triton.prism.loader.launch_profile", lambda hw_id, mode, container_dir=None: hw)
    monkeypatch.setattr("neurobrix.pytorch.prism.loader.launch_profile", lambda hw_id, mode, container_dir=None: hw)
    monkeypatch.setattr("neurobrix.cli.commands.run._resolve_plan_hw_profile", lambda args, mode, cdir: hw)

    nbx_path = tmp_path / "Synthetic-Tiny-LLM.nbx"
    _write_synthetic_llm_nbx(nbx_path, weight_bytes=500_000_000)
    full_dir = tmp_path / "cache" / "Synthetic-Tiny-LLM"
    full_dir.mkdir(parents=True)
    with zipfile.ZipFile(nbx_path) as zf:
        zf.extractall(full_dir)
    monkeypatch.setattr(run_cmd, "find_model", lambda m: full_dir)
    monkeypatch.setattr("neurobrix.cli.utils.resolve_model_arg", lambda m: m)

    branch_door._CHOSEN[0] = None
    out_run, err_run, rc_run = _run_cli(["run", "--model", "Synthetic-Tiny-LLM", "--prompt", "hi", "--explain-plan", "--triton", "--json"])
    assert rc_run == 0, err_run
    explain_rec = json.loads(out_run)

    branch_door._CHOSEN[0] = None
    plan_rec, _ = _plan_json(["plan", str(full_dir), "--prompt", "hi", "--triton", "--json"])
    assert plan_rec["plan_summary"]["strategy"] == explain_rec["strategy"]
    assert plan_rec["plan_summary"]["planned_memory_mb"] == explain_rec["planned_memory_mb"]


def test_m4_cli_setup_subparser_does_not_register_plan_or_upscale():
    init_path = Path(__file__).resolve().parents[3] / "src/neurobrix/cli/__init__.py"
    tree = ast.parse(init_path.read_text(encoding="utf-8"))
    setup_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_add_setup_subparser")
    called_names = {
        node.func.id
        for node in ast.walk(setup_fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "_add_plan_subparser" not in called_names
    assert "_add_upscale_subparser" not in called_names


def test_plan_triton_branch_imports_zero_torch(tmp_path):
    nbx_path = tmp_path / "Synthetic-Tiny-LLM.nbx"
    _write_synthetic_llm_nbx(nbx_path, weight_bytes=500_000_000)
    pi = extract_plan_inputs(nbx_path)
    pi_file = tmp_path / "plan_inputs.json"
    pi_file.write_text(json.dumps(pi))

    child = f"""
import sys
from nbxtensor.backend import cpu_backend
cpu_backend._is_cpu_only_profile = lambda: False
class RefuseTorch:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch.") or name == "neurobrix.pytorch" or name.startswith("neurobrix.pytorch."):
            raise ImportError("blocked: " + name)
sys.meta_path.insert(0, RefuseTorch())
from neurobrix.cli import main
sys.argv = ["neurobrix", "plan", {str(pi_file)!r}, "--triton", "--hardware", "cpu-only-x86", "--json"]
main()
"""
    r = subprocess.run(
        [sys.executable, "-c", child],
        env=child_env({"PATH": "/usr/bin:/bin", "PYTHONPATH": pythonpath(Path(__file__).resolve().parents[3] / "src"),
                       "CUDA_VISIBLE_DEVICES": ""}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, f"stderr={r.stderr}\nstdout={r.stdout}"
    rec = json.loads(r.stdout)
    assert rec["mode"] == "triton"
    assert rec["strategy"] in ("cpu_execution", "cpu_streaming")


def test_b2_component_flag_propagates_through_hub_and_plan_model_matching_run(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from neurobrix.cli.commands import run as run_cmd
    from tests.unit.prism._pinned_machine import V100_16GB, pin_dedicated_card, pin_host, pin_no_calibration, profile

    pin_no_calibration(monkeypatch)
    pin_host(monkeypatch, 257530, 200000, "test")
    pin_dedicated_card(monkeypatch, 16151, 306, "test")
    hw = profile(V100_16GB)
    monkeypatch.setattr("neurobrix.cli.engine_choice.triton_backend_refusal", lambda: None)
    monkeypatch.setattr("neurobrix.triton.prism.autodetect.get_or_create_default_profile", lambda: V100_16GB)
    monkeypatch.setattr("neurobrix.pytorch.prism.autodetect.get_or_create_default_profile", lambda: V100_16GB)
    monkeypatch.setattr("neurobrix.triton.prism.loader.launch_profile", lambda hw_id, mode, container_dir=None: hw)
    monkeypatch.setattr("neurobrix.pytorch.prism.loader.launch_profile", lambda hw_id, mode, container_dir=None: hw)

    nbx_flagged = tmp_path / "Flagged-LLM.nbx"
    _write_synthetic_llm_nbx(nbx_flagged, weight_bytes=500_000_000, model_name="Flagged-LLM")
    with zipfile.ZipFile(nbx_flagged, "r") as zin:
        items = {info.filename: zin.read(info.filename) for info in zin.infolist()}
    manifest = json.loads(items["manifest.json"])
    manifest["dtype"] = "float16"
    items["manifest.json"] = json.dumps(manifest).encode("utf-8")
    topo = json.loads(items["topology.json"])
    for comp_meta in topo["components"].values():
        comp_meta["dtype"] = "float16"
    topo["extracted_values"] = {"model": {"requires_fp32_compute": True}}
    items["topology.json"] = json.dumps(topo).encode("utf-8")
    for cname in ("model", "lm_head"):
        prof = json.loads(items[f"components/{cname}/profile.json"])
        prof["hints"]["dtype"] = "float16"
        items[f"components/{cname}/profile.json"] = json.dumps(prof).encode("utf-8")
        gr = json.loads(items[f"components/{cname}/graph.json"])
        gr["torch_dtype"] = "float16"
        for t in gr["tensors"].values():
            if t.get("dtype") == "bfloat16":
                t["dtype"] = "float16"
        items[f"components/{cname}/graph.json"] = json.dumps(gr).encode("utf-8")
        wi = json.loads(items[f"components/{cname}/weights_index.json"])
        wi["dtype"] = "float16"
        for t in wi["tensors"].values():
            t["dtype"] = "float16"
        items[f"components/{cname}/weights_index.json"] = json.dumps(wi).encode("utf-8")
        hdr_dict = {
            k: {"dtype": "F16", "shape": [t["size_bytes"] // 2], "data_offsets": [0, t["size_bytes"]]}
            for k, t in wi["tensors"].items()
        }
        # Re-pack safetensors headers with F16
        by_shard = {}
        for k, t in wi["tensors"].items():
            by_shard.setdefault(t["shard"], {})[k] = {"dtype": "F16", "shape": [t["size_bytes"] // 2], "data_offsets": [0, t["size_bytes"]]}
        for sname, s_hdr in by_shard.items():
            raw_hdr = json.dumps(s_hdr).encode("utf-8")
            import struct as _struct
            items[f"components/{cname}/weights/{sname}"] = _struct.pack("<Q", len(raw_hdr)) + raw_hdr
    with zipfile.ZipFile(nbx_flagged, "w") as zout:
        for k, v in items.items():
            zout.writestr(k, v)

    full_dir = tmp_path / "cache" / "Flagged-LLM"
    full_dir.mkdir(parents=True)
    with zipfile.ZipFile(nbx_flagged) as zf:
        zf.extractall(full_dir)
    monkeypatch.setattr(run_cmd, "find_model", lambda m: full_dir)
    monkeypatch.setattr("neurobrix.cli.utils.resolve_model_arg", lambda m: m)

    pi = extract_plan_inputs(nbx_flagged)
    import requests as _requests
    payload_bytes = json.dumps({**pi, "fileSize": 500_123_456}).encode("utf-8")

    class _Resp:
        def __init__(self, raw):
            self._raw = raw
            self.status_code = 200
            self.headers = {"Content-Length": str(len(raw))}

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=65536):
            yield self._raw

        def close(self):
            pass

    monkeypatch.setattr(_requests, "get", lambda url, **kw: _Resp(payload_bytes))

    from neurobrix.nbx import component_flags
    seen_in_plan = []
    orig_req_ic = run_cmd.request_input_config

    def _spy_ic(*a, **kw):
        seen_in_plan.append(component_flags.get("Flagged-LLM", "model", "requires_fp32_compute"))
        return orig_req_ic(*a, **kw)

    monkeypatch.setattr(run_cmd, "request_input_config", _spy_ic)

    for flag in ("--compiled", "--triton"):
        branch_door._CHOSEN[0] = None
        out_run, err_run, rc_run = _run_cli(["run", "--model", "Flagged-LLM", "--prompt", "hi", "--explain-plan", flag, "--json"])
        assert rc_run == 0, err_run
        explain_rec = json.loads(out_run)

        branch_door._CHOSEN[0] = None
        hub_rec, _ = _plan_json(["plan", "acme/flagged", "--hub", "--registry", "https://hub.example", flag, "--json"])
        assert seen_in_plan[-1] is True, "component_flags wiped by inner isolated_scope before plan_container runs"
        expected_summary = {k: v for k, v in explain_rec.items() if k not in ("schema", "engine", "model")}
        assert hub_rec["plan_summary"] == expected_summary

        branch_door._CHOSEN[0] = None
        nbx_rec, _ = _plan_json(["plan", str(nbx_flagged), flag, "--json"])
        assert seen_in_plan[-1] is True, "component_flags wiped during plan_model"
        assert nbx_rec["plan_summary"] == expected_summary
        assert any(c.get("dtype") == "float32" for c in hub_rec["components"]), hub_rec["components"]


def test_b1_m2_m3_dead_header_reader_single_profile_resolver_and_identical_block_parser_twins():
    from neurobrix.cli.commands import plan as plan_cmd
    from neurobrix.pytorch.prism.solver import PrismSolver as PySolver
    from neurobrix.triton.prism.solver import PrismSolver as TrSolver

    assert not hasattr(PySolver, "_read_safetensors_header")
    assert not hasattr(TrSolver, "_read_safetensors_header")
    assert not hasattr(plan_cmd, "_load_plan_profile")

    root = Path(__file__).resolve().parents[3] / "src" / "neurobrix"
    pt_src = (root / "pytorch" / "prism" / "block_parser.py").read_text(encoding="utf-8")
    tr_src = (root / "triton" / "prism" / "block_parser.py").read_text(encoding="utf-8")
    assert "nbxtensor" not in pt_src
    assert "core.dtype" not in pt_src
    assert "torch" not in tr_src
    pt_body = pt_src.split("def _read_safetensors_header(", 1)[1]
    tr_body = tr_src.split("def _read_safetensors_header(", 1)[1]
    assert pt_body == tr_body
