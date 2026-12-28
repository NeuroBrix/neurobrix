"""Tests for compact pre-download plan-inputs extraction, materialization, security caps, and Prism twin parity."""
from __future__ import annotations

import http.server
import inspect
import io
import json
import os
import struct
import subprocess
import sys
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix import branch_door
from neurobrix.nbx.container import NBXContainer
from neurobrix.nbx.plan_inputs import (
    MAX_GRAPH_MEMBER_BYTES,
    MAX_REMOTE_RANGE_READ_BYTES,
    PLAN_INPUTS_SCHEMA,
    RemoteZipReader,
    extract_plan_inputs,
    extract_plan_inputs_from_zip,
    fetch_hub_plan_inputs,
    materialize_plan_inputs,
)
from tests.unit.nbx._payload_plans import assert_the_same_plan


def _sym(sid, built):
    return {"type": "symbol", "id": sid, "trace": built}


def _write_synthetic_llm_nbx(
    nbx_path: Path,
    *,
    weight_bytes: int = 2_000_000_000,
    constant_data: str = "AAAA" * 1024,
    match_shard_bytes: bool = False,
    model_name: str = "Synthetic-Tiny-LLM",
    extra_config_name: str | None = None,
) -> None:
    """Create a minimal valid 0.2 LLM .nbx ZIP with dummy .safetensors payload."""
    manifest = {
        "nbx_container_version": "0.2",
        "model_name": model_name,
        "family": "llm",
        "dtype": "bfloat16",
        "created_at": "2026-12-06T00:00:00",
        "modules": {},
        "components": {
            "model": {"type": "language_model", "backbone": "transformers"},
            "lm_head": {"type": "lm_head", "backbone": "transformers"},
        },
    }
    topology = {
        "version": "0.1",
        "model_name": model_name,
        "model_type": "llama",
        "components": {
            "model": {"type": "language_model", "has_weights": True, "dtype": "bfloat16", "shapes": {"input_ids": [1, 8]}},
            "lm_head": {"type": "lm_head", "has_weights": True, "dtype": "bfloat16", "shapes": {"input": [1, 8, 64]}},
        },
        "flow": {
            "type": "autoregressive_generation",
            "order": ["model", "lm_head"],
            "generation": {"type": "autoregressive_text", "lm_component": "model", "head_component": "lm_head"},
        },
        "connections": [{"from": "model.output_0", "to": "lm_head.input"}],
        "state": {
            "model": [{
                "kind": "kv",
                "layers": 4,
                "kv_heads": 2,
                "k_dim": 32,
                "v_dim": 32,
                "window": 512,
            }],
        },
    }
    defaults = {
        "batch_size": 1,
        "max_tokens": 64,
        "prompt_margin": 16,
        "lm_config": {
            "num_layers": 4,
            "num_heads": 4,
            "num_kv_heads": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "vocab_size": 128,
            "max_position_embeddings": 512,
            "head_dim": 32,
        },
    }
    shard0_bytes = weight_bytes // 2
    shard1_bytes = weight_bytes - shard0_bytes
    model_wi = {
        "version": "1.0",
        "component": "model",
        "dtype": "bfloat16",
        "shards": {
            "shard_000.safetensors": {"size_mb": round(shard0_bytes / (1 << 20), 2), "tensors": 1},
            "shard_001.safetensors": {"size_mb": round(shard1_bytes / (1 << 20), 2), "tensors": 1},
        },
        "tensors": {
            "layers.0.attn.q.weight": {
                "shard": "shard_000.safetensors",
                "dtype": "bfloat16",
                "shape": [shard0_bytes // 2],         # as many bfloat16 values as its bytes hold
                "size_bytes": shard0_bytes,
            },
            "embed_tokens.weight": {
                "shard": "shard_001.safetensors",
                "dtype": "bfloat16",
                "shape": [shard1_bytes // 2],
                "size_bytes": shard1_bytes,
            },
        },
    }
    head_wi = {
        "version": "1.0",
        "component": "lm_head",
        "dtype": "bfloat16",
        "shards": {"shard_000.safetensors": {"size_mb": 0.02, "tensors": 1}},
        "tensors": {
            "weight": {
                "shard": "shard_000.safetensors",
                "dtype": "bfloat16",
                "shape": [128, 64],
                "size_bytes": 16384,
            },
        },
    }
    model_graph = {
        "format": "tensor_dag",
        "version": "1.0",
        "component_name": "model",
        "torch_dtype": "bfloat16",
        "symbolic_context": {"symbols": {
            "s0": {"name": "batch_size", "source": "input::input_ids::dim_0", "trace_value": 1},
            "s1": {"name": "seq_len", "source": "input::input_ids::dim_1", "trace_value": 8}}},
        "input_tensor_ids": ["input::input_ids"],
        "output_tensor_ids": ["hidden"],
        "execution_order": ["op_0"],
        "ops": {
            # the token table, read by the graph (a decoder fed token ids): loaded and planned with the block weight
            "op_0": {"op_uid": "op_0", "op_type": "aten::mm", "input_tensor_ids": ["input::input_ids", "p_0", "p_1", "const_0"], "output_tensor_ids": ["hidden"]},
        },
        "tensors": {
            "input::input_ids": {"shape": [1, 8], "symbolic_shape": {"dims": [_sym("s0", 1), _sym("s1", 8)]}, "dtype": "int64"},
            "p_0": {"shape": [64, 64], "dtype": "bfloat16", "is_parameter": True, "weight_name": "layers.0.attn.q.weight"},
            "p_1": {"shape": [128, 64], "dtype": "bfloat16", "is_parameter": True, "weight_name": "embed_tokens.weight"},
            "const_0": {"shape": [8, 32], "dtype": "float32", "constant": True, "constant_data": constant_data},
            "hidden": {"shape": [1, 8, 64], "symbolic_shape": {"dims": [_sym("s0", 1), _sym("s1", 8), 64]}, "dtype": "bfloat16"},
        },
    }
    head_graph = {
        "format": "tensor_dag",
        "version": "1.0",
        "component_name": "lm_head",
        "torch_dtype": "bfloat16",
        "symbolic_context": {"symbols": {
            "s0": {"name": "batch_size", "source": "input::inp::dim_0", "trace_value": 1},
            "s1": {"name": "seq_len", "source": "input::inp::dim_1", "trace_value": 8}}},
        "input_tensor_ids": ["input::inp"],
        "output_tensor_ids": ["logits"],
        "execution_order": ["op_h"],
        "ops": {"op_h": {"op_uid": "op_h", "op_type": "aten::linear", "input_tensor_ids": ["input::inp", "pw"], "output_tensor_ids": ["logits"]}},
        "tensors": {
            "input::inp": {"shape": [1, 8, 64], "symbolic_shape": {"dims": [_sym("s0", 1), _sym("s1", 8), 64]}, "dtype": "bfloat16"},
            "pw": {"shape": [128, 64], "dtype": "bfloat16", "is_parameter": True, "weight_name": "weight"},
            "logits": {"shape": [1, 8, 128], "symbolic_shape": {"dims": [_sym("s0", 1), _sym("s1", 8), 128]}, "dtype": "bfloat16"},
        },
    }
    profile_json = {"version": "2.0", "component": {"name": "model", "backbone_type": "transformers"}, "config": {"creator_dtype": "bfloat16"}}
    with zipfile.ZipFile(nbx_path, "w") as zf:
        zf.writestr("manifest.json", json.dumps(manifest))
        zf.writestr("topology.json", json.dumps(topology))
        zf.writestr("runtime/defaults.json", json.dumps(defaults))
        zf.writestr("components/model/profile.json", json.dumps(profile_json))
        zf.writestr("components/model/weights_index.json", json.dumps(model_wi))
        zf.writestr("components/model/graph.json", json.dumps(model_graph))
        if extra_config_name:
            zf.writestr(f"components/model/{extra_config_name}", json.dumps({"_class_name": "CustomLlamaModel"}))
        _hdr = json.dumps({"layers.0.attn.q.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode()
        _pad0 = max(8, shard0_bytes - 8 - len(_hdr)) if match_shard_bytes else 8
        _pad1 = max(8, shard1_bytes - 8 - len(_hdr)) if match_shard_bytes else 8
        zf.writestr("components/model/weights/shard_000.safetensors", struct.pack("<Q", len(_hdr)) + _hdr + b"\x00" * _pad0)
        zf.writestr("components/model/weights/shard_001.safetensors", struct.pack("<Q", len(_hdr)) + _hdr + b"\x00" * _pad1)
        zf.writestr("components/lm_head/profile.json", json.dumps({**profile_json, "component": {"name": "lm_head", "backbone_type": "transformers"}}))
        zf.writestr("components/lm_head/weights_index.json", json.dumps(head_wi))
        zf.writestr("components/lm_head/graph.json", json.dumps(head_graph))
        _pad_h = max(8, 16384 - 8 - len(_hdr)) if match_shard_bytes else 8
        zf.writestr("components/lm_head/weights/shard_000.safetensors", struct.pack("<Q", len(_hdr)) + _hdr + b"\x00" * _pad_h)


def test_extract_plan_inputs_strips_weights_and_constant_data(tmp_path):
    nbx_path = tmp_path / "model.nbx"
    _write_synthetic_llm_nbx(nbx_path, weight_bytes=512_000_000, constant_data="X" * 50_000)

    pi = extract_plan_inputs(nbx_path)
    assert pi["schema"] == PLAN_INPUTS_SCHEMA
    assert pi["nbx_container_version"] == "0.2"
    assert pi["family"] == "llm"
    assert pi["total_weight_bytes"] >= 512_016_384
    assert pi["dtype_breakdown"] == {"bfloat16": 512_016_384}
    assert {name: c["weights_index"]["dtype"] for name, c in pi["components"].items()} == {"model": "bfloat16", "lm_head": "bfloat16"}
    assert pi["download_size_bytes"] == nbx_path.stat().st_size
    const_tensor = pi["components"]["model"]["graph"]["tensors"]["const_0"]
    assert const_tensor["constant_data"] == "1"


def test_weight_files_without_their_index_are_refused_by_the_component_s_name(tmp_path):
    whole, bare = tmp_path / "whole.nbx", tmp_path / "bare.nbx"
    _write_synthetic_llm_nbx(whole, weight_bytes=200_000)
    with zipfile.ZipFile(whole) as src, zipfile.ZipFile(bare, "w") as dst:
        for name in src.namelist():
            if name != "components/lm_head/weights_index.json":
                dst.writestr(name, src.read(name))
    with pytest.raises(ValueError, match="components/lm_head holds weight files and no weights_index.json"):
        extract_plan_inputs(bare)


def test_b7_preserves_config_subfiles_no_stub_graph_no_invented_defaults(tmp_path):
    nbx_path = tmp_path / "Synthetic-Tiny-LLM.nbx"
    _write_synthetic_llm_nbx(nbx_path, weight_bytes=200_000, extra_config_name="model_config.json")
    pi = extract_plan_inputs(nbx_path)
    # plan inputs that carry neither a graph nor a per-tensor index: built from the full extraction by dropping both
    for comp in pi["components"].values():
        comp.pop("graph", None)
        comp.get("weights_index", {}).pop("tensors", None)
    assert "graph" not in pi["components"]["model"]
    assert "tensors" not in pi["components"]["model"]["weights_index"]
    assert pi["components"]["model"]["category"] == "CustomLlamaModel"

    mat_root = tmp_path / "mat"
    container, cdir = materialize_plan_inputs(pi, mat_root)
    assert (cdir / "components" / "model" / "model_config.json").is_file()
    assert not (cdir / "components" / "model" / "graph.json").exists()
    assert container.get_component("model").category == "CustomLlamaModel"
    assert container.get_component("model").weights_index["tensors"] == {}
    shard_sizes = container.get_shard_sizes()
    assert "components/model/weights/shard_000.safetensors" in shard_sizes["model"]
    assert "components/model/weights/shard_001.safetensors" in shard_sizes["model"]

    bad_pi = {k: v for k, v in pi.items() if k != "model_name"}
    bad_pi["manifest"] = {"nbx_container_version": "0.2", "family": "llm"}
    with pytest.raises(ValueError, match="model_name"):
        materialize_plan_inputs(bad_pi, tmp_path / "bad1")
    bad_ver = {k: v for k, v in pi.items() if k != "nbx_container_version"}
    bad_ver["manifest"] = {"model_name": "Synthetic-Tiny-LLM", "family": "llm"}
    with pytest.raises(RuntimeError, match="nbx_container_version"):
        materialize_plan_inputs(bad_ver, tmp_path / "bad2")


def test_b2_traversal_and_unsafe_names_refused_before_any_write(tmp_path):
    nbx_path = tmp_path / "Synthetic-Tiny-LLM.nbx"
    _write_synthetic_llm_nbx(nbx_path, weight_bytes=200_000)
    pi = extract_plan_inputs(nbx_path)
    root = tmp_path / "sandbox"
    root.mkdir()
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")

    for bad_name in ("../../escaped", "../x", "/tmp/abs", "a/b", "a\\b", "", ".", ".."):
        bad = json.loads(json.dumps(pi))
        bad["manifest"]["model_name"] = bad_name
        with pytest.raises(ValueError):
            materialize_plan_inputs(bad, root)

    for bad_cname in ("../../escaped", "../x", "/abs", "a/b", "a\\b", ""):
        bad = json.loads(json.dumps(pi))
        bad["components"] = {bad_cname: bad["components"]["model"]}
        with pytest.raises(ValueError):
            materialize_plan_inputs(bad, root)

    bad_cfg = json.loads(json.dumps(pi))
    bad_cfg["components"]["model"]["config_files"] = {"../../pwn.json": {"x": 1}}
    with pytest.raises(ValueError):
        materialize_plan_inputs(bad_cfg, root)

    bad_shard = json.loads(json.dumps(pi))
    bad_shard["components"]["model"]["weights_index"]["shards"] = {"../../evil.safetensors": 10}
    with pytest.raises(ValueError):
        materialize_plan_inputs(bad_shard, root)
    assert victim.read_text() == "keep"


def test_b2_symlink_containment_refused_before_any_dir_creation(tmp_path):
    nbx_path = tmp_path / "Synthetic-Tiny-LLM.nbx"
    _write_synthetic_llm_nbx(nbx_path, weight_bytes=200_000)
    pi = extract_plan_inputs(nbx_path)

    # 1. Symlinked components/ directory pointing outside root must be refused before any write/mkdir
    outside1 = tmp_path / "outside1"
    outside1.mkdir()
    root1 = tmp_path / "sandbox1"
    cdir1 = root1 / "Synthetic-Tiny-LLM"
    cdir1.mkdir(parents=True)
    (cdir1 / "components").symlink_to(outside1, target_is_directory=True)
    with pytest.raises(ValueError, match="Unsafe"):
        materialize_plan_inputs(pi, root1)
    assert list(outside1.iterdir()) == []
    assert not (cdir1 / "manifest.json").exists()

    # 2. Symlinked component directory pointing outside components/ must fail before sibling dirs/files are created
    outside2 = tmp_path / "outside2"
    outside2.mkdir()
    root2 = tmp_path / "sandbox2"
    comps2 = root2 / "Synthetic-Tiny-LLM" / "components"
    comps2.mkdir(parents=True)
    (comps2 / "model").symlink_to(outside2, target_is_directory=True)
    two_comp = json.loads(json.dumps(pi))
    two_comp["components"] = {"safe_first": pi["components"]["model"], "model": pi["components"]["model"]}
    with pytest.raises(ValueError, match="Unsafe"):
        materialize_plan_inputs(two_comp, root2)
    assert not (comps2 / "safe_first").exists()
    assert not (root2 / "Synthetic-Tiny-LLM" / "manifest.json").exists()


def test_b5_remote_zip_rejects_200_eocd_cap_and_zip_bomb(tmp_path, monkeypatch):
    nbx_path = tmp_path / "remote_model.nbx"
    _write_synthetic_llm_nbx(nbx_path, weight_bytes=123_456_789)
    with zipfile.ZipFile(nbx_path, "a", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("components/model/weights/huge_unused.safetensors", b"\xcd" * (2 * 1024 * 1024))

    requested_ranges = []
    force_200 = [False]

    class RangeHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            data = nbx_path.read_bytes()
            rng = self.headers.get("Range")
            if force_200[0]:
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if rng and rng.startswith("bytes="):
                spec = rng[len("bytes="):]
                s_str, e_str = spec.split("-", 1)
                start = int(s_str)
                end = min(int(e_str) if e_str else len(data) - 1, len(data) - 1)
                requested_ranges.append((start, end, end - start + 1))
                chunk = data[start:end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(chunk)

        def do_HEAD(self):
            data = nbx_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/remote_model.nbx"
        from neurobrix.nbx import plan_inputs as _pi_mod
        pi, dl_size = _pi_mod.fetch_remote_nbx_plan_inputs(url)
        assert pi["model_name"] == "Synthetic-Tiny-LLM"
        assert dl_size == nbx_path.stat().st_size
        assert sum(n for _, _, n in requested_ranges) < 200_000

        force_200[0] = True
        with pytest.raises(RuntimeError, match="Range|206"):
            reader = RemoteZipReader(url)
            reader.seek(0)
            reader.read(32)
    finally:
        srv.shutdown()
        srv.server_close()

    bomb_buf = io.BytesIO()
    with zipfile.ZipFile(bomb_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps({"nbx_container_version": "0.2", "model_name": "M", "family": "llm"}))
        zf.writestr("topology.json", json.dumps({"payload": "A" * 100_000}))
    bomb_buf.seek(0)
    from neurobrix.nbx import plan_inputs_extract as _pie_mod
    monkeypatch.setattr(_pie_mod, "MAX_METADATA_MEMBER_BYTES", 4096)
    with zipfile.ZipFile(bomb_buf, "r") as zf:
        with pytest.raises(ValueError, match="exceeds"):
            extract_plan_inputs_from_zip(zf)


def test_b5_b6_m5_hub_slug_validation_json_cap_and_registry_hub_json(monkeypatch):
    from neurobrix.nbx import plan_inputs as _pi_mod
    validate_hub_slug = _pi_mod.validate_hub_slug
    for bad in ("", "tiny", "org/a/b", "../x", "org/..", "https://evil.com/org/name", "org/name?x=1"):
        with pytest.raises(ValueError):
            validate_hub_slug(bad)
    assert validate_hub_slug("acme/tiny-llm_1.0") == ("acme", "tiny-llm_1.0")

    import requests as _requests
    from neurobrix.cli.commands.registry import HubUnanswered

    class _StreamResp:
        def __init__(self, chunks, status=200, headers=None):
            self._chunks = chunks
            self.status_code = status
            self.headers = headers or {}

        def raise_for_status(self):
            if self.status_code >= 400:
                err = _requests.HTTPError(f"HTTP {self.status_code}")
                err.response = self
                raise err

        def iter_content(self, chunk_size=65536):
            for c in self._chunks:
                yield c

        def close(self):
            pass

    monkeypatch.setattr(_requests, "get", lambda url, **kw: _StreamResp([b'{"x": "' + b"A" * 1024 + b'"}']))
    monkeypatch.setattr(_pi_mod, "MAX_HUB_JSON_BYTES", 128)
    with pytest.raises(ValueError, match="exceeds"):
        fetch_hub_plan_inputs("https://hub.example", "acme/tiny")

    monkeypatch.setattr(_requests, "get", lambda url, **kw: _StreamResp([b""], status=503))
    with pytest.raises(HubUnanswered):
        fetch_hub_plan_inputs("https://hub.example", "acme/tiny")


def test_b7_loop_state_missing_graph_refused_in_both_twins(tmp_path):
    from neurobrix.pytorch.prism import loop_state as pt_ls
    from neurobrix.triton.prism import loop_state as tr_ls

    topo = {"flow": {"type": "iterative_process", "loop": {"state_input": "x", "components": ["transformer"]}}}
    ic = SimpleNamespace(vae_scale=8)

    def missing_graph(comp):
        raise FileNotFoundError(str(tmp_path / f"{comp}/graph.json"))

    for ls in (pt_ls, tr_ls):
        with pytest.raises(FileNotFoundError):
            ls.refuse_a_state_the_loop_cannot_keep(topo, missing_graph, ic, "TestModel")


def test_plan_inputs_matches_full_container_in_both_twins(tmp_path, monkeypatch):
    from tests.unit.prism._pinned_machine import V100_16GB, pin_dedicated_card, pin_host, pin_no_calibration, profile

    pin_no_calibration(monkeypatch)
    pin_host(monkeypatch, 257530, 200000, "test")
    pin_dedicated_card(monkeypatch, 16151, 306, "test")

    nbx_path = tmp_path / "Synthetic-Tiny-LLM.nbx"
    _write_synthetic_llm_nbx(nbx_path, weight_bytes=131_072, match_shard_bytes=True)

    full_dir = tmp_path / "full" / "Synthetic-Tiny-LLM"
    full_dir.mkdir(parents=True)
    with zipfile.ZipFile(nbx_path) as zf:
        zf.extractall(full_dir)
    full_container = NBXContainer.load(str(full_dir))

    pi = extract_plan_inputs(nbx_path)
    mat_container, mat_dir = materialize_plan_inputs(pi, tmp_path / "mat")

    hw = profile(V100_16GB)
    from neurobrix.cli.commands.run import request_input_config
    args = SimpleNamespace(height=None, width=None, steps=None, guidance_scale=None,
                           num_frames=None, fps=None, input_image=None, audio=None,
                           prompt=None, max_tokens=None, max_context=None, dtype=None,
                           batch_size=None, speaker=None, mode=None, no_resolution_binning=False,
                           scoring=None)

    for mode in ("compiled", "triton"):
        branch_door._CHOSEN[0] = None
        branch_door.choose(mode)
        PrismSolver = branch_door.names("prism", "", "PrismSolver")[0]
        plan_record = branch_door.names("prism", "solver", "plan_record")[0]
        stamp_plan = branch_door.names("prism", "slow_plan", "stamp_plan")[0]

        ic_full = request_input_config(args, full_container.get_manifest(), "llm", full_dir)
        p_full = PrismSolver().solve_smart(full_container, hw, ic_full, mode=mode, replan=False)
        a_full = stamp_plan(p_full, hw)

        ic_mat = request_input_config(args, mat_container.get_manifest(), "llm", mat_dir)
        p_mat = PrismSolver().solve_smart(mat_container, hw, ic_mat, mode=mode, replan=False)
        a_mat = stamp_plan(p_mat, hw)

        assert_the_same_plan(plan_record(p_full), plan_record(p_mat))
        assert a_full == a_mat


def test_ruling_plan_inputs_extract_is_standalone_and_strict_rfc8259_json(tmp_path):
    import ast
    extract_mod = Path(__file__).resolve().parents[3] / "src/neurobrix/nbx/plan_inputs_extract.py"
    assert extract_mod.is_file(), "standalone plan_inputs_extract.py must exist for standalone vendoring"
    tree = ast.parse(extract_mod.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                assert not a.name.startswith(("requests", "urllib.request", "neurobrix")), a.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(("requests", "urllib.request", "neurobrix")), node.module

    nbx_path = tmp_path / "StrictJson.nbx"
    _write_synthetic_llm_nbx(nbx_path, weight_bytes=200_000, model_name="StrictJson")
    with zipfile.ZipFile(nbx_path, "r") as zin:
        items = {info.filename: zin.read(info.filename) for info in zin.infolist()}
    mg = json.loads(items["components/model/graph.json"])
    mg["ops"]["aten.scalar_tensor::0"] = {
        "op_uid": "aten.scalar_tensor::0",
        "op_type": "aten::scalar_tensor",
        "input_tensor_ids": [],
        "output_tensor_ids": [],
        "attributes": {"args": [{"type": "scalar", "value": float("-inf")}]},
    }
    mg["ops"]["aten.full::1"] = {
        "op_uid": "aten.full::1",
        "op_type": "aten::full",
        "input_tensor_ids": [],
        "output_tensor_ids": [],
        "attributes": {"args": [[1, 8], {"type": "scalar", "value": float("nan")}]},
    }
    items["components/model/graph.json"] = json.dumps(mg).encode("utf-8")
    with zipfile.ZipFile(nbx_path, "w") as zout:
        for k, v in items.items():
            zout.writestr(k, v)

    pi = extract_plan_inputs(nbx_path)
    # Strict RFC 8259 JSON: allow_nan=False MUST succeed without ValueError
    encoded = json.dumps(pi, allow_nan=False)
    assert "-Infinity" not in encoded and "Infinity" not in encoded and "NaN" not in encoded


def test_b7_multi_shard_zero3_and_image_parity_in_both_twins(tmp_path, monkeypatch):
    from tests.unit.prism._pinned_machine import V100_16GB, pin_dedicated_card, pin_host, pin_no_calibration, profile

    pin_no_calibration(monkeypatch)
    pin_host(monkeypatch, 257530, 200000, "test")
    pin_dedicated_card(monkeypatch, 16151, 306, "test")
    hw = profile(V100_16GB)

    nbx_path = tmp_path / "Zero3-MultiShard-LLM.nbx"
    _write_synthetic_llm_nbx(nbx_path, weight_bytes=20_000_000_000, match_shard_bytes=False, model_name="Zero3-MultiShard-LLM")

    full_dir = tmp_path / "full" / "Zero3-MultiShard-LLM"
    full_dir.mkdir(parents=True)
    with zipfile.ZipFile(nbx_path) as zf:
        zf.extractall(full_dir)
    # Remove real .safetensors files in mat_dir (materialize_plan_inputs writes none);
    # Sync full_dir shard headers + sparse byte sizes to match weights_index.json.
    for comp_name in ("model", "lm_head"):
        wi = json.loads((full_dir / "components" / comp_name / "weights_index.json").read_text())
        by_shard: dict[str, dict] = {}
        per_shard: dict[str, int] = {}
        for tname, t in wi.get("tensors", {}).items():
            sname = t["shard"]
            sz = int(t["size_bytes"])
            per_shard[sname] = per_shard.get(sname, 0) + sz
            by_shard.setdefault(sname, {})[tname] = {"dtype": "BF16", "shape": [sz // 2], "data_offsets": [0, sz]}
        for sname, hdr_dict in by_shard.items():
            hdr = json.dumps(hdr_dict).encode()
            spath = full_dir / "components" / comp_name / "weights" / sname
            spath.write_bytes(struct.pack("<Q", len(hdr)) + hdr)
            os.truncate(spath, per_shard[sname])
    # 20 GB of sparse zeros: their float16 range is known, and reading them back is not this test's subject
    for reader in ("neurobrix.nbx.safetensors_scan", "nbxtensor.io"):
        monkeypatch.setattr(f"{reader}.fp16_range_scan", lambda shards: SimpleNamespace(fits=True))
    full_container = NBXContainer.load(str(full_dir))
    pi = extract_plan_inputs(nbx_path)
    mat_container, mat_dir = materialize_plan_inputs(pi, tmp_path / "mat")

    from neurobrix.cli.commands.run import request_input_config
    args = SimpleNamespace(height=None, width=None, steps=None, guidance_scale=None,
                           num_frames=None, fps=None, input_image=None, audio=None,
                           prompt=None, max_tokens=None, max_context=None, dtype=None,
                           batch_size=None, speaker=None, mode=None, no_resolution_binning=False,
                           scoring=None)

    for mode in ("compiled", "triton"):
        branch_door._CHOSEN[0] = None
        branch_door.choose(mode)
        PrismSolver = branch_door.names("prism", "", "PrismSolver")[0]
        plan_record = branch_door.names("prism", "solver", "plan_record")[0]

        def outcome(container, cdir):
            # the plan's record, or the named refusal (the Triton engine on a card none of its plans fits: the
            # PyTorch engine's CPU plan, `CpuPlanUnderPyTorch`) - the same from the index as from the shards
            from neurobrix.core.slow_consent import CpuPlanUnderPyTorch
            ic = request_input_config(args, container.get_manifest(), "llm", cdir)
            try:
                return plan_record(PrismSolver().solve_smart(container, hw, ic, mode=mode, replan=False))
            except CpuPlanUnderPyTorch as exc:
                return ("refused", str(exc), exc.strategy)

        o_full = outcome(full_container, full_dir)
        o_mat = outcome(mat_container, mat_dir)
        if mode == "compiled":
            assert_the_same_plan(o_full, o_mat)
        else:
            assert o_full == o_mat


def test_m1_run_missing_local_shards_keeps_main_behavior_while_predownload_plan_uses_index(tmp_path):
    nbx_path = tmp_path / "Missing-Shards-LLM.nbx"
    _write_synthetic_llm_nbx(nbx_path, weight_bytes=200_000, model_name="Missing-Shards-LLM")

    installed_dir = tmp_path / "installed" / "Missing-Shards-LLM"
    installed_dir.mkdir(parents=True)
    with zipfile.ZipFile(nbx_path) as zf:
        zf.extractall(installed_dir)
    for sf in installed_dir.rglob("*.safetensors"):
        sf.unlink()

    installed_container = NBXContainer.load(str(installed_dir))
    pi = extract_plan_inputs(nbx_path)
    mat_container, _ = materialize_plan_inputs(pi, tmp_path / "mat")

    for mode in ("compiled", "triton"):
        branch_door._CHOSEN[0] = None
        branch_door.choose(mode)
        PrismSolver = branch_door.names("prism", "", "PrismSolver")[0]
        solver = PrismSolver()
        assert solver._parse_blocks(installed_container, "model") == {
            "blocks": {}, "block_sizes": {}, "non_block_keys": [], "non_block_mb": 0, "kv_layers": {}
        }
        mat_blocks = solver._parse_blocks(mat_container, "model")
        assert ("layers.", 0) in mat_blocks["blocks"]
        assert mat_blocks["block_sizes"][("layers.", 0)] > 0


def test_symlinked_cache_root_loads_weights_and_rejects_escape(tmp_path, monkeypatch):
    from tests.unit.prism._pinned_machine import V100_16GB, pin_dedicated_card, pin_host, pin_no_calibration, profile
    from neurobrix.cli.commands.run import plan_container

    real_cache = tmp_path / "real_cache"
    real_model = real_cache / "m"
    wdir = real_model / "components" / "c" / "weights"
    wdir.mkdir(parents=True)
    (real_model / "manifest.json").write_text(json.dumps({"nbx_container_version": "0.2", "model_name": "m"}))
    (real_model / "components" / "c" / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (wdir / "a.safetensors").write_bytes(b"x")

    link_cache = tmp_path / "link_cache"
    link_cache.symlink_to(real_cache)
    link_dir = tmp_path / "link_dir"
    link_dir.mkdir()
    link_model = link_dir / "m"
    link_model.symlink_to(real_model)

    for root in (link_cache / "m", link_model):
        loaded = NBXContainer.load(str(root))
        assert loaded.cache_path == root
        assert loaded.get_component("c").weight_paths == ["components/c/weights/a.safetensors"]

    # Shared `neurobrix run` / `neurobrix plan` load path through symlinked cache root
    nbx_path = tmp_path / "Symlink-LLM.nbx"
    _write_synthetic_llm_nbx(nbx_path, weight_bytes=200_000, model_name="Symlink-LLM")
    llm_real = real_cache / "Symlink-LLM"
    llm_real.mkdir(parents=True)
    with zipfile.ZipFile(nbx_path) as zf:
        zf.extractall(llm_real)

    pin_no_calibration(monkeypatch)
    pin_host(monkeypatch, 257530, 200000, "test")
    pin_dedicated_card(monkeypatch, 16151, 306, "test")
    hw = profile(V100_16GB)
    branch_door._CHOSEN[0] = None
    branch_door.choose("compiled")
    args = SimpleNamespace(
        height=None, width=None, steps=None, guidance_scale=None,
        num_frames=None, fps=None, input_image=None, audio=None,
        prompt="hi", max_tokens=None, max_context=None, dtype=None,
        batch_size=None, speaker=None, mode=None, no_resolution_binning=False,
        scoring=None, hardware=None,
    )
    planned = plan_container(str(link_cache / "Symlink-LLM"), args, "compiled", hw_profile=hw)
    assert sorted(planned["container"].get_component("model").weight_paths) == [
        "components/model/weights/shard_000.safetensors",
        "components/model/weights/shard_001.safetensors",
    ]

    # Escaping component symlink still refused
    outside = tmp_path / "outside"
    outside.mkdir()
    (real_model / "components" / "evil").symlink_to(outside)
    with pytest.raises(ValueError, match="Unsafe component directory"):
        NBXContainer.load(str(link_cache / "m"))


def test_pytorch_block_parser_loads_no_nbxtensor_module(tmp_path):
    src_root = Path(__file__).resolve().parents[3] / "src"
    model_dir = tmp_path / "bp_model"
    wdir = model_dir / "components" / "model" / "weights"
    wdir.mkdir(parents=True)
    (model_dir / "manifest.json").write_text(json.dumps({"nbx_container_version": "0.2", "model_name": "bp_model"}))
    (model_dir / "components" / "model" / "config.json").write_text(json.dumps({"model_type": "llama"}))

    hdr_dict = {
        "layers.0.bf16": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]},
        "layers.0.f16": {"dtype": "F16", "shape": [4], "data_offsets": [8, 16]},
        "layers.0.f32": {"dtype": "F32", "shape": [4], "data_offsets": [16, 32]},
        "layers.0.f64": {"dtype": "F64", "shape": [2], "data_offsets": [32, 48]},
        "layers.0.f8a": {"dtype": "F8_E4M3", "shape": [8], "data_offsets": [48, 56]},
        "layers.0.f8b": {"dtype": "F8_E5M2", "shape": [8], "data_offsets": [56, 64]},
        "layers.0.i64": {"dtype": "I64", "shape": [2], "data_offsets": [64, 80]},
        "layers.0.i32": {"dtype": "I32", "shape": [2], "data_offsets": [80, 88]},
        "layers.0.i16": {"dtype": "I16", "shape": [2], "data_offsets": [88, 92]},
        "layers.0.i8": {"dtype": "I8", "shape": [4], "data_offsets": [92, 96]},
        "layers.0.u8": {"dtype": "U8", "shape": [4], "data_offsets": [96, 100]},
        "embed.bool": {"dtype": "BOOL", "shape": [4], "data_offsets": [100, 104]},
    }
    hdr = json.dumps(hdr_dict).encode("utf-8")
    (wdir / "shard_000.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr)

    wi = {
        "tensors": {
            "layers.0.bf16": {"dtype": "bfloat16", "shape": [4]},
            "layers.0.f16": {"dtype": "torch.float16", "shape": [4]},
            "layers.0.f32": {"dtype": "float32", "shape": [4]},
            "layers.0.f8": {"dtype": "float8_e4m3fn", "shape": [8]},
            "layers.0.i8": {"dtype": "int8", "shape": [4]},
            "embed.bool": {"dtype": "bool", "shape": [4]},
        }
    }
    (model_dir / "components" / "model" / "weights_index.json").write_text(json.dumps(wi))

    pytorch_dir = src_root / "neurobrix" / "pytorch"
    # R34: nbxtensor stays refused through the module loads AND the PyTorch parse calls, with the reader the PyTorch
    # solver hands in (its own torch-backed `torch_dtypes`)
    child = f"""
import importlib.util, json, sys
from pathlib import Path
from types import SimpleNamespace

class RefuseNBXTensor:
    def find_spec(self, name, path=None, target=None):
        if name == "nbxtensor" or name.startswith("nbxtensor."):
            raise ImportError("refused R34: " + name)

sys.meta_path.insert(0, RefuseNBXTensor())

def load(rel):
    spec = importlib.util.spec_from_file_location("pytorch_r34_" + rel.replace("/", "_"), Path({str(pytorch_dir)!r}) / (rel + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

block_parser, dtypes = load("prism/block_parser"), load("torch_dtypes")
wi = json.loads((Path({str(model_dir)!r}) / "components" / "model" / "weights_index.json").read_text())
comp = SimpleNamespace(weights_index=wi)
c = SimpleNamespace(cache_path=Path({str(model_dir)!r}), get_component=lambda _n: comp)
from_shards = block_parser.parse_blocks(c, "model", dtypes)
from_idx = block_parser.parse_blocks_from_index(c, "model", dtypes)
loaded_nbxtensor = sorted(m for m in sys.modules if m == "nbxtensor" or m.startswith("nbxtensor."))
print(json.dumps({{"nbxtensor": loaded_nbxtensor, "shards": from_shards["key_dtypes"], "idx": from_idx["key_dtypes"]}}))
"""
    res = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True)
    assert res.returncode == 0, f"R34: the PyTorch parse path failed with nbxtensor refused:\n{res.stderr}"
    data = json.loads(res.stdout)
    assert data["nbxtensor"] == [], "R34 violation: nbxtensor imported: {data['nbxtensor']}"
    assert data["shards"]["layers.0.bf16"] == data["idx"]["layers.0.bf16"] == "bfloat16"
    assert data["shards"]["layers.0.f16"] == data["idx"]["layers.0.f16"] == "float16"

    from neurobrix.pytorch.prism import block_parser as pt_bp
    from neurobrix.pytorch import torch_dtypes as pt_dtypes
    from neurobrix.triton.prism import block_parser as tr_bp
    from nbxtensor.dtype import itemsize as tr_dtypes

    # each twin read by its own solver's reader gives the same blocks
    c = NBXContainer.load(str(model_dir))
    assert pt_bp.parse_blocks(c, "model", pt_dtypes) == tr_bp.parse_blocks(c, "model", tr_dtypes)
    assert pt_bp.parse_blocks_from_index(c, "model", pt_dtypes) == tr_bp.parse_blocks_from_index(c, "model", tr_dtypes)


class _StreamedMember:
    """Yield head + space padding + tail up to `total` bytes in bounded chunks."""

    def __init__(self, head: bytes, total: int, tail: bytes) -> None:
        self._head = head
        self._tail = tail
        self._total = total
        self._pos = 0
        self._pad_end = total - len(tail)
        self._space_blk = b" " * (8 * 1024 * 1024)
        self.emitted = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, n: int = -1) -> bytes:
        if self._pos >= self._total:
            return b""
        want = (self._total - self._pos) if n < 0 else min(n, self._total - self._pos)
        if self._pos < len(self._head):
            chunk = self._head[self._pos : self._pos + want]
            self._pos += len(chunk)
            self.emitted += len(chunk)
            return chunk
        if self._pos < self._pad_end:
            take = min(want, self._pad_end - self._pos, len(self._space_blk))
            self._pos += take
            self.emitted += take
            return self._space_blk[:take] if take < len(self._space_blk) else self._space_blk
        off = self._pos - self._pad_end
        chunk = self._tail[off : off + want]
        self._pos += len(chunk)
        self.emitted += len(chunk)
        return chunk


def test_graph_member_ceiling_2gib_local_remote_and_refusal(monkeypatch):
    from neurobrix.nbx.plan_inputs import fetch_remote_nbx_plan_inputs

    assert MAX_GRAPH_MEMBER_BYTES == 2 * 1024 * 1024 * 1024

    def _serve_bytes_range(payload: bytes):
        requested_spans: list[int] = []
        total = len(payload)
        view = memoryview(payload)

        class _RangeHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_HEAD(self):
                self.send_response(200)
                self.send_header("Content-Length", str(total))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()

            def do_GET(self):
                rng = self.headers.get("Range", "")
                if not rng.startswith("bytes="):
                    self.send_error(400)
                    return
                s_str, e_str = rng[len("bytes="):].split("-", 1)
                start = int(s_str)
                end = min(int(e_str) if e_str else total - 1, total - 1)
                length = end - start + 1
                requested_spans.append(length)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(length))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                pos = start
                while pos <= end:
                    stop = min(pos + 65536, end + 1)
                    self.wfile.write(view[pos:stop])
                    pos = stop

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        return srv, requested_spans

    manifest = {"nbx_container_version": "0.2", "model_name": "BigGraph", "family": "llm"}
    cfg = {"model_type": "llama"}
    g_head = b'{"format": "tensor_dag", "ops": {}, "tensors": {"c": {"constant_data": "AAAA"}}'
    g_tail = b"}"

    small_buf = io.BytesIO()
    with zipfile.ZipFile(small_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest))
        zf.writestr("components/model/config.json", json.dumps(cfg))
        zf.writestr("components/model/graph.json", b"{}")

    # 1. Streamed member strictly above 1 GiB (1 GiB + 1) and <= 2 GiB in an isolated subprocess
    above_1gib = 1024 * 1024 * 1024 + 1
    src_root = str(Path(__file__).resolve().parents[3] / "src")
    child_env = {k: v for k, v in os.environ.items() if k != "PYTHONTRACEMALLOC"}
    existing_pp = child_env.get("PYTHONPATH")
    child_env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing_pp}" if existing_pp else src_root
    child = f"""
import io, json, tracemalloc, zipfile
from neurobrix.nbx.plan_inputs import extract_plan_inputs_from_zip

{inspect.getsource(_StreamedMember)}

small_buf = io.BytesIO()
with zipfile.ZipFile(small_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("manifest.json", {json.dumps(manifest)!r})
    zf.writestr("components/model/config.json", {json.dumps(cfg)!r})
    zf.writestr("components/model/graph.json", b"{{}}")

small_buf.seek(0)
with zipfile.ZipFile(small_buf, "r") as zf:
    info = zf.getinfo("components/model/graph.json")
    info.file_size = {above_1gib}
    orig_open = zf.open
    zf.open = lambda item, mode="r", *a, **kw: (
        _StreamedMember({g_head!r}, {above_1gib}, {g_tail!r})
        if getattr(item, "filename", item) == "components/model/graph.json"
        else orig_open(item, mode, *a, **kw)
    )
    assert not tracemalloc.is_tracing()
    tracemalloc.start()
    try:
        pi_local = extract_plan_inputs_from_zip(zf)
        traced_cur, traced_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

print(json.dumps({{
    "constant_data": pi_local["components"]["model"]["graph"]["tensors"]["c"]["constant_data"],
    "traced_cur": traced_cur,
    "traced_peak": traced_peak,
}}))
"""
    mem_res = subprocess.run(
        [sys.executable, "-c", child],
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert mem_res.returncode == 0, (
        f"child failed (rc={mem_res.returncode})\nSTDERR:\n{mem_res.stderr}\nSTDOUT:\n{mem_res.stdout}"
    )
    mem_data = json.loads(mem_res.stdout)
    traced_cur = mem_data["traced_cur"]
    traced_peak = mem_data["traced_peak"]
    assert mem_data["constant_data"] == "1"
    assert traced_peak < 2.5 * 1024 * 1024 * 1024, f"Peak traced memory too high: {traced_peak / (1 << 20):.1f} MiB"
    assert traced_cur < 16 * 1024 * 1024, f"Retained traced memory too high: {traced_cur / (1 << 20):.1f} MiB"

    # 2. Remote ZIP_STORED member larger than MAX_REMOTE_RANGE_READ_BYTES (64 MiB) streams in <= 8 MiB chunks
    stored_buf = io.BytesIO()
    try:
        with zipfile.ZipFile(stored_buf, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("manifest.json", json.dumps(manifest))
            zf.writestr("components/model/config.json", json.dumps(cfg))
            with zf.open("components/model/graph.json", "w", force_zip64=True) as gfh:
                gfh.write(g_head)
                pad = (70 * 1024 * 1024) - len(g_head) - len(g_tail)
                blk = b" " * (4 * 1024 * 1024)
                for _ in range(pad // len(blk)):
                    gfh.write(blk)
                if pad % len(blk):
                    gfh.write(b" " * (pad % len(blk)))
                gfh.write(g_tail)

        srv_stored, spans = _serve_bytes_range(stored_buf.getvalue())
        try:
            pi_stored, _ = fetch_remote_nbx_plan_inputs(
                f"http://127.0.0.1:{srv_stored.server_address[1]}/stored_70mib.nbx"
            )
            assert pi_stored["components"]["model"]["graph"]["tensors"]["c"]["constant_data"] == "1"
            assert max(spans) <= MAX_REMOTE_RANGE_READ_BYTES
            assert max(spans) <= 8 * 1024 * 1024
        finally:
            srv_stored.shutdown()
            srv_stored.server_close()
    finally:
        stored_buf.close()

    # 3. Loud refusal above 2 GiB (declared size) in O(1) memory and streaming decompression cap refusal
    small_buf.seek(0)
    with zipfile.ZipFile(small_buf, "r") as zf:
        info = zf.getinfo("components/model/graph.json")
        info.file_size = 2 * 1024 * 1024 * 1024 + 1
        with pytest.raises(ValueError, match="exceeds cap 2147483648"):
            extract_plan_inputs_from_zip(zf)

    bomb_cap = 16 * 1024 * 1024
    bomb_stream = _StreamedMember(b"{", 40 * 1024 * 1024, b"}")
    small_buf.seek(0)
    with zipfile.ZipFile(small_buf, "r") as zf:
        info = zf.getinfo("components/model/graph.json")
        info.file_size = 1024
        orig_open = zf.open
        zf.open = lambda item, mode="r", *a, **kw: (
            bomb_stream if getattr(item, "filename", item) == "components/model/graph.json" else orig_open(item, mode, *a, **kw)
        )
        from neurobrix.nbx import plan_inputs_extract
        monkeypatch.setattr(plan_inputs_extract, "MAX_GRAPH_MEMBER_BYTES", bomb_cap)
        with pytest.raises(ValueError, match="exceeds decompression cap"):
            extract_plan_inputs_from_zip(zf)
    assert bomb_stream.emitted == bomb_cap + 1
