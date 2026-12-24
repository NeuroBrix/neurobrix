"""Common container and topology readers live in nbx/ and core/, free of torch and nbxtensor (R34 PR2)."""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

from neurobrix.core.cfg_steps import guidance_embedding_component
from neurobrix.core.runtime.resolution.packed_latent_spec import (
    conditioning_shapes,
    latent_packing_spec,
    packed_4d_shape,
    packed_5d_shape,
)
from neurobrix.nbx.weight_presence import BLOCK_RE, is_block_key
from neurobrix.triton.weight_loader import BLOCK_RE as triton_block_re, is_block_key as triton_is_block_key
from tests.unit.child_env import child_env

REPO = Path(__file__).resolve().parents[3]


def test_block_regex_and_predicate_match_canonical_and_vendor_names():
    assert is_block_key("block.0.attn.q.weight")
    assert is_block_key("blocks.12.mlp.fc1.weight")
    assert is_block_key("layers.3.self_attn.q_proj.weight")
    assert is_block_key("model.layers.5.norm.weight")
    assert is_block_key("encoder.layers.1.weight")
    assert is_block_key("decoder.layers.2.weight")
    assert int(BLOCK_RE.search("model.layers.17.mlp.gate.weight").group(1)) == 17

    assert not is_block_key("model.embed_tokens.weight")
    assert not is_block_key("final_norm.weight")
    assert not is_block_key("lm_head.weight")
    assert triton_is_block_key is is_block_key
    assert triton_block_re is BLOCK_RE


def test_guidance_embedding_component_reads_loop_inputs():
    topo_flux = {
        "flow": {"loop": {"components": ["denoiser", "aux"]}},
        "components": {
            "denoiser": {"interface": {"inputs": ["hidden_states", "guidance"]}},
            "aux": {"interface": {"inputs": ["x"]}},
        },
    }
    topo_cfg = {
        "flow": {"loop": {"components": ["denoiser"]}},
        "components": {"denoiser": {"interface": {"inputs": ["hidden_states", "timestep"]}}},
    }
    assert guidance_embedding_component(topo_flux) == "denoiser"
    assert guidance_embedding_component(topo_cfg) is None


def test_latent_packing_and_conditioning_shape_helpers(tmp_path):
    import json
    comp_dir = tmp_path / "components" / "transformer"
    comp_dir.mkdir(parents=True)
    packing = {"packed": True, "patch_size": 2, "packed_rank": 3, "pos_id_layout": "txt_ids_3ch_zero"}
    (comp_dir / "profile.json").write_text(json.dumps({"config": {"latent_packing": packing}}), encoding="utf-8")
    assert latent_packing_spec(tmp_path, ["transformer"]) == packing
    (comp_dir / "profile.json").write_text(json.dumps({"config": {"latent_packing": None}}), encoding="utf-8")
    assert latent_packing_spec(tmp_path, ["transformer"]) is None
    assert packed_4d_shape([1, 16, 64, 64], 2) == [1, 1024, 64]
    assert packed_5d_shape([1, 16, 5, 64, 64], 2) == [1, 5120, 64]
    cs = conditioning_shapes(1, 5120, 16, 5, 64, 64, 256, 2)
    assert cs == {
        "img_ids": [1, 5120, 3],
        "txt_ids": [1, 256, 3],
        "cond": [1, 5120, 68],
        "p": 2,
        "lh": 32,
        "lw": 32,
    }


def _imported_names(path: Path, tree: ast.AST):
    """Every module name `tree` imports, a relative import resolved against the file's own package (`from .. import
    triton` in neurobrix/core/x.py is `neurobrix.triton`), each imported name included (`from neurobrix import triton`
    imports `neurobrix.triton`)."""
    package = path.relative_to(REPO / "src").with_suffix("").parts[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = list(package[:len(package) - node.level + 1]) if node.level else []
            module = ".".join(base + ([node.module] if node.module else []))
            yield module
            yield from (f"{module}.{alias.name}" for alias in node.names)


def test_the_import_guard_resolves_relative_imports(tmp_path):
    # a forbidden import written relative, inside a function body (the subprocess below never runs a body): seen
    leaf = REPO / "src/neurobrix/core/cfg_steps.py"
    tree = ast.parse("def f():\n    from .. import triton\n    from ..pytorch import prism\n")
    names = set(_imported_names(leaf, tree))
    assert {"neurobrix.triton", "neurobrix.pytorch.prism"} <= names, names


def test_common_readers_have_no_branch_or_tensor_imports():
    targets = [
        REPO / "src/neurobrix/nbx/weight_presence.py",
        REPO / "src/neurobrix/core/cfg_steps.py",
        REPO / "src/neurobrix/core/runtime/resolution/packed_latent_spec.py",
    ]
    forbidden = ("torch", "nbxtensor", "triton", "neurobrix.triton", "neurobrix.pytorch", "neurobrix.kernels")
    for path in targets:
        for name in _imported_names(path, ast.parse(path.read_text())):
            assert not name.startswith(forbidden), f"{path}: imports {name}"

    code = """
import importlib.util, sys
class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "nbxtensor", "triton", "neurobrix"):
            raise ImportError(f"blocked: {name}")
        return None
sys.meta_path.insert(0, Blocker())
for rel in (
    "src/neurobrix/nbx/weight_presence.py",
    "src/neurobrix/core/cfg_steps.py",
    "src/neurobrix/core/runtime/resolution/packed_latent_spec.py",
):
    spec = importlib.util.spec_from_file_location("mod", rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO),
                       env=child_env({"PATH": "/usr/bin:/bin"}), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
