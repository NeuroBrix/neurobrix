"""Regression tests for #3898: no model/family guesswork in the engine; config.latent_packing decides."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.resolution.guidance_conditioning_spec import (
    build_img_ids_array,
    build_txt_ids_array,
    txt_ids_carry_a_sequence_axis,
)
from neurobrix.core.runtime.resolution.packed_latent_spec import (
    latent_packing_spec,
    packed_4d_shape,
    packed_5d_shape,
    validate_latent_packing,
)

REPO = Path(__file__).resolve().parents[3]


def test_validate_latent_packing_strict_contract():
    assert validate_latent_packing(None, where="test.latent_packing") is None
    valid = {"packed": True, "patch_size": 2, "packed_rank": 3, "pos_id_layout": "txt_ids_3ch_zero"}
    assert validate_latent_packing(valid, where="test.latent_packing") == valid
    unpacked = {"packed": False, "patch_size": 2, "packed_rank": 3, "pos_id_layout": "txt_ids_3ch_zero"}
    assert validate_latent_packing(unpacked, where="test.latent_packing") is None

    with pytest.raises(ContractRefusal, match="patch_size"):
        validate_latent_packing({"packed": True, "packed_rank": 3, "pos_id_layout": "txt_ids_3ch_zero"}, where="t")
    with pytest.raises(ContractRefusal, match="patch_size"):
        validate_latent_packing({"packed": True, "patch_size": 0, "packed_rank": 3, "pos_id_layout": "txt_ids_3ch_zero"}, where="t")
    with pytest.raises(ContractRefusal, match="pos_id_layout"):
        validate_latent_packing({"packed": True, "patch_size": 2, "packed_rank": 3, "pos_id_layout": "bogus"}, where="t")
    with pytest.raises(ContractRefusal, match="dict or null"):
        validate_latent_packing("yes", where="t")


def test_guidance_ids_driven_by_latent_packing_contract():
    p3 = {"packed": True, "patch_size": 2, "packed_rank": 3, "pos_id_layout": "txt_ids_3ch_zero"}
    p4 = {"packed": True, "patch_size": 4, "packed_rank": 3, "pos_id_layout": "txt_ids_4ch_sequence"}
    assert txt_ids_carry_a_sequence_axis(p3) is False
    assert txt_ids_carry_a_sequence_axis(p4) is True
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        txt_ids_carry_a_sequence_axis(None)

    t3 = build_txt_ids_array([1, 8, 3], p3)
    assert np.all(t3 == 0)
    t4 = build_txt_ids_array([1, 8, 4], p4)
    assert list(t4[0, :, -1]) == list(range(8))

    ids2 = build_img_ids_array([1, 64, 3], p3, 16, 16)
    assert ids2.shape == (1, 64, 3)
    ids4 = build_img_ids_array([1, 16, 3], p4, 16, 16)
    assert ids4.shape == (1, 16, 3)
    assert packed_4d_shape([1, 16, 16, 16], patch_size=4) == [1, 16, 256]
    assert packed_5d_shape([1, 16, 3, 16, 16], patch_size=4) == [1, 48, 256]

    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        build_img_ids_array([1, 64, 3], None, 16, 16)


def test_removed_family_files_and_symbols_absent_from_src():
    src = REPO / "src" / "neurobrix"
    for removed in (
        src / "core/runtime/resolution/flux_video_spec.py",
        src / "pytorch/core/runtime/resolution/flux_video_conditioning.py",
        src / "triton/flux_video_conditioning.py",
        src / "core/module/vision/pixart_modes.py",
    ):
        assert not removed.exists(), f"stale family-named file still present: {removed}"

    forbidden = (
        "def is_flux_family",
        "def declared_packing",
        "def apply_zimage_cfg",
        "def apply_zimage_norm",
        "def resolve_pixart_image_mode",
        "def _build_condition_cogvideox",
        "def _build_condition_wan",
        "def resolve_flex_guidance",
    )
    for py in src.rglob("*.py"):
        text = py.read_text(encoding="utf-8", errors="ignore")
        for sym in forbidden:
            assert sym not in text, f"{py} still defines {sym}"


def test_containers_latent_packing_parity_if_present(tmp_path):
    """Every container present is judged; how many are present is the disk's business, since a published
    one leaves it. Of the models known to pack their latents, those present must be found packed."""
    root = Path("/mnt/ai_datasets/c3809_v02")
    nbxs = sorted(root.rglob("*.nbx"))
    if not nbxs:
        pytest.skip(f"no container under {root}: the corpus is absent or empty")
    packed_models = []
    for nbx in nbxs:
        with zipfile.ZipFile(nbx) as z:
            names = set(z.namelist())
            if "topology.json" not in names:
                continue
            topo = json.loads(z.read("topology.json"))
            flow = topo.get("flow", {})
            if flow.get("type") != "iterative_process":
                continue
            lcomps = (flow.get("loop") or {}).get("components") or []
            comps = topo.get("components", {})
            old_decision = any(
                "img_ids" in (comps.get(c, {}).get("interface", {}).get("inputs", []) or [])
                or len(comps.get(c, {}).get("shapes", {}).get("hidden_states", [])) == 3
                for c in lcomps
            )
            cdir = tmp_path / nbx.parent.name
            for c in lcomps:
                pp = f"components/{c}/profile.json"
                assert pp in names, f"{nbx.parent.name} missing {pp}"
                out_p = cdir / pp
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_bytes(z.read(pp))
            spec = latent_packing_spec(cdir, lcomps, nbx.parent.name)
            new_decision = spec is not None
            assert new_decision == old_decision, f"parity mismatch on {nbx.parent.name}: old={old_decision} new={new_decision}"
            if new_decision:
                packed_models.append(nbx.parent.name)
    present = {nbx.parent.name for nbx in nbxs}
    assert sorted(packed_models) == sorted({"Flex.1-alpha", "Open-Sora-v2"} & present)


def test_3898_missing_latent_packing_and_null_cache_path_refused(tmp_path):
    """QA 3898 blocker: missing config.latent_packing or cache_path=None must be refused by name (RL23)."""
    d = tmp_path / "components" / "transformer"
    d.mkdir(parents=True)
    (d / "profile.json").write_text(json.dumps({"config": {"guidance_mode": "embedded"}}))
    with pytest.raises(ContractRefusal, match="latent_packing"):
        latent_packing_spec(tmp_path, ["transformer"], "m")
    with pytest.raises(ContractRefusal, match="latent_packing"):
        latent_packing_spec(None, ["transformer"], "m")


@pytest.mark.parametrize("p", [1, 2, 4])
def test_3898_pack_unpack_roundtrip_both_branches(p):
    """QA 3898: 4D and 5D pack/unpack round-trips bit-exact and equal across both branches for p in (1, 2, 4)."""
    import numpy as np
    try:
        import torch
    except ImportError:
        return
    try:
        from nbxtensor import Tensor
    except ImportError:
        return
    from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler as P
    from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler as T

    a = np.random.default_rng(3).standard_normal((2, 3, 8, 16)).astype(np.float32)
    v = np.random.default_rng(4).standard_normal((2, 3, 5, 8, 16)).astype(np.float32)
    x, y = P._pack_latents(torch.from_numpy(a), p), T._pack_latents(Tensor.from_numpy(a.copy(), device="cpu"), p)
    assert list(x.shape) == packed_4d_shape(a.shape, p) and np.array_equal(x.numpy(), y.numpy())
    assert np.array_equal(P._unpack_latents(x, 8, 16, 3, p).numpy(), a)
    assert np.array_equal(T._unpack_latents(y, 8, 16, 3, p).numpy(), a)
    x, y = P._pack_latents_5d(torch.from_numpy(v), p), T._pack_latents_5d(Tensor.from_numpy(v.copy(), device="cpu"), p)
    assert list(x.shape) == packed_5d_shape(v.shape, p) and np.array_equal(x.numpy(), y.numpy())
    assert np.array_equal(P._unpack_latents_5d(x, 5, 8, 16, 3, p).numpy(), v)
    assert np.array_equal(T._unpack_latents_5d(y, 5, 8, 16, 3, p).numpy(), v)
