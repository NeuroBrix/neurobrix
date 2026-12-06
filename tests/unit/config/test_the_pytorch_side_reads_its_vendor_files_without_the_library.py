"""The PyTorch side reads its vendor files, imports its Prism and measures its storage with no nbxtensor (red line 34).

The engine's loader merged the library's half of every vendor file (nbxtensor/backend/devices) for both branches, so a
`--compiled` or `--sequential` process loaded the library to read `config/vendors/<vendor>/<name>.yml`, and importing
the `neurobrix.pytorch.prism` package loaded it through the library's dtype widths and tiling sizes. Now the library's
half is merged on the Triton side only (`core/config/loader._parsed_vendor_file`, by the branch door's side); the keys
the PyTorch side read from it answer there by policy (`config/vendors/policies.yml`: the compiled float64 kernels, the
attention operand alignment, the MPS attention's row block), a chip file is matched by the name its device's arch
string gives it, and the package imports the library where a plan prices a width or a tile, never at its import.

The proof runs in a child process with nbxtensor and `neurobrix.triton` refused (the test process loads nbxtensor
through tests/conftest.py). `import neurobrix` still installs the library host (`_nbxtensor_host.install`, a separate
row): the child stubs that one hook and nothing else.
"""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from neurobrix import branch_door
from neurobrix.core.config import loader
from neurobrix.core.dtype.config import device_supports_fp64

SRC = Path(__file__).resolve().parents[3] / "src"
VOLTA = str(loader.CONFIG_ROOT / "vendors" / "nvidia" / "volta.yml")

_CHILD = textwrap.dedent("""
    import sys, types
    from pathlib import Path

    class Refuse:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] == "nbxtensor" or name.startswith("neurobrix.triton"):
                raise ImportError("refused R34: " + name)

    sys.meta_path.insert(0, Refuse())
    host = types.ModuleType("neurobrix._nbxtensor_host")
    host.install = lambda: None            # the library host install is a separate row
    sys.modules["neurobrix._nbxtensor_host"] = host

    import neurobrix.pytorch.prism  # noqa: F401  the package
    from neurobrix import branch_door
    from neurobrix.core.config import loader
    from neurobrix.core.runtime import io_rate
    from neurobrix.pytorch.prism.loader import load_profile

    branch_door.choose("compiled")
    profile = load_profile("v100-16g")                  # a committed profile, its devices declared to the facts twin
    assert [d.architecture for d in profile.devices] == ["volta"]
    precision = loader.get_vendor_config("nvidia", "volta")["precision"]
    assert precision["kernels_carry_fp64"]["compiled"] is True and precision["attention_operands"] == "narrowest"
    assert loader.vendor_profile_for_device("nvidia", "volta", "7.0", model="Tesla V100-SXM2-16GB") == "volta"
    assert loader.vendor_profile_for_device("apple", "apple_silicon", "0.0", model="Apple M4 Pro") == "apple_m4_pro"
    assert loader.vendor_param("apple", "apple_m4_pro", "memory", "sdpa_math_min_chunk_rows", None) == 128

    shard = Path(sys.argv[1]) / "model.safetensors"     # the storage read the first launch prices its probes at
    shard.write_bytes(b"x" * (1 << 20))
    io_rate.evict([shard])
    assert io_rate.read_seconds(sys.argv[1], 1 << 20) > 0

    loaded = sorted(m for m in sys.modules if m.split(".")[0] == "nbxtensor" or m.startswith("neurobrix.triton"))
    assert not loaded, loaded
    print("R34-OK")
""")


def test_a_pytorch_process_reads_a_committed_profile_s_vendor_files_with_no_library(tmp_path):
    out = subprocess.run([sys.executable, "-c", _CHILD, str(tmp_path)], capture_output=True, text=True,
                         env={"PYTHONPATH": str(SRC), "CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin",
                              "NEUROBRIX_HOME": str(tmp_path / "home")},
                         cwd=str(tmp_path), timeout=300)
    assert out.returncode == 0 and "R34-OK" in out.stdout, out.stdout[-2000:] + out.stderr[-4000:]


def test_the_library_s_half_is_merged_on_the_triton_side_only():
    triton, pytorch = loader._parsed_vendor_file(VOLTA, "triton"), loader._parsed_vendor_file(VOLTA, "pytorch")
    assert triton["compute_capability"] == "7.0" and triton["precision"]["attention_operands"] == "narrowest"
    assert "compute_capability" not in pytorch and "attention_operands" not in pytorch["precision"]
    assert set(pytorch) <= set(triton)                  # the engine's half, whole, on both sides
    assert all(triton["memory"][k] == v for k, v in pytorch["memory"].items())


@pytest.mark.parametrize("path", sorted(p for p in (loader.CONFIG_ROOT / "vendors").glob("*/*.yml")
                                        if p.parent.name != "cpu"), ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_the_policies_answer_the_pytorch_side_as_the_library_s_half_did(path, monkeypatch):
    """What the PyTorch side read of the library's half, answered by policy: the compiled float64 answer and the
    attention operand alignment of every vendor file, and the row block where its compiled attention writes its
    scores, alike on both sides."""
    vendor, stem = path.parent.name, path.stem
    seen = {}
    for side in ("triton", "pytorch"):
        monkeypatch.setattr(branch_door, "_CHOSEN", [side])
        cfg = loader.get_vendor_config(vendor, stem)
        memory = cfg.get("memory") or {}
        seen[side] = (device_supports_fp64("gpu", vendor, stem), cfg["precision"]["attention_operands"],
                      memory.get("sdpa_math_min_chunk_rows") if memory.get("compiled_sdpa_full_scores") else None)
    assert seen["pytorch"] == seen["triton"]


def test_a_process_that_chose_no_branch_is_refused_its_vendor_files_by_name():
    """No branch chosen and no prism loader's declaration: which half of a vendor file to read is unknown, so the read
    is refused by name — never the engine's half alone in silence, never the Triton side by default (ORCH 06/12)."""
    assert branch_door.chosen() is None and loader._DECLARED_TO[0] is None      # tests/conftest.py resets both
    with pytest.raises(RuntimeError, match="NO BRANCH CHOSEN"):
        loader._side()
    with pytest.raises(RuntimeError, match="NO BRANCH CHOSEN"):
        loader.get_vendor_config("nvidia", "volta")


def test_a_prism_loader_s_declaration_names_the_side(monkeypatch):
    from neurobrix.pytorch.prism import hardware_facts as torch_side
    from neurobrix.triton.prism import hardware_facts as triton_side
    for twin, side in ((torch_side, "pytorch"), (triton_side, "triton")):
        monkeypatch.setattr(loader, "_DECLARED_TO", [twin])
        assert loader._side() == side
