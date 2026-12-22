"""A PyTorch compiled overflow component plans without Triton-only helpers (R34 PR1 regression).

Sana 1600M 1024px on a 16 GB V100 (`mode="compiled"`) enters `_compute_memory`'s
`ap.overflow_ops` branch for its VAE (2 048 MB activation peak). PR1 removed the
`_engine_of` import in `neurobrix.pytorch.prism.solver` while leaving an
`_engine_of(...) == "triton"` guard at the `f2a_uids` assignment, turning every
compiled overflowing component into `PlanNotComputable` (`NameError: name '_engine_of'
is not defined`).

SEEN RED on e991c2e45:
  * test_a_compiled_overflow_component_plans_with_empty_f2a_uids -> PlanNotComputable (NameError: _engine_of)
  * test_sana_1024px_compiled_plans_on_v100_16gb -> PlanNotComputable (NameError: _engine_of)

Run: CUDA_VISIBLE_DEVICES= PYTHONPATH=src:. python -m pytest -q \
     tests/unit/prism/test_a_compiled_overflow_component_plans_without_triton_helpers.py
"""
from __future__ import annotations

import json
from pathlib import Path

from neurobrix.nbx import NBXContainer
from neurobrix.pytorch.prism import InputConfig, PrismSolver
from tests.unit.prism._graph import as_graph
from tests.unit.prism._pinned_machine import (
    V100_16GB,
    container_root,
    pin_dedicated_card,
    pin_host,
    pin_no_calibration,
    profile,
)


def _make_overflow_vae_container(root: Path) -> Path:
    """Build a minimal extracted v0.2 image container whose `vae` triggers `ap.overflow_ops`."""
    cdir = root / "Synth-Overflow-VAE"
    comp = cdir / "components" / "vae"
    (comp / "weights").mkdir(parents=True)
    (cdir / "runtime").mkdir(parents=True)

    (cdir / "manifest.json").write_text(json.dumps({
        "nbx_container_version": "0.2",
        "model_name": "Synth-Overflow-VAE",
        "family": "image",
        "dtype": "float32",
        "components": {"vae": {"type": "neural", "backbone": "vae", "blocks": 0, "globals": 1}},
    }))
    (cdir / "topology.json").write_text(json.dumps({
        "flow": {"type": "iterative_process", "pre_loop": [], "loop": {"components": []}, "post_loop": ["vae"]},
    }))
    (cdir / "runtime" / "variables.json").write_text("{}")
    (cdir / "runtime" / "defaults.json").write_text("{}")

    # Single op whose output is [1, 1800, 1024, 1024] (2 GiB in float32), exceeding V100-16GB's op_budget_fraction
    # so `ap.overflow_ops` is populated while still fitting whole on a dedicated 16 GB card.
    dag = as_graph({
        "tensors": {
            "x": {"shape": [1, 1800, 1024, 1024], "dtype": "float32"},
            "y": {"shape": [1, 1800, 1024, 1024], "dtype": "float32"},
        },
        "ops": {
            "aten.silu::0": {
                "op_uid": "aten.silu::0",
                "op_type": "aten::silu",
                "input_tensor_ids": ["x"],
                "output_tensor_ids": ["y"],
            },
        },
        "execution_order": ["aten.silu::0"],
        "input_tensor_ids": ["x"],
        "output_tensor_ids": ["y"],
    })
    (comp / "graph.json").write_text(json.dumps(dag))
    (comp / "profile.json").write_text(json.dumps({"config": {"creator_dtype": "float32"}}))
    (comp / "runtime.json").write_text("{}")
    (comp / "neurotax_map.json").write_text("{}")
    (comp / "weights_index.json").write_text(json.dumps({"tensors": {}}))
    return cdir


def test_a_compiled_overflow_component_plans_with_empty_f2a_uids(monkeypatch, tmp_path):
    """Compiled mode with `ap.overflow_ops` non-empty plans cleanly without `_engine_of`."""
    pin_dedicated_card(monkeypatch, 16151, 306, "v100-16gb card 0")
    pin_host(monkeypatch, 257530, 200000, "dell host")
    pin_no_calibration(monkeypatch)

    container = NBXContainer.load(str(_make_overflow_vae_container(tmp_path)))
    plan = PrismSolver().solve_smart(
        container,
        profile(V100_16GB),
        InputConfig(batch_size=1, height=1024, width=1024),
        mode="compiled",
    )
    assert plan.strategy == "single_gpu"
    assert plan.component_memory["vae"].activation_profiled is True


def test_sana_1024px_compiled_plans_on_v100_16gb(monkeypatch):
    """Real Sana 1600M 1024px (0.2) on V100-16GB compiled: regression for solver.py `_engine_of` NameError."""
    pin_dedicated_card(monkeypatch, 16151, 306, "v100-16gb card 0")
    pin_host(monkeypatch, 257530, 200000, "dell host")
    pin_no_calibration(monkeypatch)

    container = NBXContainer.load(str(container_root("Sana_1600M_1024px_MultiLing")))
    plan = PrismSolver().solve_smart(
        container,
        profile(V100_16GB),
        InputConfig(batch_size=1, height=1024, width=1024),
        mode="compiled",
    )
    assert plan.strategy == "single_gpu"
    assert plan.component_memory["vae"].activation_profiled is True
