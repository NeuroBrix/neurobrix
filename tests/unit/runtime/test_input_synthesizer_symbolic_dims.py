"""Unit tests for #3541: InputSynthesizer._symbolic_dims direct graph.json lookup."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from neurobrix.core.runtime.resolution.input_synthesizer import InputSynthesizer


def test_symbolic_dims_reads_direct_input_tensor_spec_even_when_topology_shape_differs():
    dag = {
        "input_tensor_ids": ["input::inputs_embeds", "input::visual_pos_masks"],
        "symbolic_context": {
            "symbols": {
                "s0": {"name": "batch", "trace_value": 13, "source": "input::inputs_embeds::dim_0"},
                "s1": {"name": "seq_len", "trace_value": 23, "source": "input::inputs_embeds::dim_1"},
            }
        },
        "tensors": {
            "input::inputs_embeds": {
                "shape": [13, 23, 2048],
                "input_name": "inputs_embeds",
                "symbolic_shape": {"dims": [{"type": "symbol", "id": "s0"}, {"type": "symbol", "id": "s1"}, 2048]},
            },
            "input::visual_pos_masks": {
                "shape": [13, 23, 2048],
                "input_name": "visual_pos_masks",
                "symbolic_shape": {"dims": [{"type": "symbol", "id": "s0"}, {"type": "symbol", "id": "s1"}, 2048]},
            },
        },
    }
    topo = {
        "components": {
            "thinker.model": {
                "shapes": {
                    "inputs_embeds": [10, 23, 2048],
                    "visual_pos_masks": [10, 23, 2048],
                }
            }
        }
    }
    synth = InputSynthesizer(topo, SimpleNamespace(resolved={}, mode="triton"), SimpleNamespace(components={}), {}, executors={"thinker.model": SimpleNamespace(_dag=dag)})
    assert synth._symbolic_dims("thinker.model", "visual_pos_masks") == {0, 1}

    mask = np.zeros((1, 214, 2048), dtype=bool)
    out = synth.apply_shape_transforms("thinker.model", {"visual_pos_masks": mask})
    assert out["visual_pos_masks"].shape == (1, 214, 2048)
