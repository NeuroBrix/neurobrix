"""`FlowBindings` reads the VACE spec from the container it is built from, whoever builds it.

The flow once read `vace_control_conditioning` from a table filled only when a container was OPENED: the run opened
it, the derived census did not, so Wan2.1-VACE's control encoder was keyed at batch 1 while the run feeds it the
(inactive, reactive) pair, batch 2 (the Mac's zero-miss gate, 2026-10-04 19:19, `aten.convolution::0` conv2d_forward
(2, 3, 162, 162, ...)). The table is gone: the spec is the loop denoiser's `components/<c>/profile.json`
`config.vace_control_conditioning` (contract 2.2, amendment 18), read from the container's files by every builder.
Injection: the declaration read from anything but the container's own profile -> RED."""
import json

from neurobrix.pytorch.prism.flow_bindings import FlowBindings

TOPOLOGY = {"flow": {"type": "iterative_process", "pre_loop": ["text_encoder", "vae_encoder"],
                     "loop": {"components": ["transformer"]}, "post_loop": ["vae"]},
            "connections": [{"from": "global.image", "to": "vae_encoder.args"}]}
SPEC = {"condition_component": "vae_encoder", "z_dim": 16, "mask_channels": 64, "items_per_pass": 1}


def _container(tmp_path, config):
    comp = tmp_path / "components" / "transformer"
    comp.mkdir(parents=True)
    (comp / "profile.json").write_text(json.dumps({"config": config}))
    return tmp_path


def test_a_never_opened_container_still_binds_the_vace_pair(tmp_path):
    root = _container(tmp_path, {"vace_control_conditioning": SPEC, "vace_layers": [0, 2, 4]})
    fb = FlowBindings(TOPOLOGY, root, "a-container-nobody-opened")
    assert fb.vace_control_batch("vae_encoder") == 2
    assert fb.vace_control_batch("vae") is None


def test_a_container_without_the_declaration_binds_no_pair(tmp_path):
    root = _container(tmp_path, {})
    assert FlowBindings(TOPOLOGY, root, "another-container").vace_control_batch("vae_encoder") is None
