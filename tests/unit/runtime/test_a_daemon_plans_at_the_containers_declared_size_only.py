"""A daemon plans at load, before any request, at the size its container declares (runtime/defaults.json `height`,
`width`, contract 2.7.4) and the scale its VAE components declare (`config.vae_scale_factor`, 2.2): never at a size
derived from a built latent extent. A "from_image" container declares no size, so it is planned with none until a
request brings its image.

What this test does if the code is wrong: the first cell fails when the daemon takes anything but the declared size
and scale; the second when a from_image container is given a size it never declared."""
import json

from neurobrix.cli.commands.run import planned_size
from neurobrix.core.runtime.resolution.container_size import vae_scale_factor
from neurobrix.serving import engine


def _container(tmp_path, defaults, vae_config):
    (tmp_path / "components" / "vae").mkdir(parents=True)
    (tmp_path / "components" / "vae" / "profile.json").write_text(json.dumps({"config": vae_config}))
    return defaults, tmp_path


def test_the_daemon_plans_at_the_declared_size_and_scale(tmp_path):
    defaults, cache = _container(tmp_path, {"size_policy": "default", "height": 480, "width": 720},
                                 {"vae_scale_factor": 8, "temporal_compression_ratio": 4})
    assert (*planned_size(None, defaults, cache), vae_scale_factor(cache)) == (480, 720, 8)
    assert engine._temporal_axis({"num_frames": 81}, cache) == (81, 4)


def test_a_from_image_container_is_planned_with_no_size(tmp_path):
    defaults, cache = _container(tmp_path, {"size_policy": "from_image", "max_area": 399360, "size_multiple": 16},
                                 {"vae_scale_factor": 8})
    assert (*planned_size(None, defaults, cache), vae_scale_factor(cache)) == (None, None, 8)
    assert engine._temporal_axis({}, cache) == (None, None)
