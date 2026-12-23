"""A container's `components/<name>/profile.json` carrying `config.cfg_formula` (contract 2.2), for tests that run a
CFG engine: the guidance combination is the component's declared fact, so a test's container declares it."""
import json
import tempfile
from pathlib import Path

_DIRS = []   # each TemporaryDirectory lives as long as the test process, then is removed


def profiled_cache(*components: str, formula: str = "uncond_plus_scale_diff",
                   schedule: str = "constant") -> str:
    """A fresh container folder whose `components` each declare `formula` and `schedule`; its path."""
    tmp = tempfile.TemporaryDirectory(prefix="nbx_cfg_profile_")
    _DIRS.append(tmp)
    for name in components:
        d = Path(tmp.name) / "components" / name
        d.mkdir(parents=True)
        (d / "profile.json").write_text(json.dumps({"config": {"cfg_formula": formula, "guidance_schedule": schedule}}), encoding="utf-8")
    return tmp.name
