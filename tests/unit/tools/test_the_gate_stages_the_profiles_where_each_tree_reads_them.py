"""An archived tree's loader reads the machine's generated hardware profiles where ITS engine kept them: its own
package's config/hardware/ (before GENERATED_DIR), the engine home's hardware/ (GENERATED_DIR under the home, before
the config/ layout), or the home's config/hardware/ (now, nothing to stage). The gate stages the profile there from
the one place the machine keeps it (config/hardware/), never overwriting one present.

What this test would do if the code were wrong: a loader of the home's hardware/ given no profile (red at the second
tree); a profile copied into a newer tree's package, where it is refused by name (red at the third)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from tests.unit.workshop_configuration import the_workshop_configuration  # noqa: E402
with the_workshop_configuration():
    import gate_scope as G               # noqa: E402

_LOADERS = {
    "package": "HARDWARE = Path(__file__).parent.parent.parent / 'config' / 'hardware'\n",
    "home": 'GENERATED_DIR = _engine_home() / "hardware"\n',
    "config": 'GENERATED_DIR = _config_dir() / "hardware"\n',
}


def _tree(root: Path, loader: str) -> Path:
    tree = root / "trees" / loader
    (tree / "src" / "neurobrix" / "pytorch" / "prism").mkdir(parents=True)
    (tree / "src" / "neurobrix" / "pytorch" / "prism" / "loader.py").write_text(_LOADERS[loader], encoding="utf-8")
    return tree


def test_each_tree_finds_the_machine_s_profile_where_its_loader_reads_it(tmp_path):
    home = tmp_path / "home"
    (home / "config" / "hardware").mkdir(parents=True)
    (home / "config" / "hardware" / "default.yml").write_text("machine: true\n", encoding="utf-8")
    package = _tree(tmp_path, "package")
    G.stage_generated_profiles(package, home)
    assert (package / "src" / "neurobrix" / "config" / "hardware" / "default.yml").read_text() == "machine: true\n"
    old_home_tree = _tree(tmp_path, "home")
    G.stage_generated_profiles(old_home_tree, home)
    assert (home / "hardware" / "default.yml").read_text() == "machine: true\n"
    (home / "hardware" / "default.yml").write_text("kept\n", encoding="utf-8")
    G.stage_generated_profiles(old_home_tree, home)                       # a profile present is never overwritten
    assert (home / "hardware" / "default.yml").read_text() == "kept\n"
    config = _tree(tmp_path, "config")
    G.stage_generated_profiles(config, home)
    assert not (config / "src" / "neurobrix" / "config").exists()
