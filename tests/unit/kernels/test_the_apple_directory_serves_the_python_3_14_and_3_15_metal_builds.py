"""The Apple M4 Pro directory is proven under one generator; the Metal builds shipped for Python 3.14 (the published
pair, its backend built for cp314) and Python 3.15 (Triton admitted to 3.15, the torch bridge optional) identify
differently, so without an alias they would be served no certified setting and sweep at runtime. Each is aliased, one
hop, to the directory's generator, on the evidence that every distinct compiled variant of the directory generates
byte-identical code under them; the shipped alias file passes its own gate."""
import json
from pathlib import Path

from nbxtensor.ops import autotune_certified as C

DIR = Path(__file__).resolve().parents[3] / "src/neurobrix/config/autotune/apple/apple_m4_pro"
DIRECTORY_GENERATOR = ("3.8.0+git4a15f415.nbx1", "mps", "content-0c61dc742284af40")
SHIPPED_BUILDS = {
    "cp314": ("3.8.0+git4a15f415.nbx1", "mps", "content-89a03e7271611c39"),
    "cp315": ("3.8.0+git12d320ee.nbx1", "mps", "content-1e0fc82be5e1b164"),
}


def _aliases():
    return json.loads((DIR / C.GENERATOR_ALIASES).read_text(encoding="utf-8"))


def _ident(d):
    return (d["triton"], d["name"], d["backend_hash"])


def test_the_shipped_alias_file_passes_its_gate():
    assert C.validate_generator_aliases(_aliases(), DIR) == []


def test_each_shipped_python_build_is_aliased_one_hop_to_the_directory_generator():
    by_from = {_ident(a["from"]): _ident(a["to"]) for a in _aliases()["aliases"]}
    for py, ident in SHIPPED_BUILDS.items():
        assert by_from.get(ident) == DIRECTORY_GENERATOR, f"{py} build {ident} is not aliased to the directory"


def test_each_new_alias_names_evidence_that_exists_with_its_sha256():
    import hashlib
    repo = DIR.parents[5]
    targets = [a for a in _aliases()["aliases"] if _ident(a["from"]) in SHIPPED_BUILDS.values()]
    assert sorted(_ident(a["from"]) for a in targets) == sorted(SHIPPED_BUILDS.values()), "an alias of a shipped build is missing"
    for a in targets:
        ev = a["evidence"]
        path = repo / ev["path"]
        assert path.exists(), path
        assert hashlib.sha256(path.read_bytes()).hexdigest() == ev["sha256"]
