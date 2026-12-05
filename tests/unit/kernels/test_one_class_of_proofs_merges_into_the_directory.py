"""Two card classes are re-proven in parallel into two trees, and one class's
proofs are carried back without touching the other's.

Two certifiers may not write one file (2026-09-16: two cards shared a kernel
file and the second died on a rename). Each class writes its own tree; this
merge puts a class's proof into the destination's slot for that class and
leaves everything else alone.

Injection: the variant slot written unconditionally (ignoring which class the
destination's primary proof carries) → the 16 GB primary was overwritten by a
32 GB proof and the first test caught it."""
import json
import subprocess
import sys
from pathlib import Path

from nbxtensor.ops.autotune_certified import BITS_EPOCH

TOOL = Path(__file__).resolve().parents[3] / "tools" / "merge_certified_class.py"


def _entry(cls, ver, config="A"):
    return {"config": {"BLOCK_M": config},
            "proof": {"backend": {"triton": ver, "name": "cuda"},
                      "machine": {"device": {"memory_mb": cls * 1024}}, "bits_epoch": BITS_EPOCH},
            "excluded": []}


def _file(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"format": "nbx-autotune-certified/1", "vendor": "nvidia",
                                "profile": "volta", "kernel": "k", "dtype": "fp32",
                                "entries": entries}))


def _run(src, dst, cls, apply=True, replace=False):
    cmd = [sys.executable, str(TOOL), "--from", str(src), "--into", str(dst), "--class", str(cls)]
    if apply:
        cmd.append("--apply")
    if replace:
        cmd.append("--replace-generator")   # these tests retire the previous generator on purpose
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_the_class_lands_in_its_own_slot_and_the_other_class_is_untouched(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _file(src / "k.fp32.json", {"key1": _entry(32, "3.8.0", "NEW32")})
    _file(dst / "k.fp32.json", {"key1": _entry(16, "3.8.0", "OLD16")})
    rec = _run(src, dst, 32)
    assert rec["files"][0]["moved"] == 1
    out = json.loads((dst / "k.fp32.json").read_text())["entries"]["key1"]
    assert out["config"]["BLOCK_M"] == "OLD16", "the 16 GB primary was overwritten"
    assert out["variants"]["32g"]["config"]["BLOCK_M"] == "NEW32"


def test_a_destination_whose_primary_is_that_class_takes_the_new_proof(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _file(src / "k.fp32.json", {"key1": _entry(32, "3.8.0", "NEW")})
    _file(dst / "k.fp32.json", {"key1": _entry(32, "3.6.0", "OLD")})
    _run(src, dst, 32, replace=True)
    out = json.loads((dst / "k.fp32.json").read_text())["entries"]["key1"]
    assert out["config"]["BLOCK_M"] == "NEW"
    assert out["proof"]["backend"]["triton"] == "3.8.0"


def test_a_key_only_in_the_source_is_copied_and_one_without_that_class_is_skipped(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _file(src / "k.fp32.json", {"new": _entry(32, "3.8.0"), "other": _entry(16, "3.8.0")})
    _file(dst / "k.fp32.json", {"kept": _entry(16, "3.6.0")})
    rec = _run(src, dst, 32)
    out = json.loads((dst / "k.fp32.json").read_text())["entries"]
    assert set(out) == {"kept", "new"} and rec["files"][0]["source_without_that_class"] == 1


def test_without_apply_nothing_is_written(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _file(src / "k.fp32.json", {"key1": _entry(32, "3.8.0", "NEW")})
    _file(dst / "k.fp32.json", {"key1": _entry(16, "3.6.0", "OLD")})
    before = (dst / "k.fp32.json").read_text()
    _run(src, dst, 32, apply=False)
    assert (dst / "k.fp32.json").read_text() == before


def _run_expecting_refusal(src, dst, cls):
    cmd = [sys.executable, str(TOOL), "--from", str(src), "--into", str(dst), "--class", str(cls)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r


def test_a_destination_one_level_above_the_kernel_files_is_refused(tmp_path):
    """The silently wrong invocation, made loud.

    The certified directory is `autotune/<vendor>/<profile>/<kernel>.<dtype>.json` and a side
    tree written by `certify --out` is FLAT, so `--into .../config/autotune` is a plausible
    thing to type. Without this door every key reads as absent, the summary says
    `moved: 0, added: 4641` — which looks like a successful FIRST merge — and the tool writes
    flat files at the autotune root that serve no card while the real directory is untouched.
    Caught by a dry run against the live trees on 2026-09-16, before the real merge.

    Injection: the refusal removed → this returns 0 and writes `k.fp32.json` at the root.
    """
    src, root = tmp_path / "src", tmp_path / "autotune"
    _file(src / "k.fp32.json", {"key1": _entry(32, "3.8.0", "NEW32")})
    _file(root / "nvidia" / "volta" / "k.fp32.json", {"key1": _entry(16, "3.8.0", "OLD16")})
    r = _run_expecting_refusal(src, root, 32)
    assert r.returncode != 0, f"the wrong destination was accepted: {r.stdout[:300]}"
    said = r.stdout + r.stderr
    assert "holds no kernel file" in said
    assert str(root / "nvidia" / "volta") in said, "the refusal must name what was meant"
    assert not (root / "k.fp32.json").exists(), "nothing may be written at the wrong level"
    assert json.loads((root / "nvidia" / "volta" / "k.fp32.json").read_text()
                      )["entries"]["key1"]["config"]["BLOCK_M"] == "OLD16"


def test_the_right_destination_still_merges(tmp_path):
    """The half that keeps the door from being a wall: the nested path works."""
    src, root = tmp_path / "src", tmp_path / "autotune"
    _file(src / "k.fp32.json", {"key1": _entry(32, "3.8.0", "NEW32")})
    _file(root / "nvidia" / "volta" / "k.fp32.json", {"key1": _entry(16, "3.8.0", "OLD16")})
    rec = _run(src, root / "nvidia" / "volta", 32)
    assert rec["files"][0]["moved"] == 1 and rec["files"][0]["added"] == 0


def test_a_destination_with_nothing_under_it_says_so_rather_than_guessing(tmp_path):
    src, empty = tmp_path / "src", tmp_path / "empty"
    _file(src / "k.fp32.json", {"key1": _entry(32, "3.8.0", "NEW32")})
    empty.mkdir()
    r = _run_expecting_refusal(src, empty, 32)
    assert r.returncode != 0
    assert "Nothing below it holds kernel files" in (r.stdout + r.stderr)


def _entry_gen(cls, ver, config="A"):
    """An entry whose proof names a generator and a memory class."""
    return _entry(cls, ver, config)


def test_a_stale_snapshot_may_not_write_over_a_newer_proof(tmp_path):
    """The hazard a SEEDED side tree creates, closed before the two 32 GB trees were merged.

    A freed card is given its class-mate's remaining work by copying the tree that class-mate is
    still filling, so `--reprove-generator` skips what is already ranked. The copy is a SNAPSHOT:
    every key the live tree re-proves after the seed is older in the copy. Merging the copy back
    afterwards would write the older proof over the newer one, and `moved` would count it as a
    success — nothing else looks.

    Injection: the generator comparison removed → the 3.6.0 proof lands and this fails.
    """
    src, dst = tmp_path / "src", tmp_path / "dst"
    _file(src / "k.fp32.json", {"key1": _entry_gen(32, "3.6.0", "STALE")})
    _file(dst / "k.fp32.json", {"key1": _entry_gen(32, "3.8.0", "FRESH")})
    rec = _run(src, dst, 32, replace=True)
    assert rec["files"][0]["kept_newer_in_destination"] == 1, rec["files"][0]
    assert rec["files"][0]["moved"] == 0
    out = json.loads((dst / "k.fp32.json").read_text())["entries"]["key1"]
    assert out["config"]["BLOCK_M"] == "FRESH", "a newer proof was overwritten by a staler one"


def test_the_same_generator_still_moves(tmp_path):
    """Two valid proofs of one key under one generator: either may win, and refusing both would
    make the second source's work unmergeable."""
    src, dst = tmp_path / "src", tmp_path / "dst"
    _file(src / "k.fp32.json", {"key1": _entry_gen(32, "3.8.0", "FROM_SRC")})
    _file(dst / "k.fp32.json", {"key1": _entry_gen(32, "3.8.0", "IN_DST")})
    rec = _run(src, dst, 32)
    assert rec["files"][0]["moved"] == 1 and rec["files"][0]["kept_newer_in_destination"] == 0


def test_a_newer_proof_still_lands_on_an_older_one(tmp_path):
    """The direction the merge exists for."""
    src, dst = tmp_path / "src", tmp_path / "dst"
    _file(src / "k.fp32.json", {"key1": _entry_gen(32, "3.8.0", "NEW")})
    _file(dst / "k.fp32.json", {"key1": _entry_gen(32, "3.6.0", "OLD")})
    rec = _run(src, dst, 32, replace=True)
    assert rec["files"][0]["moved"] == 1
    out = json.loads((dst / "k.fp32.json").read_text())["entries"]["key1"]
    assert out["config"]["BLOCK_M"] == "NEW"


def test_the_other_class_slot_is_compared_on_its_own(tmp_path):
    """The destination's PRIMARY is 16 GB and its 32 GB variant is what this merge touches, so
    the comparison must read the variant and not the primary's generator."""
    src, dst = tmp_path / "src", tmp_path / "dst"
    _file(src / "k.fp32.json", {"key1": _entry_gen(32, "3.6.0", "STALE32")})
    d = _entry_gen(16, "3.6.0", "PRIMARY16")
    d["variants"] = {"32g": _entry_gen(32, "3.8.0", "FRESH32")}
    _file(dst / "k.fp32.json", {"key1": d})
    rec = _run(src, dst, 32, replace=True)
    assert rec["files"][0]["kept_newer_in_destination"] == 1, rec["files"][0]
    out = json.loads((dst / "k.fp32.json").read_text())["entries"]["key1"]
    assert out["variants"]["32g"]["config"]["BLOCK_M"] == "FRESH32"
    assert out["config"]["BLOCK_M"] == "PRIMARY16", "the other class's primary must not move"


# --- a new generator's proofs filed BESIDE the previous generator's (--generator) ---------------------------------
# A triton 3.9.0 campaign merged into the shipped 3.8.0 directory must keep the 3.8.0 certificates: an install whose
# Python resolves triton 3.8.0 is served them. The class-slot merge replaces the class head (a swept key's draft holds
# only its 3.9.0 proof): measured on the volta tree 2026-12-05, a 32 GB key kept ['triton 3.9.0'] and lost 3.8.0.

def _run_gen(src, dst, cls, gen):
    cmd = [sys.executable, str(TOOL), "--from", str(src), "--into", str(dst), "--class", str(cls), "--generator", gen,
           "--apply"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _generators(entry, cls):
    from nbxtensor.ops import autotune_certified as C
    head = C.entry_for_memory_gb(entry, cls)
    return sorted(C.proof_backend(p) for c in C.class_certifications(head) for p in C.certification_proofs(c))


def test_a_new_generator_is_filed_beside_the_previous_one_never_over_it(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _file(src / "k.fp32.json", {"key1": _entry(32, "3.9.0", "NEW"), "key2": _entry(32, "3.9.0", "N2")})
    _file(dst / "k.fp32.json", {"key1": _entry(32, "3.8.0", "OLD")})
    rec = _run_gen(src, dst, 32, "triton 3.9.0")
    assert rec["files"][0]["filed_beside"] == 2
    out = json.loads((dst / "k.fp32.json").read_text())["entries"]
    assert _generators(out["key1"], 32) == ["triton 3.8.0", "triton 3.9.0"], "the 3.8.0 certificate was replaced"
    assert _generators(out["key2"], 32) == ["triton 3.9.0"]


def test_the_generator_merge_carries_no_other_generator(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _file(src / "k.fp32.json", {"key1": _entry(32, "3.8.0", "STALE")})
    _file(dst / "k.fp32.json", {"key1": _entry(32, "3.8.0", "OLD")})
    rec = _run_gen(src, dst, 32, "triton 3.9.0")
    assert rec["files"][0]["source_without_that_generator"] == 1
    out = json.loads((dst / "k.fp32.json").read_text())["entries"]["key1"]
    assert out["config"]["BLOCK_M"] == "OLD"


def test_without_generator_a_merge_that_would_replace_another_generator_is_refused(tmp_path):
    # the class-slot merge replaces the class head: over another generator's certification it would retire it for
    # every install still on that generator, so it is refused unless --replace-generator says so; nothing written
    src, dst = tmp_path / "src", tmp_path / "dst"
    _file(src / "k.fp32.json", {"key1": _entry(32, "3.9.0", "NEW")})
    _file(dst / "k.fp32.json", {"key1": _entry(32, "3.8.0", "OLD")})
    before = (dst / "k.fp32.json").read_text()
    r = subprocess.run([sys.executable, str(TOOL), "--from", str(src), "--into", str(dst), "--class", "32", "--apply"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "--generator" in r.stderr and "--replace-generator" in r.stderr, r.stderr
    assert (dst / "k.fp32.json").read_text() == before
