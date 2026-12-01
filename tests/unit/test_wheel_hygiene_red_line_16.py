"""Red Line 16 hygiene gate: shipped package tree and public tests must carry zero lab paths or forbidden words."""
from pathlib import Path

from tools.check_wheel_hygiene import scan_text, scan_tree

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "src" / "neurobrix"
PRISM_TEST = REPO_ROOT / "tests" / "unit" / "prism" / "test_every_prism_strategy_builds_a_serve_plan_without_unbound_bounded.py"


def test_shipped_package_has_no_red_line_16_leaks():
    hits = scan_tree(PKG_ROOT)
    assert not hits, "Red Line 16 leaks in src/neurobrix:\n" + "\n".join(hits[:20])


def test_prism_serve_strategy_test_has_no_lab_paths_or_host_names():
    text = PRISM_TEST.read_text(encoding="utf-8")
    hits = scan_text(PRISM_TEST.name, text)
    assert "dell" not in text.lower(), "Public test must not reference internal host name"
    assert not hits, "Red Line 16 leaks in prism serve test:\n" + "\n".join(hits)


def test_hygiene_gate_and_moe_router_test_carry_no_forbidden_literals():
    gate_file = REPO_ROOT / "tools" / "check_wheel_hygiene.py"
    moe_test = REPO_ROOT / "tests" / "unit" / "runtime" / "test_the_choice_score_moe_router_fuses_and_matches_reference.py"
    for fp in (gate_file, moe_test):
        text = fp.read_text(encoding="utf-8")
        hits = scan_text(fp.name, text)
        assert not hits, f"Hygiene leak in {fp.name}:\n" + "\n".join(hits)


def test_n5_hygiene_gate_scans_sdist_and_catches_widened_words(tmp_path):
    import io, tarfile
    from tools.check_wheel_hygiene import scan_target
    sdist = tmp_path / "demo-0.0.1.tar.gz"
    payload = ("# note from " + "super" + "visor on " + "De" + "ll host\n").encode("utf-8")
    with tarfile.open(sdist, "w:gz") as tf:
        info = tarfile.TarInfo("demo-0.0.1/src/demo.py")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    hits = scan_target(sdist)
    assert len(hits) >= 2, f"Expected widened sdist hits, got: {hits}"
