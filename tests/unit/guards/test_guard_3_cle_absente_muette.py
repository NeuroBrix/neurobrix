"""Guard 3 (cle_absente_muette): strict contract reads, semantic baseline, and zero swallowed ContractRefusal.

Covers the recurring family (3 lessons: #3842, #3898, #3899):
- Intraprocedural `.get(...)` on container dicts (`component_config`, `read_member`, `load_manifest`, `read_manifest`,
  and `pkg.defaults` / `*.pkg.defaults` / `*._pkg.defaults`), including aliases, annotated assignments, nested
  subscripts, and direct subscripts on calls, is rejected outside `container_contract.py`.
- Canonical optional key form (`if key in config:` then `read_fact(...)`) is accepted.
- Any `except` handler catching `ContractRefusal` without unconditionally re-raising it is rejected.
- Semantic baseline (`file::qualname::key` + count) is immune to shifted line numbers from added comments,
  and catches a new `.get` even on a line that already has a baseline entry.
"""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import lesson_guards  # noqa: E402


def test_no_new_dot_get_on_container_reader_dicts():
    base = lesson_guards.load_baseline()
    now = lesson_guards.check_container_gets()
    new_offenders, stale = lesson_guards.compare_against_baseline(now, base.get("container_gets", {}))
    assert new_offenders == [], "New .get() on container dicts outside read_fact:\n" + "\n".join(new_offenders)
    assert stale == [], "Fixed container .get() still in baseline (run tools/lesson_guards.py --update):\n" + "\n".join(stale)


def test_optional_key_if_in_config_then_read_fact_is_accepted(tmp_path):
    """Canonical optional contract key form (`core/cfg_steps.py:134`): `if key in config:` then `read_fact`."""
    pkg = tmp_path / "src" / "neurobrix"
    pkg.mkdir(parents=True)
    good = pkg / "optional_reader.py"
    good.write_text(
        "from neurobrix.core.config.container_contract import component_config, read_fact\n"
        "def guides_at(cache_path, component, scale):\n"
        "    config, where = component_config(cache_path, component)\n"
        "    if 'cfg_active_above' in config:\n"
        "        return float(scale) > read_fact(config, 'cfg_active_above', where=where, kind=float)\n"
        "    return False\n",
        encoding="utf-8",
    )
    assert lesson_guards.check_container_gets(pkg_root=pkg, repo_root=tmp_path) == {}


def test_mutation_all_intraprocedural_forms_and_pkg_defaults_are_caught(tmp_path):
    """Covers all 6 intraprocedural forms including alias, subscript, annotated assign, call[0], and pkg.defaults.get."""
    pkg = tmp_path / "src" / "neurobrix"
    pkg.mkdir(parents=True)
    bad = pkg / "reader.py"
    bad.write_text(
        "from neurobrix.core.config.container_contract import component_config, read_member\n"
        "def forms(cache_path, pkg):\n"
        "    cfg, _ = component_config(cache_path, 'denoiser')\n"
        "    a = cfg.get('latent_packing')\n"
        "    alias = cfg\n"
        "    b = alias.get('from_alias')\n"
        "    c = cfg['vae'].get('nested_key')\n"
        "    d = component_config(cache_path, 'vae')[0].get('direct_sub')\n"
        "    ann: dict = read_member(cache_path / 'x.json')\n"
        "    e = ann.get('annotated_key')\n"
        "    f = pkg.defaults.get('max_tokens')\n"
        "    return (a, b, c, d, e, f)\n",
        encoding="utf-8",
    )
    findings = lesson_guards.check_container_gets(pkg_root=pkg, repo_root=tmp_path)
    expected_keys = {
        "src/neurobrix/reader.py::forms::'latent_packing'",
        "src/neurobrix/reader.py::forms::'from_alias'",
        "src/neurobrix/reader.py::forms::'nested_key'",
        "src/neurobrix/reader.py::forms::'direct_sub'",
        "src/neurobrix/reader.py::forms::'annotated_key'",
        "src/neurobrix/reader.py::forms::'max_tokens'",
    }
    assert set(findings.keys()) == expected_keys


def test_semantic_baseline_survives_comment_shift_and_catches_different_key_on_same_line(tmp_path):
    pkg = tmp_path / "src" / "neurobrix"
    pkg.mkdir(parents=True)
    mod = pkg / "shift.py"
    mod.write_text(
        "def f(pkg):\n"
        "    return pkg.defaults.get('old_key')\n",
        encoding="utf-8",
    )
    now1 = lesson_guards.check_container_gets(pkg_root=pkg, repo_root=tmp_path)
    base = {k: {"count": len(v), "brick": "test", "reason": "r"} for k, v in now1.items()}

    # Adding comments at the top shifts line numbers -> 0 new offenders, 0 stale
    mod.write_text(
        "# comment 1\n# comment 2\n"
        "def f(pkg):\n"
        "    return pkg.defaults.get('old_key')\n",
        encoding="utf-8",
    )
    now2 = lesson_guards.check_container_gets(pkg_root=pkg, repo_root=tmp_path)
    assert lesson_guards.compare_against_baseline(now2, base) == ([], [])

    # Adding a DIFFERENT .get on the same line -> caught!
    mod.write_text(
        "# comment 1\n# comment 2\n"
        "def f(pkg):\n"
        "    return pkg.defaults.get('old_key') or pkg.defaults.get('new_key')\n",
        encoding="utf-8",
    )
    now3 = lesson_guards.check_container_gets(pkg_root=pkg, repo_root=tmp_path)
    new_off, stale = lesson_guards.compare_against_baseline(now3, base)
    assert len(new_off) == 1 and "'new_key'" in new_off[0] and stale == []


def test_no_new_swallowed_contract_refusal():
    base = lesson_guards.load_baseline()
    now = lesson_guards.check_swallowed_contract_refusal()
    new_offenders, stale = lesson_guards.compare_against_baseline(now, base.get("swallowed_contract_refusal", {}))
    assert new_offenders == [], "New except swallowing ContractRefusal:\n" + "\n".join(new_offenders)
    assert stale == [], "Fixed swallowed ContractRefusal still in baseline (run tools/lesson_guards.py --update):\n" + "\n".join(stale)


def test_mutation_swallowed_contract_refusal_is_caught(tmp_path):
    """Swallowing ContractRefusal (alone or in a tuple) is rejected; explicit re-raise is accepted."""
    pkg = tmp_path / "src" / "neurobrix"
    pkg.mkdir(parents=True)
    sample = pkg / "refusal_sample.py"
    sample.write_text(
        "from neurobrix.core.config.container_contract import ContractRefusal\n"
        "def ok(fn):\n"
        "    try:\n"
        "        return fn()\n"
        "    except ContractRefusal:\n"
        "        raise\n"
        "    except RuntimeError:\n"
        "        return None\n"
        "def bad_tuple(fn):\n"
        "    for _ in range(1):\n"
        "        try:\n"
        "            return fn()\n"
        "        except (ContractRefusal, KeyError):\n"
        "            continue\n"
        "def bad_direct(fn):\n"
        "    try:\n"
        "        return fn()\n"
        "    except ContractRefusal:\n"
        "        return None\n",
        encoding="utf-8",
    )
    findings = lesson_guards.check_swallowed_contract_refusal(pkg_root=pkg, repo_root=tmp_path)
    assert set(findings.keys()) == {
        "src/neurobrix/refusal_sample.py::bad_tuple::(ContractRefusal, KeyError)",
        "src/neurobrix/refusal_sample.py::bad_direct::ContractRefusal",
    }
