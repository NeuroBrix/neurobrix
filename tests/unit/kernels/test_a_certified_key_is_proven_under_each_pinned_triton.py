"""A key a certification files is proven under each triton the engine pins, not only under the one running.

The engine pins `triton~=3.8.0` below Python 3.15 and `triton==3.9.0` from 3.15 and serves a setting only to the
generator that proved it; 264 Volta keys filed under 3.8.0 alone were unserved under 3.9.0
(`test_every_entry_on_disk_is_served_under_each_pinned_generator`). The certifier now names an interpreter for every
other pinned generator at entry (or `--one-generator`, deliberately) and re-proves there every key it filed that is
still unserved there (`certify_generators.GeneratorCover`). Card-less: the interpreters are answered by a fake run.

SEEN RED, each restored:
- `GeneratorCover.note` with its body replaced by `return`: `test_a_key_filed_under_one_generator_is_reproven_under_the_other`.
- `bind` with its `if missing: raise` removed: `test_a_pass_without_the_other_generators_interpreter_is_refused`.
- `PINNED_GENERATORS = ("triton 3.8.0",)`: `test_the_certifier_pins_the_generators_pyproject_pins`.
- `_BoundedWriter.add` with its `if self.generators is not None:` made `if False:` (QA 3374 M6, moved with the wiring):
  `test_the_pass_s_writer_binds_the_cover_and_owes_each_key_it_files`.
- `_BoundedWriter.__init__` without its bind: the same test.
- `reprove_after` returning True at once, or True whatever the re-proof rc:
  `test_after_the_pass_the_owed_keys_are_reproven_and_a_failed_reproof_is_said_by_name`.
- `cover_for` giving an epoch re-prove a cover: `test_an_epoch_reprove_owes_nothing_and_any_other_pass_has_a_cover_with_the_named_interpreters`.

Run: CUDA_VISIBLE_DEVICES= PYTHONPATH=src python -m pytest tests/unit/kernels/test_a_certified_key_is_proven_under_each_pinned_triton.py
"""
from __future__ import annotations

import types
from pathlib import Path

import pytest
from nbxtensor.ops import autotune_certified as C

from neurobrix.triton.kernels import certify_generators as G
from neurobrix.triton.kernels.autotune_certify import certify

from .test_a_certified_setting_is_served_only_to_the_compiler_that_proved_it import _pinned_generators

_A, _B = G.PINNED_GENERATORS[0], G.PINNED_GENERATORS[-1]


def _entry(triton_version, variants=None):
    """An entry proven under the CUDA triton `triton_version` (the backend the pins are lines of), with no card."""
    e = {"config": {"kwargs": {"BLOCK_M": 32}, "num_warps": 2, "num_stages": 4},
         "proof": {"date": "2026-12-15T00:00:00+00:00", "backend": {"name": "cuda", "triton": triton_version},
                   "machine": {"device": {"memory_mb": 16384}}, "deviation": 1e-7, "tolerance": 1e-4}}
    if variants:
        e["variants"] = variants
    return e


class _Run:
    """subprocess.run, card-less: an interpreter answers the generator its path names; a certify command is recorded."""

    def __init__(self, runs: dict, rc: int = 0):
        self.runs, self.rc, self.calls = runs, rc, []

    def __call__(self, cmd, **kw):
        self.calls.append(list(cmd))
        if cmd[1] == "-c":
            return types.SimpleNamespace(returncode=0, stdout=self.runs[cmd[0]] + "\n", stderr="")
        return types.SimpleNamespace(returncode=self.rc, stdout="", stderr="")


def _python(tmp_path: Path, name: str) -> str:
    p = tmp_path / name
    p.write_text("")
    return str(p)


def test_the_certifier_pins_the_generators_pyproject_pins():
    """The pins are recorded once in the engine (it reads no pyproject at run time); this keeps them one list."""
    assert set(G.PINNED_GENERATORS) == _pinned_generators()


def test_a_pass_without_the_other_generators_interpreter_is_refused(tmp_path):
    if len(G.PINNED_GENERATORS) < 2:
        pytest.skip("one pinned generator: nothing is owed")
    same = _python(tmp_path, "same")
    cover = G.GeneratorCover([same], run=_Run({same: _A}))
    with pytest.raises(RuntimeError, match=f"also pins {_B}"):
        cover.bind(_A)
    G.GeneratorCover([], one_generator=True, run=_Run({})).bind(_A)          # the deliberate opening
    G.GeneratorCover([], run=_Run({})).bind("triton 3.8.0 metal")            # an unpinned generator owes nothing


def test_an_interpreter_that_cannot_name_its_generator_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="no such interpreter"):
        G.GeneratorCover([str(tmp_path / "absent")], run=_Run({})).bind(_A)
    silent = _python(tmp_path, "silent")
    with pytest.raises(RuntimeError, match="cannot name the generator"):
        G.GeneratorCover([silent], run=_Run({silent: "None"})).bind(_A)


def test_a_key_filed_under_one_generator_is_reproven_under_the_other(tmp_path):
    """The cover notes a key whose entry is unserved under the other pinned generator, and re-proves exactly that key
    there, by the same command, with the stored configuration (`--reprove-generator`), into the same directory."""
    if len(G.PINNED_GENERATORS) < 2:
        pytest.skip("one pinned generator: nothing is owed")
    other = _python(tmp_path, "other")
    run = _Run({other: _B})
    cover = G.GeneratorCover([other], run=run)
    cover.bind(_A)
    va, vb = _A.split()[1], _B.split()[1]
    cover.note(16, "matmul", "(1, 2)", _entry(va))                              # owed
    cover.note(16, "matmul", "(3, 4)", _entry(va, variants={"g": _entry(vb)}))  # served under both
    args = types.SimpleNamespace(profile="volta", vendor=None, out=str(tmp_path / "draft"), working_set_mb=None,
                                 allow_uncheckpointed=True, allow_off_protocol_clock=False)
    rcs = cover.reprove_owed(G.child_argv(args), tmp_path / "owed", say=lambda *_: None)
    assert rcs == {_B: 0}
    (cmd,) = [c for c in run.calls if c[1] == "-m"]
    assert cmd[0] == other and cmd[1:5] == ["-m", "neurobrix", "autotune", "certify"]
    for flag in ("--reprove-generator", "--only-missing", "--one-generator", "--allow-uncheckpointed"):
        assert flag in cmd, cmd
    assert cmd[cmd.index("--out") + 1] == str(tmp_path / "draft") and cmd[cmd.index("--profile") + 1] == "volta"
    keys = Path(cmd[cmd.index("--keys") + 1]).read_text().splitlines()
    assert keys == ["matmul::(1, 2)"]


def test_the_card_is_given_back_before_the_reproof_that_needs_it(tmp_path, monkeypatch):
    """The re-proof runs in a child on the same card: the pass gives its devices back first, and a device it could not
    give back is said by name (the child then has what the driver has left). Nothing owed: nothing given back."""
    if len(G.PINNED_GENERATORS) < 2:
        pytest.skip("one pinned generator: nothing is owed")
    from neurobrix.triton import cli_support
    other, order, said = _python(tmp_path, "other"), [], []
    monkeypatch.setattr(cli_support, "release_all_device_contexts", lambda: order.append("card back") or [
        (0, "released", ""), (1, "refused", "the driver said no")])

    class Run(_Run):
        def __call__(self, cmd, **kw):
            order.append("child" if cmd[1] == "-m" else "asked")
            return super().__call__(cmd, **kw)
    cover = G.GeneratorCover([other], run=Run({other: _B}))
    cover.bind(_A)
    cover.reprove_owed([], tmp_path / "owed", say=said.append)
    assert order == ["asked"]
    cover.note(16, "matmul", "(1, 2)", _entry(_A.split()[1]))
    cover.reprove_owed([], tmp_path / "owed", say=said.append)
    assert order == ["asked", "card back", "child"]
    assert [line for line in said if "given back" in line] == [
        "[certify] device 1 is not given back before the re-proof: the driver said no"]


def test_nothing_owed_runs_nothing(tmp_path):
    other = _python(tmp_path, "other")
    run = _Run({other: _B})
    cover = G.GeneratorCover([other], run=run)
    cover.bind(_A)
    assert cover.reprove_owed(["--profile", "volta"], tmp_path / "owed", say=lambda *_: None) == {}
    assert all(c[1] == "-c" for c in run.calls)


def test_the_pass_s_writer_binds_the_cover_and_owes_each_key_it_files(tmp_path, monkeypatch):
    """The pass's writer (`_BoundedWriter`, the one `certify` builds with the CLI's cover) binds the cover to the
    generator this pass runs when it is built, before any key is measured, and owes every key it files that is still
    unserved under another pinned generator; a key already served there is owed nothing. Card-less: the running
    generator's stamp and the files are faked."""
    if len(G.PINNED_GENERATORS) < 2:
        pytest.skip("one pinned generator: nothing is owed")
    from neurobrix.triton.kernels import autotune_certify as A
    monkeypatch.setattr(A, "_backend", lambda: {"name": "cuda", "triton": _A.split()[1]})
    with pytest.raises(RuntimeError, match=f"also pins {_B}"):                   # no interpreter for the other: refused
        A._BoundedWriter("nvidia", "volta", generators=G.GeneratorCover([], run=_Run({})))
    other = _python(tmp_path, "other")
    cover = G.GeneratorCover([other], run=_Run({other: _B}))
    w = A._BoundedWriter("nvidia", "volta", write=lambda *a, **k: None, generators=cover)
    assert cover.owed == {_B: []}, "bound at construction"
    va, vb = _A.split()[1], _B.split()[1]
    w.add(tmp_path / "matmul.json", "matmul", "fp16", {"(1, 2)": _entry(va)}, "(1, 2)", _entry(va))
    w.add(tmp_path / "matmul.json", "matmul", "fp16", {"(3, 4)": _entry(va, variants={"g": _entry(vb)})}, "(3, 4)",
          _entry(va))
    assert cover.owed[_B] == ["matmul::(1, 2)"]


def test_certify_hands_the_cover_to_its_writer():
    """`certify` builds the pass's writer with the cover it was given (driving `certify` itself needs a card)."""
    import inspect
    assert "_BoundedWriter(vendor, profile, generators=generators, memory_class=certifying_class)" in inspect.getsource(certify)


def _proven(gen, block, day, memory_mb=16384):
    """What a certification under `gen` of the setting `block` files, on that day."""
    return {"config": {"kwargs": {"BLOCK_M": block}, "num_warps": 2, "num_stages": 4}, "excluded": [],
            "proof": {"date": f"2026-12-{day:02}T00:00:00+00:00", "backend": {"name": "cuda", "triton": gen.split()[1]},
                      "machine": {"device": {"memory_mb": memory_mb}}, "deviation": 1e-7, "tolerance": 1e-4}}


def _tree(*proven):
    entries = {}
    for one in proven:
        C.file_certification(entries, "(1, 2)", one)
    return entries


@pytest.mark.parametrize("filed, block", [
    ([(_A, 32, 1), (_B, 32, 2), (_A, 64, 3)], 64),                        # proven again under the first, another setting
    ([(_A, 32, 1), (_B, 32, 2), (_A, 32, 3)], None),                      # the same one: the other's proof still holds
    ([(_A, 32, 1), (_B, 64, 2)], None),                                   # the other's is the last: it failed 32 and swept
    ([(_A, 32, 2), (_B, 64, 2)], None),
    ([(_A, 32, 1), (_B, 32, 2), (_A, 64, 3, 32768)], None),               # another card's own setting
])
def test_a_setting_older_than_another_generator_s_is_told_by_the_last_one_proven(filed, block):
    found = G.newer_setting(16, _B, [_A], _tree(*(_proven(*one) for one in filed))["(1, 2)"])
    assert (found and found["config"]["kwargs"]["BLOCK_M"]) == block
    assert G.newer_setting(None, _B, [_A], _tree(*(_proven(*one) for one in filed))["(1, 2)"]) is None


def test_a_newer_setting_is_found_across_two_trees_and_on_each_memory_class():
    draft, shipped = _tree(_proven(_A, 64, 3))["(1, 2)"], _tree(_proven(_A, 32, 1), _proven(_B, 32, 2))["(1, 2)"]
    assert G.newer_setting(16, _B, [_A], draft, shipped)["config"]["kwargs"]["BLOCK_M"] == 64
    assert G.newer_setting(16, _B, [_A], None, shipped) is None and G.newer_setting(16, _B, [_A], draft) is None
    big = _tree(_proven(_A, 32, 1), _proven(_B, 32, 2), _proven(_A, 64, 3, 32768))["(1, 2)"]
    assert G.newer_setting(32, _B, [_A], big)["config"]["kwargs"]["BLOCK_M"] == 64


@pytest.mark.parametrize("sound", [True, False])
@pytest.mark.parametrize("cut", [False, True])
def test_a_key_proven_again_ends_with_one_setting_under_both_generators(tmp_path, monkeypatch, cut, sound):
    """One tree that holds 32 under both; a pass under the first chooses 64, then its child runs under the second: 64 is
    proven there, not swept, and 32 leaves. A pass cut before its child leaves it to the next one. Where 64 fails under the
    second, what that one sweeps is the last one proven: a pass of its own, not a child, offers it to the first."""
    from neurobrix.triton.kernels import autotune_certify as A
    path = tmp_path / "volta" / "matmul.fp32.json"
    entries = _tree(_proven(_A, 32, 1), _proven(_B, 32, 2))
    monkeypatch.setattr(C, "output_dtype", lambda tuner, key: "fp32")
    monkeypatch.setattr(C, "describe_key", lambda tuner, key: str(key))
    monkeypatch.setattr(C, "file_for", lambda *a, **k: path)
    monkeypatch.setattr(C, "read_refused", lambda p: {})
    monkeypatch.setattr(A, "_file_entries", lambda cache, dtype, p: entries)
    monkeypatch.setattr(A, "_tolerance", lambda *a: 1e-4)
    monkeypatch.setattr(A, "_num_stages_space", lambda *a: [4])
    monkeypatch.setattr(A, "_release_between_keys", lambda: None)
    monkeypatch.setattr(A, "unit_owed", lambda *a: False)
    monkeypatch.setattr(A, "_count_certified", lambda *a: None)          # it says the times of a proof: this one has none
    did, day = [], iter(range(3, 28))

    def a_pass(gen, best, *flags):
        monkeypatch.setattr(A, "_backend", lambda: {"name": "cuda", "triton": gen.split()[1]})

        def certify_key(qual, tuner, key, tol, rng, only_config=None, **k):
            did.append((gen, only_config["kwargs"]["BLOCK_M"] if only_config else "swept"))
            if only_config and not sound:
                raise RuntimeError("fails the oracle here")
            return _proven(gen, only_config["kwargs"]["BLOCK_M"] if only_config else best, next(day))
        monkeypatch.setattr(A, "certify_key", certify_key)
        other = _python(tmp_path, "other")
        cover = G.GeneratorCover([other], run=_Run({other: _B if gen == _A else _A}))
        writer = A._BoundedWriter("nvidia", "volta", write=lambda *a, **k: None, generators=cover, memory_class=16)
        summary = {"skipped": 0, "certified": 0, "failed": 0, "unreachable": 0, "excluded_configs": 0, "kernels": {}, "started": 0.0}
        A._certify_loop({"matmul": [(1, 2)]}, {"matmul": types.SimpleNamespace()}, "nvidia", "volta", tmp_path, None,
                        "only missing" in flags, False, "reprove" in flags, {"memory_mb": 16384}, 16, None, 0, None,
                        summary, lambda *_: None, writer, None)
        return cover.owed[_B if gen == _A else _A]
    assert a_pass(_A, 64) == ["matmul::(1, 2)"]
    if cut:
        assert a_pass(_A, 16, "only missing") == ["matmul::(1, 2)"], "the resumed pass proves nothing and owes it still"
    assert a_pass(_B, 128, "only missing", "reprove") == ([] if sound else ["matmul::(1, 2)"])
    assert did == [(_A, "swept"), (_B, 64), *([] if sound else [(_B, "swept")])]
    served = [C.served_for_memory_gb(entries["(1, 2)"], 16, g)["config"]["kwargs"]["BLOCK_M"] for g in (_A, _B)]
    assert served == ([64, 64] if sound else [64, 128])
    assert a_pass(_A, 16, "only missing") == [] and a_pass(_B, 16, "only missing", "reprove") == ([] if sound else ["matmul::(1, 2)"])
    assert len(did) == (2 if sound else 3), "nothing is proven twice"


def _bound_cover(tmp_path, rc=0):
    """A cover bound under the first pinned generator with an interpreter for the other, its runs recorded."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    other = _python(tmp_path, "other")
    run = _Run({other: _B}, rc=rc)
    cover = G.GeneratorCover([other], run=run)
    cover.bind(_A)
    cover.note(16, "matmul", "(1, 2)", _entry(_A.split()[1]))                 # owed to the other
    return cover, run, other


def _args(tmp_path, **kw):
    base = dict(profile="volta", vendor=None, out=None, working_set_mb=None, allow_uncheckpointed=False,
                allow_off_protocol_clock=False, reprove_epoch_from=None, generator_python=None, one_generator=False)
    return types.SimpleNamespace(**{**base, **kw})


def test_after_the_pass_the_owed_keys_are_reproven_and_a_failed_reproof_is_said_by_name(tmp_path, monkeypatch):
    """`reprove_after`, the step the command runs after a pass that did not abort: each owed key is re-proven under
    the other generator's interpreter by the same command (True on rc 0); a re-proof that fails returns False and
    names the generator; an aborted pass or a pass with no cover runs nothing."""
    if len(G.PINNED_GENERATORS) < 2:
        pytest.skip("one pinned generator: nothing is owed")
    monkeypatch.setenv("NEUROBRIX_HOME", str(tmp_path / "home"))
    said = []
    cover, run, other = _bound_cover(tmp_path / "ok")
    assert G.reprove_after(cover, _args(tmp_path), {"aborted": None}, say=said.append) is True
    (cmd,) = [c for c in run.calls if c[1] == "-m"]
    assert cmd[0] == other
    for flag in ("--keys", "--only-missing", "--reprove-generator", "--one-generator"):
        assert flag in cmd, cmd
    assert Path(cmd[cmd.index("--keys") + 1]).read_text().splitlines() == ["matmul::(1, 2)"]

    cover, run, _ = _bound_cover(tmp_path / "red", rc=1)
    said.clear()
    assert G.reprove_after(cover, _args(tmp_path), {}, say=said.append) is False
    assert any(f"{_B} ended rc 1" in line for line in said), said

    cover, run, _ = _bound_cover(tmp_path / "aborted")
    assert G.reprove_after(cover, _args(tmp_path), {"aborted": {"key": "k", "reason": "r"}}, say=said.append) is True
    assert all(c[1] == "-c" for c in run.calls), "an aborted pass re-proves nothing"
    assert G.reprove_after(None, _args(tmp_path), {}, say=said.append) is True


def test_an_epoch_reprove_owes_nothing_and_any_other_pass_has_a_cover_with_the_named_interpreters(tmp_path):
    """`cover_for`: an epoch re-prove writes a draft of stored configurations (merged by its own tool) and gets no
    cover; any other certify pass gets one, with the interpreters named and the deliberate --one-generator."""
    assert G.cover_for(_args(tmp_path, reprove_epoch_from="/tree")) is None
    cover = G.cover_for(_args(tmp_path, generator_python=["/py/a", "/py/b"], one_generator=True))
    assert isinstance(cover, G.GeneratorCover)
    assert cover.pythons == ["/py/a", "/py/b"] and cover.one_generator is True
    assert G.cover_for(_args(tmp_path)).pythons == []


#: what the child's command does with each option of `certify`: repeated from the first pass, or said here why not
_REPEATED = {"profile", "vendor", "out", "working_set_mb", "allow_uncheckpointed", "allow_off_protocol_clock", "reprove_only"}
_ALWAYS = {"keys", "only_missing", "recertify_shipped", "reprove_generator", "one_generator"}   # the child's own
_NEVER = {"kernels": "chooses keys", "models": "chooses keys", "limit": "chooses keys", "skip_keys": "chooses keys",
          "skip_proven_since": "chooses keys, and the first pass's own proof would skip them all",
          "reprove_unclocked": "chooses keys", "generator_python": "the child proves under its own generator alone",
          "census": "refused by every pass", "reprove_epoch_from": "such a pass has no child"}


def test_each_option_of_the_command_is_repeated_to_the_child_or_said_not_to_be(tmp_path):
    """The child's real command, read by the command's own parser. An option added to `certify` is red until it is placed."""
    import argparse
    from neurobrix.cli import create_parser
    action = lambda parser, name: next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices[name]  # noqa: E731
    options = {a.dest: a for a in action(action(create_parser(), "autotune"), "certify")._actions if a.dest != "help"}
    assert set(options) == _REPEATED | _ALWAYS | set(_NEVER)
    given = {d: True if a.nargs == 0 else 7 if a.type is int else f"the {d}" for d, a in options.items()}
    given["generator_python"] = ["/py/a"]
    run = _Run({})
    cover = G.GeneratorCover(run=run)
    cover.interpreters, cover.owed = {_B: "/py/other"}, {_B: ["matmul::(1, 2)"]}
    cover.reprove_owed(G.child_argv(types.SimpleNamespace(**given)), tmp_path / "owed", say=lambda *_: None)
    child = vars(create_parser().parse_args(run.calls[0][3:]))
    assert {d: child[d] for d in _REPEATED} == {d: given[d] for d in _REPEATED}
    assert all(child[d] for d in _ALWAYS) and child["keys"] != given["keys"]
    assert not any(child[d] for d in _NEVER)
