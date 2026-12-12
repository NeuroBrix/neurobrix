"""The brick ratchet (`tools/brick_ratchet.py`, the owner's rule of 2026-11-10: code in bricks, guard 6) refuses, by
name, a lot that makes the code more tangled, and holds the repository to its committed baseline.

What this file does if the tool is wrong:
1. counting: a docstring, a comment or a blank line counted as code, an `elif` chain or a `with` counted as depth, a
   kernel's body held to the length limit - red;
2. on a small package written in a temporary directory, each of these must be refused by name and is injected one at
   a time: a new function over the length limit, one over the depth limit, a listed offender that grew, a private
   name taken from another module, an import against the declared direction, more `x._name` reaches, a new long
   module, a module without a docstring, one more tensor mechanism in a file of the engine (the owner's rule of
   2026-11-12: tensor mechanics live in nbxtensor) and a first one in a clean file; and a listed offender that no
   longer offends must ask for `--update` - a tool that lets any of them through is red;
   the tensor-mechanism count itself: one hit per pattern kind, none for a comment, a string, or a call of torch (the
   PyTorch engine's own library) - red otherwise;
3. the repository itself: anything worse than `tools/brick_ratchet.baseline.json`, or a baseline entry already
   resolved, is red - this is the ratchet a lot meets before it lands; and a package's measured 95th percentile above
   its limit, or a limit raised above its ceiling (`CEILING`), is red - a new function over the limit or a rising
   percentile; a falling one forces no chase, and the functions already over the limit are held by their entries.
4. a package's `sep_c_copy` section (the branch copies' findings the separation leaves for its cleanup): an entry there
   not accepted like a baseline entry, a section `--update` drops or lets grow, or an entry it keeps after it no
   longer offends - red;
5. a door read of a library in common code (`x = branch_door.library("m")`) not bound like the import it replaces
   (its hits lost) - red; a door-binding line counted in a function's or a module's length (the import it replaces,
   moved from the module's top), or a line holding another statement besides a binding left uncounted - red.

No card. Run: python -m pytest tests/unit/brick_ratchet
"""
import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("brick_ratchet", REPO / "tools" / "brick_ratchet.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

CONFIG = {"packages": {"pkg": {"root": "pkg", "top": "pkg", "max_code_lines": 5, "max_depth": 2}},
          "max_module_code_lines": 30,
          "direction": [{"in": "pkg/core/", "never": ["pkg.door", "nbxtensor.backend.launcher"]}],
          "tensor_logic": json.loads((REPO / "tools" / "brick_ratchet.json").read_text())["tensor_logic"]
          | {"packages": ["pkg"], "justified": []}}

CLEAN = {
    "pkg/__init__.py": "",
    "pkg/door.py": '"""The door."""\n\ndef open_():\n    return 1\n',
    "pkg/core/__init__.py": "",
    "pkg/core/a.py": '"""Does a."""\n_HIDDEN = 1\n\n\ndef small(x):\n    """Says x."""\n    # a reason\n\n    return x\n',
    "pkg/core/b.py": ('"""Does b."""\n\n\ndef old(x):\n' + "".join(f"    x += {i}\n" for i in range(8)) + "    return x\n"),
    "pkg/flow.py": ('"""Moves a block."""\nfrom nbxtensor.memory.allocator import DeviceAllocator as DA\n\n\n'
                    'def move(d, s, n):\n    DA.memcpy(d, s, n, 1)\n'),
}


def _write(root, files):
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _refusals(tmp_path, change):
    """The check's refusals after `change` {path: text} is applied to the clean package (whose state is the baseline)."""
    _write(tmp_path, CLEAN)
    baseline = B.offenders(B.measure(tmp_path, CONFIG), CONFIG)
    _write(tmp_path, change)
    return B.check(B.offenders(B.measure(tmp_path, CONFIG), CONFIG), baseline)


def test_code_lines_are_neither_docstrings_comments_nor_blanks():
    src = '"""Module."""\n\n# comment\nX = 1  # trailing\n\n\ndef f():\n    """Doc\n    more."""\n    # why\n    return (\n        X\n    )\n'
    assert B.code_lines(src) == {4, 7, 11, 12, 13}


def test_an_elif_chain_and_a_with_add_no_depth():
    import ast
    fn = ast.parse("def f(a):\n    if a == 1:\n        pass\n    elif a == 2:\n        pass\n    elif a == 3:\n"
                   "        with open(a):\n            for i in a:\n                pass\n    else:\n        pass\n").body[0]
    assert B.depth(fn) == 2
    nested = ast.parse("def f(a):\n    if a:\n        pass\n    else:\n        if a:\n            pass\n        x = 1\n").body[0]
    assert B.depth(nested) == 2


def test_the_clean_package_and_its_listed_offender_pass(tmp_path):
    _write(tmp_path, CLEAN)
    found = B.offenders(B.measure(tmp_path, CONFIG), CONFIG)
    assert list(found["pkg"]["functions"]) == ["pkg/core/b.py::old"] and found["pkg"]["functions"]["pkg/core/b.py::old"] == [10, 0]
    assert B.check(found, found) == []


def test_a_new_long_function_is_refused_by_name(tmp_path):
    long = '"""Does a."""\n_HIDDEN = 1\n\n\ndef fresh(x):\n' + "".join(f"    x += {i}\n" for i in range(6)) + "    return x\n"
    out = _refusals(tmp_path, {"pkg/core/a.py": long})
    assert len(out) == 1 and "pkg/core/a.py::fresh is new and over the limit" in out[0], out


def test_a_new_deep_function_is_refused(tmp_path):
    deep = '"""Does a."""\n_HIDDEN = 1\n\n\ndef deep(x):\n    for i in x:\n        if i:\n            while i:\n                i -= 1\n'
    out = _refusals(tmp_path, {"pkg/core/a.py": deep})
    assert len(out) == 1 and "pkg/core/a.py::deep is new and over the limit ([5, 3]" in out[0], out


def test_a_kernel_body_is_exempt_from_length_not_from_depth(tmp_path):
    body = "".join(f"    x += {i}\n" for i in range(9))
    kernel = '"""Does a."""\n_HIDDEN = 1\nimport triton\n\n\n@triton.jit\ndef k(x):\n' + body + "    return x\n"
    assert [r for r in _refusals(tmp_path, {"pkg/core/a.py": kernel}) if "tensor logic" not in r] == []
    deep = kernel + "\n\n@triton.jit\ndef k2(x):\n    for i in x:\n        if i:\n            while i:\n                i -= 1\n"
    assert any("::k2 is new" in r for r in _refusals(tmp_path, {"pkg/core/a.py": deep}))


def test_a_listed_offender_that_grows_is_refused_and_one_that_shrinks_asks_for_update(tmp_path):
    grown = CLEAN["pkg/core/b.py"].replace("    return x\n", "    x += 99\n    return x\n")
    out = _refusals(tmp_path, {"pkg/core/b.py": grown})
    assert len(out) == 1 and "pkg/core/b.py::old grew ([10, 0] -> [11, 0]" in out[0], out
    shrunk = '"""Does b."""\n\n\ndef old(x):\n    return x\n'
    out = _refusals(tmp_path, {"pkg/core/b.py": shrunk})
    assert out and all(r.startswith("resolved, run --update") for r in out) and "pkg/core/b.py::old" in out[0], out


def test_a_private_name_taken_from_another_module_is_refused(tmp_path):
    out = _refusals(tmp_path, {"pkg/core/b.py": CLEAN["pkg/core/b.py"] + "\nfrom .a import _HIDDEN\n"})
    assert out == ["pkg private: pkg/core/b.py <- pkg.core.a._HIDDEN \u2014 a private name taken from another module"], out


def test_an_import_against_the_direction_is_refused_relative_or_absolute(tmp_path):
    for line in ("from pkg.door import open_", "from ..door import open_", "import pkg.door"):
        out = _refusals(tmp_path, {"pkg/core/b.py": CLEAN["pkg/core/b.py"] + "\n" + line + "\n"})
        assert out == ["pkg direction: pkg/core/b.py -> pkg.door \u2014 an import against the declared direction"], (line, out)
    assert _refusals(tmp_path, {"pkg/door.py": CLEAN["pkg/door.py"] + "\nfrom pkg.core.a import small\n"}) == []


def test_reaching_into_another_objects_private_state_is_counted(tmp_path):
    out = _refusals(tmp_path, {"pkg/door.py": CLEAN["pkg/door.py"] + "\n\ndef peek(o):\n    return o._inside\n"})
    assert len(out) == 1 and out[0].startswith("pkg reach: 1 uses of x._name"), out
    own = CLEAN["pkg/door.py"] + "\n\nclass C:\n    def get(self):\n        return self._inside\n"
    assert _refusals(tmp_path, {"pkg/door.py": own}) == []


def test_a_new_long_module_and_a_mute_module_are_refused(tmp_path):
    long = '"""Long."""\n' + "".join(f"V{i} = {i}\n" for i in range(31))
    out = _refusals(tmp_path, {"pkg/core/c.py": long})
    assert len(out) == 1 and "pkg/core/c.py is new and over the limit (31 code lines)" in out[0], out
    out = _refusals(tmp_path, {"pkg/core/d.py": "X = 1\n"})
    assert out == ["pkg mute: pkg/core/d.py \u2014 a module that states no responsibility (no docstring)"], out


def _hits(source):
    """The tensor-mechanism hits of one module, by kind."""
    import ast
    return [kind for _, kind, _ in B.tensor_hits(ast.parse(source), CONFIG["tensor_logic"])]


def test_each_tensor_mechanism_is_one_hit_and_comments_strings_and_torch_are_none():
    one = {
        "the library's allocator, arenas and pools": "from nbxtensor.memory.allocator import DeviceAllocator\nDeviceAllocator.set_device(0)\n",
        "ctypes pointers and buffers": "import ctypes as _ct\nb = (_ct.c_char * 8)()\n",
        "kernel definitions": "import triton\n\n\n@triton.jit\ndef k(x):\n    pass\n",
        "raw copies and pointers": "def f(t, u):\n    t.memcpy(u)\n",
        "array buffer addresses": "def f(a):\n    return a.ctypes.data\n",
        "driver calls": "def f(rt, d, s, n):\n    rt.cudaMemcpy(d, s, n, 1)\n",
        "kernel launches": "def f(x, grid):\n    add_kernel[grid](x)\n    other[(1,)](x)\n",
        "arena calls": "def f(self):\n    self._arena.alloc(4)\n",
    }
    for kind, source in one.items():
        assert set(_hits(source)) == {kind}, (kind, _hits(source))
    assert _hits(one["kernel launches"]) == ["kernel launches"] * 2
    quiet = ('"""DeviceAllocator.memcpy(d, s, n) in a docstring."""\n# t.data_ptr() and cudaMemcpy in a comment\n'
             'X = "DeviceAllocator.memcpy(d, s, n)"\nimport torch\n\n\ndef f(o, ops, op, block):\n'
             '    torch.cuda.cudart().cudaHostUnregister(block.data_ptr())\n    t = torch.empty(3)\n    st = o.untyped_storage()\n    torch.cuda.cudart().cudaHostRegister(t.data_ptr(), 4, 0)\n'
             '    return st.data_ptr(), o.untyped_storage().data_ptr(), ops[op](o)\n')
    assert _hits(quiet) == [], _hits(quiet)


def test_a_door_read_of_a_library_binds_like_the_import_it_replaces():
    """`x = branch_door.library("m")` is `import m as x` and `a, b = branch_door.library("m", "a", "b")` is
    `from m import a, b` (the branch door's pass-through read of a library in common code, step b of the
    separation): the same hits are read through either form, none lost to the door."""
    imported = ('from nbxtensor.memory.allocator import DeviceAllocator as DA\nimport ctypes as _ct\n\n\n'
                'def f(d, s, n):\n    DA.memcpy(d, s, n, 1)\n    return (_ct.c_char * 8)()\n')
    door = ('from neurobrix import branch_door\n\n\ndef f(d, s, n):\n'
            '    DA = branch_door.library("nbxtensor.memory.allocator", "DeviceAllocator")\n'
            '    _ct = branch_door.library("ctypes")\n    DA.memcpy(d, s, n, 1)\n    return (_ct.c_char * 8)()\n')
    pair = ('from neurobrix import branch_door\n\n\ndef f(d, s, n):\n'
            '    DA, _ = branch_door.library("nbxtensor.memory.allocator", "DeviceAllocator", "other")\n'
            '    _ct = branch_door.library("ctypes")\n    DA.memcpy(d, s, n, 1)\n    return (_ct.c_char * 8)()\n')
    assert len(_hits(imported)) == 2, _hits(imported)
    assert _hits(door) == _hits(imported) == _hits(pair), (_hits(door), _hits(pair))


def test_a_door_binding_line_is_not_counted_in_a_functions_length(tmp_path):
    """A function whose only growth is door-binding lines (the module-top imports they replace moved to its first
    lines, each on its own line) measures the same length, and its module counts no binding line either; a binding
    sharing its line with another statement does not hide that statement."""
    before = ('"""Reads a library."""\nimport torch\nimport torch.nn.functional as F\nfrom m import a, b\n\n\n'
              'def f(x):\n    """Doc."""\n    y = torch.relu(x)\n    return F.gelu(y) + a(b)\n')
    after = ('"""Reads a library."""\nfrom neurobrix import branch_door\n\n\n'
             'def f(x):\n    """Doc."""\n    torch = branch_door.library("torch")\n'
             '    F = branch_door.library("torch.nn.functional")\n    a, b = branch_door.library("m", "a", "b")\n'
             '    branch_door.library("torch.cuda")\n    y = torch.relu(x)\n    return F.gelu(y) + a(b)\n')
    joined = after.replace('    a, b = branch_door.library("m", "a", "b")\n    branch_door.library("torch.cuda")\n',
                           '    a, b = branch_door.library("m", "a", "b"); branch_door.library("torch.cuda")\n')
    hidden = after.replace('    y = torch.relu(x)\n', '').replace('branch_door.library("torch.cuda")\n',
                                                                     'branch_door.library("torch.cuda"); y = torch.relu(x)\n')
    unbound = "".join(line for line in after.splitlines(keepends=True) if "branch_door.library(" not in line)
    lengths, modules = {}, {}
    for name, src in (("before", before), ("after", after), ("joined", joined), ("hidden", hidden),
                      ("unbound", unbound)):
        _write(tmp_path / name, {"pkg/__init__.py": '"""Pkg."""\n', "pkg/flow.py": src})
        measured = B.measure(tmp_path / name, CONFIG)["pkg"]
        lengths[name], modules[name] = measured["functions"]["pkg/flow.py::f"][0], measured["modules"]["pkg/flow.py"]
    assert lengths["after"] == lengths["joined"] == lengths["before"] == 3, lengths
    assert modules["after"] == modules["joined"] == modules["unbound"] == 4, modules   # the door import + f's 3
    assert lengths["hidden"] == 3, lengths        # `y = ...` behind a binding on one line: still counted (not 2)


def test_one_more_tensor_mechanism_in_the_engine_is_refused_and_said_to_belong_in_nbxtensor(tmp_path):
    more = CLEAN["pkg/flow.py"] + "    DA.memcpy(s, d, n, 2)\n"
    out = _refusals(tmp_path, {"pkg/flow.py": more})
    assert len(out) == 1 and "pkg/flow.py holds 2" in out[0] and "baseline 1" in out[0] and "nbxtensor" in out[0], out
    print("\n".join(out))
    fresh = CLEAN["pkg/door.py"] + "\n\ndef shut(d, s):\n    from nbxtensor.memory.allocator import DeviceAllocator\n" \
                                   "    DeviceAllocator.memcpy(d, s, 4, 1)\n"
    out = _refusals(tmp_path, {"pkg/door.py": fresh})
    assert len(out) == 1 and "pkg/door.py holds 1" in out[0] and "had none" in out[0] and "nbxtensor" in out[0], out
    out = _refusals(tmp_path, {"pkg/flow.py": '"""Moves a block."""\n'})
    assert out and all(r.startswith("resolved, run --update") for r in out) and "pkg/flow.py" in out[0], out


def _with_justified(entries):
    return CONFIG | {"tensor_logic": CONFIG["tensor_logic"] | {"justified": entries}}


MEMCPY = "nbxtensor.memory.allocator.DeviceAllocator.memcpy"


def test_a_justified_hit_is_not_counted_and_one_more_of_it_is_refused(tmp_path):
    """A JUSTIFIED entry (policy, not tensor work, with its reason; qa reviews the list) accepts exactly its count."""
    _write(tmp_path, CLEAN)
    cfg = _with_justified([{"path": "pkg/flow.py", "what": MEMCPY, "count": 1, "reason": "a test's reason"}])
    found = B.offenders(B.measure(tmp_path, cfg), cfg)
    assert "pkg/flow.py" not in found["pkg"]["tensor_logic"] and "justified_mismatch" not in found["pkg"]
    _write(tmp_path, {"pkg/flow.py": CLEAN["pkg/flow.py"] + "    DA.memcpy(s, d, n, 2)\n"})
    out = B.check(B.offenders(B.measure(tmp_path, cfg), cfg), found)
    assert any("justified x1, found 2" in r for r in out), out
    assert any("pkg/flow.py holds 2" in r for r in out), out       # the hits stay counted while the entry is wrong


def test_a_justified_entry_whose_hits_are_gone_is_refused(tmp_path):
    _write(tmp_path, CLEAN)
    cfg = _with_justified([{"path": "pkg/flow.py", "what": MEMCPY, "count": 1, "reason": "a test's reason"},
                           {"path": "pkg/gone.py", "what": MEMCPY, "count": 1, "reason": "a file deleted since"}])
    out = B.check(B.offenders(B.measure(tmp_path, cfg), cfg), B.offenders(B.measure(tmp_path, CONFIG), CONFIG))
    assert any("pkg/gone.py" in r and "found 0" in r for r in out), out


def test_a_justified_entry_without_its_reason_is_refused(tmp_path):
    _write(tmp_path, CLEAN)
    cfg = _with_justified([{"path": "pkg/flow.py", "what": MEMCPY, "count": 1, "reason": " "}])
    with pytest.raises(ValueError, match="needs a reason and a count"):
        B.measure(tmp_path, cfg)


def test_an_import_of_a_name_out_of_a_forbidden_package_is_against_direction(tmp_path):
    out = _refusals(tmp_path, {"pkg/core/b.py": CLEAN["pkg/core/b.py"] + "\nfrom nbxtensor.backend import launcher\n"})
    assert out == ["pkg direction: pkg/core/b.py -> nbxtensor.backend.launcher \u2014 an import against the declared "
                   "direction"], out


def test_the_repository_holds_its_baseline():
    config = json.loads(B.CONFIG.read_text())
    refusals = B.check(B.offenders(B.measure(REPO, config), config), json.loads(B.BASELINE.read_text()))
    assert not refusals, "\n".join(refusals[:40])


# The ceiling of each package's limits: its 95th percentile measured on 2026-11-22 at 1834306d4 (code lines 62,
# depth 4; the supervisor's ruling of 23:00). Lowering a limit in tools/brick_ratchet.json is free; raising one above
# this needs this line changed, in a reviewed commit.
CEILING = {"neurobrix": {"max_code_lines": 62, "max_depth": 4}}


def _percentile_refusals(state, config, ceiling):
    """What the limits guard, by name: a package's measured 95th percentile ABOVE its limit (the code got longer or
    deeper than the figure the limit was drawn from), and a limit raised above its ceiling. A percentile that falls
    is no refusal: the limit may be lowered after it, never must be (no chase). The functions already over a limit
    are not judged here: each is held by its own baseline entry, down only (`B.check`)."""
    out = []
    for name, st in state.items():
        lim = config["packages"][name]
        functions = B.distinct_functions(st)        # a twin function counted once (red line 19)
        for key, values in (("max_code_lines", [n for n, _, kernel in functions.values() if not kernel]),
                            ("max_depth", [d for _, d, _ in functions.values()])):
            p95 = B._percentile(values, .95)
            if p95 > lim[key]:
                out.append(f"{name} {key}: the measured 95th percentile {p95} is above the limit {lim[key]}")
            if lim[key] > ceiling.get(name, {}).get(key, lim[key]):
                out.append(f"{name} {key}: the limit {lim[key]} is raised above its ceiling {ceiling[name][key]}")
    return out


def _measured(lengths, depth=4):
    """A synthetic measure of one package: one function per length, none a kernel."""
    return {"pkg": {"functions": {f"pkg/m.py::f{i}": (n, depth, False) for i, n in enumerate(lengths)}}}


def _limits(lines, depth=4):
    return {"packages": {"pkg": {"max_code_lines": lines, "max_depth": depth}}}


def _body(name, lines):
    return f"def {name}(x):\n" + "".join(f"    x += {i}\n" for i in range(lines - 2)) + "    return x\n"


def test_a_new_function_of_63_lines_is_refused_under_the_repository_limit(tmp_path):
    """(a) The engine's limit holds a NEW function of 63 code lines out: it is refused, by name."""
    engine = json.loads(B.CONFIG.read_text())["packages"]["neurobrix"]["max_code_lines"]
    cfg = CONFIG | {"packages": {"pkg": CONFIG["packages"]["pkg"] | {"max_code_lines": engine}}, "max_module_code_lines": 1500}
    _write(tmp_path, CLEAN)
    baseline = B.offenders(B.measure(tmp_path, cfg), cfg)
    _write(tmp_path, {"pkg/core/c.py": '"""Does c."""\n\n\n' + _body("fresh", 63)})
    out = B.check(B.offenders(B.measure(tmp_path, cfg), cfg), baseline)
    assert any("pkg/core/c.py::fresh is new and over the limit ([63, 0]" in r for r in out), out


def test_a_95th_percentile_that_rises_above_the_limit_is_refused():
    """(b) A package whose 95th percentile rises to 63 against a limit of 62 is refused; at 62 it passes."""
    assert _percentile_refusals(_measured([10] * 95 + [62] * 5), _limits(62), {}) == []
    out = _percentile_refusals(_measured([10] * 95 + [63] * 5), _limits(62), {})
    assert out and "63" in out[0], out


def test_a_95th_percentile_that_falls_forces_no_chase():
    """A falling 95th percentile is no refusal: the limit may be lowered after it, never must be."""
    assert _percentile_refusals(_measured([10] * 95 + [50] * 5), _limits(62), {}) == []


def test_a_listed_function_at_its_size_is_not_refused(tmp_path):
    """(c) A function already over the limit and held by its baseline entry at its size passes; one line more is red."""
    cfg = CONFIG | {"packages": {"pkg": CONFIG["packages"]["pkg"] | {"max_code_lines": 62}}, "max_module_code_lines": 1500}
    _write(tmp_path, CLEAN | {"pkg/core/c.py": '"""Does c."""\n\n\n' + _body("held", 70)})
    baseline = B.offenders(B.measure(tmp_path, cfg), cfg)
    assert baseline["pkg"]["functions"]["pkg/core/c.py::held"] == [70, 0]
    assert B.check(B.offenders(B.measure(tmp_path, cfg), cfg), baseline) == []
    _write(tmp_path, {"pkg/core/c.py": '"""Does c."""\n\n\n' + _body("held", 71)})
    out = B.check(B.offenders(B.measure(tmp_path, cfg), cfg), baseline)
    assert out == ["pkg function: pkg/core/c.py::held grew ([70, 0] -> [71, 0] code lines, depth): a listed offender "
                   "only shrinks"], out


def test_the_limits_hold_the_measured_percentile():
    """The repository's 95th percentiles are not above their package's limits, and no limit is above its ceiling."""
    config = json.loads(B.CONFIG.read_text())
    refusals = _percentile_refusals(B.measure(REPO, config), config, CEILING)
    assert not refusals, "\n".join(refusals)


def test_pytorch_branch_refuses_new_triton_kernels_or_nbxtensor_imports(tmp_path):
    """The R34 direction rule refuses any new import from neurobrix.triton, neurobrix.kernels, or nbxtensor under pytorch/."""
    repo_cfg = json.loads(B.CONFIG.read_text())
    cfg = {
        "packages": {"neurobrix": {"root": "src/neurobrix", "top": "neurobrix", "max_code_lines": 62, "max_depth": 4}},
        "max_module_code_lines": 1500,
        "direction": repo_cfg["direction"],
    }
    clean = {
        "src/neurobrix/__init__.py": "",
        "src/neurobrix/pytorch/__init__.py": "",
        "src/neurobrix/pytorch/mod.py": '"""PyTorch helper."""\n\n\ndef ok():\n    return 1\n',
    }
    _write(tmp_path, clean)
    baseline = B.offenders(B.measure(tmp_path, cfg), cfg)
    assert baseline["neurobrix"]["direction"] == []
    for bad_import, expected in (
        ("import neurobrix.triton.dtype\n", "src/neurobrix/pytorch/mod.py -> neurobrix.triton.dtype"),
        ("def ok():\n    from neurobrix.kernels import census\n    return census\n",
         "src/neurobrix/pytorch/mod.py -> neurobrix.kernels"),
        ("def ok():\n    import nbxtensor.memory\n    return nbxtensor.memory\n",
         "src/neurobrix/pytorch/mod.py -> nbxtensor.memory"),
    ):
        _write(tmp_path, {"src/neurobrix/pytorch/mod.py": f'"""PyTorch helper."""\n{bad_import}'})
        out = B.check(B.offenders(B.measure(tmp_path, cfg), cfg), baseline)
        assert any(expected in r for r in out), (bad_import, out)


_LONG = '"""Does a."""\n_HIDDEN = 1\n\n\ndef fresh(x):\n' + "".join(f"    x += {i}\n" for i in range(6)) + "    return x\n"
_AGAINST = CLEAN["pkg/core/b.py"] + "\nfrom pkg.door import open_\n"


def _copy_section(tmp_path):
    """The clean package's baseline with a long function and an import against the direction recorded in its
    `sep_c_copy` section, and the measure of the tree that holds both."""
    _write(tmp_path, CLEAN)
    baseline = B.offenders(B.measure(tmp_path, CONFIG), CONFIG)
    _write(tmp_path, {"pkg/core/a.py": _LONG, "pkg/core/b.py": _AGAINST})
    found = B.offenders(B.measure(tmp_path, CONFIG), CONFIG)
    baseline["pkg"][B.SEP_C_COPY] = {"functions": {"pkg/core/a.py::fresh": found["pkg"]["functions"]["pkg/core/a.py::fresh"]},
                                     "direction": ["pkg/core/b.py -> pkg.door"]}
    return baseline, found


def test_a_sep_c_copy_entry_is_accepted_like_a_baseline_entry(tmp_path):
    baseline, found = _copy_section(tmp_path)
    assert B.check(found, baseline) == []
    del baseline["pkg"][B.SEP_C_COPY]["direction"]
    assert B.check(found, baseline) == ["pkg direction: pkg/core/b.py -> pkg.door \u2014 an import against the declared direction"]


def test_update_keeps_the_sep_c_copy_section_apart(tmp_path):
    baseline, found = _copy_section(tmp_path)
    new = B.updated(found, baseline)
    assert new["pkg"][B.SEP_C_COPY] == baseline["pkg"][B.SEP_C_COPY]
    assert "pkg/core/a.py::fresh" not in new["pkg"]["functions"] and new["pkg"]["direction"] == []
    assert B.check(found, new) == []


def test_update_only_shrinks_the_sep_c_copy_section(tmp_path):
    baseline, found = _copy_section(tmp_path)
    _write(tmp_path, {"pkg/core/a.py": CLEAN["pkg/core/a.py"]})          # the long copy function is gone
    found = B.offenders(B.measure(tmp_path, CONFIG), CONFIG)
    assert any(r.startswith("resolved, run --update") and "pkg/core/a.py::fresh" in r for r in B.check(found, baseline))
    new = B.updated(found, baseline)
    assert new["pkg"][B.SEP_C_COPY] == {"functions": {}, "direction": ["pkg/core/b.py -> pkg.door"]}
    _write(tmp_path, {"pkg/core/a.py": _LONG.replace("fresh", "later")})   # a new offender never enters the section
    found = B.offenders(B.measure(tmp_path, CONFIG), CONFIG)
    assert B.updated(found, new)["pkg"][B.SEP_C_COPY] == new["pkg"][B.SEP_C_COPY]
    assert any("pkg/core/a.py::later is new and over the limit" in r for r in B.check(found, new))
