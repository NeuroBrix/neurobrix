"""R34 (owner red line: no nbxtensor where a PyTorch run reaches), classification rows PR7 of facts_probe, owed_facts,
kept_launch_facts and other_card_models: the PyTorch Prism measures the compiled engine on torch and keys what it
keeps by torch.

* the device copies (pinned h2d, d2h, d2d, pageable h2d), the GEMM and the host's GEMM and copy are torch's;
* the cards a first launch sees are torch's (`torch.cuda.device_count`: test_one_seen_card_is_read_in_process_...);
* a compiled first launch neither reads the library's chunk rule nor sweeps the Triton expandable pool's chunk: the
  compiled engine reads no `vmm_*`;
* the compiled facts are keyed by "torch <release>"; each engine's reload rates carry their own key in the generated
  profile both Prisms write, so neither Prism's stale-fact cleanup drops the other's facts;
* a shipped compiled runtime base is read only when it names this torch release.

What each test would do if the code were wrong: a measure that loads nbxtensor with the library refused (red on main
f74a3cba4: `facts_probe` imports `nbxtensor.backend.device_measure`), the library's host measure run (red), the chunk
rule read or a sweep run by a compiled launch (red), a compiled fact keyed by the library's release (red), one Prism's
cleanup dropping the other engine's reload rates (red), a base of an nbxtensor release read for the compiled engine
(red)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

from neurobrix.pytorch.prism import autodetect as A
from neurobrix.pytorch.prism import facts_probe as P
from neurobrix.pytorch.prism import kept_launch_facts as K
from neurobrix.pytorch.prism import other_card_models as O
from neurobrix.pytorch.prism import owed_facts as OF
from neurobrix.triton.prism import kept_launch_facts as TK
import pytest

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

PRISM = Path(__file__).resolve().parents[3] / "src" / "neurobrix" / "pytorch" / "prism"
C16 = {"brand": "nvidia", "model": "Card-16", "architecture": "unknownarch", "supports_dtypes": ["float16"],
       "memory_mb": 16384}

_CHILD = r"""
import importlib.util, json, sys
from pathlib import Path
import neurobrix          # the common package (its library install hook is the common modules' row, not this one)
for name in [m for m in sys.modules if m == "nbxtensor" or m.startswith(("nbxtensor.", "neurobrix.triton"))]:
    sys.modules[name] = None                  # an import of an already-loaded library module is refused too

class Refuse:
    def find_spec(self, name, path=None, target=None):
        if name == "nbxtensor" or name.startswith(("nbxtensor.", "neurobrix.triton")):
            raise ImportError("refused R34: " + name)

sys.meta_path.insert(0, Refuse())

def load(name):
    spec = importlib.util.spec_from_file_location("r34_" + name, Path(PRISM) / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

P, K = load("facts_probe"), load("kept_launch_facts")
copies = P.copies(1 << 20, 2)
mm = P.matmul_tflops_for_engine("float32", (32,), 1, 1, engine="compiled")
host = {}
K.put_reload(host, "compiled", "BF16", 1.0, None, "now")
print("R34 " + json.dumps({"copies": sorted(copies), "mm": mm["best"] > 0,
                           "host": [P.host_matmul_gflops(32) > 0, P.host_memory_gbps(1 << 20) > 0],
                           "key": K.library_key(), "under": host["weight_reload_under"]["compiled"],
                           "loaded": sorted(m for m, v in sys.modules.items() if v is not None
                                            and (m == "nbxtensor" or m.startswith(("nbxtensor.", "neurobrix.triton"))))}))
"""


def test_the_compiled_measures_and_keys_run_with_the_library_refused():
    import torch
    r = subprocess.run([sys.executable, "-c", f"PRISM = {str(PRISM)!r}\n" + _CHILD], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    said = json.loads([line for line in r.stdout.splitlines() if line.startswith("R34 ")][-1][4:])
    assert said["loaded"] == [], said["loaded"]
    assert said["copies"] == ["d2h_gbps", "h2d_gbps", "h2d_pageable_gbps", "memory_gbps"]
    assert said["mm"] and said["host"] == [True, True]
    assert said["key"] == f"torch {torch.__version__}" == said["under"]["library"]


def test_the_host_facts_are_torch_s(tmp_path, monkeypatch):
    from nbxtensor.backend import host_measure

    def library(*a, **k):
        raise AssertionError("the library's host measure was run by the PyTorch Prism")
    monkeypatch.setattr(host_measure, "host_matmul_gflops", library)
    monkeypatch.setattr(host_measure, "host_memory_gbps", library)
    monkeypatch.setattr(A, "HARDWARE_DIR", tmp_path)
    monkeypatch.setattr(P, "host_matmul_gflops", lambda n: 300.0)
    monkeypatch.setattr(P, "host_memory_gbps", lambda nbytes: 20.0)
    (tmp_path / "default-one.yml").write_text(yaml.safe_dump({"id": "default-one", "devices": [dict(C16, index=0)]}))
    assert OF.measure_host_facts("default-one") == ["host_matmul_gflops", "host_memory_gbps"]
    host = yaml.safe_load((tmp_path / "default-one.yml").read_text())["host_measured"]
    assert (host["host_matmul_gflops"], host["host_memory_gbps"]) == ({"compiled": 300}, {"compiled": 20})


def test_a_compiled_first_launch_reads_no_chunk_rule_and_sweeps_no_chunk(tmp_path, monkeypatch):
    import torch
    from nbxtensor.memory import chunk_rule, trace_replay

    def library(*a, **k):
        raise AssertionError("a compiled first launch reached the Triton expandable pool's chunk")
    for mod, name in ((chunk_rule, "vmm_chunk_bytes"), (trace_replay, "vmm_granularity"),
                      (trace_replay, "first_replay"), (trace_replay, "chunk_by_replay")):
        monkeypatch.setattr(mod, name, library)
    monkeypatch.setattr(A, "HARDWARE_DIR", tmp_path)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(P, "matmul_tflops_for_engine", lambda t, *a, **k: {"best": 10.0})
    monkeypatch.setattr(P, "copies", lambda *a, **k:
                        {"memory_gbps": 500.0, "h2d_gbps": 10.0, "d2h_gbps": 9.0, "h2d_pageable_gbps": 5.0})
    monkeypatch.setattr(P, "card_facts_in_a_child", lambda i: {"runtime_total_mb": 16000, "runtime_context_mb": 300})
    devices = [dict(C16, index=0), dict(C16, index=1), dict(C16, model="Card-48", memory_mb=49152, index=2)]
    (tmp_path / "default-mix.yml").write_text(yaml.safe_dump({"id": "default-mix", "devices": devices}))
    added = A.ensure_measured_facts("default-mix")
    assert added["measured"] and not any(k.startswith("vmm_") for k in added), added
    written = yaml.safe_load((tmp_path / "default-mix.yml").read_text())["devices"]
    assert not any(k.startswith("vmm_") for d in written for k in (d.get("measured") or {})), written
    assert written[0]["measured"]["matmul_tflops"] == {"compiled": {"float16": 10.0}}


def test_the_compiled_facts_are_keyed_by_torch():
    import nbxtensor
    import torch
    assert K.library_key() == f"torch {torch.__version__}"
    assert K.card_key() == {"driver": K.driver_key(), "library": f"torch {torch.__version__}"}
    assert str(nbxtensor.__version__) not in K.read_key(PRISM).split(";")[0]
    assert K.read_key(PRISM).startswith(f"library torch {torch.__version__}; storage ")


def test_each_engine_s_reload_rates_survive_the_other_prism_s_cleanup():
    host = {}
    K.put_reload(host, "compiled", "BF16", 1.0, None, "now")
    TK.put_reload(host, "triton", "BF16", 2.0, None, "now")
    host["weight_reload_source"] = ["compiled BF16: 1.0 GB/s", "triton BF16: 2.0 GB/s"]
    assert host["weight_reload_under"] == {"compiled": K.card_key(), "triton": TK.card_key()}
    data = {"devices": [], "host_measured": host}
    assert K.drop_stale(data) == [] and TK.drop_stale(data) == []
    assert host["weight_reload_gbps"] == {"compiled": {"BF16": 1.0}, "triton": {"BF16": 2.0}}
    # a compiled rate of another torch release: the PyTorch Prism drops its own, the Triton rates stay
    host["weight_reload_under"]["compiled"] = {"driver": K.driver_key(), "library": "torch 0.0.0"}
    assert K.drop_stale(data) == ["host: weight_reload_gbps.compiled measured under "
                                  f"{ {'driver': K.driver_key(), 'library': 'torch 0.0.0'} }"]
    assert host["weight_reload_gbps"] == {"triton": {"BF16": 2.0}}
    assert host["weight_reload_under"] == {"triton": TK.card_key()}
    assert host["weight_reload_source"] == ["triton BF16: 2.0 GB/s"]
    # one key for every engine, kept before the keys were per engine: no engine's key, each Prism measures again
    legacy = {"devices": [], "host_measured": {"weight_reload_gbps": {"compiled": {"F32": 1.0}, "triton": {"F32": 2.0}},
                                               "weight_reload_under": K.card_key()}}
    assert K.drop_stale(legacy) and legacy["host_measured"] == {"weight_reload_gbps": {"triton": {"F32": 2.0}}}


def test_a_shipped_compiled_base_is_read_only_under_its_torch_release(tmp_path, monkeypatch):
    import torch
    shipped = {"runtime_base_mb": {"compiled": 803, "triton": 207}}
    monkeypatch.setattr("neurobrix.pytorch.prism.loader.vendor_block",
                        lambda device, key: dict(shipped, runtime_base_library=release))
    path = tmp_path / "default-one.yml"
    release = f"torch {torch.__version__}"
    assert O.shipped_or_sibling_base(C16, path, "compiled") == 803
    release = "0.1.11"                                                # an nbxtensor release: the Triton engine's
    assert O.shipped_or_sibling_base(C16, path, "compiled") is None
