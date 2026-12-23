"""The installed rack containers built before the container contract, served to the tests with what the contract
added: their prompt lengths (section 2.3) and the dtype each component's creator runs it in (section 2.2).

Prompt lengths. The tokenizer now reads `eos_token_id` and its other facts from `tokenizer_config.json` by the
container contract and refuses a container that does not carry them, as the engine must (red line 23). The containers
installed on this rack (TinyLlama-1.1B-Chat-v1.0, Qwen2.5-Coder-7B-Instruct) were built before the model registry wrote
those keys, so every plan of them stops at the prompt's count, before Prism is reached. The tests that plan them test
Prism, not the tokenizer: they keep the prompt length main counted for the same container and prompt (recorded
2026-12-21 on main 6aface47 with the engine's own `prompt_length.prompt_tokens`), and nothing else. Only a container
whose tokenizer file lacks the contract's `eos_token_id` takes the recorded count; a rebuilt container is counted by
the engine. A (model, prompt) not recorded here fails the test by name: a new plan of an old container needs its count
recorded on main first, never a number written by hand.

Creator dtypes. Both planners read `components/<c>/profile.json :: config.creator_dtype` and refuse a container without
it. `with_creator_dtypes` serves a VIEW of an installed container: a session directory of symlinks to its files, where
only the profile.json files that lack the fact are rewritten, with the registry's own value
(`dtype/data/catalogue_creator_dtypes.json`). The installed cache is never written. A model or a component the registry's
file does not hold is refused by name; a container that states the fact is served as it is.

The view is for PLANNING. The loader refuses a weight file that resolves outside its component's directory, so a shard is
not a symlink but a sparse stand-in: the shard's own safetensors header and byte size, which are all a plan reads of it,
and zeros for its values. One reader of a plan looks at values, the float16 range check of a bfloat16 creator; zeros
would always pass it, so only the components whose real shards were scanned and fit (`WEIGHTS_FIT_FLOAT16`) are served,
and `pin_pre_contract_prompt_lengths` answers the check with that record (a scan reads every byte again for every test).
A test that computes with the weights asks for them (`weights_read`) and an old container is refused there.
"""
from __future__ import annotations

import atexit
import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

#: the model registry's creator dtypes, by container and component
CREATOR_DTYPES = Path(__file__).parent / "dtype" / "data" / "catalogue_creator_dtypes.json"
#: (container, component) whose installed shards `nbxtensor.io.fp16_range_scan` read whole and found inside float16's range
WEIGHTS_FIT_FLOAT16 = {
    ("TinyLlama-1.1B-Chat-v1.0", "model"), ("TinyLlama-1.1B-Chat-v1.0", "lm_head"),
    ("Qwen2.5-Coder-7B-Instruct", "model"), ("Qwen2.5-Coder-7B-Instruct", "lm_head"),
    ("granite-3.1-1b-a400m-instruct", "model"), ("granite-3.1-1b-a400m-instruct", "lm_head"),
    ("GLM-4.7-Flash", "model"), ("GLM-4.7-Flash", "lm_head"),
}
#: installed container -> the view of it this process serves
_VIEWS: dict = {}

#: (container, prompt, enable_thinking) -> prefill tokens, as main 6aface47 counted them
COUNTED_ON_MAIN = {
    ("TinyLlama-1.1B-Chat-v1.0", "hi", None): 16,
    ("TinyLlama-1.1B-Chat-v1.0", "Hello", None): 16,
    ("TinyLlama-1.1B-Chat-v1.0", "Explain what a GPU is in one sentence and why it is fast.", None): 30,
    ("TinyLlama-1.1B-Chat-v1.0", "Explain in three sentences why the sky is blue and the sunset red.", None): 31,
    ("TinyLlama-1.1B-Chat-v1.0", "Explain why the sky is blue.", None): 23,
    ("TinyLlama-1.1B-Chat-v1.0",
     " ".join(["The quick brown fox jumps over the lazy dog near the river bank."] * 30), None): 495,
    ("Qwen2.5-Coder-7B-Instruct", "hi", None): 30,
    ("Qwen2.5-Coder-7B-Instruct", "Write a Python function that returns the n-th Fibonacci number.", None): 41,
}


_VIEW_PREFIX = "nbx-creator-dtype-view-"


def _views_root() -> Path:
    if None not in _VIEWS:
        _VIEWS[None] = Path(tempfile.mkdtemp(prefix=_VIEW_PREFIX))
        atexit.register(shutil.rmtree, _VIEWS[None], ignore_errors=True)
    return _VIEWS[None]


def _stand_in(shard: Path, at: Path) -> None:
    """`shard`'s header and byte size at `at`, its values left as a hole (zeros)."""
    with open(shard, "rb") as src, open(at, "wb") as out:
        length = src.read(8)
        out.write(length + src.read(int.from_bytes(length, "little")))
        out.truncate(shard.stat().st_size)


def with_creator_dtypes(root: Path, weights_read: bool = False) -> Path:
    """The container at `root` with every component's `config.creator_dtype` stated: `root` itself when it states them
    all, else its view (module docstring), `<session directory>/<the container's name>`."""
    root = Path(root)
    if root in _VIEWS:
        return _VIEWS[root]
    lacking = {}
    for path in sorted((root / "components").glob("*/profile.json")):
        profile = json.loads(path.read_text(encoding="utf-8"))
        if "creator_dtype" not in (profile.get("config") or {}):
            lacking[path.relative_to(root)] = profile
    if not lacking:
        return root
    if weights_read:
        raise LookupError(f"{root.name} was built before the contract's creator_dtype and its view holds no weight values: "
                          f"rebuild the container to compute with it")
    registry = json.loads(CREATOR_DTYPES.read_text(encoding="utf-8"))["components"]
    for rel, profile in lacking.items():
        component = rel.parts[1]
        if component not in registry.get(root.name, {}):
            raise LookupError(f"{root.name}/{component} states no creator_dtype and {CREATOR_DTYPES.name} holds none")
        if registry[root.name][component] == "bfloat16" and (root.name, component) not in WEIGHTS_FIT_FLOAT16:
            raise LookupError(f"{root.name}/{component}: its shards were not scanned against the float16 range "
                              f"(WEIGHTS_FIT_FLOAT16), and the view's stand-ins would hide a weight past it")
        profile["config"] = {**(profile.get("config") or {}), "creator_dtype": registry[root.name][component]}
    view = _views_root() / root.name
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if path.is_dir():
            (view / rel).mkdir(parents=True, exist_ok=True)
        elif rel in lacking:
            (view / rel).parent.mkdir(parents=True, exist_ok=True)
            (view / rel).write_text(json.dumps(lacking[rel]), encoding="utf-8")
        elif path.suffix == ".safetensors" and rel.parts[0] == "components":
            (view / rel).parent.mkdir(parents=True, exist_ok=True)
            _stand_in(path, view / rel)
        else:
            (view / rel).parent.mkdir(parents=True, exist_ok=True)
            (view / rel).symlink_to(path)
    _VIEWS[root] = view
    return view


def _carries_the_contract(root: Path) -> bool:
    topo = json.loads((root / "topology.json").read_text(encoding="utf-8"))
    tok = (topo.get("modules") or {}).get("tokenizer")
    path = ((tok.get("path") if isinstance(tok, dict) else tok) or "modules/tokenizer")
    cfg = root / str(path).rstrip("/") / "tokenizer_config.json"
    return cfg.is_file() and "eos_token_id" in json.loads(cfg.read_text(encoding="utf-8"))


def _counting(engine_count, refuse):
    def counted(root, prompt, defaults=None, enable_thinking=None, system=None, **asked):
        root = Path(root)
        if _carries_the_contract(root):
            return engine_count(root, prompt, defaults, enable_thinking=enable_thinking, system=system, **asked)
        key = (root.name, prompt, enable_thinking)
        if system is not None or any(v is not None for v in asked.values()) or key not in COUNTED_ON_MAIN:
            refuse(f"{key} plans a container built before the tokenizer contract and has no count recorded "
                   f"on main (tests/unit/_pre_contract_prompts.py)")
        return COUNTED_ON_MAIN[key]
    return counted


def _scanning(engine_scan):
    def scanned(shards):
        shards = [Path(s) for s in shards]
        if shards and all(any(p.name.startswith(_VIEW_PREFIX) for p in s.parents) for s in shards):
            return SimpleNamespace(fits=True, key=None, abs_max=None)       # WEIGHTS_FIT_FLOAT16, or the view was refused
        return engine_scan(shards)
    return scanned


def pin_pre_contract_prompt_lengths(monkeypatch) -> None:
    """Count an old container's prompt as main did and answer its view's float16 range check with the recorded scan; a
    rebuilt container is counted and scanned by the engine."""
    import nbxtensor.io as library_io
    from neurobrix.core.runtime import prompt_length as pl
    from neurobrix.nbx import safetensors_scan
    monkeypatch.setattr(pl, "prompt_tokens", _counting(pl.prompt_tokens, pytest.fail))
    for reader in (library_io, safetensors_scan):           # the Triton planner's, the PyTorch planner's
        monkeypatch.setattr(reader, "fp16_range_scan", _scanning(reader.fp16_range_scan))


def _refuse_in_child(message):
    raise RuntimeError(message)


def install_in_child() -> None:
    """The same count and range record in a `neurobrix` child the test starts (its `sitecustomize`, `child_env`)."""
    import nbxtensor.io as library_io
    from neurobrix.core.runtime import prompt_length as pl
    from neurobrix.nbx import safetensors_scan
    pl.prompt_tokens = _counting(pl.prompt_tokens, _refuse_in_child)
    for reader in (library_io, safetensors_scan):
        reader.fp16_range_scan = _scanning(reader.fp16_range_scan)


def child_env(env: dict, tmp_path: Path) -> dict:
    """`env` for a `neurobrix` child that counts an old container's prompt as main did: a `sitecustomize` on its
    path installs `install_in_child` before the CLI runs."""
    import os
    site = tmp_path / "pre_contract_site"
    site.mkdir(exist_ok=True)
    (site / "sitecustomize.py").write_text(
        "from tests.unit._pre_contract_prompts import install_in_child\ninstall_in_child()\n", encoding="utf-8")
    repo = Path(__file__).resolve().parents[2]
    parts = [str(site), env.get("PYTHONPATH", ""), str(repo)]
    return {**env, "PYTHONPATH": os.pathsep.join(p for p in parts if p)}


def admit_pre_contract_containers(monkeypatch) -> None:
    """Open an installed container of this rack built before the symbolic fixed point stamp.

    The tools open a container only when every graph declares the fixed point (`nbx.fixed_point.refuse_unstamped`),
    as the engine loads it. The installed containers recorded above predate that stamp; a test that plans one tests
    the plan, not the stamp, so only those named containers are admitted: any other unstamped container is still
    refused by name.
    """
    from neurobrix.nbx import fixed_point as fp
    installed = {model for model, _prompt, _thinking in COUNTED_ON_MAIN}
    real = fp.refuse_unstamped

    def refuse(cache_path, topology):
        if Path(cache_path).name not in installed:
            real(cache_path, topology)
    monkeypatch.setattr(fp, "refuse_unstamped", refuse)
