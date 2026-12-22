"""The prompt lengths of the installed rack containers built before the contract's tokenizer facts (section 2.3).

The tokenizer now reads `eos_token_id` and its other facts from `tokenizer_config.json` by the container contract and
refuses a container that does not carry them, as the engine must (red line 23). The containers installed on this rack
(TinyLlama-1.1B-Chat-v1.0, Qwen2.5-Coder-7B-Instruct) were built before the model registry wrote those keys, so every
plan of them stops at the prompt's count, before Prism is reached. The tests that plan them test Prism, not the
tokenizer: they keep the prompt length main counted for the same container and prompt (recorded 2026-12-21 on main
6aface47 with the engine's own `prompt_length.prompt_tokens`), and nothing else.

Only a container whose tokenizer file lacks the contract's `eos_token_id` takes the recorded count; a rebuilt container
is counted by the engine. A (model, prompt) not recorded here fails the test by name: a new plan of an old container
needs its count recorded on main first, never a number written by hand.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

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


def _carries_the_contract(root: Path) -> bool:
    topo = json.loads((root / "topology.json").read_text(encoding="utf-8"))
    tok = (topo.get("modules") or {}).get("tokenizer")
    path = ((tok.get("path") if isinstance(tok, dict) else tok) or "modules/tokenizer")
    cfg = root / str(path).rstrip("/") / "tokenizer_config.json"
    return cfg.is_file() and "eos_token_id" in json.loads(cfg.read_text(encoding="utf-8"))


def _counting(engine_count, refuse):
    def counted(root, prompt, defaults=None, enable_thinking=None):
        root = Path(root)
        if _carries_the_contract(root):
            return engine_count(root, prompt, defaults, enable_thinking=enable_thinking)
        key = (root.name, prompt, enable_thinking)
        if key not in COUNTED_ON_MAIN:
            refuse(f"{key} plans a container built before the tokenizer contract and has no count recorded "
                   f"on main (tests/unit/_pre_contract_prompts.py)")
        return COUNTED_ON_MAIN[key]
    return counted


def pin_pre_contract_prompt_lengths(monkeypatch) -> None:
    """Count an old container's prompt as main did; a rebuilt container is counted by the engine."""
    from neurobrix.core.runtime import prompt_length as pl
    monkeypatch.setattr(pl, "prompt_tokens", _counting(pl.prompt_tokens, pytest.fail))


def _refuse_in_child(message):
    raise RuntimeError(message)


def install_in_child() -> None:
    """The same count in a `neurobrix` child the test starts (its `sitecustomize`, `child_env`)."""
    from neurobrix.core.runtime import prompt_length as pl
    pl.prompt_tokens = _counting(pl.prompt_tokens, _refuse_in_child)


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
