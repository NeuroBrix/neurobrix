"""`neurobrix autotune status` says what each memory class is SERVED, not only what it proved: one profile is one
die, so a proof made on one class serves the other, unless the key is in that class's size-refusal register
(owner 2026-12-05, the library's `serving_heads`).

What it would do if the code were wrong: a status still counting per proving class says 32 GB is served one shape
where it is served two (red); one that ignored the register serves the refused key on 16 GB (red)."""
import json

from nbxtensor.ops import autotune_certified as C

from neurobrix.triton.cli_commands import autotune as A

QUAL = "nbxtensor.ops.matmul.matmul_kernel"


def _proof(mb):
    return {"backend": {"triton": "3.9.0", "name": "cuda"}, "machine": {"device": {"memory_mb": mb}}}


def test_a_proof_on_one_class_is_served_on_both_and_a_refused_key_is_not(tmp_path, monkeypatch):
    root = tmp_path / "nvidia" / "volta"
    root.mkdir(parents=True)
    k16, k32 = "(1, 2, 3)", "(4, 5, 6)"
    (root / "matmul_kernel.fp32.json").write_text(json.dumps({
        "kernel": QUAL, "entries": {k16: {"config": {}, "proof": _proof(16384)},
                                    k32: {"config": {}, "proof": _proof(32768)}}}))
    # the 32 GB key is too large for a 16 GB card: refused there by size, never served there by the other class
    (root / "refused.16g.jsonl").write_text(json.dumps({"kernel": QUAL, "key": k32}) + "\n")
    monkeypatch.setattr(C, "directory", lambda: tmp_path)
    monkeypatch.setattr(C, "executing_memory_gb", lambda: None)
    st = A._status_counts(("nvidia", "volta"))
    assert st["proven"] == {16: 1, 32: 1}
    assert st["served"] == {16: 1, 32: 2}
