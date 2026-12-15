"""The derived census keys a serving session's CONTINUED prefill (docs/design/prism_kv.md §5bis): a turn's chunk
attends over the cache's keys gathered as whole pages with an explicit 0/-inf mask (triton/kv_cache.py
`_prefill_over_pages`), keyed through the launch-key functions the wrappers use (`_op_launches`, decode_kv
`continued`), and records each prefill-chunk candidate's keys for Prism (`_session_chunks`).

Before (2026-11-08): `neurobrix run --turns` on TinyLlama, Triton, certified-only, stopped at turn 2 on
`baddbmm_kernel fp32 (M_BUCKET=32 N_BUCKET=192 K_BUCKET=64 ...)` - 28 new rows over 192 whole-page keys - a key the
census never formed: it keyed a prefill's attention only where its query rows equal its keys.

What this test does if the code is wrong (TinyLlama, the 16 GB profile, its top rung, derived - nothing runs):
1. no chunk planned: the candidates' continuation is not derived - a 64-row chunk's softmax over 192 whole-page keys
   absent - or no chunk record names the candidates (whole pages up to the session's priced prefill rows) with their
   graph and their attention at every whole-page key length up to the reach - red (red on main: no such key, no
   record). A turn running its own 28 rows in one chunk is NOT keyed (the crossed grid of every turn length with every
   key length is not derived): its turn-2 key stays absent, said;
2. the plan's chunk C = 128: the continuation is keyed at 128 rows only - the 64-row key absent, the 128-row softmax
   over 192 keys present.

Run: python -m pytest tests/unit/census/test_the_census_keys_a_sessions_continued_prefill.py
"""
import sys
import types
from pathlib import Path

import pytest
from tests.unit.workshop_configuration import the_workshop_configuration  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
MODEL = "TinyLlama-1.1B-Chat-v1.0"
HW = "default-ff6008b7"
TURN2 = ("baddbmm", "(32, 192, 64, True, False, False, 'fp32', 'fp32', 'fp32', 'fp32')")
# at 128 rows the scores product takes the matrix unit (no autotune key); its softmax over 192 keys (a next power of
# two of 256 columns, 32 heads x 128 rows) is the keyed launch
AT128 = ("softmax.forward", "(4096, 256, False, 'fp32', 'fp32')")
AT64 = ("softmax.forward", "(2048, 256, False, 'fp32', 'fp32')")


_UNPLANNED = object()


def _derive(monkeypatch, chunk=_UNPLANNED):
    sys.path.insert(0, str(REPO / "tools"))
    with the_workshop_configuration():
        import certified_census as CC
    import derived_census as D
    if not (D.CACHE / MODEL / "manifest.json").exists():
        pytest.skip(f"{MODEL} is not in the engine cache")
    try:
        from neurobrix.triton.prism.loader import load_profile
        load_profile(HW)
    except Exception as e:                  # a machine without this rack's profile
        pytest.skip(f"profile {HW}: {e}")
    # chunk=None: the plan as before Prism chose a chunk (Prism now plans one from the certified times, so the
    # candidates' case is the plan with its chunk cleared); an int: that chunk planned; unset: Prism's own plan.
    if chunk is not _UNPLANNED:
        real = D.plan_record

        def with_chunk(*a, **k):
            p = real(*a, **k)
            p["kv_cache"]["prefill_chunk"] = chunk
            return p
        monkeypatch.setattr(D, "plan_record", with_chunk)
    D.SESSION_CHUNKS.clear()
    req = CC.census_requests(MODEL, CC._family(MODEL), [], None)[0]
    derived, _plan, _P, unhandled = D.derive_keys(MODEL, HW, "triton", CC.rungs_for(HW)[-1], req)
    assert not [w for w in unhandled if not w.startswith(("NOTE ", D.KEYLESS))], unhandled
    return {(q, k) for _u, q, k in derived}, D.SESSION_CHUNKS.get("triton")


def test_the_candidates_continuation_is_derived_and_recorded(monkeypatch):
    keys, rec = _derive(monkeypatch, chunk=None)
    assert AT64 in keys and AT128 in keys, "the candidates' continuation over 192 whole-page keys is not derived"
    assert TURN2 not in keys, "a 28-row one-chunk turn is keyed: the crossed grid is derived after all"
    assert rec is not None and rec["page_tokens"] == 64 and rec["reach"] == 2048, rec and rec["page_tokens"]
    assert [c["rows"] for c in rec["candidates"]] == [64, 128]
    for c in rec["candidates"]:
        tks = sorted({a[0] for a in c["attention"]})
        assert tks == list(range(c["rows"], 2049, 64)), (c["rows"], tks[:3], tks[-3:])
        assert c["graph"] and all(len(r) == 4 and r[3] >= 1 for r in c["graph"])
        assert not any("baddbmm" in r[0] and r[1].startswith(f"({c['rows']}, {c['rows']},") for r in c["graph"]), \
            "the chunk's graph carries the one-pass prefill's attention"


def test_a_planned_chunk_keys_its_rows_only(monkeypatch):
    keys, rec = _derive(monkeypatch, chunk=128)
    assert AT128 in keys and AT64 not in keys and TURN2 not in keys
    assert rec["prefill_chunk"] == 128


def test_a_chunk_reads_what_the_graph_wrote_where_a_one_pass_prefill_reads_the_cache_dtype(monkeypatch):
    """A chunk over whole pages answers its attention in Q's dtype (`chunk_attention` gathers K and V in it): its
    graph is derived with no cache dtype named, so the ops after the attention keep an fp32 Q's width. A one-pass
    prefill aligns Q, K and V to the cache's dtype. Red if the chunk's graph reuses the one-pass prefill's binding."""
    sys.path.insert(0, str(REPO / "tools"))
    import derived_census as D
    from nbxtensor import DType
    seen = []

    def run_at_inputs(model, comp, cdtype, mode, inputs, *a, decode_kv=None, **k):
        seen.append(decode_kv)
        return [("sdpa", "flash", ("k",)), ("sum", "reduce", ("fp32",))], {}
    monkeypatch.setattr(D, "run_at_inputs", run_at_inputs)
    got = D._chunk_at("m", "triton", "lm", "float32", lambda n: {"input_ids": [1, n]}, 64, True, (), None)
    assert seen == [{"prefill": True}] and ("sum", "reduce", ("fp32",)) in got
    ops = {"sdpa": {"op_type": "aten::scaled_dot_product_attention", "input_tensor_ids": ["q", "k", "v"]}}
    assert D._cache_reads(ops, seen[0]) == {}
    assert D._cache_reads(ops, {"prefill": True, "dtype": DType.float16}) == {"sdpa": dict.fromkeys("qkv", "float16")}


def test_a_chunks_own_keys_reach_the_census_and_its_record_leaves_attention_to_the_pages(monkeypatch):
    """`_session_chunks` end to end, every reader of the machine and the container stubbed: the chunk's graph keys at
    its rows (an fp32 reduction after a whole-page attention) are in the keys the census certifies AND in the record
    Prism prices from; the attention is keyed only at the whole-page key lengths, never in the record's graph. Red if
    the chunk's keys are left out of the census, or the record's graph keeps the attention."""
    sys.path.insert(0, str(REPO / "tools"))
    import derived_census as D
    import nbxtensor.device
    from nbxtensor import tuning
    from neurobrix.core.state import price as P
    from neurobrix.kernels import census_table
    from neurobrix.triton.kernels import autotune_certify
    page = 64
    monkeypatch.setattr(tuning, "certified", lambda: types.SimpleNamespace(output_dtype=lambda t, k: "fp32",
                                                                            key_repr=repr))
    monkeypatch.setattr(tuning, "tiling_sizes", lambda: types.SimpleNamespace(PAGED_DECODE_TILE_CANDIDATES=(16,)))
    monkeypatch.setattr(nbxtensor.device, "device_files", lambda: types.SimpleNamespace(
        in_force=lambda: {"memory": {"state_page_granule_bytes": 1, "async_release": False}}))
    monkeypatch.setattr(P, "paged_cache_params", lambda *a: (page, None))
    monkeypatch.setattr(P, "prefill_chunk_candidates", lambda pg, rows: [page])
    monkeypatch.setattr(P, "session_prefill_rows", lambda defaults: page)
    monkeypatch.setattr(autotune_certify, "census_tuners", lambda names: {})
    monkeypatch.setattr(census_table, "container_sha", lambda path: "sha")
    monkeypatch.setattr(D, "runtime_graph", lambda model, comp: {"ops": {
        "sdpa": {"op_type": "aten::scaled_dot_product_attention"}, "sum": {"op_type": "aten::sum"}}})
    chunk = [("sdpa", "flash", ("one-pass",)), ("sum", "reduce", ("fp32",))]
    monkeypatch.setattr(D, "run_at_inputs", lambda *a, decode_kv=None, **k: (chunk, {}))
    monkeypatch.setattr(D, "_continued_at", lambda m, mo, lm, cd, feed, n, keys_len, *a: frozenset(
        {("sdpa", "flash", ("pages", keys_len))}))
    plan = {"kv_cache": {"num_kv_heads": 1, "k_head_dim": 8, "v_head_dim": 8, "dtype": "float16",
                         "memory_bytes": 1 << 20, "prefill_chunk": None}}
    session = {"lm": "lm", "feed": lambda n: {"input_ids": [1, n]}, "reach": 2 * page}
    keys, record = D._session_chunks("m", "triton", plan, {}, session, "float32", True, (), None)
    assert ("sum", "reduce", ("fp32",)) in keys, "the chunk's own keys are not in the census"
    assert ("sdpa", "flash", ("one-pass",)) not in keys, "a one-pass attention a chunk never launches is keyed"
    assert {("sdpa", "flash", ("pages", j * page)) for j in (1, 2)} <= keys
    (cand,) = record["candidates"]
    assert [r[0] for r in cand["graph"]] == ["reduce"], "the record's graph keeps the attention"
    assert sorted({a[0] for a in cand["attention"]}) == [page, 2 * page]
