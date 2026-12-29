"""Prism chooses a serving session's prefill chunk C from the certified times of each candidate's census keys
(docs/design/prism_kv.md §5bis; pytorch/prism/prefill_chunk.py), never a constant; None, its reason stated, when no
candidate's keys are all certified. A SERVED Triton turn is still cut then, at the rows the plan prices its prefill at:
certified times choose the fastest chunk, never whether the turn is cut (card 4081: without a record,
DeepSeek-Prover-V2-7B served 28 032 tokens in one pass and ran out of a V100-32GB).

Before (A, 2026-11-08): `KVCachePlan.prefill_chunk` was always None - "Prism chooses no C yet" - and the exactness
of "A then B" against "A+B" held only when a test set the field by hand.

What this test does if the code is wrong:
1. the rule on a record: a candidate with an uncertified key is chosen anyway, the dearer one is chosen, a tie is
   not broken to the smaller C, or None comes without the key that refused each candidate - red;
2. TinyLlama planned for the Triton engine on the pinned 16 GB card, with a census chunk record in a redirected
   census root and the certified times stubbed: the plan's C is the candidate the stub makes cheapest, and with the
   record's container hash stale the plan says no record holds this graph; the compiled engine states that it keeps
   no certified times (red on main: no chooser, the field always None, no reason field);
3. a served Triton plan without a record, without a certified candidate, with its cache partly on the host or over two
   card classes plans None (one unpriced pass), hides why no time chose, or changes the choice where one is certified;
   a run (not served) starts to be cut - red.

Run: python -m pytest tests/unit/prism/test_a_session_chunk_is_chosen_from_certified_times.py
"""
import json

import pytest
from tests.unit.prism._pinned_machine import container_root, profile, V100_16GB, pin_no_calibration, pin_dedicated_card

@pytest.fixture(autouse=True)
def _the_card_reads_as_the_profile_states(monkeypatch):
    """The plans read the card through `_prepare_devices`: pinned to the V100-16GB profile's own runtime facts
    (16151 MB, 306 MB of context), never the live card (card-less, the reading raised; on a card host it planned on
    whatever the card held at that moment)."""
    pin_dedicated_card(monkeypatch, 16151, 306, "an idle V100-16GB, as the profile states it")


MODEL = "TinyLlama-1.1B-Chat-v1.0"


def _record(costs_by_rows):
    """A chunk record: per candidate one graph key and one attention key per key length 1..4 pages."""
    cands = []
    for C in costs_by_rows:
        cands.append({"rows": C, "graph": [["k.mm", f"({C},)", "fp32", 2]],
                      "attention": [[tk, "k.sm", f"({C}, {tk})", "fp32", 1] for tk in range(C, 257, 64)]})
    return {"candidates": cands}


def test_the_cheapest_certified_candidate_is_chosen():
    from neurobrix.pytorch.prism import prefill_chunk as PC
    times = {"(64,)": 1.0, "(128,)": 1.5}

    def served(kernel, dtype, key):
        if kernel == "k.mm":
            return times.get(key)
        return 0.1
    # a turn of 128 rows: C=64 costs 2 chunks x 2 ops x 1.0 + attention at 64 and 128; C=128 one chunk x 2 x 1.5 + one
    C, why = PC.choose(_record([64, 128]), [64, 128], 128, served)
    assert C == 128 and "C=128" in why and "C=64" in why, why          # 3.1 ms against 4.2 ms
    times["(128,)"] = 3.0
    assert PC.choose(_record([64, 128]), [64, 128], 128, served)[0] == 64
    del times["(64,)"]                                                  # C=64's graph key no longer certified
    C, why = PC.choose(_record([64, 128]), [64, 128], 128, served)
    assert C == 128 and "C=64: 1 key(s) not certified, first k.mm (64,)" in why, why
    del times["(128,)"]
    C, why = PC.choose(_record([64, 128]), [64, 128], 128, served)
    assert C is None and why.startswith("one chunk per turn: no candidate's keys are all certified"), why
    assert "C=128: 1 key(s) not certified" in why
    assert PC.choose(None, [64], 128, served) == (None, "one chunk per turn: the derived census holds no "
                                                        "prefill-chunk record for this model")


def test_a_tie_takes_the_smaller_chunk():
    from neurobrix.pytorch.prism import prefill_chunk as PC
    rec = {"candidates": [{"rows": 64, "graph": [["k", "a", "fp32", 1]], "attention": []},
                          {"rows": 128, "graph": [["k", "b", "fp32", 1]], "attention": []}]}
    assert PC.choose(rec, [64, 128], 128, lambda k, d, key: 2.0 if key == "b" else 1.0)[0] == 64


def _plan(monkeypatch, tmp_path, mode, served, container=None, serve=False):
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import request_input_config
    from neurobrix.kernels import census_table as T
    from neurobrix.nbx import NBXContainer
    pin_no_calibration(monkeypatch)
    root = container_root(MODEL)
    rec = dict(_record([64, 128]), model=root.name, mode="triton", container=container or T.container_sha(root))
    monkeypatch.setattr(T, "ROOT", tmp_path)
    path = T.table_path("nvidia", "volta", 16)
    path.parent.mkdir(parents=True)
    T.chunks_path(path).write_text(json.dumps(rec) + "\n")
    if mode == "triton":
        from neurobrix.triton.prism import PrismSolver, loader as triton_loader, prefill_chunk as PC
        monkeypatch.setattr(PC, "certified_times", lambda vendor, arch, cls: served)
        prof = profile(V100_16GB, loader=triton_loader)
    else:
        from neurobrix.pytorch.prism import PrismSolver
        prof = profile(V100_16GB)
    c = NBXContainer.load(str(root))
    man = c.get_manifest() or {}
    flag = "--triton" if mode == "triton" else "--compiled"
    args = create_parser().parse_args(["run", "--model", MODEL, "--prompt", "hi", "--max-tokens", "32", flag])
    solver, config = PrismSolver(), request_input_config(args, man, man.get("family"), c.cache_path)
    if serve:
        return solver.solve_smart(c, prof, config, serve_mode=True, mode=mode).kv_cache_plan
    return solver.solve(c, prof, config, mode=mode).kv_cache_plan


def test_the_plan_carries_the_chosen_chunk_and_its_reason(monkeypatch, tmp_path):
    served = lambda kernel, dtype, key: {"(64,)": 1.0, "(128,)": 1.5}.get(key, 0.1)
    kv = _plan(monkeypatch, tmp_path, "triton", served)
    assert kv.prefill_chunk == 128, (kv.prefill_chunk, kv.prefill_chunk_reason)
    assert kv.prefill_chunk_reason.startswith("C=128: the cheapest certified turn of 128 rows"), kv.prefill_chunk_reason


def test_a_record_of_another_graph_is_none_and_said(monkeypatch, tmp_path):
    kv = _plan(monkeypatch, tmp_path, "triton", lambda *a: 1.0, container="0000000000000000")
    assert kv.prefill_chunk is None and "holds no prefill-chunk record" in kv.prefill_chunk_reason


def test_the_compiled_engine_states_why_it_plans_one_chunk(monkeypatch, tmp_path):
    kv = _plan(monkeypatch, tmp_path, "compiled", lambda *a: 1.0)
    assert kv.prefill_chunk is None and "compiled engine keeps no certified kernel times" in kv.prefill_chunk_reason


# the request states one page of rows
BY_THE_PLAN = "chunks of 64 rows: the rows the plan prices a served turn's prefill at (whole pages of 64); "


def test_a_served_turn_without_a_record_is_cut_at_the_rows_the_plan_prices(monkeypatch, tmp_path):
    kv = _plan(monkeypatch, tmp_path, "triton", lambda *a: 1.0, container="0000000000000000", serve=True)
    assert kv.prefill_chunk == 64, kv.prefill_chunk_reason
    assert kv.prefill_chunk_reason == (BY_THE_PLAN + "no certified kernel times to choose among them "
                                       "(the derived census holds no prefill-chunk record for this model)")


def test_a_served_turn_whose_record_has_no_certified_candidate_is_cut_and_says_the_first_key(monkeypatch, tmp_path):
    kv = _plan(monkeypatch, tmp_path, "triton", lambda *a: None, serve=True)
    assert kv.prefill_chunk == 64, kv.prefill_chunk_reason
    assert kv.prefill_chunk_reason.startswith(BY_THE_PLAN + "no certified kernel times to choose among them (")
    assert "first k.mm (64,)" in kv.prefill_chunk_reason


@pytest.mark.parametrize("large_ms, want", [(1.5, 128), (9.0, 64)])
def test_a_certified_record_chooses_for_a_served_turn_as_for_a_run(monkeypatch, tmp_path, large_ms, want):
    served = lambda kernel, dtype, key: {"(64,)": 1.0, "(128,)": large_ms}.get(key, 0.1)
    kv = _plan(monkeypatch, tmp_path, "triton", served, serve=True)
    assert kv.prefill_chunk == want and kv.prefill_chunk_reason.startswith(f"C={want}: the cheapest certified turn")
    assert "no certified kernel times" not in kv.prefill_chunk_reason


def _chunk(cards, devices, *, serve, tiles={}, seq_len=None, mode="triton", times=lambda *a: None, sequences=1):
    """`_prefill_chunk` itself over stated cards: {index: (vendor, profile, class)}."""
    from types import SimpleNamespace as N
    from neurobrix.triton.prism import solver as S
    from neurobrix.core.state import price as P
    s = S.PrismSolver.__new__(S.PrismSolver)
    s._mode, s._serve_requested, s._input_config = mode, serve, N(seq_len=seq_len)
    s._kv_sequences = lambda container: sequences
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(S, "_device_is_unified", lambda d, prof: False)
        mp.setattr(S.PC, "card_tables", lambda spec: cards[spec.index])
        mp.setattr(S.PC, "chunk_record", lambda *a: None)
        mp.setattr(S.PC, "certified_times", lambda *a: times)
        mp.setattr("neurobrix.core.config.loader.get_vendor_config", lambda vendor, arch: {"memory": arch})
        mp.setattr(P, "paged_cache_params", lambda *a: (tiles.get(a[4], 64), False))
        mp.setattr(P, "session_prefill_rows", lambda defaults: 256)
        kv = N(session_reach=4096, num_kv_heads=1, k_head_dim=8, v_head_dim=8, dtype="fp16", kv_quant="none", memory_bytes=1)
        return s._prefill_chunk(N(cache_path="/x"), kv, None, N(devices=[N(index=i) for i in cards]), devices)


V16, V32 = ("nvidia", "volta", 16), ("nvidia", "other", 32)


def test_a_served_cache_partly_on_the_host_is_cut_and_a_run_is_not():
    C, why = _chunk({0: V16}, {"cuda:0", "cpu"}, serve=True)
    assert C == 256 and "the decoder's cache lives on cpu, which certifies no kernel time" in why, why
    assert "no certified kernel times" in why           # the phrase the served turn's rows are raised by
    C, why = _chunk({0: V16}, {"cuda:0", "cpu"}, serve=False)
    assert C is None and why.startswith("one chunk per turn: the decoder's cache lives on cpu"), why


def test_a_served_cache_over_two_card_classes_takes_the_larger_page():
    C, why = _chunk({0: V16, 1: V32}, {"cuda:0", "cuda:1"}, serve=True, tiles={"volta": 64, "other": 128}, seq_len=400)
    assert C == 384 and "whole pages of 128" in why and "several classes" in why, (C, why)
    assert "no certified kernel times" in why
    C, why = _chunk({0: V16, 1: V32}, {"cuda:0", "cuda:1"}, serve=False)
    assert C is None and why.startswith("one chunk per turn: the decoder's cards are of several classes"), why


def test_a_served_chunk_is_the_requests_priced_rows_when_it_states_them():
    assert _chunk({0: V16}, {"cuda:0"}, serve=True, seq_len=1000)[0] == 960
    assert _chunk({0: V16}, {"cuda:0"}, serve=True)[0] == 256
    assert _chunk({0: V16}, {"cuda:0"}, serve=True, seq_len=1000, mode="compiled")[0] == 960


def test_a_cache_on_no_card_is_never_cut():
    for devices in ({"cpu"}, {"cuda:7"}):
        C, why = _chunk({0: V16}, devices, serve=True)
        assert C is None and why.startswith("one chunk per turn: "), why


@pytest.mark.parametrize("mode", ["triton", "compiled"])
def test_a_served_chunk_no_certified_time_chose_says_the_phrase_its_readers_look_for(mode):
    """`served_prefill` raises the rows, and the flow cuts the turn's tail (`certified_chunk`), on this phrase alone."""
    from neurobrix.triton.prism.served_prefill import UNTIMED
    C, why = _chunk({0: V16}, {"cuda:0"}, serve=True, mode=mode)
    assert C == 256 and UNTIMED in why, why


@pytest.mark.parametrize("serve", [True, False])
def test_a_cache_of_several_sequences_is_never_cut(serve):
    C, why = _chunk({0: V16}, {"cuda:0"}, serve=serve, sequences=2)
    assert C is None and why == "one chunk per request: chunked prefill serves one sequence (plan holds 2)", why
