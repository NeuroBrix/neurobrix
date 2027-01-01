"""The decoder a flow runs, its text head, the tables its rows come from and their scale are the container's words
(contract 2.6): `lm_facts` gives them to the plan and to the flows, `flow_reads` says which components and which weights
they make the flow read, `tied_weights` what a component reads in another. A missing word is refused by its name.

What these tests do if the code is wrong: a reader that falls back on another key, another component or a default gives a
value where a refusal is asked, or the wrong name where the topology gives two; each cell is then red."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime import lm_facts
from neurobrix.core.runtime.flow_reads import components_read_by_the_flow, disk_role, index_of
from neurobrix.core.runtime.tied_weights import TiedWeightsError, bind_ties_across, ties_across, ties_within
from tests.unit.decoder_facts import TABLE, decoding, table

SPLIT = decoding("vlm", "lm", head="lm_head", components=("vision", "tables"), layer_rows=table("tables", "layers", 16.0),
                 rows=table("lm", "tokens", 50.5))
STORED = {"lm": ["tokens", "block.0.w"], "lm_head": ["weight"], "tables": ["layers", "other"], "vision": ["patch"]}


def _without(topology, *path):
    out = copy.deepcopy(topology)
    held = out
    for key in path[:-1]:
        held = held[key]
    del held[path[-1]]
    return out


def _with(topology, value, *path):
    out = copy.deepcopy(topology)
    held = out
    for key in path[:-1]:
        held = held[key]
    held[path[-1]] = value
    return out


# ---- the decoder and its head -----------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", lm_facts.DECODING_FLOWS)
def test_every_decoding_flow_names_its_decoder_and_its_head_in_one_place(kind):
    topology = decoding(kind, "lm", head="lm_head")
    assert lm_facts.lm_component(topology) == lm_facts.decode_lm_component(topology) == "lm"
    assert lm_facts.head_component(topology) == "lm_head"
    assert lm_facts.head_component(decoding(kind, "lm")) is None, "the decoder's graph gives the logits"


@pytest.mark.parametrize("key", ["lm_component", "head_component"])
def test_a_flow_that_leaves_one_unnamed_is_refused_by_the_key(key):
    with pytest.raises(ContractRefusal, match=key):
        lm_facts.decoder_names(_without(SPLIT, "flow", "generation", key)["flow"])


def test_a_name_that_is_no_component_is_refused():
    for reader, key in ((lm_facts.lm_component, "lm_component"), (lm_facts.head_component, "head_component")):
        with pytest.raises(ContractRefusal, match="'elsewhere' is no component"):
            reader(_with(SPLIT, "elsewhere", "flow", "generation", key))


def test_the_text_head_of_a_model_whose_generation_writes_images_is_named_apart():
    topology = decoding("autoregressive_generation", "lm", head="image_head", components=("text_head",),
                        generation={"type": "autoregressive_image"}, vlm={"head_component": "text_head"})
    assert lm_facts.decoder_names(topology["flow"]) == ("lm", "text_head")
    with pytest.raises(ContractRefusal, match="head_component"):
        lm_facts.decoder_names(_without(topology, "flow", "vlm", "head_component")["flow"])
    # a decode of codes alone has no text answer: its one head is its generation's
    assert lm_facts.decoder_names(_without(topology, "flow", "vlm")["flow"]) == ("lm", "image_head")
    # a text generation beside a vision tower reads its generation's head
    text = _with(topology, "autoregressive_text", "flow", "generation", "type")
    assert lm_facts.decoder_names(text["flow"]) == ("lm", "image_head")


def test_a_flow_that_decodes_nothing_has_neither():
    topology = {"flow": {"type": "iterative_process"}, "components": {"transformer": {}}}
    assert lm_facts.decode_lm_component(topology) is None and lm_facts.head_component(topology) is None


# ---- the tables and their scale ---------------------------------------------------------------------------------

def test_a_table_is_its_component_its_weight_and_its_scale():
    assert lm_facts.token_table(SPLIT, "lm") == ("lm", "tokens", 50.5)
    assert lm_facts.per_layer_token_table(SPLIT, "lm") == ("tables", "layers", 16.0)
    assert set(lm_facts.declared_tables(SPLIT)) == {("lm", "tokens", 50.5), ("tables", "layers", 16.0)}


@pytest.mark.parametrize("key", ["component", "weight", "scale"])
@pytest.mark.parametrize("block,read", [("token_embedding", lm_facts.token_table),
                                        ("per_layer_token_embedding", lm_facts.per_layer_token_table)])
def test_a_table_that_lacks_one_of_its_words_is_refused_by_the_key(block, read, key):
    with pytest.raises(ContractRefusal, match=key):
        read(_without(SPLIT, "components", "lm", block, key), "lm")


def test_a_table_is_one_block_never_a_bare_name_nor_an_absence():
    for broken in (_without(SPLIT, "components", "lm", "token_embedding"),
                   _with(SPLIT, None, "components", "lm", "token_embedding"),
                   _with(SPLIT, "tokens", "components", "lm", "token_embedding")):
        with pytest.raises(ContractRefusal, match="token_embedding"):
            lm_facts.token_table(broken, "lm")


def test_a_table_held_by_no_component_is_refused():
    with pytest.raises(ContractRefusal, match="'elsewhere' is no component"):
        lm_facts.token_table(_with(SPLIT, table("elsewhere"), "components", "lm", "token_embedding"), "lm")


def test_a_decoder_says_whether_its_layers_read_rows():
    assert lm_facts.reads_rows_at_every_layer(SPLIT, "lm")
    assert not lm_facts.reads_rows_at_every_layer(decoding("vlm", "lm"), "lm")
    with pytest.raises(ContractRefusal, match="per_layer_token_embedding"):
        lm_facts.reads_rows_at_every_layer(_without(SPLIT, "components", "lm", "per_layer_token_embedding"), "lm")
    # a decoder fed token ids looks its own rows up: the flow feeds it none
    assert not lm_facts.reads_rows_at_every_layer(_with(SPLIT, {}, "components", "lm"), "lm")


# ---- what the flow reads ----------------------------------------------------------------------------------------

def test_the_components_the_flow_reads_are_those_of_its_tables_and_of_its_head():
    assert components_read_by_the_flow(SPLIT, STORED.get) == {"lm", "tables", "lm_head"}
    assert components_read_by_the_flow(decoding("vlm", "lm", components=("vision",)), STORED.get) == {"lm"}
    assert components_read_by_the_flow({"components": {"vae": {}}}, STORED.get) == frozenset()
    assert components_read_by_the_flow({"components": {"vae": {}}, "flow": {"type": "iterative_process"}},
                                       STORED.get) == frozenset()


def test_a_component_another_one_is_tied_to_is_read_unless_the_reader_stores_its_copy():
    topology = decoding("autoregressive_generation", "lm", rows=table("tables", "layers"), components=("tables", "embedder"))
    topology["components"]["lm"]["tied_weights"] = [
        {"param": "head.weight", "source_component": "embedder", "source_weight": "w"}]
    stored = {"lm": ["block.0.w"], "embedder": ["w"], "tables": ["layers"]}
    assert components_read_by_the_flow(topology, stored.get) == {"tables", "embedder"}
    assert disk_role(topology, stored.get, "embedder", "w", (8, 4)) is None, "a graph binds it whole"
    stored["lm"].append("head.weight")
    assert components_read_by_the_flow(topology, stored.get) == {"tables"}


def test_a_table_and_a_one_matrix_head_are_read_from_disk_piece_by_piece():
    def role(component, weight, shape=(8, 4), stored=STORED):
        return disk_role(SPLIT, stored.get, component, weight, shape)
    assert role("lm", "tokens") == role("tables", "layers") == "embed"
    assert role("lm_head", "weight") == "lm_head"
    assert role("lm_head", "weight", stored={"lm_head": ["weight", "bias"]}) == "lm_head"
    assert role("lm_head", "weight", stored={"lm_head": ["weight", "proj.weight"]}) is None, "a head of two matrices"
    assert role("lm", "block.0.w") is None and role("tables", "other") is None and role("vision", "patch") is None
    assert role("tables", "tokens") is None, "a table is its component and its weight"
    assert role("lm", "tokens", shape=(8,)) is None
    assert disk_role({"components": {}}, STORED.get, "lm", "tokens", (8, 4)) is None


def test_the_weights_an_audio_stage_reads_are_held_whole():
    stages = [{"component": "vision", "execution": "forward"},
              {"component": "speech_lm", "auxiliary_weights": {"text_emb": "tokens", "speech_head": "head.weight"}}]
    topology = decoding("tts_llm", "lm", rows=table("speech_lm", "tokens"), components=("vision", "speech_lm"),
                        audio={"stages": stages})
    stored = {**STORED, "speech_lm": ["tokens", "head.weight", "other"]}
    assert components_read_by_the_flow(topology, stored.get) == {"speech_lm"}
    assert disk_role(topology, stored.get, "speech_lm", "tokens", (8, 4)) is None, "the stage reads the whole table"
    del stages[1]["auxiliary_weights"]
    assert disk_role(topology, stored.get, "speech_lm", "tokens", (8, 4)) == "embed"
    # a stage of a component that lends no table and is no head is read for its weight alone
    stages[0]["auxiliary_weights"] = {"voice": "patch"}
    assert components_read_by_the_flow(topology, stored.get) == {"speech_lm", "vision"}


def test_a_table_another_graph_is_tied_to_is_held_whole():
    tied = _with(SPLIT, [{"param": "weight", "source_component": "lm", "source_weight": "tokens"}],
                 "components", "lm_head", "tied_weights")
    assert disk_role(tied, {**STORED, "lm_head": []}.get, "lm", "tokens", (8, 4)) is None
    assert disk_role(tied, STORED.get, "lm", "tokens", (8, 4)) == "embed", "the head stores its own copy"


def test_an_index_is_read_once_and_a_component_that_stores_none_has_an_empty_one(tmp_path):
    index = tmp_path / "components" / "lm" / "weights_index.json"
    index.parent.mkdir(parents=True)
    index.write_text('{"tensors": {"w": {"shape": [2, 2]}}}', encoding="utf-8")
    stored = index_of(tmp_path)
    assert stored("lm") == {"w": {"shape": [2, 2]}} and stored("tokenizer") == {}
    index.unlink()
    assert stored("lm") == {"w": {"shape": [2, 2]}}


# ---- a weight read in another component -------------------------------------------------------------------------

TIED = {"components": {"decoder": {"tied_weights": [
            {"param": "head.weight", "source_component": "embedder", "source_weight": "tokens"},
            {"param": "own.weight", "source_component": "decoder", "source_weight": "other"}]}, "embedder": {}}}


def _executors(**held):
    return {name: SimpleNamespace(_weights=dict(weights)) for name, weights in held.items()}


def test_a_tie_is_within_its_component_or_across_two():
    assert ties_within(TIED, "decoder") == {"own.weight": "other"}
    assert ties_across(TIED, "decoder") == {"head.weight": ("embedder", "tokens")}
    assert ties_across(TIED, "embedder") == {}


def test_a_component_holds_by_reference_the_weight_it_reads_in_another():
    executors, tokens, loaded = _executors(decoder={"block": 1}, embedder={}), object(), []

    def load(name):
        loaded.append(name)
        executors[name]._weights["tokens"] = tokens
    bind_ties_across(TIED, "decoder", executors, load)
    assert loaded == ["embedder"], "the component that holds it is loaded first"
    assert executors["decoder"]._weights["head.weight"] is tokens
    assert set(executors["decoder"]._weights) == {"block", "head.weight"}, "the tie within is the executor's own"


def test_a_weight_the_reader_stores_is_left_as_loaded():
    executors = _executors(decoder={"head.weight": "its own"}, embedder={"tokens": "the other's"})
    bind_ties_across(TIED, "decoder", executors, lambda name: pytest.fail("nothing to load"))
    assert executors["decoder"]._weights["head.weight"] == "its own"


def test_a_tie_to_nothing_is_refused_by_both_names():
    with pytest.raises(TiedWeightsError, match="'tokens' of 'embedder', which is no component"):
        bind_ties_across(TIED, "decoder", _executors(decoder={}), lambda name: None)
    with pytest.raises(TiedWeightsError, match="'embedder' does not hold once loaded"):
        bind_ties_across(TIED, "decoder", _executors(decoder={}, embedder={"other": 1}), lambda name: None)


def test_the_helper_writes_the_table_every_cell_names():
    assert lm_facts.token_table(decoding("vlm", "lm"), "lm") == ("lm", TABLE, 1.0)


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    import json
    path.write_text(json.dumps(payload), encoding="utf-8")


def _streamed_tie_topology():
    topo = decoding("autoregressive_generation", "model", head="lm_head", rows=table("model", "token_embed.weight"))
    topo["components"]["lm_head"]["tied_weights"] = [
        {"param": "weight", "source_component": "model", "source_weight": "token_embed.weight"},
    ]
    return topo


def test_a_streamed_reader_that_stores_its_own_copy_is_not_bound_from_source(tmp_path):
    topo = _streamed_tie_topology()
    _write_json(tmp_path / "components" / "model" / "weights_index.json", {"tensors": {"token_embed.weight": {"shape": [4, 2]}}})
    _write_json(tmp_path / "components" / "lm_head" / "weights_index.json", {"tensors": {"weight": {"shape": [4, 2]}}})
    executors, loaded = _executors(model={}, lm_head={}), []
    bind_ties_across(topo, "lm_head", executors, loaded.append, stored=index_of(tmp_path))
    assert loaded == [], "the reader stores its own copy and must not force a resident load of source"
    assert executors["lm_head"]._weights == {}


def test_a_streamed_reader_without_its_own_copy_binds_from_source_and_refuses_if_absent(tmp_path):
    topo = _streamed_tie_topology()
    _write_json(tmp_path / "components" / "model" / "weights_index.json", {"tensors": {"token_embed.weight": {"shape": [4, 2]}}})
    _write_json(tmp_path / "components" / "lm_head" / "weights_index.json", {"tensors": {}})
    stored = index_of(tmp_path)
    assert "model" in components_read_by_the_flow(topo, stored)
    executors, tokens, loaded = _executors(model={}, lm_head={}), object(), []

    def load(name):
        loaded.append(name)
        executors[name]._weights["token_embed.weight"] = tokens

    bind_ties_across(topo, "lm_head", executors, load, stored=stored)
    assert loaded == ["model"]
    assert executors["lm_head"]._weights["weight"] is tokens

    with pytest.raises(TiedWeightsError, match="'model' does not hold once loaded"):
        bind_ties_across(topo, "lm_head", _executors(model={}, lm_head={}), lambda name: None, stored=stored)


def test_bind_ties_across_propagates_contract_refusal_for_invalid_or_missing_index(tmp_path):
    topo = _streamed_tie_topology()
    bad_dir = tmp_path / "bad_json"
    bad_idx = bad_dir / "components" / "lm_head" / "weights_index.json"
    bad_idx.parent.mkdir(parents=True, exist_ok=True)
    bad_idx.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ContractRefusal, match="weights_index.json"):
        bind_ties_across(topo, "lm_head", _executors(model={}, lm_head={}), lambda name: None, stored=index_of(bad_dir))

    no_tensors_dir = tmp_path / "no_tensors"
    _write_json(no_tensors_dir / "components" / "lm_head" / "weights_index.json", {"shards": []})
    with pytest.raises(ContractRefusal, match="tensors"):
        bind_ties_across(topo, "lm_head", _executors(model={}, lm_head={}), lambda name: None, stored=index_of(no_tensors_dir))

    missing_dir = tmp_path / "missing_idx"
    _write_json(missing_dir / "topology.json", topo)
    _write_json(missing_dir / "components" / "lm_head" / "graph.json", {
        "tensors": {"param::bias": {"is_parameter": True, "name": "bias"}},
    })
    with pytest.raises(ContractRefusal, match="weights_index.json"):
        bind_ties_across(topo, "lm_head", _executors(model={}, lm_head={}), lambda name: None, stored=index_of(missing_dir))


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_ensure_weights_loaded_passes_stored_index_to_bind_ties_across(branch, tmp_path):
    if branch == "pytorch":
        pytest.importorskip("torch")
        ex_mod = pytest.importorskip("neurobrix.pytorch.core.runtime.executor")
    else:
        from neurobrix.triton.core.runtime import executor as ex_mod

    RuntimeExecutor = ex_mod.RuntimeExecutor
    topo = _streamed_tie_topology()

    def _make_runtime(cache_root, on_install):
        class _StreamStrategy:
            manages_weight_residency = True
            loads_own_weights = True

            def install_for_executor(self, comp_name, executor):
                on_install(comp_name, executor)
                return True

        execs = {
            name: SimpleNamespace(
                _weights={},
                _weights_loaded=False,
                _weight_loading_params={"nbx_path": str(cache_root), "component": name, "shard_map": {}},
            )
            for name in ("model", "lm_head")
        }
        rt = RuntimeExecutor.__new__(RuntimeExecutor)
        rt.executors = execs
        rt.strategy = _StreamStrategy()
        rt.plan = None
        rt.pkg = SimpleNamespace(topology=topo, cache_path=cache_root)
        return rt, execs

    # Case 1: lm_head stores its own copy of weight under layer_streaming -> no TiedWeightsError, model untouched.
    own_root = tmp_path / f"{branch}_own"
    _write_json(own_root / "components" / "model" / "weights_index.json", {"tensors": {"token_embed.weight": {"shape": [4, 2]}}})
    _write_json(own_root / "components" / "lm_head" / "weights_index.json", {"tensors": {"weight": {"shape": [4, 2]}}})
    installed = []
    rt, execs = _make_runtime(own_root, lambda name, _ex: installed.append(name))
    rt._ensure_weights_loaded("lm_head")
    assert installed == ["lm_head"]
    assert not execs["model"]._weights_loaded
    assert execs["lm_head"]._weights == {}

    # Case 2: lm_head does NOT store weight -> model is loaded and its flow-read weight is bound.
    tied_root = tmp_path / f"{branch}_tied"
    _write_json(tied_root / "components" / "model" / "weights_index.json", {"tensors": {"token_embed.weight": {"shape": [4, 2]}}})
    _write_json(tied_root / "components" / "lm_head" / "weights_index.json", {"tensors": {}})
    tokens = object()

    def _install_with_flow_read(name, ex):
        if name == "model":
            ex._weights["token_embed.weight"] = tokens

    rt2, execs2 = _make_runtime(tied_root, _install_with_flow_read)
    rt2._ensure_weights_loaded("lm_head")
    assert execs2["model"]._weights_loaded
    assert execs2["lm_head"]._weights["weight"] is tokens

    # Case 3: lm_head does NOT store weight and model does not hold it once loaded -> TiedWeightsError.
    rt3, _ = _make_runtime(tied_root, lambda _name, _ex: None)
    with pytest.raises(TiedWeightsError, match="'model' does not hold once loaded"):
        rt3._ensure_weights_loaded("lm_head")
