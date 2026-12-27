"""A request of each creator's vision-language model walked on the host, on either branch, up to its language model: the
flow, its prompt and its tensors are the engine's; the components are stand-ins that number the vectors they make.

`Walk.fed` holds what every component was handed, {component: [{input: dtype name}, one a run]}; `Walk.read()` what the
language model reads, the prompt as text with `v0`, `v1` .. at the vectors of the images or of the video and `a0`, `a1` ..
at those of the sound: a vector left out, read twice, moved, or put where a token stands is seen in the text."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.module.vision.visual import Visual, VisualGroup, VisualPass
from neurobrix.core.module.vision.visual_facts import visual_facts
from tests.unit.decoder_facts import TABLE, decoding, table
from tests.unit.flow._component_dtypes import Reached
from tests.unit.tokenizer_facts import config
from tests.unit.vlm_container import CREATORS, MARKS, NAMES, MarkTokenizer, front_end

F32 = np.float32
LM, VISION, PROJ, AUDIO, APROJ = "lm", "vision", "vision_proj", "audio", "audio_proj"
COMPONENTS = (LM, VISION, PROJ, AUDIO, APROJ)
H = 4                                                         # every hidden width
LAYERS, LAYER_WIDTH, LAYER_TABLE = 2, 3, "ple_token_embed.weight"
PAD, SEEN, HEARD, RAW = 0, 500, 700, 300                      # the values of the pad row and of the first vectors
TAP = 1000                                                    # what a row of the `hidden_tap` output adds


def _f(*shape):
    return "float32", list(shape)


def _i(*shape, dtype="int64"):
    return dtype, list(shape)


def _b(*shape):
    return "bool", list(shape)


NATIVE = {"hidden_states": _f("N", H), "grid_thw": _i(1, 3)}
PLANES = {"inputs_embeds": _f("B", "S", H), "position_ids": _i(3, "B", "S")}
LINE = {**PLANES, "position_ids": _i("B", "S")}
LEVELS = {f"deepstack_visual_embeds.{k}": _f("N", H) for k in range(2)}
POSED = {VISION: {"pixel_values": _f(1, "N", H), "pixel_position_ids": _i(1, "N", 2)}}

#: creator -> the graph inputs of its components
GRAPHS = {
    "glm": {VISION: NATIVE, LM: PLANES},
    "qwen3_vl": {VISION: NATIVE, LM: {**PLANES, "visual_pos_masks": _b("B", "S"), **LEVELS}},
    "qwen3_omni": {VISION: NATIVE, LM: {**PLANES, "visual_pos_masks": _b("B", "S", H), **LEVELS},
                   AUDIO: {"input_features": _f(128, "L"), "feature_lens": _i(1), "aftercnn_lens": _i(1)}},
    "gemma": {**POSED, PROJ: {"inputs_embeds": _f(1, "N", H)}, APROJ: {"y": _f(1, "N", H)},
              AUDIO: {"input_features": _f(1, "T", 128), "input_features_mask": _b(1, "T")},
              LM: {**LINE, "per_layer_inputs": _f("B", "S", LAYERS, LAYER_WIDTH)}},
    "gemma_12b": {**POSED, AUDIO: {"frames": _f(1, "N", 640)}, LM: LINE},
    "devstral": {VISION: {"pixel_values": _f(1, 3, "h", "w")},
                 PROJ: {"image_features": _f("N", H), "image_sizes": _i(1, 2)}, LM: LINE},
    "janus": {VISION: {"images": _f(1, 3, 8, 8)}, PROJ: {"x_or_tuple": _f(1, "N", H)}, LM: LINE},
    "minicpm": {VISION: {"all_pixel_values": _f(1, "N", H), "patch_attention_mask": _b(1, 1, "N"),
                         "tgt_sizes": _i(1, 2, dtype="int32")},
                PROJ: {"x": _f(1, "N", H), "tgt_sizes": _i(1, 2, dtype="int32")},
                AUDIO: {"input_features": _f(1, 80, "L"), "attention_mask": _f(1, 1, "S", "S")},
                APROJ: {"audio_features": _f(1, "S", H)},
                LM: {**LINE, "visual_pos_masks": _b("B", "S", H), "audio_pos_masks": _b("B", "S", H),
                     "vision_hidden_states": _f("N", H), "audio_hidden_states": _f("N", H)}},
    "ming": {VISION: NATIVE, PROJ: {"image_embeds": _f("N", H)}, AUDIO: {"x": _f(1, "L", 128)},
             APROJ: {"audio_feats": _f(1, "N", H)},
             LM: {**PLANES, "image_pos_masks": _b("B", "S", H), "image_embeds": _f("N", H),
                  "audio_pos_masks": _b("B", "S", H), "audio_embeds": _f("N", H)}},
}
#: the masks a language model's graph splices by, and the vectors each one places
SPLICES = {"minicpm": (("visual_pos_masks", "vision_hidden_states"), ("audio_pos_masks", "audio_hidden_states")),
           "ming": (("image_pos_masks", "image_embeds"), ("audio_pos_masks", "audio_embeds"))}
#: what a container's `lm_config` says beside its token ids
TOWER_COUNTS = {"qwen3_omni": {"audio_n_window": 50, "position_id_per_seconds": 13},
                "ming": {"audio_ds_kernel_size": 3, "audio_ds_stride": 2},
                "minicpm": {"audio_chunk_length": 1.0, "audio_pool_step": 5}}
CLIP = 3340                                                   # samples; 21 frames of 160, the last one not whole
#: the vectors that come of the clip, and the ones the tower's mask keeps when it makes one
HEARD_COUNTS = {"qwen3_omni": 3, "ming": 5, "minicpm": 2, "gemma": 5, "gemma_12b": 6}
KEPT = [True, False, True, True, False]
DEFAULTS = {"max_tokens": 2, "temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "repetition_penalty": 1.0, "seed": 0}
#: what a container writes beside them
OWN_DEFAULTS = {"ming": {"no_repeat_ngram_size": 10}}


def _cells(count):
    return {2: (1, 1, 2), 4: (1, 2, 2), 8: (2, 2, 2)}[count]


def seen_by(root, creator, sense, counts, beside_a_video=False):
    """An image or a video of the container of `creator` whose groups take `counts` places each."""
    facts = visual_facts(root, sense, beside_a_video)
    kind, given = facts["type"], [(n,) if isinstance(n, int) else n for n in counts]
    if kind.startswith("native_patch_grid"):
        groups = [VisualGroup(runs, _cells(sum(runs)), 0.25 + 65.5 * i) for i, runs in enumerate(given)]
        whole = sum(map(sum, given))
        passes = [VisualPass(np.zeros((whole * 4, H), F32), np.array([[len(given), 2, whole * 2 // len(given)]]))]
    elif kind == "patch_pos_grid":
        groups = [VisualGroup(runs, None, 0.25 + 65.5 * i) for i, runs in enumerate(given)]
        passes = [VisualPass(np.zeros((1, sum(r), H), F32), np.zeros((1, sum(r), 2), np.int64)) for r in given]
    elif kind == "minicpm_adaptive_slice":
        groups = [VisualGroup(runs, None, None, (len(runs) - 1, 1) if len(runs) > 1 else None) for runs in given]
        passes = [VisualPass(np.zeros((1, 4, H), F32), np.array([[2, 2]]), np.ones((1, 1, 4), bool)) for r in given for _ in r]
    else:
        groups = [VisualGroup(runs) for runs in given]
        side = 28 if kind == "longest_edge_patch_grid" else 8
        passes = [VisualPass(np.zeros((1, 3, side, side), F32), np.array([[side, side]]) if side == 28 else None)]
    return Visual(sense, tuple(passes), tuple(groups), facts)


def clip_at(root):
    """The path of a clip of `CLIP` samples."""
    path = root / "clip.wav"
    pytest.importorskip("soundfile").write(path, np.sin(np.arange(CLIP) / 9).astype(F32), 16000)
    return str(path)


class _HostContext:
    """The context a decode adds its tokens to; the library writes a slice of a tensor on a card only."""

    def __init__(self, initial, _bound):
        self._held = [initial]

    seq_len = property(lambda self: sum(int(part.shape[1]) for part in self._held))

    def view(self):
        import nbxtensor
        return nbxtensor.cat(self._held, dim=1)

    def last(self):
        return self._held[-1][:, -1:]

    def append(self, row):
        self._held.append(row)


class _Cache:
    """The decoder cache a decode's steps drive (`DecodeSteps`)."""
    decoding = False                                          # whether the question is read
    chunks = ()

    def use_branch(self, _branch):
        pass

    def update_position_offset(self):
        pass

    def set_decode_mode(self, actual_seq_len=None):
        self.decoding = True


class PagedCache(_Cache):
    """One whose card holds `pages` pages of `page` positions, the older ones in host memory: it refuses a run past them,
    or one that does not follow the last. `chunks` holds (its first position, its rows) of each part of the question."""
    planned_chunk = None

    def __init__(self, page, pages, masks=()):
        self.cache = SimpleNamespace(host_spill=object(), card_pages=pages, page_tokens=page, spilled=0)
        self.share, self.masks, self.image_spans, self.chunks, self.length = page * pages, masks, (), [], 0

    def begin_chunk(self, start, real, whole_pages=True):
        assert start == self.length and whole_pages and not self.decoding
        self.cache.spilled = start // self.cache.page_tokens * self.cache.page_tokens
        assert start - self.cache.spilled + real <= self.share, "a chunk past the card's reach"
        self.chunks.append((start, real))
        self.length += real


class BranchedCache(PagedCache):
    """One that holds several sequences (a guided decode's two, the beams of a search), each with its own length."""

    def __init__(self, page, pages, masks=()):
        super().__init__(page, pages, masks)
        self.branches = []
        self.used = self.new_branch()
        self.use_branch(self.used)                              # its list of parts is the one filled from now on

    def new_branch(self):
        branch = SimpleNamespace(length=0, decoding=False, chunks=[])
        self.branches.append(branch)
        return branch

    def branch_state(self):
        return self.used

    def clone_branch(self, branch):
        self.use_branch(self.used)
        copy = self.new_branch()
        copy.__dict__.update(length=branch.length, decoding=branch.decoding, chunks=list(branch.chunks))
        return copy

    def use_branch(self, branch):
        self.used.__dict__.update(length=self.length, decoding=self.decoding, chunks=self.chunks)
        self.used = branch
        self.__dict__.update(branch.__dict__)


class Walk:
    """A request over the container of `creator`: `visuals` [(sense, counts)], a sound or none, under `plan`."""

    def __init__(self, side, root, monkeypatch, creator, visuals=(), sound=False, plan=None, vlm=None, lm_config=None,
                 graphs=None, resolved=None, topology=None, **defaults):
        self.side, self.creator, self.fed, self.spans, self.calls = side, creator, {}, [], []
        self.cache, self.steps, self.decodes = None, [], False
        self.levels_read, self.layers_read = [], []
        self.plan = plan or dict.fromkeys(COMPONENTS, "float32")
        self.graphs = graphs or GRAPHS[creator]
        names, parts, template, order = CREATORS[creator]
        front_end(root, creator)
        tokens = root / "modules" / "tokenizer" / "tokenizer_config.json"
        tokens.parent.mkdir(parents=True, exist_ok=True)
        tokens.write_text(json.dumps(config(boi_token="<i>", eoi_token="</i>")))
        self.visuals = [seen_by(root, creator, sense, counts, any(s == "video" for s, _ in visuals)) for sense, counts in visuals]
        block = {"image_variable": "global.image", "prompt_variable": "global.prompt", "prompt_order": order,
                 "vision_component": VISION, "vision_projection_component": PROJ if PROJ in self.graphs else None,
                 "audio_component": AUDIO, "audio_projection_component": APROJ if APROJ in self.graphs else None,
                 "audio_valid_output": 1, **(vlm or {})}
        layered = "per_layer_inputs" in self.graphs[LM]
        held = {"global.prompt": "say", **({"global.image": tuple(self.visuals)} if visuals else {}),
                **({"global.audio_path": clip_at(root)} if sound else {}), **(resolved or {})}
        ids = {f"{n}_token_id": NAMES[n] for n in names}
        said = {**ids, **TOWER_COUNTS.get(creator, {}), **(lm_config or {})}
        self.flow = object.__new__(self._engine())
        self.flow.ctx = side.context(
            root, self.plan, decoding("vlm", LM, layer_rows=table(LM, LAYER_TABLE) if layered else None,
                                      vlm={k: v for k, v in block.items() if v is not ...}, **(topology or {})),
            self.graphs, held, {**DEFAULTS, **OWN_DEFAULTS.get(creator, {}), "prompt_template": template,
                                "lm_config": {k: v for k, v in said.items() if v is not ...}, **defaults})
        self.tokenizer = self.flow.ctx.modules["tokenizer"] = MarkTokenizer(MARKS, parts)
        rows = np.arange(1200, dtype=F32)[:, None]
        weights = {TABLE: np.repeat(rows, H, 1), LAYER_TABLE: np.repeat(rows, LAYERS * LAYER_WIDTH, 1)}
        self.flow.ctx.executors[LM]._weights = {k: side.tensor(v) for k, v in weights.items()}
        self._stand_ins(monkeypatch)

    def _engine(self):
        if self.side.name == "pytorch":
            from neurobrix.pytorch.core.flow.vlm import VLMEngine as engine
        else:
            from neurobrix.triton.flow.vlm import TritonVLMEngine as engine
        return engine

    @property
    def resolved(self):
        return self.flow.ctx.variable_resolver.resolved

    def _stand_ins(self, monkeypatch):
        if self.side.name == "pytorch":
            import neurobrix.core.flow.decoder_cache as decoder_cache
        else:
            import neurobrix.triton.flow.decoder_cache as decoder_cache
            import neurobrix.triton.flow.vlm as module
            monkeypatch.setattr(module, "_ContextEmbedsBuffer", _HostContext)
        monkeypatch.setattr(decoder_cache, "open_decoder_cache", self._open_cache)
        self.flow._ensure_weights_loaded = lambda name: self.calls.append(("load", name))
        self.flow._unload_component_weights = lambda name: self.calls.append(("unload", name))
        self.flow._execute_component = self._execute
        self.flow._get_component_output = lambda name: self.resolved.get(f"{name}.output_0")
        each = lambda v: [n for g in v.groups for n in g.runs] if len(v.passes) > 1 else [v.count]
        self.counts = {VISION: [n for v in self.visuals for n in each(v)], AUDIO: [HEARD_COUNTS.get(self.creator, 0)]}
        self.made = dict.fromkeys(COMPONENTS, 0)

    def _open_cache(self, _ctx, _name, _bound, image_spans=()):
        self.spans.append(tuple(image_spans))
        if self.cache is not None:
            self.cache.image_spans = tuple(image_spans)
        return self.cache

    def _vectors(self, component):
        """The vectors `component` makes at this run: the last ones of a sense's chain are numbered from SEEN or HEARD."""
        first = {PROJ: VISION, APROJ: AUDIO}.get(component, component)
        last = component == first and {VISION: PROJ, AUDIO: APROJ}[first] in self.graphs
        count = self.counts[first][len(self.fed[component]) - 1]
        start = (RAW if last else SEEN if first == VISION else HEARD) + self.made[component]
        self.made[component] += count
        rows = np.repeat(np.arange(start, start + count, dtype=F32)[:, None], H, 1)
        return rows if self.creator in ("qwen3_vl", "qwen3_omni", "ming") and component != APROJ else rows[None]

    def _execute(self, component, *_a):
        self.calls.append(("run", component))
        prefix = component + "."
        handed = {k[len(prefix):]: v for k, v in self.resolved.items() if k.startswith(prefix)
                  and not k[len(prefix):].startswith("output_")}
        if component == LM:
            handed = {name: self.resolved[name] for name in self.graphs[LM] if name in self.resolved}
        self.fed.setdefault(component, []).append({name: self._dtype(value) for name, value in handed.items()})
        if component == LM:
            if not self.decodes:
                raise Reached
            self.steps.append((self.read(), self.positions()))
            if LEVELS.keys() <= self.graphs[LM].keys():
                self.levels_read.append(self.levels())
            if "per_layer_inputs" in self.graphs[LM]:
                self.layers_read.append(self.layer_text())
            rows = np.repeat(np.array(self.steps[-1][1][0], F32)[None, :, None], H, 2)      # a row is its position
            for name, out in (("output_0", rows), ("hidden_tap", rows + TAP)):
                self.resolved[f"{LM}.{name}"] = self.side.tensor(out, self.plan[LM])
            return
        for name in handed:                                   # a run is handed nothing of the one before
            del self.resolved[prefix + name]
        own = self.plan[component]
        out = self._vectors(component)
        self.resolved[f"{component}.output_0"] = self.side.tensor(out, own)
        if component == VISION and LEVELS.keys() <= self.graphs[LM].keys():
            for k in range(1, len(LEVELS) + 1):
                self.resolved[f"{component}.output_{k}"] = self.side.tensor(out + 100 * k, own)
        if component == AUDIO and self.creator == "gemma":
            self.resolved[f"{component}.output_1"] = self.side.tensor(np.array([KEPT]))

    def _dtype(self, value):
        assert hasattr(value, "is_floating_point"), f"a component is handed {type(value).__name__}"
        name = str(value.dtype).replace("torch.", "") if self.side.name == "pytorch" else value.nbx_dtype.name
        return name.rstrip("_")

    def expected_dtypes(self, *components):
        """Every input of the graphs of `components`: a floating one at its component's dtype, another as declared."""
        return {c: {name: self.plan[c] if dtype == "float32" else dtype for name, (dtype, _) in self.graphs[c].items()}
                for c in components}

    def go(self):
        """Run the flow up to its language model."""
        with pytest.raises(Reached):
            self.flow.execute()
        return self

    def decode(self, monkeypatch, sampled, cached=True):
        """Run the whole request, the ids `sampled` one a step; `steps` holds (what the language model reads, the
        positions it is handed) at each of its runs (`levels_read` and `layers_read` its further inputs), whose row at
        position p is p, and TAP + p in its `hidden_tap`;
        `held_back` the tokens each draw was refused. `cached`: whether it has a cache, or the cache itself."""
        if self.side.name == "pytorch":
            import neurobrix.pytorch.core.flow.audio_utils as output
            import neurobrix.pytorch.core.module.autoregressive.samplers as samplers
            written = "postprocess_text_output"
        else:
            import neurobrix.triton.audio_frontend as output
            import neurobrix.triton.flow.vlm as samplers
            written = "postprocess_text_output_np"
        ids, self.held_back = iter(sampled), []

        self.flow.ctx.constraint = grammar = object()

        def draw(_sampler, _logits, _written, refused=(), constraint=None):
            assert constraint is grammar, "every step is drawn under the request's grammar"
            self.held_back.append(sorted(set(refused)))
            return next(ids)
        monkeypatch.setattr(samplers, "sample_next_id", draw)
        monkeypatch.setattr(output, written, lambda ctx: None)
        self.cache, self.decodes = _Cache() if cached is True else cached or None, True
        self.flow.execute()
        return self

    def host(self, name) -> np.ndarray:
        value = self.resolved[name]
        if value.is_floating_point():
            value = value.to(self.side.tensor(np.zeros(1, F32)).dtype)
        return np.asarray(value.numpy())

    def _rows(self, name):
        rows = self.host(name)
        rows = rows.reshape(*rows.shape[:2], -1) if rows.ndim > 2 else rows
        assert (rows == rows[..., :1]).all(), f"{name} mixes rows"
        return rows[..., 0].copy()

    def _mask(self, name) -> np.ndarray:
        mask = self.host(name)
        assert mask.ndim == 2 or (mask == mask[..., :1]).all()
        return mask[0] if mask.ndim == 2 else mask[0, :, 0]

    def _text(self, values):
        numbered = lambda v: f"v{v - SEEN}" if SEEN <= v < HEARD else f"a{v - HEARD}" if HEARD <= v < 1000 else (
            self.tokenizer.decode([v], skip_special_tokens=False) if v else "_")
        return "".join(numbered(int(v)) for v in values)

    def read(self) -> str:
        """The language model's context as text."""
        rows = self._rows("inputs_embeds")[0]
        for mask, vectors in SPLICES.get(self.creator, ()):
            at, values = self._mask(mask), self._rows(vectors)
            cached = self.cache is not None and self.cache.decoding               # a decoded token: no place, the same vectors
            assert cached or (at.sum() == len(values) if at.any() else values.tolist() == [0.0]), f"{mask}: other vectors"
            rows[at] = values if at.any() else 0
        return self._text(rows)

    def levels(self):
        """[(the places the tower's further outputs are added at, their values), one an output]."""
        at = np.flatnonzero(self._mask("visual_pos_masks")).tolist()
        return [(at, self._rows(name).tolist()) for name in LEVELS]

    def layer_text(self) -> str:
        """The per-layer rows as text, `_` at the pad row."""
        return self._text(self._rows("per_layer_inputs")[0])

    def positions(self):
        return self.host("position_ids").reshape(-1, self.host("position_ids").shape[-1]).tolist()
