"""The symbol bindings a request's FLOW implies for one component - facts no symbol name carries.

`ActivationProfiler.build_symbol_map` binds a graph's symbols by NAME from one request config
(batch, height, width, time, seq_len). Four flow facts are per component, and a name cannot say them:

* **CFG batch** - the CFG engine runs the flow's LOOP components on [uncond, cond] in one batch
  (`CFGEngine._execute_batched_cfg`), and nothing else. The request's `InputConfig.guidance_passes`
  says it, whatever the denoiser's inputs: one that takes a `guidance` input may be guided by two
  passes as well (its container's `guidance_mode`). Where the request states no pass, a denoiser with
  that input embeds the scale and keeps its build's batch (`core.cfg_steps.guidance_embedding_component`).
  A loop component the plan splits (`ExecutionPlan.cfg_split_components`) runs each branch on its own,
  at one branch's batch.
* **A diffusion encoder's length** - the prompt is tokenized to the encoder's declared length
  (`text.processor.diffusion_max_length`): Open-Sora's T5 runs at 512 tokens, built at 31.
* **The denoiser's text axis** - a pre-loop encoder's hidden state is FINALIZED before the loop
  (`text_encoder_handler.finalized_text_length`: Wan pads to 512, Sana slices to 300).
* **A FLUX denoiser's packed inputs** - the flow packs the latent (`packed_4d_shape` /
  `packed_5d_shape`) and synthesizes its positional ids and cond (`conditioning_shapes` for a video,
  `packed_position_ids_shapes` for an image); its image tokens are that packing, not the build's.
* **An image encoder's view** - the request's image reaches `global.pixel_values` as the CLIP view
  of the build's own processor (`input_processor.prepare_image_inputs`, `image_dsp.clip_view_shape`),
  whatever the request's height and width: Wan2.1-I2V's image encoder runs at 224x224. Its height and
  width symbols bound by name took the request's latent grid (60x104 at 480x832).
* **A vision-language model's vision tower** - the request's image or video reaches it as the container's preparation
  makes it (`visual.read_visual`, the function the run calls), under the names its graph gives its inputs: the shape of
  its pixels, and the grid or the sizes whose VALUES bind its symbols. Unbound, every one of them took its build extent
  under the placement floor: Ming-Lite-Omni-1.5's tower was priced at its build's 17 020 patches (4 x 17 020 x 17 020
  fp32 attention, 9.9 GB of activations) for a 448x448 image of about a thousand, and its Triton plan was refused on
  Apple silicon and on a 16 GB card (2026-10-14).
* **A sound's encoder** - the request's sound reaches the first stage of a listening flow, or the tower of a model that
  also reads images, as the container's front end makes it; the voice the request asks for reaches that tower too when
  its model hears it, and a voice to imitate reaches the encoders of a dual-AR prompt or of a speech leg the same way
  (`core/runtime/heard_sounds`, by the functions the run calls): a graph that leaves the time open runs at the sound's
  own length, not at the build's.
* **A transducer's step** - its decoder and its joint network run one token and one frame of one sound at a time
  (`core/flow/transducer.py`), whatever the extents their graphs were built at.
* **A length another component makes** - a stage fed by a component that learns a length while it runs (a speech decoder,
  its frames summed from predicted durations) is sized at the greatest length the producer declares for this request
  (`connections.lengths_fed`), as the producer itself is; a length no container bounds is the request's to bound
  (`born_lengths`), else stays at the build's, and the plan
  says so (`symbols.unbounded_lengths`).
* **A VACE control encoder's pair** - under the loop component's `vace_control_conditioning`
  flag the run feeds the component `global.image` reaches the (inactive, reactive) clips stacked on
  its batch (`image_dsp.VACE_CONTROL_CLIPS`, the CLI's `vace_control_pair_np`).

Prism prices each component with these (the plan), and the derived census keys with the same map:
one binding for both. Each rule CALLS the function the flow itself runs.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from neurobrix.core.runtime.prompt_rows import media_asked, prompt_rows
from neurobrix.core.runtime.speech_model import as_asked, speech_models
from neurobrix.core.runtime.lm_facts import DECODING_FLOWS, decode_lm_component, decoder_names


class _Shape:
    """A shape the runtime's binder reads (`SymbolResolver.bind_from_inputs` reads `.shape`)."""

    def __init__(self, shape):
        self.shape = tuple(int(d) for d in shape)


class _Values(_Shape):
    """An input whose VALUES bind symbols too (`input::<name>::val_<i>`): its shape and its data, as the
    runtime's binder reads them (`.shape`, `.numpy()`)."""

    def __init__(self, array):
        import numpy as np
        self._a = np.asarray(array)
        super().__init__(self._a.shape)

    def numpy(self):
        return self._a


def bind_from_shapes(dag: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, int]:
    """{symbol: value} of a graph fed `inputs` {input name: shape, or an array whose values bind symbols}
    - the runtime's own binder. A symbol read on an input that is not among them is another part of the plan's to state."""
    from neurobrix.core.runtime.symbols import InputSource, SymbolResolver, source_of, symbol_table
    given = {sid: info for sid, info in symbol_table(dag).items()
             if isinstance(source := source_of(info), InputSource) and source.tensor_id[len("input::"):] in inputs}
    res = SymbolResolver({"symbols": given})
    feed = {f"input::{k}": (v if isinstance(v, _Shape) else
                            _Values(v) if hasattr(v, "dtype") else _Shape(v)) for k, v in inputs.items()}
    res.bind_from_inputs(feed)
    return dict(res.bindings)


def _image_gen_latent_inputs(flow, comp: str, dag: Dict[str, Any], input_config) -> Dict[str, list]:
    """Latent spatial dimensions for `flow.image_gen` denoiser/VAE components from the requested (or declared)
    image height/width and `vae_scale_factor`."""
    ig = (getattr(flow, "flow", None) or {}).get("image_gen")
    if not isinstance(ig, dict):
        return {}
    comps = ig.get("components") or {}
    if comp not in (comps.get("denoiser"), comps.get("denoiser_with_reference"), comps.get("vae"), comps.get("vae_encoder")):
        return {}
    h = getattr(input_config, "height", None) or ig.get("height")
    w = getattr(input_config, "width", None) or ig.get("width")
    scale = (ig.get("vae") or {}).get("vae_scale_factor") or getattr(input_config, "vae_scale", None)
    if not (h and w and scale):
        return {}
    is_enc = comp == comps.get("vae_encoder")
    sh, sw = (int(h), int(w)) if is_enc else (int(h) // int(scale), int(w) // int(scale))
    out: Dict[str, list] = {}
    for tensor in (dag.get("tensors") or {}).values():
        name, shape = tensor.get("input_name"), tensor.get("shape")
        if name and isinstance(shape, (list, tuple)) and len(shape) == 4:
            if is_enc:
                b = 1
            elif comp == comps.get("denoiser_with_reference"):
                img_cfg = (getattr(input_config, "resolved", None) or {}).get("global.image_guidance_scale")
                b = 2 if (img_cfg is not None and float(img_cfg) <= 1.0) else 4
            else:
                b = int(shape[0])
            out[name] = [b, int(shape[1]), sh, sw]
    return out


class FlowBindings:
    """A request's flow, as far as symbol bindings go: built once per request from the container's
    topology (`run.request_input_config`), asked per component graph by `build_symbol_map`."""

    def __init__(self, topology: Dict[str, Any], cache_path, container_name: Optional[str] = None,
                 cfg_split_components=(), image_path: Optional[str] = None, video_path: Optional[str] = None,
                 detail: Optional[Dict[str, Any]] = None, sound_path: Optional[str] = None,
                 voice: Optional[Dict[str, Any]] = None, messages: Optional[Sequence[Dict[str, Any]]] = None):
        # as this request runs it: of a voice that holds several speech models, the one asked (`core/runtime/speech_model`)
        self.asked = {**(voice or {}), "global.audio_path": sound_path}
        self.topology = as_asked(topology or {}, self.asked)
        # the request's image (`--input-image`) or video (`--input-video`), and how finely it asks them read (`visual_detail`):
        # what a vision tower is fed
        self.detail, self.messages = detail, messages
        # and the sounds it gives to listen to (`--audio`), a conversation's in its turns; and what it says of the voice
        # to speak in, by the run's variables (`global.mode`, `global.reference_audio`, `global.speaker`)
        self.seen, self.heard = media_asked(messages, image_path, video_path, sound_path)
        self.voice = voice or {}
        self._visuals, self._sounds = None, {}
        self._spliced: Dict[str, Dict[str, Any]] = {}
        self._spoken: Dict[tuple, Dict[str, Any]] = {}
        self._spoken_media: Dict[str, Any] = {}
        self._next_token: Dict[str, Dict[str, Any]] = {}
        self._born: Dict[str, Dict[str, int]] = {}
        # {component: {symbol: extent}} the lengths made before a component, where they are known or planned shorter than the
        # most they may be (`at_lengths`)
        self.known_lengths: Dict[str, Dict[str, int]] = {}
        self.cache_path = Path(cache_path) if cache_path is not None else None
        # the name the container registers its flags under: its MANIFEST model_name, never the
        # name the request used (a path, an alias)
        self.container_name = container_name
        # The loop components whose guidance branches run one pass each (`ExecutionPlan.
        # cfg_split_components`): their batch is ONE branch's, not the guidance batch.
        self.cfg_split_components = frozenset(cfg_split_components or ())
        self.flow = self.topology.get("flow") or {}
        self._graphs: Dict[str, Dict[str, Any]] = {}

    # -- the container's own graphs ------------------------------------------------------------
    def graph(self, comp: str) -> Dict[str, Any]:
        if comp not in self._graphs:
            self._graphs[comp] = json.loads(
                (self.cache_path / "components" / comp / "graph.json").read_text(encoding="utf-8"))
        return self._graphs[comp]

    # -- the rules ------------------------------------------------------------------------------
    def prompt_prefill_length(self, comp: str, input_config=None) -> Optional[int]:
        """The longest pass the flow's GENERATING language model runs: its prompt - the request's own token count when
        the request states it (`InputConfig.seq_len`, counted by the flow's own rule, `core/runtime/prompt_length`), else
        the prompt budget the state engine sizes its cache with (`defaults.prompt_margin`, the same figure
        `PrismSolver._estimate_kv_cache_bytes` adds to max_tokens) - every later token is a pass of one row. A 400-token
        prompt was priced at the margin's 128 rows (TinyLlama ~0.01 GiB, 652 MB held, 2026-11-08). None for any other
        component. Unbound, the
        language model's sequence axis took its BUILD extent under the placement floor, the whole cache at once:
        Janus-Pro-7B, built at 704 positions (576 image tokens + 128), priced its text logits over 5 x 704 rows,
        687.5 MB of a 1 375 MB activation figure, where the run held ~300 MB (the reference GPU host's split on a V100, 2026-10-28)."""
        if self.cache_path is None or comp not in {decode_lm_component(self.topology), *speech_models(self.topology)}:
            return None
        asked = getattr(input_config, "seq_len", None) if input_config is not None else None
        if asked:
            return int(asked)
        defaults_path = self.cache_path / "runtime" / "defaults.json"
        defaults = json.loads(defaults_path.read_text(encoding="utf-8")) if defaults_path.exists() else {}
        from neurobrix.core.state.price import DEFAULT_PROMPT_MARGIN
        margin = int(defaults.get("prompt_margin", DEFAULT_PROMPT_MARGIN))
        if self.flow.get("type") == "encoder_decoder":
            # Full uncached alignment reread runs up to the decoder context (T <= 448; Amendment 50 precision 3).
            from neurobrix.core.module.audio.stt_longform import prompt_margin as stt_prompt_margin
            reread = stt_prompt_margin(defaults) + int(defaults.get("max_tokens") or 0)
            state_entries = (self.topology.get("state") or {}).get(comp) or []
            kv_windows = [int(e["window"]) for e in state_entries if e.get("kind") == "kv" and e.get("window")]
            if kv_windows:
                reread = min(reread, kv_windows[0]) if reread else kv_windows[0]
            return max(margin, reread)
        return margin

    def prompt_rows(self, asked: Dict[str, Any]) -> Optional[int]:
        """The rows the language model of a model that sees or hears reads in its prompt pass at the request, `asked` its
        text variables (`core/runtime/prompt_rows`); None for any other model."""
        return prompt_rows(self.topology, self.cache_path, self.graph, {**self.voice, **asked}, self.request_visuals(),
                           self.heard, self.messages)

    def head_rows(self, comp: str, input_config=None) -> Optional[int]:
        """The rows the flow feeds its generation HEAD in one pass: 1 - both engines project the last position only
        (`core/flow/autoregressive.py` `get_logits(hidden[:, -1:, :])`, the Triton strategies' `hidden.select(1, T - 1)`),
        at the prompt's pass as at every token's. Bound by name, the head's sequence axis took the request's prompt
        rows: Qwen3-Coder-30B-A3B's 151 936-wide head was priced 1.2 MB a prompt row, 1 184 MB between a 128-row and
        a 1 024-row prefill chunk, for logits no engine computes (2026-11-10). None for any other component, and for
        a scoring request (`InputConfig.scoring`, `--set global.score_mode=1`), whose head does run every position
        (`get_logits_all`): its rows are the request's."""
        if getattr(input_config, "scoring", False) or not self._is_head(comp):
            return None
        return 1

    def head_runs_without_amp(self, comp: str) -> bool:
        """True when `comp` is the text head (`lm_facts.decoder_names`), which every compiled flow runs with AMP off
        (`LogitsHead`: "logits are scores, not activations" - the fp32 upcast would copy vocabulary x hidden). With AMP
        off no dtype wrapper copies an operand (`DtypeEngine.compile_op`), so the head's transposed weight is read as
        the view it is: its bytes are no activation on the compiled engine either
        (`profiler.weight_transposes_read_in_place`, the Triton engines' rule). Not the image-token head: the flow
        leaves its AMP on."""
        return self._decodes() and decoder_names(self.flow)[1] == comp

    def _decodes(self) -> bool:
        """Whether the container's flow decodes tokens (`lm_facts.DECODING_FLOWS`)."""
        return self.flow.get("type") in DECODING_FLOWS

    def _is_head(self, comp: str) -> bool:
        """Whether `comp` is the flow's generation head (`lm_facts.decoder_names`)."""
        if not self._decodes():
            return False
        generation = self.flow.get("generation") or {}
        return comp in (generation.get("head_component"), decoder_names(self.flow)[1])

    def prompt_facts(self, enc: str):
        """The diffusion prompt facts of text encoder `enc` (its tokenizer's `modules/<tok>/tokenizer_config.json`,
        contract 2.3), the facts the run tokenizes and finalizes with; None for a component that is no text
        encoder. A text encoder without its tokenizer file is refused by name."""
        from neurobrix.core.module.tokenizer.contract import (
            diffusion_prompt_facts, read_tokenizer_config, tokenizer_of_text_encoder,
        )
        tok = tokenizer_of_text_encoder(enc)
        if tok is None:
            return None
        if self.cache_path is None:
            from neurobrix.core.config.container_contract import ContractRefusal
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {self.container_name or 'the container'} text "
                                  f"encoder '{enc}' is planned with no container to read modules/{tok} from.")
        return diffusion_prompt_facts(read_tokenizer_config(self.cache_path / "modules" / tok),
                                      f"{self.container_name or 'the container'} modules/{tok}/tokenizer_config.json")

    def encoder_lengths(self) -> Dict[str, int]:
        """{pre-loop text encoder: tokenized length} of an iterative (diffusion) flow: the length its tokenizer's
        facts tokenize the prompt to (`diffusion_max_length`)."""
        if self.flow.get("type") != "iterative_process":
            return {}
        from neurobrix.core.module.text.processor import diffusion_max_length
        out = {}
        for enc in self.flow.get("pre_loop") or []:
            prompt = self.prompt_facts(enc)
            if prompt is not None:
                out[enc] = diffusion_max_length(prompt)
        return out

    def _vlm_declared_pixel_view(self, comp: str) -> Optional[Dict[str, tuple]]:
        """{input name: shape} for a served VLM vision tower with no request image yet: the largest picture its
        container's preparation makes (`modules/processor/preprocessor_config.json`, contract 2.5; a missing file or
        fact is refused by name). None for a preparation whose size is the image's own: the profiler then refuses the
        unbound height by name (ZERO FALLBACK)."""
        vlm = self.flow.get("vlm") or {}
        if comp != vlm.get("vision_component") or self.seen or self.cache_path is None:
            return None
        from neurobrix.core.module.vision.visual import input_kinds
        from neurobrix.core.module.vision.visual_facts import front_end, visual_facts
        kind = front_end(self.cache_path)
        if kind not in ("fixed_square_vlm", "longest_edge_patch_grid"):
            return None
        facts = visual_facts(self.cache_path, "image")
        if kind == "fixed_square_vlm":
            side = facts["image_size"]
        else:
            unit = facts["patch_size"] * facts["merge_size"]
            side = -(-facts["longest_edge"] // unit) * unit
        return {input_kinds(self.graph(comp), comp)["vectors"]: (1, 3, side, side)}

    def pixel_view(self, comp: str) -> Optional[Dict[str, tuple]]:
        """{input name: shape} of the image view the run feeds `comp` through `global.pixel_values`:
        the CLIP view of the container's processor, when the topology feeds `comp` the image view and the
        flow declares no VLM preprocessing of its own (`input_processor.prepare_image_inputs`'s own branch), or the
        container-declared vision extent for a VLM vision tower planned without an image; None
        otherwise, an upscaler's network among them: it reads the request's image, sized by
        `run.planned_size` as its creator's preparation makes it."""
        if self.flow.get("vlm"):
            return self._vlm_declared_pixel_view(comp)
        if self.cache_path is None:
            return None
        names = [c.get("to", "").partition(".")[2] for c in self.topology.get("connections") or []
                 if c.get("from") == "global.pixel_values" and c.get("to", "").partition(".")[0] == comp]
        if not names:
            return None
        # the image view's preprocessing: the container's one preprocessor (contract 2.5, amendment 17)
        from neurobrix.core.module.vision.visual_facts import clip_view_facts, front_end
        if front_end(self.cache_path) == "upscaler_image":
            return None
        facts = clip_view_facts(self.cache_path)
        shape = (1, 3, facts["height"], facts["width"])
        return {n: shape for n in names}

    def vision_inputs(self, comp: str) -> Optional[Dict[str, Any]]:
        """{input name: shape or values} the VLM flow feeds its vision tower, or the projection after it, for the
        request's images or videos (`core/runtime/seen_visuals`), at the largest one: it is fed one at a time. None for
        any other component, or a request with neither."""
        vlm = self.flow.get("vlm") or {}
        if comp not in (vlm.get("vision_component"), vlm.get("vision_projection_component")):
            return None
        visuals = self.request_visuals()
        if not visuals:
            return None
        from neurobrix.core.runtime.seen_visuals import visual_shapes
        return visual_shapes(self.topology, comp, self.graph, visuals)

    def request_visuals(self) -> tuple:
        """The request's images and videos as the container's preparation makes them (`visual.Visual`), in order, read
        once, their pixels kept as their shape alone; none for a model that answers about no image."""
        if self._visuals is None:
            import numpy as np
            from neurobrix.core.module.vision.visual import read_visuals
            read = ()
            if self.flow.get("vlm") and self.cache_path is not None:
                read = read_visuals(self.cache_path, self.seen, self.detail)
            self._visuals = tuple(one._replace(passes=tuple(
                run._replace(pixels=np.broadcast_to(np.float32(0), run.pixels.shape)) for run in one.passes)) for one in read)
        return self._visuals

    def text_axes(self, input_config) -> Dict[tuple, int]:
        """{(loop component, input name): finalized length} - each pre-loop encoder's SEQUENCE feeding a loop input,
        whatever its graph names that output, finalized as the handler finalizes it (a pooled vector, [batch, width],
        is no sequence)."""
        from neurobrix.core.runtime.connections import output_tensor
        from neurobrix.core.components.handlers.text_encoder_handler import finalized_text_length
        loop = set((self.flow.get("loop") or {}).get("components") or [])
        pre = self.flow.get("pre_loop") or []
        enc_len = self.encoder_lengths()
        out = {}
        for conn in self.topology.get("connections") or []:
            src, dst = conn.get("from", ""), conn.get("to", "")
            enc, _, oname = src.partition(".")
            comp, _, inp = dst.partition(".")
            if enc not in pre or comp not in loop or len(output_tensor(self.graph(enc), oname, src)["shape"]) < 3:
                continue
            n = enc_len.get(enc)
            if n is None:
                from neurobrix.pytorch.prism.profiler import ActivationProfiler
                ge = self.graph(enc)
                be = ActivationProfiler(ge).build_symbol_map(input_config, placement_floor=False,
                                                             flow=False)
                lens = [int(be[s]) for s, i in ((ge.get("symbolic_context") or {}).get("symbols")
                                               or {}).items()
                        if i.get("name") in ("seq_len", "sequence_length") and be.get(s) is not None]
                if not lens:
                    continue
                n = max(lens)
            prompt = self.prompt_facts(enc)                 # each encoder finalizes with its own tokenizer's facts
            out[(comp, inp)] = n if prompt is None else finalized_text_length(prompt, n)
        return out

    def packed_denoiser_inputs(self, comp: str, dag: Dict[str, Any], input_config,
                               text_axes: Dict[tuple, int]) -> Optional[Dict[str, list]]:
        """A FLUX denoiser's inputs as the flow builds them (batch 1; the CFG batch after):
        the post-loop VAE's own input at the request, packed, with its ids, cond and text. None for
        any other component."""
        loop = self.flow.get("loop") or {}
        if comp not in (loop.get("components") or []):
            return None
        from neurobrix.core.runtime.resolution.guidance_conditioning_spec import (
            TEXT_STATES_INPUT, packed_position_ids_shapes,
        )
        from neurobrix.core.runtime.resolution.packed_latent_spec import (
            conditioning_shapes, latent_packing_spec, packed_4d_shape, packed_5d_shape,
        )
        ins = {sp.get("input_name"): sp for sp in dag["tensors"].values() if sp.get("input_name")}
        packing = latent_packing_spec(self.cache_path, loop.get("components") or [], self.container_name)
        if packing is None:
            return None
        patch_size = int(packing["patch_size"])
        vae = next(iter(self.flow.get("post_loop") or []), None)
        if vae is None:
            return None
        from neurobrix.pytorch.prism.profiler import ActivationProfiler
        from neurobrix.core.runtime.symbols import SymbolResolver
        gv = self.graph(vae)
        bv = ActivationProfiler(gv).build_symbol_map(input_config, placement_floor=False, flow=False)
        rv = SymbolResolver(gv.get("symbolic_context") or {})
        for sid, v in bv.items():
            if v is not None:
                rv._bind(sid, int(v))
        zin = next(sp for sp in gv["tensors"].values() if sp.get("input_name"))
        ss = zin.get("symbolic_shape")
        latent = ([rv.resolve(d) for d in ss["dims"]] if isinstance(ss, dict) and ss.get("dims")
                  else list(zin["shape"]))
        latent = [1, *latent[1:]]
        out: Dict[str, list] = {}
        if len(latent) == 5:
            packed = packed_5d_shape(latent, patch_size)
            txt_seq = next((n for (lc, inp), n in text_axes.items() if lc == comp and inp == "txt"),
                           None)
            if txt_seq is None:
                return None
            cs = conditioning_shapes(1, packed[1], latent[1], latent[2], latent[3],
                                     latent[4], txt_seq, patch_size)
            out = {"img": packed, "img_ids": cs["img_ids"], "txt_ids": cs["txt_ids"],
                   "cond": cs["cond"], "txt": [1, txt_seq, ins["txt"]["shape"][-1]]}
        elif len(latent) == 4:
            packed = packed_4d_shape(latent, patch_size)
            out[loop.get("state_input", "hidden_states")] = packed
            for (lc, inp), n in text_axes.items():
                if lc == comp and inp in ins:
                    out[inp] = [1, n, ins[inp]["shape"][-1]]
            # the ids the run synthesizes, by the run's own rule: left at the build's length, a request of another
            # size or text mixed two sequences in one graph (4 608 tokens against 4 999) and had no plan
            out.update(packed_position_ids_shapes({name: sp["shape"] for name, sp in ins.items()}, packed[1],
                                                  out.get(TEXT_STATES_INPUT), packing))
        else:
            return None
        for name, sp in ins.items():
            if name not in out:
                out[name] = [1, *sp["shape"][1:]] if sp.get("shape") else [1]
        return out

    def vace_control_batch(self, comp: str) -> Optional[int]:
        """The batch the run feeds `comp` when it is the VACE control encoder: the component the
        image input reaches, under a loop component declaring `vace_control_conditioning` (contract 2.2,
        `vace_spec.declaration`). None for any other component."""
        from neurobrix.core.module.vision.image_dsp import VACE_CONTROL_CLIPS
        from neurobrix.core.runtime.resolution.vace_spec import declaration
        if declaration(self.cache_path, self.topology, self.container_name or "the container") is None:
            return None
        fed = {conn.get("to", "").partition(".")[0] for conn in self.topology.get("connections") or []
               if conn.get("from") == "global.image"}
        return len(VACE_CONTROL_CLIPS) if comp in fed else None

    def pass_batch(self, comp: str) -> Optional[int]:
        """The batch `comp` runs in ONE PASS when the flow feeds it a stack of independent items: the stack's size,
        or fewer when the vendor's own reference runs them in separate passes, as the container declares
        (`vace_control_conditioning.items_per_pass`, required - diffusers'
        WanVACEPipeline.prepare_video_latents encodes `inactive` and `reactive` as two calls of one item). None for a
        component the flow does not feed such a stack. A declared value that is not a positive divisor of the stack is
        refused by name: the passes would not cover the stack."""
        fed = self.vace_control_batch(comp)
        if fed is None:
            return None
        from neurobrix.core.runtime.resolution.vace_spec import declaration
        _, spec = declaration(self.cache_path, self.topology, self.container_name or "the container")
        per = spec["items_per_pass"]
        if per <= 0 or fed % per:
            raise ValueError(f"ZERO FALLBACK: {comp}'s control pair declares items_per_pass={per!r}, which does not "
                             f"divide the {fed} items the flow feeds it")
        return per

    def split_batches(self, components) -> Dict[str, Dict[str, int]]:
        """{component: {"fed": the items the flow feeds it, "per_pass": the items one pass takes}} for every component
        of `components` the vendor's reference runs in more than one pass (`pass_batch` below its fed batch): what
        `ExecutionPlan.batch_split_components` records and the executor runs item group by item group."""
        out: Dict[str, Dict[str, int]] = {}
        for comp in components:
            fed, per = self.vace_control_batch(comp), self.pass_batch(comp)
            if fed is not None and per is not None and per < fed:
                out[comp] = {"fed": int(fed), "per_pass": int(per)}
        return out

    def sound_inputs(self, comp: str) -> Dict[str, Any]:
        """{input name: shape, or the array of a length} of the request's longest sound, or of its voice, as `comp` receives it
        (`core/runtime/heard_sounds`); empty for a component that reads neither."""
        if comp not in self._sounds and self.cache_path is not None:
            from neurobrix.core.runtime.heard_sounds import sound_shapes
            self._sounds[comp] = sound_shapes(self.topology, self.cache_path, comp, self.graph, self.heard,
                                              self.voice)
        return self._sounds.get(comp, {})

    def runs_one_step_at_a_time(self, comp: str) -> bool:
        """Is `comp` a transducer's decoder or joint network, which the flow runs a token and a frame at a time?"""
        if self.flow.get("type") != "rnnt":
            return False
        from neurobrix.core.runtime.transducer_facts import transducer_of
        parts = transducer_of(self.flow)
        return comp in (parts.decoder, parts.joint)

    def lengths_made_before(self, comp: str, dag: Dict[str, Any], input_config) -> Dict[str, int]:
        """{symbol id: extent} of the input axes of `comp` whose length another component makes as it runs: the
        expression its graph writes for that axis, at the greatest length it declares for this request."""
        from neurobrix.core.runtime import symexpr
        from neurobrix.core.runtime.connections import lengths_fed
        from neurobrix.pytorch.prism.profiler import ActivationProfiler
        out = {}
        for sid, (producer, extent) in lengths_fed(
                self.topology, comp, lambda name: dag if name == comp else self.graph(name)).items():
            made = ActivationProfiler(self.graph(producer)).build_symbol_map(input_config, placement_floor=False)
            out[sid] = symexpr.evaluate(extent, lambda s, _node=None: made[s], symexpr.SHAPE)
        return {**out, **self.known_lengths.get(comp, {})}

    def lengths_awaited(self, input_config, share: int = 1) -> Dict[str, Dict[str, int]]:
        """{component: {symbol id: extent}} of the stages of a voice fed a length its producer bounds by no expression of
        its inputs (`born_lengths`), at a `share`-th of the most this request may make it; empty for any other model."""
        from neurobrix.core.runtime import symexpr
        from neurobrix.core.runtime.connections import lengths_fed
        from neurobrix.core.runtime.spoken_lengths import spoken_stages
        from neurobrix.core.runtime.symbols import mentioned_symbols
        from neurobrix.pytorch.prism.profiler import ActivationProfiler
        out: Dict[str, Dict[str, int]] = {}
        for comp in spoken_stages(self.topology):
            for sid, (producer, extent) in lengths_fed(self.topology, comp, self.graph).items():
                born = self.born_lengths(self.graph(producer))
                if mentioned_symbols(extent, born):
                    made = {**ActivationProfiler(self.graph(producer)).build_symbol_map(input_config, placement_floor=False),
                            **{s: max(1, most // share) for s, most in born.items()}}
                    out.setdefault(comp, {})[sid] = symexpr.evaluate(extent, lambda s, _node=None: made[s], symexpr.SHAPE)
        return out

    def shares_of_a_length(self, input_config) -> List[int]:
        """2, 4, 8...: the shares of the most a length awaited may be that a plan is sought at, down to a segment of one
        phoneme; none where no length is awaited."""
        from neurobrix.core.components.text_to_phonemes import ENDS, longest_segment
        if not self.lengths_awaited(input_config):
            return []
        phonemes = longest_segment(self.topology, self.cache_path, self.voice) // (1 + ENDS)
        return [2 ** halved for halved in range(1, phonemes.bit_length())]

    def at_lengths(self, lengths: Dict[str, Dict[str, int]]) -> "FlowBindings":
        """These bindings with the components of `lengths` fed those extents ({component: {symbol id: extent}})."""
        import copy
        other = copy.copy(self)
        other.known_lengths = lengths
        return other

    def born_lengths(self, dag: Dict[str, Any]) -> Dict[str, int]:
        """{symbol id: extent} of the lengths `dag` makes as it runs and declares no greatest for, where the request
        bounds them: the frames of a voice, by the speed asked (`core/runtime/spoken_lengths`)."""
        comp = dag.get("component_name") or ""
        if comp not in self._born:
            from neurobrix.core.runtime.spoken_lengths import spoken_frames
            self._born[comp] = spoken_frames(self.topology, self.cache_path, dag, self.voice)
        return dict(self._born[comp])

    def _received(self, comp: str, dag: Dict[str, Any], input_config) -> Dict[str, int]:
        """{symbol id: value} of what `comp` is handed at this request: the lengths another component made, the sound of
        a first listening stage, and the inputs of a vision tower - every symbol of the tower's inputs, the patch-row
        axis included (the builder names `hidden_states`'s dim 0 `batch`; a tower runs no guidance batch)."""
        out = self.lengths_made_before(comp, dag, input_config)
        out.update(bind_from_shapes(dag, self.sound_inputs(comp)))
        out.update(bind_from_shapes(dag, self.vision_inputs(comp) or {}))
        out.update(bind_from_shapes(dag, _image_gen_latent_inputs(self, comp, dag, input_config)))
        out.update(self.single_images(comp, dag, input_config))
        from neurobrix.core.runtime.prompt_rows import spliced_vectors
        from neurobrix.core.runtime.spoken_lengths import next_token_shapes, spoken_shapes, token_codec_shapes, use_media_cache
        if comp not in self._spliced:
            self._spliced[comp] = spliced_vectors(
                self.topology, self.cache_path, comp, self.graph, self.request_visuals(), self.heard, self.voice)
        out.update(bind_from_shapes(dag, self._spliced[comp]))
        decode_tokens = getattr(input_config, "decode_tokens", None)
        prefill = self.prompt_prefill_length(decode_lm_component(self.topology), input_config)
        sp_key = (comp, decode_tokens, prefill)
        if sp_key not in self._spoken:
            with use_media_cache(getattr(self, "_spoken_media", None)):
                self._spoken[sp_key] = spoken_shapes(
                    self.topology, self.cache_path, comp, self.graph, self.asked, decode_tokens, prefill)
        out.update(bind_from_shapes(dag, self._spoken[sp_key]))
        if comp not in self._next_token:
            self._next_token[comp] = next_token_shapes(self.topology, self.cache_path, comp, self.graph, self.voice)
        out.update(bind_from_shapes(dag, self._next_token[comp]))
        out.update(bind_from_shapes(dag, token_codec_shapes(self.topology, self.cache_path, comp)))
        out.update(_bind_duplex_stream(self.topology, self.cache_path, self.graph, comp, dag, input_config))
        return out

    def single_images(self, comp: str, dag: Dict[str, Any], input_config) -> Dict[str, int]:
        """{symbol id: extent} of the time axis of a component a video starts or ends on an image through, when the flow
        hands it that image alone, or the part it is told of a video (`told_frames`): its frames for the component it
        goes to, what that one makes of them for the next. Empty where the creator fills the clip with zeros behind the image
        (contract 2.6 `flow.pad_image_to_num_frames`)."""
        from neurobrix.core.config.container_contract import read_fact
        from neurobrix.core.runtime.connections import index_connections, output_extents, split_port
        told = getattr(input_config, "told_frames", None)
        if not (told or "image" in (getattr(input_config, "inputs", None) or ())) or not getattr(input_config, "num_frames", None):
            return {}
        table = dag["symbolic_context"]["symbols"]
        feeds, out = index_connections(self.topology), {}
        images = ("global.image", "global.last_image")
        for name, ports in feeds.get(comp, {}).items():
            axes = {sid: int(info["source"].rpartition("::dim_")[2]) for sid, info in table.items()
                    if info.get("name") == "time" and str(info.get("source")).startswith(f"input::{name}::dim_")}
            for port in ports if axes else ():
                if port in images:
                    made = None
                elif port.startswith("global."):
                    continue
                else:
                    producer, output = split_port(port, self.topology["components"])
                    fed = [given for given, sources in feeds.get(producer, {}).items() if set(sources) & set(images)]
                    if not fed:
                        continue
                    graph = self.graph(producer)
                    shape = next(list(t["shape"]) for t in graph["tensors"].values() if t.get("input_name") == fed[0])
                    shape[2] = told or 1
                    made = output_extents(graph, output, {fed[0]: shape}, port)
                if read_fact(self.flow, "pad_image_to_num_frames", where="topology.json flow", kind=bool):
                    return {}
                out.update({sid: (told or 1) if made is None else made[axis] for sid, axis in axes.items()})
        return out

    def _own_rows(self, comp: str, table: Dict[str, Any], input_config) -> Dict[str, int]:
        """{symbol id: extent} of the sequence axes of `comp` a flow states by the component's role: the prompt of the
        language model it generates with (never the encoder's memory that one reads), the rows of its head, the tokenized
        length of a pre-loop text encoder."""
        from neurobrix.core.runtime.connections import is_encoder_memory
        axes = [sid for sid, info in table.items() if info.get("name") in ("seq_len", "sequence_length")]
        prefill, head = self.prompt_prefill_length(comp, input_config), self.head_rows(comp, input_config)
        out = {} if prefill is None else {
            sid: prefill for sid in axes if not is_encoder_memory(table[sid].get("source"))}
        rows = self.encoder_lengths().get(comp, head)
        return out if rows is None else dict.fromkeys(axes, rows)

    def _reference_frames(self, comp: str, table: Dict[str, Any], input_config) -> Dict[str, int]:
        """{time symbol: the clip's latent frames and one per reference image} of the denoiser that takes the VACE control:
        its references are latent frames before the clip, cut off again before the VAE decodes it."""
        from neurobrix.core.runtime.resolution.vace_spec import declaration
        found = declaration(self.cache_path, self.topology, self.container_name or "the container")
        if found is None or found[0] != comp:
            return {}
        frames = (input_config.num_frames - 1) // input_config.temporal_compression + 1 + input_config.vace_num_refs
        return {sid: frames for sid, info in table.items() if info.get("name") == "time"}

    def overrides(self, dag: Dict[str, Any], input_config) -> Dict[str, int]:
        """{symbol id: value} this component's flow imposes on top of the name-driven map."""
        comp = dag.get("component_name")
        if not comp:
            return {}
        table = (dag.get("symbolic_context") or {}).get("symbols") or {}
        if self.runs_one_step_at_a_time(comp):
            return {sid: 1 for sid in table}
        out = self._received(comp, dag, input_config)
        view = self.pixel_view(comp)
        if view:
            # an image encoder reads the one image of the request (`image_dsp.clip_view_np`), whatever batch its graph was
            # built at: guidance repeats its output. A vision tower's declared extent says nothing of its batch.
            out.update({sid: v for sid, v in bind_from_shapes(dag, view).items()
                        if not self.flow.get("vlm") or (table.get(sid) or {}).get("name") != "batch"})
        pair = self.pass_batch(comp)                 # the items ONE pass takes, the batch every figure is priced at
        if pair:
            for sid, info in table.items():
                if info.get("name") == "batch":
                    out[sid] = pair
        own = self._own_rows(comp, table, input_config)
        is_scoring_head = bool(getattr(input_config, "scoring", False)) and self._is_head(comp)
        if not own and not is_scoring_head and getattr(input_config, "seq_len", None) and self._decodes():
            for sid, info in table.items():
                if sid not in out and info.get("name") in ("seq_len", "sequence_length") and info.get("trace_value") is not None:
                    out[sid] = int(info["trace_value"])
        out.update({**own, **self.born_lengths(dag)})
        loop = set((self.flow.get("loop") or {}).get("components") or [])
        if comp not in loop:
            return out
        if input_config.vace_num_refs:
            out.update(self._reference_frames(comp, table, input_config))
        axes = self.text_axes(input_config)
        packed = self.packed_denoiser_inputs(comp, dag, input_config, axes)
        if packed is not None:
            out.update(bind_from_shapes(dag, packed))
        else:
            for (lc, inp), n in axes.items():
                if lc != comp:
                    continue
                for sid, info in table.items():
                    src = info.get("source") or ""
                    length = src.startswith(f"input::{inp}::dim_") and info.get("name") in ("seq_len", "sequence_length")
                    if length or src == f"input::{inp}::dim_1" or ("mask" in src and src.endswith("::dim_1")):
                        out[sid] = n
        from neurobrix.core.cfg_steps import guidance_embedding_component
        passes = getattr(input_config, "guidance_passes", None)
        if (passes or guidance_embedding_component(self.topology) is None) and input_config.batch_size:
            n = int(input_config.batch_size)
            if comp in self.cfg_split_components:
                if not passes:
                    raise ValueError(
                        f"ZERO FALLBACK: {comp} is planned to run its guidance branches one pass "
                        f"each, but the request states no guidance batch to split "
                        f"(guidance_passes={passes!r})")
                n //= int(passes)
            for sid, info in table.items():
                if info.get("name") == "batch":
                    out[sid] = n
        return out

    def freeze_media(self, input_config=None) -> None:
        """Read and cache all ephemeral media-file dimensions on this FlowBindings instance while spool files exist."""
        if self.cache_path is None:
            return
        self.request_visuals()
        from neurobrix.core.runtime.prompt_rows import spliced_vectors
        from neurobrix.core.runtime.spoken_lengths import next_token_shapes, spoken_shapes, use_media_cache
        decode_tokens = getattr(input_config, "decode_tokens", None) if input_config is not None else None
        prefill = self.prompt_prefill_length(decode_lm_component(self.topology), input_config)
        for comp in (self.topology.get("components") or {}):
            self.sound_inputs(comp)
            if comp not in self._spliced:
                self._spliced[comp] = spliced_vectors(
                    self.topology, self.cache_path, comp, self.graph, self.request_visuals(), self.heard, self.voice)
            sp_key = (comp, decode_tokens, prefill)
            if sp_key not in self._spoken:
                with use_media_cache(self._spoken_media):
                    self._spoken[sp_key] = spoken_shapes(
                        self.topology, self.cache_path, comp, self.graph, self.asked, decode_tokens, prefill)
            if comp not in self._next_token:
                self._next_token[comp] = next_token_shapes(self.topology, self.cache_path, comp, self.graph, self.voice)
            self.born_lengths(self.graph(comp))

    def split_guidance(self, components) -> "FlowBindings":
        """These bindings with `components` running their guidance branches one pass each - the
        request the solver re-prices when the guidance batch does not fit (`_split_guidance_batch`).
        The rest (graphs read, flags registered) is shared, not re-read."""
        import copy
        other = copy.copy(self)
        other.cfg_split_components = frozenset(components)
        return other


def _bind_duplex_stream(topology, cache_path, graph, comp: str, dag: Dict[str, Any], input_config) -> Dict[str, int]:
    """Bind the 4 duplex `*_stream` components from the duplex contract and their graph inputs."""
    from neurobrix.core.config.duplex_contract import has_duplex_contract
    if not has_duplex_contract(topology):
        return {}
    resolved = getattr(input_config, "resolved", None) or {}
    duplex_comps = set(((topology.get("flow") or {}).get("duplex") or {}).get("components", {}).values())
    if not resolved.get("global.duplex") or comp not in duplex_comps:
        return {}
    from neurobrix.core.state.price import duplex_ref_mel_frames, duplex_stream_shapes
    graph_fn = lambda n: dag if n == comp else graph(n)
    ref_mel = duplex_ref_mel_frames(topology, cache_path, graph_fn, resolved)
    shapes = duplex_stream_shapes(topology, graph_fn, ref_mel_frames=ref_mel, cache_path=cache_path)
    return bind_from_shapes(dag, shapes.get(comp, {}))
