"""
Autoregressive Flow Handler - Universal Loop

ZERO SEMANTIC: Executes token-by-token generation from topology.
ZERO HARDCODE: All configuration from NBX container.

Architecture (Strategy Pattern):
  AutoregressiveHandler            - universal loop
    ├── GraphLMSession             - executor + KV cache lifecycle
    └── GenerationStrategy (ABC)   - text/image differences
          ├── TextStrategy         - F.linear logits, F.embedding, no CFG
          └── ImageStrategy        - gen_head logits, gen_embed+aligner, CFG
"""

from typing import Any, Dict

import logging
log = logging.getLogger(__name__)


from contextlib import contextmanager


@contextmanager
def reset_recurrent_on_error(session):
    """Reset hybrid recurrent state if prefill or decode aborts mid-request."""
    try:
        yield
    except BaseException:
        if session.recurrent_state is not None:
            session.recurrent_state.reset()
        raise


def claim_the_executor(ctx, session, generator) -> None:
    """What a text request cannot share its executor for, named (core/serving/request_scope.py): another live request
    refuses it, or it refuses the next one, by that name. ZERO FALLBACK: never a silent serialisation. A request run
    outside the executor's steps has no scope and nothing to share."""
    scope = ctx.scope
    if scope is None:
        return
    if not ctx.persistent_mode:
        scope.demand_alone("a non-persistent executor unloads its language model when a request ends, which the other "
                           "request still decodes with")
    if ctx.kv_session is not None:
        scope.demand_alone("a serving session keeps the executor's one cache wrapper between its turns")
    if ctx.speculative != "none":
        scope.demand_alone("speculative decoding verifies drafts over the executor's one cache")
    if generator.temperature != 0.0:
        scope.demand_alone("a sampling request draws from the process-wide random stream")
    if getattr(session, "recurrent_state", None) is not None:
        scope.demand_alone("a recurrent state has no slot per sequence")
    cache = getattr(getattr(session, "kv_wrapper", None), "cache", None)
    if cache is not None and not getattr(cache, "paged", False):
        scope.demand_alone("the KV cache is not paged, one sequence owns its buffers")


# ═══════════════════════════════════════════════════════════════════════════════
# Module-Level Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def image_ar_component(gen_info: Dict, role: str) -> str:
    """The component an image-AR generation names for `role` in topology.json flow.generation (`head_component`,
    `embed_component`, `aligner_component`, `decoder_component`), refused by name when absent: a component name is the
    container's, never a default of the engine."""
    from neurobrix.core.config.container_contract import read_fact
    return read_fact(gen_info, role, where="topology.json flow.generation", kind=str)


def image_token_count(defaults: Dict) -> int:
    """The VQ image's token count, the fixed length of an image generation: (image / patch)^2."""
    return (defaults["image_size"] // defaults["patch_size"]) ** 2


def build_generator_config(defaults: Dict, resolver: Any, gen_type: str, eos_token_id: Any) -> Dict:
    """Build generator config from defaults + CLI overrides. `eos_token_id` is the stop the decode ends on: the
    tokenizer's contract fact (2.3) for text, None for a VQ image decode (a fixed token count, no EOS)."""
    image_size = defaults.get("image_size")
    patch_size = defaults.get("patch_size")
    codebook_size = defaults.get("codebook_size")
    codebook_dim = defaults.get("codebook_dim")
    from neurobrix.core.runtime.decode_bound import decode_bound  # NBX_DECODE_BOUND harness
    max_tokens = decode_bound(defaults.get("max_tokens"))

    if gen_type == "autoregressive_image":
        for required in ("image_size", "patch_size", "codebook_size", "codebook_dim"):
            if defaults.get(required) is None:
                raise RuntimeError(
                    f"ZERO FALLBACK: {required} not found in defaults for autoregressive_image."
                )
        if max_tokens is None:
            max_tokens = image_token_count(defaults)

    config = {
        "_class_name": "VQImageGenerator" if gen_type == "autoregressive_image" else "AutoregressiveGenerator",
        "image_size": image_size,
        "patch_size": patch_size,
        "codebook_size": codebook_size,
        "codebook_dim": codebook_dim,
        "max_tokens": max_tokens,
        "eos_token_id": eos_token_id,
    }
    # The sampling, resolved the one way every decode of both branches resolves it (request > container > family).
    from neurobrix.core.module.sampling_contract import resolve_sampling
    config.update(resolve_sampling(resolver, defaults, f"{gen_type} (compiled)"))

    # The request's token budget over the container's
    cli_val = resolver.get("global.max_tokens", default=None)
    if cli_val is not None:
        config["max_tokens"] = int(cli_val)

    return config


def detect_int_arange_for_rope(dag: Dict) -> bool:
    """
    Detect if model needs absolute position_ids during KV cache decode.

    DATA-DRIVEN detection:
    - First arange op outputs float → model computes RoPE via float arange → relative pos OK
      (the arange interceptor shifts float aranges by cache_len)
    - First arange op outputs int64 → model indexes position table directly → absolute pos
    - NO arange ops → model uses pre-computed cos/sin tables indexed by position_ids
      → absolute pos (no aranges for the interceptor to shift)

    Handles: DeepSeek-V1 (float→relative), DeepSeek-V2 MLA (int→absolute),
             Janus (int→absolute), TinyLlama (no arange→absolute),
             Llama/Mistral (float→relative)
    """
    ops = dag.get("ops", {})
    tensors = dag.get("tensors", {})

    for _, op in ops.items():
        if op.get("op_type") == "aten::arange":
            out_tid = op.get("output_tensor_ids", [None])[0]
            if out_tid:
                t = tensors.get(out_tid, {})
                dtype = t.get("dtype", "")
                if "int" in dtype.lower():
                    return True
                return False
    # No arange ops found - model uses pre-computed RoPE tables indexed by
    # position_ids directly. Needs absolute position_ids since there are no
    # float aranges for the interceptor to shift.
    return True


def get_graph_input_name(executor, fallback: str = "x") -> str:
    """Get expected input name from graph."""
    if not hasattr(executor, '_dag'):
        return fallback
    dag = executor._dag
    tensors = dag.get("tensors", {})
    for tdata in tensors.values():
        if tdata.get("is_input"):
            input_name = tdata.get("input_name")
            if input_name:
                return input_name
    return fallback
