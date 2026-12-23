"""How many times a request runs each component of a container, for the plan's time and for the components it keeps
loaded: one reader for both branches. Pure Python; every fact is the container's (contract 2.6, 2.7.4)."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from neurobrix.core.config.container_contract import ContractRefusal, read_fact
from neurobrix.core.runtime.lm_facts import DECODING_FLOWS, GENERATION, decoder_names


class MissingFact(KeyError):
    """A fact an estimate needs is not measured in the profile, or not stated by the request."""


def denoiser_experts(topology: Mapping[str, Any], defaults: Optional[Mapping[str, Any]],
                     loop: Sequence[str]) -> Optional[Tuple[str, str, float]]:
    """The two experts of a model that switches denoiser along its schedule: (the one of the high noise, the one of the
    low noise, the `boundary_ratio` of runtime/defaults.json that parts them), None for a model of one denoiser. Which
    is which is their role in the topology (`denoiser`, `denoiser_low_noise`)."""
    ratio = read_fact(defaults or {}, "boundary_ratio", where="runtime/defaults.json", kind=float, nullable=True)
    if ratio is None:
        return None
    of_role: Dict[Any, List[str]] = {}
    for name in loop:
        of_role.setdefault((topology.get("components") or {}).get(name, {}).get("role"), []).append(name)
    high, low = (of_role.get(role, []) for role in ("denoiser", "denoiser_low_noise"))
    if len(high) != 1 or len(low) != 1:
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): runtime/defaults.json declares boundary_ratio = {ratio}, a model of two "
            f"denoisers; its loop must hold one component of role 'denoiser' and one of role 'denoiser_low_noise', and "
            f"it holds {of_role}.")
    return high[0], low[0], ratio


def repeated_components(flow: Mapping[str, Any]) -> Tuple[str, Tuple[str, ...]]:
    """("loop", the components of a denoising loop), ("token", the decoder and its head, with the three
    components an image generation runs at each of its codes, or a transducer's decoder and joint network) or
    ("once", ())."""
    loop = tuple((flow.get("loop") or {}).get("components") or ())
    if loop:
        return "loop", loop
    if flow.get("type") in DECODING_FLOWS:
        names = list(decoder_names(flow))
        if flow["generation"].get("type") == "autoregressive_image":
            names += [read_fact(flow["generation"], role, where=GENERATION, kind=str)
                      for role in ("head_component", "embed_component", "aligner_component")]
        return "token", tuple(dict.fromkeys(name for name in names if name))
    if flow.get("type") == "rnnt":
        from neurobrix.core.runtime.transducer_facts import transducer_of
        parts = transducer_of(flow)
        return "token", (parts.decoder, parts.joint)
    return "once", ()


def uses_per_request(topology: Mapping[str, Any], defaults: Optional[Mapping[str, Any]], steps: Optional[int],
                     tokens: Optional[int]) -> Dict[str, tuple]:
    """{component: (kind, runs)} for a request: a component of a denoising loop runs `steps` times ("loop"), the decoder
    and its head once at the prompt and once per generated token ("token", `tokens`), every other component once
    ("once"). `steps` / `tokens` are the request's (or the container's defaults); a flow that loops or generates without
    them is refused by name."""
    flow = topology.get("flow") or {}
    out: Dict[str, tuple] = {comp: ("once", 1) for key in ("order", "pre_loop", "post_loop") for comp in flow.get(key) or ()}
    kind, repeated = repeated_components(flow)
    if kind == "token" and not tokens:
        raise MissingFact(f"the flow generates with {list(repeated)} and the request names no token count")
    if kind == "loop" and not steps:
        raise MissingFact(f"the flow loops over {list(repeated)} and the request names no step count")
    out.update({comp: (kind, int(tokens if kind == "token" else steps)) for comp in repeated})
    if kind == "loop" and (experts := denoiser_experts(topology, defaults, repeated)):
        # Each step runs ONE of the two, so `steps` uses between them. Every term of a plan's time is linear in an
        # expert's uses and the experts are alike: the sum is exact however the steps are parted, and so is each one's
        # single load.
        half = int(steps) // 2
        out.update({experts[0]: ("loop", int(steps) - half), experts[1]: ("loop", half)})
    return out
