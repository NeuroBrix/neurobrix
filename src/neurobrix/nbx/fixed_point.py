"""The container's graphs are at the re-propagation fixed point, or the engine refuses it.

The compiled sequence carried a compensation for graphs whose build left a cross-branch
dimension literal: it re-keyed an expand / view / reshape literal equal to the build value of
the only expression of that value in the graph. On the graphs the build toolchain's single
write leaves at its symbolic fixed point it could only corrupt literals, and it did
(2026-10-04): Ming-Lite-Omni-1.5's GQA heads 4 / 16 became 2176 at a 275-token prompt once
the MoE token counts were the only expressions of build 3 and 4, and Sana_1600M_4Kpx_BF16's
VAE `view::31` merged its 4096 channels into an expression of build 1024. The pass is gone;
the defect it compensated is fixed where it is born, in the build.

The writer records that fact on every component it leaves at the fixed point:
`components.<component>.symbolic_fixed_point` in topology.json, its value the writer's revision
(contract 2.6, amendment 16: provenance, not a model value). A
container carrying a graph without it was not written at the fixed point and may still
depend on the deleted compensation, so it is refused by name before any weight I/O, like a
container of another NeuroTax version (`<branch>.neurotax.NEUROTAX_VERSION`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

#: The per-component declaration the single write carries in `topology.json components.<c>`.
FIXED_POINT_FLAG = "symbolic_fixed_point"


def unstamped_components(cache_path, topology: Dict[str, Any]) -> List[str]:
    """Components of the container at ``cache_path`` that carry a graph and no fixed-point
    declaration, sorted."""
    components = topology.get("components")
    components = components if isinstance(components, dict) else {}
    missing = []
    for graph in sorted((Path(cache_path) / "components").glob("*/graph.json")):
        name = graph.parent.name
        declared = (components.get(name) or {}).get(FIXED_POINT_FLAG) if isinstance(components.get(name), dict) else None
        if not (isinstance(declared, str) and declared):
            missing.append(name)
    return missing


def refuse_unstamped(cache_path, topology: Dict[str, Any]) -> None:
    """Raise, naming the container and each component, unless every graph declares the fixed
    point."""
    missing = unstamped_components(cache_path, topology)
    if missing:
        raise RuntimeError(
            f"SYMBOLIC FIXED POINT: this container's graph(s) {missing} carry no "
            f"'{FIXED_POINT_FLAG}' declaration in topology.json components, so they were "
            f"not written at the symbolic fixed point this engine runs.\n"
            f"  Container: {cache_path}\n"
            f"  FIX: install the container published for this engine "
            f"(`neurobrix remove <model> && neurobrix import <org>/<model>`).")
