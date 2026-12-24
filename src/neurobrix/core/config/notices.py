"""What a container says of the works it holds: the model's own licence, and a notice for each work of another author
(contract 2.1 `manifest.json`: `license`, `third_party_notices`). Shown word for word; nothing is computed from them."""
from __future__ import annotations

from typing import Any, Dict, Iterator, List, Mapping

from neurobrix.core.config.container_contract import ContractRefusal, read_fact

WHERE = "manifest.json third_party_notices"


def notices_of(manifest: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The notices of the works of other authors the container holds; none in a container that holds its creator's alone."""
    if "third_party_notices" not in manifest:
        return []
    told = read_fact(manifest, "third_party_notices", where="manifest.json", kind=list)
    if not told:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {WHERE} is empty; a container without one leaves the key out.")
    return [{**{key: read_fact(one, key, where=f"{WHERE}[{i}]", kind=str) for key in ("component", "license", "source", "text")},
             "copyright": read_fact(one, "copyright", where=f"{WHERE}[{i}]", kind=str, nullable=True),
             "modified": read_fact(one, "modified", where=f"{WHERE}[{i}]", kind=bool)} for i, one in enumerate(told)]


def lines_of(manifest: Mapping[str, Any], whole: bool) -> Iterator[str]:
    """The licence of the model, then each notice: whose work, under what, changed or not, and with `whole` its licence's text."""
    yield f"License: {read_fact(manifest, 'license', where='manifest.json', kind=str)}"
    notices = notices_of(manifest)
    if not notices:
        return
    yield f"\nWorks of other authors ({len(notices)}):"
    for one in notices:
        yield f"  - {one['component']}: {one['license']}, {'modified' if one['modified'] else 'as its author published it'}, from {one['source']}"
        if one["copyright"] is not None:
            yield f"    {one['copyright']}"
        if whole:
            yield f"\n{one['text']}\n"
    if not whole:
        yield "  Their licenses in full: add --licenses"
