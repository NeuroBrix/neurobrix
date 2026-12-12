"""THE census table - one per vendor profile and memory class, committed, the single source of truth.

The owner's method (2026-09-28 20:06): the census extracts from every container every kernel key its
runs will form, the certifier certifies exactly that list, and a confirmation run is served from the
certified directory alone. This module is the one reader and writer of the list:

    config/census/<vendor>/<profile>/<memory class>g.jsonl

one JSON object per line, one line per (model, mode, kernel, key), sorted, with these columns:

    model      the container's name
    container  the sha the census computed over the container's graph.json files - a rebuild changes
               it, and the model's rows are replaced, never added to
    mode       the served mode that formed the key (triton, triton-sequential)
    rungs_mb   the memory budgets the shadow planned under when it formed the key, ascending (a key
               formed only at small rungs is a tiled plan's shape class; its reason to exist); None
               for the profile's own budget
    ops        the graph ops that formed it (op uids), sorted; a None among them for a key formed
               outside any graph op (a flow's own call) or consolidated from a census taken before the
               shadow recorded ops. One row per key with the LIST, never one row per (op, key): a
               transformer forms one key in every layer, and a row per op made a class table ~15 MB
    kernel     the kernel's qualified name
    key        the key tuple as the certifier reads it (`key_repr`) - the bucketed shape class
    dtype      the dtypes the key names, in order
    tool       the census tool's tree revision

The census tool writes it, the certifier reads it and nothing else, and a confirmation run's refusal
(`autotune_certified.census_row`) names the row that should have held a missing key. No torch, no
device: a table is data.
"""
from __future__ import annotations
import sys
from typing import Optional
from neurobrix.kernels.census_table import key_line as key_line, rows_for as rows_for, table_path as table_path  # this file's pure names: one object, shared state


def census_row(kernel_qual: str, key: tuple, memory_gb: Optional[int]) -> str:
    """Where the census table stands on a key a confirmation run missed, in words (installed as the library's miss
    explainer, `autotune_settings.set_miss_explainer`, by `neurobrix._nbxtensor_host.install`): the table of the profile in force and
    this card's memory class holds it (a certification gap) or not (a census defect)."""
    from nbxtensor import tuning as _tuning
    _cert = _tuning.certified()
    active_profile, key_repr = _cert.active_profile, _cert.key_repr
    census_table = sys.modules[__name__]
    prof = active_profile()
    if prof is None:
        return "no vendor profile is bound, so no census table can be named"
    if memory_gb is None:
        return f"the card's memory class is unknown, so no {prof[0]}/{prof[1]} census table can be named"
    line = census_table.key_line(kernel_qual, key_repr(tuple(key)))
    if not census_table.table_path(prof[0], prof[1], memory_gb).exists():
        return (f"there is no census table {census_table.table_path(prof[0], prof[1], memory_gb)} \u2014 take the census "
                f"for this profile and memory class first")
    try:
        path, rows = census_table.rows_for(kernel_qual, key_repr(tuple(key)), prof[0], prof[1], memory_gb)
    except Exception as exc:  # noqa: BLE001 - said: an unreadable table is not an absent row
        return f"the census table could not be read ({type(exc).__name__}: {exc})"
    if not path.exists():
        return f"there is no census table {path} \u2014 take the census for this profile and memory class first"
    if not rows:
        return (f"ABSENT from the census table {path} \u2014 a CENSUS defect: fix the census tool so the shadow "
                f"forms {line}, certify it, re-run the cell")
    models = ", ".join(sorted({r["model"] for r in rows}))
    return (f"present in the census table {path} (models: {models}) but not certified for this card \u2014 "
            f"a CERTIFICATION gap: certify the table, re-run the cell")
