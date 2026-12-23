"""Is an installed container whole? Every file its own records name must be on disk before a model is opened to run.

One responsibility: compare what a container's manifest, its components' weight indexes and its modules declare with
what its cache directory holds, and refuse an incomplete one by name, with the command that installs it again.

Contract:
    missing_files(cache_path, manifest) -> list of relative paths (POSIX), empty when the container is whole.
    refuse_incomplete(cache_path, manifest) -> None, or raises IncompleteContainer naming every missing file.
    whole_manifest(container) -> the opened container's manifest, once it is known whole (the doors' one call).

What a container's manifest declares, and so what must be there (the runtime loader refuses its own mandatory
files by name later; only what the manifest lists is judged here):
    * per component the manifest lists: `components/<name>/graph.json`, and, when it has a `weights_index.json`,
      every shard that index names under `components/<name>/weights/`;
    * per module the manifest lists with a `config`: that configuration file.

A container opened for planning before its weights are downloaded (pre-download plan inputs) is not judged here: its
own reader validates what it fetched, and it holds no shards by design.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


class IncompleteContainer(RuntimeError):
    """An installed container lacks files its own records name (an interrupted download or copy); `missing` holds
    them, relative to the container's directory."""

    def __init__(self, message: str, missing: List[str]):
        super().__init__(message)
        self.missing = list(missing)


def _shards(index_path: Path) -> List[str]:
    shards = json.loads(index_path.read_text(encoding="utf-8")).get("shards") or {}
    return list(shards) if isinstance(shards, dict) else [s if isinstance(s, str) else s.get("file") for s in shards]


def _has_valid_dropped_quant_cache(cache_path: Path, component: str, index_path: Path) -> bool:
    """True when shards were intentionally dropped by `--drop-original-weights` with a complete NBXQ1 cache: the
    marker's fingerprint names a cache directory of either branch (`quant_cache_layout.quant_cache_root`) whose
    manifest has the marker's mode, whose every indexed `.nbxq1` file is there, and whose quantized and dense weights
    together cover every tensor the component's index declares."""
    from neurobrix.core.state.quant_cache_layout import quant_cache_root, read_dropped_marker
    from neurobrix.core.state.engine_stores import BRANCHES
    info = read_dropped_marker(str(cache_path), component)
    if not info:
        return False
    fp = str(info.get("fingerprint") or "").strip()
    if not fp:
        return False
    mode = str(info.get("mode") or "")
    for cdir in (quant_cache_root(branch) / fp for branch in BRANCHES):
        try:
            manifest = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
            index = json.loads((cdir / "weights_index.json").read_text(encoding="utf-8"))
            dense = (json.loads((cdir / "nonquant_meta.json").read_text(encoding="utf-8"))
                     if (cdir / "nonquant_meta.json").is_file() else {})
            widx = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not all(isinstance(doc, dict) for doc in (manifest, index, dense, widx)):
            continue                                    # a record of another shape is not this cache's
        if manifest.get("mode") != mode or not index or not all((cdir / f).is_file() for f in index.values()):
            continue
        if dense and not (cdir / "nonquant.npz").is_file():
            continue
        if uncovered_declared(widx, index, dense):
            continue
        return True
    return False


def uncovered_declared(weights_index: Dict[str, Any], quant_index: Dict[str, Any], dense: Dict[str, Any]) -> List[str]:
    """The tensors a component's weights index declares that neither the NBXQ1 cache's quantized index nor its dense
    (`nonquant_meta.json`) table holds, sorted: what dropping the component's shards would lose for good. Read before
    the drop unlinks a shard and when a dropped component is opened."""
    declared = weights_index.get("tensors")
    if not isinstance(declared, dict):
        from neurobrix.core.config.container_contract import ContractRefusal
        raise ContractRefusal("ZERO FALLBACK: weights_index.json is missing required 'tensors' mapping (outdated container - re-download with neurobrix remove && neurobrix import)")
    return sorted(set(declared) - set(quant_index) - set(dense))


def missing_files(cache_path: Path, manifest: Dict[str, Any]) -> List[str]:
    """Every file this container's records name that its directory does not hold, as relative POSIX paths."""
    root = Path(cache_path)
    missing: List[str] = []
    for name in (manifest.get("components") or {}):
        comp = root / "components" / name
        if not (comp / "graph.json").is_file():
            missing.append(f"components/{name}/graph.json")
        index = comp / "weights_index.json"
        if index.is_file() and not _has_valid_dropped_quant_cache(root, name, index):
            try:
                shards = _shards(index)
            except (OSError, ValueError):
                missing.append(f"components/{name}/weights_index.json")
            else:
                missing += [f"components/{name}/weights/{s}" for s in shards
                            if s and not (comp / "weights" / s).is_file()]
    for module in (manifest.get("modules") or {}).values():
        config = (module or {}).get("config") if isinstance(module, dict) else None
        if config and not (root / config).is_file():
            missing.append(config)
    return missing


def _reinstall_advice(cache_path: Path, manifest: Dict[str, Any]) -> str:
    """The command that installs the model again, from the one name a recorded entry answers to or from what the
    manifest states of itself; without either, what the manifest lacks."""
    from neurobrix.nbx.names import recorded_name
    recorded: Optional[str] = recorded_name(Path(cache_path))
    local, hub = recorded or manifest.get("model_name"), recorded or (manifest.get("origin") or {}).get("repository")
    if local and hub:
        return f"Install it again: neurobrix remove {local} && neurobrix import {hub}"
    return "Its manifest does not state the name and the repository (`model_name`, `origin.repository`) to install it from."


def refuse_incomplete(cache_path: Path, manifest: Dict[str, Any]) -> None:
    """Raise IncompleteContainer naming every missing file and the command that installs the model again."""
    missing = missing_files(cache_path, manifest)
    if missing:
        shown = ", ".join(missing[:12]) + (f" and {len(missing) - 12} more" if len(missing) > 12 else "")
        raise IncompleteContainer(
            f"the installed model at {cache_path} is incomplete: {len(missing)} file(s) its own records name are "
            f"missing ({shown}). {_reinstall_advice(cache_path, manifest)}", missing)


def whole_manifest(container) -> Dict[str, Any]:
    """The opened container's manifest, after refusing it when incomplete. A container opened for planning before its
    weights are downloaded (`has_preloaded_plan_metadata`) holds no shards by design and is not judged here."""
    manifest = container.get_manifest() or {}
    if not container.has_preloaded_plan_metadata:
        refuse_incomplete(container.cache_path, manifest)
    return manifest
