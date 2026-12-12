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
    """True when shards were intentionally dropped by `--drop-original-weights` with a complete NBXQ1 index."""
    from neurobrix.core.state.quant_cache_layout import cache_key_path, quant_cache_dir, read_dropped_marker
    info = read_dropped_marker(str(cache_path), component)
    if not info:
        return False
    fp = str(info.get("fingerprint") or "").strip()
    if not fp:
        return False
    cdir = quant_cache_dir(fp)
    idx_path = cdir / "component_index.json"
    if not idx_path.is_file():
        return False
    try:
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    mode = str(info.get("mode") or "")
    if not (idx.get("shards_dropped") and idx.get("mode") == mode):
        return False
    q_keys = list(idx.get("quantized_keys") or [])
    n_keys = list(idx.get("native_keys") or [])
    if n_keys and not (cdir / "nonquant.pt").is_file():
        return False
    if any(not cache_key_path(cdir, fp, k, mode).is_file() for k in q_keys):
        return False
    try:
        widx = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    declared = widx.get("weight_map") or widx.get("tensors")
    if isinstance(declared, dict) and not set(declared.keys()).issubset(set(q_keys) | set(n_keys)):
        return False
    return True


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


def _reinstall_command(cache_path: Path, manifest: Dict[str, Any]) -> str:
    from neurobrix.nbx.names import recorded_name
    local = manifest.get("model_name") or Path(cache_path).name
    recorded: Optional[str] = recorded_name(Path(cache_path))        # the one name a recorded entry answers to
    hub = recorded or (manifest.get("origin") or {}).get("repository")
    return f"neurobrix remove {recorded or local} && neurobrix import {hub or '<org>/' + local}"


def refuse_incomplete(cache_path: Path, manifest: Dict[str, Any]) -> None:
    """Raise IncompleteContainer naming every missing file and the command that installs the model again."""
    missing = missing_files(cache_path, manifest)
    if missing:
        shown = ", ".join(missing[:12]) + (f" and {len(missing) - 12} more" if len(missing) > 12 else "")
        raise IncompleteContainer(
            f"the installed model at {cache_path} is incomplete: {len(missing)} file(s) its own records name are "
            f"missing ({shown}). Install it again: {_reinstall_command(cache_path, manifest)}", missing)


def whole_manifest(container) -> Dict[str, Any]:
    """The opened container's manifest, after refusing it when incomplete. A container opened for planning before its
    weights are downloaded (`has_preloaded_plan_metadata`) holds no shards by design and is not judged here."""
    manifest = container.get_manifest() or {}
    if not container.has_preloaded_plan_metadata:
        refuse_incomplete(container.cache_path, manifest)
    return manifest
