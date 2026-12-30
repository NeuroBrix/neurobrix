"""
neurobrix info/inspect - System information and NBX inspection commands.
"""

import json
import sys
from pathlib import Path

from neurobrix import __version__
from neurobrix.cli.utils import PACKAGE_ROOT, format_size, get_cache_dir, get_store_dir
from neurobrix import branch_door as _branch_door


# The compute branches whose installed version `info` reports, read from the
# package metadata: discovery imports no branch (Studio request 1 - a start-up
# call answers in the time of the OS probes, not of a framework import).
_BRANCH_DISTRIBUTIONS = ("torch", "triton")


def _is_internal_test_profile(name: str) -> bool:
    """Internal fixture profiles kept in config/hardware/ for tests only, not shown to end users."""
    return name == "test_profile" or "-tight" in name


def _raw_devices() -> list:
    """Raw device dicts from autodetect (carrying brand and compute_capability, zero framework import)."""
    detect_devices = _branch_door.names("prism", "autodetect", "detect_devices")[0]
    devices, _brand = detect_devices()
    return list(devices)


def _devices() -> list:
    """The accelerators, from the engine's own detection (`pytorch/prism/autodetect`),
    the one Prism plans from: every vendor its OS probes know, no framework import."""
    return [{"index": d["index"], "name": d["model"], "memory_bytes": int(d["memory_mb"]) << 20,
             "brand": d["brand"], "architecture": d["architecture"],
             "unified_memory": d.get("unified_memory")}       # None: the detector does not state it
            for d in _raw_devices()]


def _branches() -> dict:
    """Installed version of each compute branch, None when not installed."""
    from importlib.metadata import version, PackageNotFoundError
    found = {}
    for dist in _BRANCH_DISTRIBUTIONS:
        try:
            found[dist] = version(dist)
        except PackageNotFoundError:
            found[dist] = None
    return found


def info_record(args) -> dict:
    """What `info` knows, as one record: the engine's version, where things live
    on disk, the installed models, the hardware profiles, the compute stack -
    read from the same sources the human listing reads (Studio request 1:
    machine-readable discovery without loading a model)."""
    from neurobrix.nbx.spec import MAX_SUPPORTED_NBX_CONTAINER_VERSION, MIN_SUPPORTED_NBX_CONTAINER_VERSION
    rec = {"version": __version__, "package": str(PACKAGE_ROOT), "cache": str(get_cache_dir()), "store": str(get_store_dir()),
           "python": sys.version.split()[0], "models": [], "hardware_profiles": [], "gpus": _devices(),
           "branches": _branches(),
           # the container versions this engine loads, from the constants its loader checks (nbx/spec.py)
           "supported_container_versions": {"min": MIN_SUPPORTED_NBX_CONTAINER_VERSION,
                                            "max": MAX_SUPPORTED_NBX_CONTAINER_VERSION}}
    from neurobrix.core.runtime.capabilities import container_specialties, installed_manifest
    from neurobrix.nbx.names import recorded_name
    if get_cache_dir().exists():
        for model_dir in sorted(get_cache_dir().iterdir()):
            if model_dir.is_dir() and (model_dir / "manifest.json").exists():
                try:
                    one_name = recorded_name(model_dir) or model_dir.name
                except RuntimeError:
                    one_name = model_dir.name
                manifest = installed_manifest(model_dir, one_name)
                rec["models"].append({"name": one_name,
                                      "entry": model_dir.name,
                                      "size_bytes": sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file()),
                                      "specialties": container_specialties(manifest, one_name)})
    list_available_profiles = _branch_door.names("prism", "loader", "list_available_profiles")[0]
    rec["hardware_profiles"] = [p for p in list_available_profiles() if not _is_internal_test_profile(p)]
    try:
        from neurobrix.serving.engine import daemon_identity
        rec.update({k: v for k, v in daemon_identity().items() if k != "engine"})
    except Exception as exc:          # the serving module may not import on a minimal install: said, not hidden
        rec["daemon"] = f"unavailable ({exc})"
    return rec


def cmd_info(args):
    """Display system information."""
    from neurobrix.cli.json_out import wants_json, emit
    if wants_json(args):
        emit("info", info_record(args))
        return
    print(f"NeuroBrix v{__version__}")

    show_all = not any([args.models, args.hardware, args.system])

    if args.models or show_all:
        print("\nModels:")
        has_models = False

        if get_cache_dir().exists():
            registry_models = [
                d for d in sorted(get_cache_dir().iterdir())
                if d.is_dir() and (d / "manifest.json").exists()
            ]
            if registry_models:
                has_models = True
                for model_dir in registry_models:
                    total_size = sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file())
                    print(f"  - {model_dir.name} ({format_size(total_size)})")

        if not has_models:
            print("  No models found")

    if args.hardware or show_all:
        print("\nHardware Profiles:")
        list_available_profiles = _branch_door.names("prism", "loader", "list_available_profiles")[0]
        _profiles = [p for p in list_available_profiles() if not _is_internal_test_profile(p)]
        for _name in _profiles:
            print(f"  - {_name}")
        if not _profiles:
            print("  No hardware profiles found")

    if args.system or show_all:
        print("\nSystem:")
        print(f"  Package: {PACKAGE_ROOT}")
        print(f"  Cache: {get_cache_dir()}")
        print(f"  Store: {get_store_dir()}")
        print(f"  Python: {sys.version.split()[0]}")

        for dist, ver in _branches().items():
            print(f"  {dist}: {ver or 'not installed'}")
        devices = _devices()
        print(f"  Accelerators: {len(devices)}")
        for d in devices:
            print(f"    [{d['index']}] {d['name']}: {d['memory_bytes'] / (1024**3):.1f} GB")


def _required_manifest(manifest):
    from neurobrix.core.config.container_contract import ContractRefusal, read_fact
    if not isinstance(manifest, dict) or not manifest:
        raise ContractRefusal("ZERO FALLBACK (red line 23): manifest.json is missing or empty.")
    return (
        manifest,
        read_fact(manifest, "model_name", where="manifest.json", kind=str),
        read_fact(manifest, "nbx_container_version", where="manifest.json", kind=str),
        read_fact(manifest, "family", where="manifest.json", kind=str),
    )


def _inspect_manifest(container, nbx_path: Path, *, installed: bool = False):
    """Manifest of an inspected target: an installed model must be whole (`whole_manifest`),
    while an uninstalled `.nbx` archive file keeps its direct `get_manifest()` read."""
    if installed or nbx_path.is_dir():
        from neurobrix.nbx.completeness import whole_manifest
        raw = whole_manifest(container)
    else:
        raw = container.get_manifest()
    return _required_manifest(raw)


def _emit_inspect_json(nbx_cls, nbx_path: Path, *, installed: bool = False) -> None:
    from neurobrix.cli.json_out import emit
    from neurobrix.core.config.container_contract import read_fact
    from neurobrix.core.config.notices import notices_of
    from neurobrix.core.flow.audio_utils import voice_listing
    from neurobrix.core.state.quant_cache_layout import inspect_quant_disk_cache
    container = nbx_cls.load(str(nbx_path))
    manifest, model_name, container_ver, family = _inspect_manifest(container, nbx_path, installed=installed)
    comps = []
    for comp_name in container.list_components():
        comp = container.get_component(comp_name)
        entry = {"name": comp_name, "category": comp.category, "neural": bool(comp.is_neural)}
        if comp.graph:
            nodes = comp.graph.get("nodes", comp.graph.get("operations", comp.graph.get("ops", [])))
            entry["ops"] = len(nodes)
        if getattr(comp, "weight_paths", None):
            entry["shards"] = len(comp.weight_paths)
        comps.append(entry)
    from neurobrix.core.runtime.capabilities import describe_container_capabilities
    root = container.cache_path or nbx_path
    defaults = _runtime_defaults(root)
    topo = getattr(container, "topology", None)
    caps = describe_container_capabilities(
        root, manifest=manifest, topology=topo if topo else None, defaults=defaults, devices=_raw_devices(),
    )
    emit("inspect", {
        "path": str(nbx_path), "model": model_name,
        "nbx_container_version": container_ver, "family": family,
        "license": read_fact(manifest, "license", where="manifest.json", kind=str), "third_party_notices": notices_of(manifest),
        "components": comps, "quant_disk_cache": inspect_quant_disk_cache(str(root)),
        "voices": voice_listing(root, defaults, topology=topo if topo else None),
        "capabilities": caps,
    })


def _runtime_defaults(root) -> dict:
    """The container's `runtime/defaults.json` (its declared voice among them), {} when it has none."""
    p = Path(root) / "runtime" / "defaults.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def cmd_inspect(args):
    """Inspect a .nbx file."""
    from neurobrix.nbx import NBXContainer

    nbx_path = Path(args.nbx_path)
    installed = False
    if not nbx_path.exists():
        # `inspect <model-name>` is the signature people reach for - it was
        # documented that way and it reads naturally - but only a path was
        # accepted, so a model name answered "File not found: <name>" with no
        # hint that a path was wanted (hub walkthrough, 2026-09-03). Resolve a
        # name against the installed models before giving up.
        try:
            from neurobrix.cli.utils import find_model, resolve_model_arg

            nbx_path = Path(find_model(resolve_model_arg(args.nbx_path)))
            installed = True
        except FileNotFoundError as exc:
            print(f"ERROR: '{args.nbx_path}' is neither a file nor an "
                  f"installed model.")
            print(f"  {exc}")
            sys.exit(1)

    from neurobrix.cli.json_out import wants_json
    if wants_json(args):
        _emit_inspect_json(NBXContainer, nbx_path, installed=installed)
        return

    container = NBXContainer.load(str(nbx_path))
    manifest, model_name, container_ver, family = _inspect_manifest(container, nbx_path, installed=installed)
    print(f"NBX Inspect: {nbx_path.name}")

    print(f"\nFile: {nbx_path}")
    print(f"Model: {model_name}")
    print(f"NBX Container Version: {container_ver}")
    print(f"Family: {family}")
    from neurobrix.core.config.notices import lines_of
    for line in lines_of(manifest, whole=args.licenses):
        print(line)

    components = container.list_components()
    print(f"\nComponents ({len(components)}):")
    for comp_name in components:
        comp = container.get_component(comp_name)
        neural_str = "neural" if comp.is_neural else "config"
        print(f"  - {comp_name}: {comp.category} ({neural_str})")

    if args.topology:
        print("\nTopology (per neural component):")
        for comp_name in components:
            comp = container.get_component(comp_name)
            if comp.graph:
                nodes = comp.graph.get("nodes", comp.graph.get("operations", []))
                print(f"  {comp_name}: {len(nodes)} nodes")
                for node in nodes[:3]:
                    node_id = node.get("id", node.get("op_id", "?"))
                    op_type = node.get("op", node.get("op_type", "?"))
                    print(f"    - {node_id}: {op_type}")

    if args.weights:
        print("\nWeights:")
        for comp_name in components:
            comp = container.get_component(comp_name)
            if comp.weight_paths:
                print(f"  {comp_name}: {len(comp.weight_paths)} shard(s)")
                for wp in comp.weight_paths[:3]:
                    print(f"    - {Path(wp).name}")
