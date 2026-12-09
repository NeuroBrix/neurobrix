# core/config/loader.py
"""
NeuroBrix Configuration Loader.

ZERO HARDCODE: Loads family/vendor configs as source of truth.

Usage:
    from neurobrix.core.config.loader import get_family_config, get_vendor_config

    image_config = get_family_config("image")
    llm_config = get_family_config("llm")
    nvidia_config = get_vendor_config("nvidia", "volta")
"""

import copy
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from functools import lru_cache
from neurobrix import branch_door


# Config root directory
CONFIG_ROOT = Path(__file__).parent.parent.parent / "config"


@lru_cache(maxsize=16)
def get_family_config(family: str) -> Dict[str, Any]:
    """
    Load family-level configuration.

    ZERO HARDCODE: Family defaults (image, llm, audio, video) from config files.

    Args:
        family: Family name (image, llm, audio, video)

    Returns:
        Dict with family configuration

    Raises:
        FileNotFoundError: If family config not found
    """
    config_path = CONFIG_ROOT / "families" / f"{family}.yml"

    if not config_path.exists():
        raise FileNotFoundError(
            f"ZERO FALLBACK: Family config not found: {config_path}\n"
            f"Available families: {list_families()}"
        )

    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def get_precision_calibration_policy() -> Dict[str, Any]:
    """Load config/precision_calibration.yml (the DtypeEngine fp32-island
    policy: headroom, reference path). ZERO FALLBACK: a missing file raises —
    the engine never guesses how much margin an fp16 store needs."""
    config_path = CONFIG_ROOT / "precision_calibration.yml"
    if not config_path.exists():
        raise FileNotFoundError(
            f"ZERO FALLBACK: precision calibration policy not found: {config_path}"
        )
    with open(config_path, encoding="utf-8") as f:
        policy = yaml.safe_load(f) or {}
    if "headroom_bits" not in policy:
        raise KeyError("ZERO FALLBACK: precision_calibration.yml carries no headroom_bits")
    return policy


class UnsupportedArchitectureError(FileNotFoundError):
    """No hardware profile describes the detected GPU.

    Subclasses FileNotFoundError so existing handlers keep working, while
    letting a caller tell "this GPU has no profile" apart from "a config file
    is missing from the install".
    """


# The arch string of a device's model name: one engine-neutral rule for the vendor files keyed by it (core/device_utils),
# the library's own rule on the Triton side (a drift test in tests/unit/runtime holds them equal).
from neurobrix.core.device_utils import device_arch_string  # noqa: E402


def vendor_config_for_device(vendor: str, architecture: Optional[str], compute_capability: Optional[str],
                             model: Optional[str] = None) -> Dict[str, Any]:
    """The vendor file that describes ONE device, by the rule the kernels resolve their active profile with
    (`nbxtensor/ops/_configs.py`, the shared-memory budget: `arch_smem_budget`): the file whose declared `compute_capability` equals the
    device's, else one whose `compute_capability_matches` prefixes it, else the same major's, dotted, at or below it,
    else the architecture's file. The Apple M4 Pro reports `apple-m4-pro` and its facts live in the CHIP file
    `apple/apple_m4_pro.yml`, not in the family file `apple_silicon.yml` (Apple silicon, 2026-10-25 17:20: the time estimate
    found no measured facts there). A device whose detection reports no capability (autodetect writes "0.0" for every
    non-NVIDIA brand; Apple silicon's generated profile, 17:37) is resolved by the arch string of its MODEL name
    (`device_arch_string`: "Apple M4 Pro" -> "apple-m4-pro"), the string the chip files are keyed by."""
    found = _vendor_file_for_device(vendor, compute_capability, model)
    if found is not None:
        return copy.deepcopy(_vendor_file_in_force(str(found[1])))     # the resolution is shared: never edited
    if not architecture:
        raise UnsupportedArchitectureError(f"no vendor file describes {vendor!r} (compute capability "
                                           f"{compute_capability or '?'}) and the device names no architecture")
    return get_vendor_config(vendor, str(architecture))


def vendor_profile_for_device(vendor: str, architecture: Optional[str], compute_capability: Optional[str],
                              model: Optional[str] = None) -> str:
    """The VENDOR PROFILE of one device: the stem of the file `vendor_config_for_device` resolves, the name its census
    tables and certified settings are kept under (config/census/<vendor>/<profile>, config/autotune/<vendor>/<profile>).
    Not the device's `architecture` field: the M4 Pro's is the family `apple_silicon` while its tables are the chip's,
    `apple_m4_pro`. A V100's coincide (`volta`: its capability 7.0 resolves volta.yml)."""
    found = _vendor_file_for_device(vendor, compute_capability, model)
    if found is None and not architecture:
        raise UnsupportedArchitectureError(f"no vendor file describes {vendor!r} (compute capability "
                                           f"{compute_capability or '?'}) and the device names no architecture")
    return found[0] if found is not None else str(architecture)


def _vendor_file_for_device(vendor: str, compute_capability: Optional[str], model: Optional[str]):
    """(stem, path) of the vendor file describing one device by its capability or model arch string — the exact match
    first (the capability its file declares, else the file the arch string names: `apple_m4_pro.yml` for
    `apple-m4-pro`), else the family's — or None. Matched on the parse alone: naming a device's file resolves no key
    (the prism loaders name the files of a profile's devices before any branch's facts are in force). The PyTorch side
    reads the engine's half alone, which declares no capability (`_parsed_vendor_file`): its device is matched by the
    name of its file, else by its architecture (`vendor_config_for_device`)."""
    wanted = str(compute_capability or "").strip().lower()
    by_model = device_arch_string(model)
    family = None
    if wanted or by_model:
        side = _side()
        for path in sorted((CONFIG_ROOT / "vendors" / vendor).glob("*.yml")):
            try:
                cfg = _parsed_vendor_file(str(path), side)   # parsed once per process and side, never edited
            except Exception:  # noqa: BLE001 — an unreadable vendor file is not this device's
                continue
            declared = str(cfg.get("compute_capability", "")).strip().lower()
            if (declared and (declared == wanted or declared == by_model)) or path.stem.replace("_", "-") == by_model:
                return path.stem, path
            prefixes = [str(m).strip().lower() for m in (cfg.get("compute_capability_matches") or [])]
            major = declared.split(".")[0] == wanted.split(".")[0] and "." in declared and "." in wanted
            if family is None and (any(w.startswith(m) for m in prefixes for w in (wanted, by_model) if w)
                                   or (declared and major and declared <= wanted)):    # 8.6 is 8.0's, not 8.9's
                family = (path.stem, path)
    return family


def declared_arena_factor(vendor: str, architecture: Optional[str], compute_capability: Optional[str],
                          model: Optional[str] = None) -> Tuple[Optional[float], str]:
    """(the Triton arena's activation factor of a device, where it comes from): its vendor file's
    `memory.triton_arena_activation_factor` (the architecture or chip), else its family's (`vendors/family_facts.yml`),
    else (None, why). Never measured at a user's first run (the maintainer 2026-11-07 12:00)."""
    import yaml
    try:
        own = (vendor_config_for_device(vendor, architecture, compute_capability, model=model).get("memory") or {})
        value = own.get("triton_arena_activation_factor")
    except UnsupportedArchitectureError:
        value = None
    if value is not None:
        return float(value), f"vendors/{vendor}/{architecture}"
    fam = ((yaml.safe_load((CONFIG_ROOT / "vendors" / "family_facts.yml").read_text(encoding="utf-8")) or {})
           .get("triton_arena_activation_factor") or {}).get(str(vendor))
    if fam and fam.get("value") is not None:
        return float(fam["value"]), f"the {vendor} family: {fam.get('source')}"
    return None, f"neither the vendor file of {vendor}/{architecture} nor the {vendor} family declares it"


def get_vendor_config(vendor: str, architecture: str, *, side: Optional[str] = None) -> Dict[str, Any]:
    """
    Load vendor/architecture configuration.

    ZERO HARDCODE: Hardware-specific defaults from config files.

    Args:
        vendor: Vendor name (nvidia, amd, apple)
        architecture: Architecture name (volta, ampere, hopper, cdna, cdna2,
            cdna3, apple_silicon)
        side: the side whose half is read ("pytorch" or "triton"), said by a caller that knows its own (each
            autodetect twin); omitted, the side this process runs (`_side`)

    Returns:
        Dict with vendor/architecture configuration

    Raises:
        UnsupportedArchitectureError: when no profile describes this GPU. The
            refusal is deliberate — guessing block sizes and memory limits for
            an unknown architecture produces wrong results rather than an
            error. But it must SAY that, which is what this message is for:
            hardware detection can name architectures no profile covers
            (Blackwell, RDNA, Vega, pre-Volta NVIDIA), and users met a bare
            FileNotFoundError with a path in it before running a single op.
    """
    config_path = CONFIG_ROOT / "vendors" / vendor / f"{architecture}.yml"

    if not config_path.exists():
        available = list_vendors()
        known = ", ".join(f"{v}/{a}" for v, arches in sorted(available.items())
                          for a in sorted(arches)) or "none"
        raise UnsupportedArchitectureError(   # the text a user reads, kept whole beside the vendor files
            (CONFIG_ROOT / "vendors" / "no_profile_for_device.txt").read_text(encoding="utf-8").rstrip("\n")
            .format(vendor=vendor, architecture=architecture, known=known, config_path=config_path))

    # A copy of the file parsed ONCE per process: the vendor files do not change while an engine runs, and this
    # reader sits under per-op paths (kernels/wrappers._arch_param, read by every attention launch). Parsed at every
    # call it cost whisper-large's Triton decode 4.9 s a token instead of 0.13 (2026-10-26).
    return copy.deepcopy(_vendor_file_in_force(str(config_path), side))


def vendor_file(path) -> Dict[str, Any]:
    """The device a vendor file describes as this process's branch reads it: the engine's file at `path`, merged with
    the library's half of the same device (nbxtensor/backend/devices) on the Triton side (`_parsed_vendor_file`),
    resolved — what a reader of `config/vendors/<vendor>/<name>.yml` means (a copy)."""
    return copy.deepcopy(_vendor_file_in_force(str(path)))


@lru_cache(maxsize=128)
def _parsed_vendor_file(path: str, side: str) -> Dict[str, Any]:
    """One vendor file as the branch `side` (`_side`) reads it, parsed once per process and side: the engine's file;
    off the PyTorch side, merged with the library's half of the same device (nbxtensor/backend/devices/<vendor>/<name>.yml,
    API.md section 11: its launch facts, the keys the library reads; a key written in both refused by name). The
    PyTorch side never reaches the library (red line 34): what it reads of the library's half answers there by policy
    (vendors/policies.yml). Never handed out: callers get a copy (`get_vendor_config`) or one leaf value
    (`vendor_param`), so no caller can alter what the next one reads."""
    with open(path, encoding="utf-8") as f:
        engine_half = yaml.safe_load(f) or {}
    if side != "triton":
        return engine_half
    p = Path(path)
    return branch_door.module("prism", "hardware_facts", mode="triton").merge_vendor_file(
        p.parent.name, p.stem, engine_half
    )


#: the hardware-facts twin a prism loader declared the facts of its profile to, in this process (`declare_facts`)
_DECLARED_TO: list = [None]


def declare_facts(twin: Any, profile: Any) -> Any:
    """The prism loader's line: the devices of a hardware profile just parsed declared to its branch's hardware-facts
    module `twin` (`twin.declare`, each device's vendor file named by `vendor_profile_for_device`), and the profile
    handed back. That twin resolves the vendor files of a process that chose no branch (`_facts_twin`)."""
    _DECLARED_TO[0] = twin
    twin.declare(((profile or {}).get("devices") or []) if isinstance(profile, dict) else [], vendor_profile_for_device)
    return profile


def _facts_twin():
    """The hardware-facts module of the branch this process runs: `neurobrix.pytorch.prism.hardware_facts` (facts read
    with torch) or `neurobrix.triton.prism.hardware_facts` (facts read by the library). One rule, once per branch (red
    line 8); the PyTorch branch never reaches the library's reader (red line 34). The branch door's chosen side; in a
    process that chose none (a tool, a census), the twin its prism loader declared the facts to — the door's default
    would guess a side, and import it, on the profile path of the other (`declare_facts`)."""
    from neurobrix import branch_door
    if branch_door.chosen() is None and _DECLARED_TO[0] is not None:
        return _DECLARED_TO[0]
    return branch_door.module("prism", "hardware_facts")


def _side() -> str:
    """The side whose half of a vendor file this process reads: the branch door's choice, else in a process that chose
    none, the side of the prism loader that declared its profile (`declare_facts`). "pytorch" reads the engine's half
    alone (red line 34), "triton" the device whole. Neither said: refused by name — a process never reads a vendor
    file on a side it did not choose (a Triton tool chooses `branch_door.choose("triton")` first)."""
    from neurobrix import branch_door
    if branch_door.chosen() is not None:
        return branch_door.chosen()
    declared = getattr(_DECLARED_TO[0], "__name__", "")
    for side in ("pytorch", "triton"):
        if declared.startswith(f"neurobrix.{side}."):
            return side
    raise RuntimeError("NO BRANCH CHOSEN: a vendor file is read by the side this process runs (the PyTorch side reads "
                       "the engine's half, the Triton side the library's half with it), and this process chose none: "
                       "its command or tool calls neurobrix.branch_door.choose(mode) first")


@lru_cache(maxsize=256)
def _resolved_vendor_file(path: str, twin: str, side: str, facts_token: int) -> Dict[str, Any]:
    """One vendor file as the engine reads it: stated (`_parsed_vendor_file`, the side's) > read from this machine >
    measured once > launch > documented (Triton) > policy (the branch's `hardware_facts.resolve`, module `twin`: the
    library's `device_files.merged` on the Triton branch, torch's twin of it on the PyTorch branch), once per file,
    branch and set of facts in force.
    Never handed out, like the parse."""
    from neurobrix import branch_door
    from neurobrix.core.config.profile_contract import PLATFORM_OF_VENDOR
    p = Path(path)
    facts_mod = branch_door.module("prism", "hardware_facts", mode="triton" if side == "triton" else "compiled")
    return facts_mod.resolve(p.parent.name, p.stem, _parsed_vendor_file(path, side),
                             PLATFORM_OF_VENDOR.get(p.parent.name))


def _vendor_file_in_force(path: str, side: Optional[str] = None) -> Dict[str, Any]:
    if side is None:                     # refused first when no side is known: the door's default is never taken
        side, twin = _side(), _facts_twin()
    else:                                # a caller that knows its side reads it with that side's facts twin
        from neurobrix import branch_door
        twin = branch_door.module("prism", "hardware_facts", mode="triton" if side == "triton" else "compiled")
    return _resolved_vendor_file(path, twin.__name__, side, twin.token())


_ABSENT = object()


def vendor_param(vendor: str, architecture: str, section: str, key: str, default):
    """One `<section>.<key>` value of a vendor file, without copying the file — the per-op readers' entry
    (kernels/wrappers._arch_param). `default` when the section or the key is absent; a mapping or list value comes
    back as a copy. Raises like `get_vendor_config` when no file describes the architecture."""
    path = CONFIG_ROOT / "vendors" / vendor / f"{architecture}.yml"
    if not path.exists():
        get_vendor_config(vendor, architecture)          # the refusal that names the missing profile
    value = (_vendor_file_in_force(str(path)).get(section) or {}).get(key, _ABSENT)
    if value is _ABSENT:
        return default
    return copy.deepcopy(value) if isinstance(value, (dict, list)) else value


def list_families() -> list:
    """List available family configurations."""
    families_dir = CONFIG_ROOT / "families"
    if not families_dir.exists():
        return []
    return [p.stem for p in families_dir.glob("*.yml")]


def list_vendors() -> Dict[str, list]:
    """List available vendor/architecture configurations."""
    vendors_dir = CONFIG_ROOT / "vendors"
    if not vendors_dir.exists():
        return {}

    result = {}
    for vendor_dir in vendors_dir.iterdir():
        if vendor_dir.is_dir():
            result[vendor_dir.name] = [p.stem for p in vendor_dir.glob("*.yml")]
    return result


def get_rope_base(family: str = "llm", model_config: Optional[Dict] = None) -> float:
    """
    Get RoPE base value.

    Priority:
    1. Model-specific config (runtime/defaults.json or component config)
    2. Family config (config/families/llm.yml)
    3. Universal default (10000.0)

    Args:
        family: Family name for default lookup
        model_config: Optional model-specific config dict

    Returns:
        RoPE base value (e.g., 10000.0)
    """
    # 1. Check model-specific config
    if model_config:
        rope_theta = model_config.get("rope_theta")
        if rope_theta is not None:
            return float(rope_theta)

    # 2. Check family config
    try:
        family_cfg = get_family_config(family)
        arch = family_cfg.get("architecture", {})
        rope = arch.get("rope", {})
        base = rope.get("base")
        if base is not None:
            return float(base)
    except FileNotFoundError:
        pass

    # 3. Universal default
    return 10000.0


def get_default(family: str, key: str) -> Any:
    """
    Get a default value from family config.

    Args:
        family: Family name (image, llm, etc.)
        key: Config key (e.g., "temperature", "num_inference_steps")

    Returns:
        Default value, or None if not found
    """
    try:
        family_cfg = get_family_config(family)

        defaults = family_cfg.get("defaults", {})
        return defaults.get(key)

    except FileNotFoundError:
        return None


# ============================================================================
# Family Config Helpers (consolidated from core/runtime/family_config.py)
# ============================================================================


def get_output_processing(family: str) -> Dict[str, Any]:
    """
    Get output processing config for a family.

    Returns dict with keys like:
    - layout: "CHW", "HWC", "TCHW", "sequence"
    - channel_axis: int
    - batch_axis: int
    - valid_channels: List[int]
    - bit_depth: int
    - output_range: List[float]
    """
    try:
        config = get_family_config(family)
        return config.get("output_processing", {})
    except FileNotFoundError:
        return {}


def get_family_defaults(family: str) -> Dict[str, Any]:
    """
    Get default values for a family.

    Returns dict with keys like:
    - num_inference_steps: int
    - guidance_scale: float
    - height: int
    - width: int
    - negative_prompt: str
    """
    try:
        config = get_family_config(family)
        return config.get("defaults", {})
    except FileNotFoundError:
        return {}


def cascade_default(
    cli_value: Optional[Any],
    defaults: Dict[str, Any],
    defaults_key: str,
    family: str,
    family_key: Optional[str] = None
) -> Any:
    """
    Cascade through value sources silently.

    Resolution order:
    1. CLI value (if not None)
    2. runtime/defaults.json value (if key exists)
    3. Family config value (if key exists)
    4. CRASH (ZERO FALLBACK)

    Args:
        cli_value: Value from command line (may be None)
        defaults: Dict from runtime/defaults.json
        defaults_key: Key to look up in defaults
        family: Family name for family config
        family_key: Key in family config (defaults to defaults_key)

    Returns:
        First non-None value from cascade

    Raises:
        RuntimeError: If all sources are empty
    """
    if family_key is None:
        family_key = defaults_key

    # 1. CLI value
    if cli_value is not None:
        return cli_value

    # 2. runtime/defaults.json
    if defaults_key in defaults and defaults[defaults_key] is not None:
        return defaults[defaults_key]

    # 3. Family config
    family_defaults = get_family_defaults(family)
    if family_key in family_defaults and family_defaults[family_key] is not None:
        return family_defaults[family_key]

    # 4. CRASH
    raise RuntimeError(
        f"ZERO FALLBACK: No value for '{defaults_key}' found.\n"
        f"Checked: CLI arg, runtime/defaults.json, config/families/{family}.yml\n"
        f"Provide value via --{defaults_key.replace('_', '-')} or update configs."
    )


# ============================================================================
# Vendor Config Helpers (consolidated from core/runtime/vendor_config.py)
# ============================================================================


def get_device_prefix(vendor: str, architecture: str) -> str:
    """
    Get device prefix for vendor/architecture.

    Maps:
    - nvidia (any) → "cuda"
    - amd (any) → "cuda" (via HIP/ROCm)

    Returns:
        Device prefix string for torch.device()
    """
    config = get_vendor_config(vendor, architecture)
    return config.get("device_prefix", "cuda")


def get_precision_support(vendor: str, architecture: str) -> Dict[str, bool]:
    """
    Get precision support flags for vendor/architecture.

    Returns:
        Dict with supports_fp16, supports_bf16, supports_tf32, supports_fp8
    """
    config = get_vendor_config(vendor, architecture)
    return config.get("precision", {
        "supports_fp16": True,
        "supports_bf16": False,
        "supports_tf32": False,
        "supports_fp8": False,
    })


def list_available_vendor_configs() -> list:
    """List all available vendor/arch configs."""
    vendors_dir = CONFIG_ROOT / "vendors"
    if not vendors_dir.exists():
        return []

    configs = []
    for vendor_dir in vendors_dir.iterdir():
        if vendor_dir.is_dir():
            for arch_file in vendor_dir.glob("*.yml"):
                configs.append(f"{vendor_dir.name}/{arch_file.stem}")

    return sorted(configs)
