"""Adding the Maxwell (5.x), Pascal (6.x) and Blackwell consumer (12.x) classes, and naming cc 8.6 `ampere`, changes
NOTHING for a class that runs today (the project lead, 2026-11-24): for every existing vendor file (nvidia volta, turing,
ampere, ada, hopper, blackwell; every amd, intel and apple file), every shipped hardware profile (the four 8.6 ones,
a10-24g, rtx3060-12g, rtx3080-10g and rtx3090-24g, included: they name ampere, as on main), and every NVIDIA
capability that resolved before, what the engine builds is byte-identical to main's (engine 9787ac25, library 50597afc):
- the merged vendor profile (the engine's half and the library's, `get_vendor_config`), its file by capability
  (`vendor_profile_for_device`) and its Triton arena factor with its source (`declared_memory_fact`);
- the device each twin's detector makes of one nvidia-smi line;
- the devices of each shipped hardware profile as the engine's loader reads them.
cc 8.6 is the one capability that did not run when auto-detected: main's detector named it `ampere_consumer`, which had
no engine file ("No hardware profile"). Its detected device is fingerprinted with the architecture read as `ampere`
(`AMPERE_86`): on main that is the name substituted, here the detector's own output, so the name is the only change.
The figures below are the SHA-256 of each one's canonical JSON, computed on main by `fingerprints()` itself. What it
catches: any edit that moves a value an existing class reads - red. No card.
2026-12-14: the key `precision.compiled_inductor_fusions` (the fused ops a device runs compiled, owed
by every accelerator file: core/config/profile_contract.py) was added to every vendor file; the 19 entries of the
classes that passed on main (af19a05a1) are re-derived here, each recomputed with that key dropped and found equal to
main's stored figure: no other profile value moved. The entries red on main before are left as main has them.
2026-12-15: those 28 entries are re-derived. Each was computed on engine 841f09e6b with nbxtensor 6c6135b84 (all
138 cases green there) and again on main 1e28edacc with nbxtensor 65b0ed472; the canonical objects differ by these
named keys only, every other value equal:
- `gemv_rows.max_rows` (5) added to the library's volta device file (nbxtensor 913e626, mm at 2 to 4 rows in one
  GEMV-rows launch): vendor nvidia/volta, active 7.0;
- `fp32_dot.tf32_default` (true) added to the library's device files of the TF32 classes (nbxtensor 8afe81b, the
  strict fp32 dot follows the device's TF32 fact; 6a51af6 for AMD CDNA3): vendor nvidia/ampere, ada, hopper,
  blackwell, amd/cdna3, active 8.0 and 9.0;
- `memory.state_page_granule_bytes` (256) removed from the Apple vendor files (engine 52e635d42, an
  unmeasured figure): the 19 Apple chip files other than apple_m4_pro and apple_silicon;
- `precision.compiled_inductor_fusions` ([]) added to every vendor file (the 2026-12-14 key above): the 25
  vendor entries of this list.
2026-12-15 (pin nbxtensor 2bd2a55): the key `memory.last_level_cache_bytes` was added to every library device file
(nbxtensor 4112820, library PR 166: the autotune bench flushes the caches through one scratch per device, sized from
the device's last-level cache). The 48 entries it touched are re-derived here: the 44 vendor entries (every nvidia,
amd, intel and apple class) and the 4 active ones (7.0, 8.0, 9.0, apple-m4-pro), each recomputed on 2bd2a55 with that
key dropped and found equal to the stored figure: no other value moved. The value by class, in MiB: nvidia volta and
turing 6, ampere 40, hopper 50, ada 96, blackwell 126; amd cdna and cdna2 8, rdna4 64, rdna3 96, cdna3 and cdna4 256;
intel mtl 4, arl_h and arl_s 8, dg2, lnl, ptl_h, ptl_u and wcl 16, bmg 24, xe_lp 36, pvc 408; apple base chips (m1 to
m6) 8, pro 24, max 48, ultra and apple_silicon 96.
A hardware profile states no preferred dtype any more (a component computes in its creator's): the 18 `detected`
entries, which hashed that word beside the device, are re-derived on main 5d3ebce55 over the device alone; the entries
main held were first recomputed there and found equal, so no detected device moved.
`precision.supports_tf32` of nvidia volta went from true to false (Volta has no TF32): its vendor entry is re-derived,
and with that one key put back it is equal to the figure main held, so no other value moved.
2026-12-22 (pin nbxtensor 68fc9c1): the OPEN row of every dimension ladder of a library device file (`up_to: null`) is
a quarter-octave (`per_octave: 4`) instead of a fixed step for ever (library PR 192). The 45 entries it touched (41
vendor, 4 active) are re-derived: the profiles of the former pin aa797ad, with those open rows alone rewritten, give
exactly these figures, and unrewritten the figures stored before.
2026-12-23: `memory.unified_expert_store_room_fraction` (0.5) is a policy of every backend (config/vendors/policies.yml)
where it was the Metal policy alone. Dropped on the classes that are not Apple's, each figure is the one stored: no
other value moved.
2026-12-23 (pin nbxtensor 5d9f866): 48 entries (44 vendor, 4 active) are re-derived. Their objects were compared key by
key with main's under its own pin 6fe1f56, whose every figure was the one stored; they differ by these keys only:
`autotune.timed_interval` added to every library device file; the ladders `autotune.buckets` `gemm_rows`,
`softmax_rows`, `layer_norm_rows`, `rms_norm_rows`, `reduce_rows` and `splits` added on nvidia/volta and apple/apple_m4_pro;
`precision.stores_fp64.triton` true on the 13 classes whose chip has float64 (every nvidia and amd class, intel/pvc).
2026-12-24 (pin nbxtensor 711a48e): the width ladder of a one-row convolution, `autotune.buckets.W` of nvidia/volta, is
exact to 4, a quarter-octave to 256, an eighth to 8 192 and a quarter-octave above. Its two entries (vendor nvidia/volta,
active 7.0) are re-derived: with the former ladder put back under the new pin each is the figure stored before, so no
other value moved.
2026-12-25 (pin nbxtensor e356fcf): `autotune.buckets.conv_out_width` of nvidia/volta, the ladder of the output width of a
2-D convolution, is added. Its two entries (vendor nvidia/volta, active 7.0) are re-derived: with that one key dropped
under the new pin each is the figure stored before, so no other value moved.
2026-12-26 (pin nbxtensor 42d137b): the ladders of a batched matrix product, `autotune.buckets.batched_columns` and
`batched_depth`, are new on nvidia/volta and apple/apple_m4_pro, and `conv_out_width` on apple/apple_m4_pro. Their four
entries (vendor nvidia/volta, apple/apple_m4_pro, active 7.0 and apple-m4-pro) are re-derived: with those keys dropped
under the new pin each is the figure stored before, so no other value moved.
2026-12-27 (pin nbxtensor 95f9ed7): `autotune.buckets.conv_patches` of nvidia/volta, the ladder of the patches a
convolution embeds, is added. Its two entries (vendor nvidia/volta, active 7.0) are re-derived: with that one key
dropped under the new pin each is the figure stored before, so no other value moved.
2026-12-27 (pin nbxtensor 7edf3c0): the ladders `autotune.buckets.one_deep_columns`, `attention_rows` and `attention_keys` of
nvidia/volta are added. The same two entries are re-derived: with those three keys dropped under the new pin each is
the figure stored before, so no other value moved.2026-12-31 (pin nbxtensor 49b891e8): 48 vendor/active entries re-derived for nbxtensor 49b891e8 (attention_weights
#4120 and apple_m4_pro ladders #4251); all other profile values unchanged.
"""
import hashlib
import json
import subprocess

import pytest
import yaml

from neurobrix.core.config.loader import CONFIG_ROOT

VENDORS = ("nvidia", "amd", "intel", "apple")
NEW_CLASSES = {"maxwell", "pascal", "blackwell_consumer"}
# (nvidia-smi name, MiB, capability) of a card of each capability that resolved before, and the RTX 3090's 8.6
NVIDIA_CARDS = [("Tesla V100-SXM2-16GB", 16384, "7.0"), ("Tesla T4", 15360, "7.5"), ("NVIDIA A100-SXM4-80GB", 81920, "8.0"),
                ("NVIDIA GeForce RTX 3090", 24576, "8.6"),
                ("Jetson AGX Orin", 32768, "8.7"), ("NVIDIA L40S", 46068, "8.9"), ("NVIDIA H100 80GB HBM3", 81559, "9.0"),
                ("NVIDIA B200", 183359, "10.0"), ("NVIDIA B300", 270000, "10.3")]
AMPERE_86 = "8.6"


def _sha(obj) -> str:
    """The SHA-256 of an object's canonical JSON (keys sorted, non-JSON values by their str)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


#: Named, justified diff since main (GitHub issue #6): nbxtensor now declares autotune.buckets on ada/turing/blackwell.
_ADDED_AUTOTUNE_BUCKETS_VENDORS = frozenset({("nvidia", "ada"), ("nvidia", "turing"), ("nvidia", "blackwell")})

#: Named, justified diffs of the hardware facts read at first launch (pytorch/prism/hardware_facts with torch,
#: triton/prism/hardware_facts through the library; each class is fingerprinted on both branches and both must agree):
#: - keys read by nothing, deleted from every file (a provenance text became a comment);
_DEAD_KEYS = ("sdpa_smem_safety", "gpu_family", "memory.compiled_conv3d_workspace_source",
              # the compiled runtime base keyed to library 0.1.11 (volta, apple_m4_pro): a compiled figure is read under
              # its torch release only, so no reader matched it
              "measured.runtime_base_mb.compiled")
#: - a key added to every class with the value that keeps what each one did: the streamed pieces a device holds at once
#:   (`memory.layer_stream_prefetch_depth`, 1 everywhere: one piece at a time, as every streamed run loaded before).
_ADDED_KEYS = ("memory.layer_stream_prefetch_depth",)
#: - the share of unified memory an expert store may take: the policy of every backend, the Metal one before.
_ROOM_SHARE = "memory.unified_expert_store_room_fraction"
#: - the keys a class now resolves from a policy (config/vendors/policies.yml) or no longer states, by class: the
#:   Volta queue figures copied into every AMD and Intel file are deleted (the policy holds them, as a fraction of the
#:   device's memory), the release rule comes from the policy there; cuDNN's conv3d workspace (none) is the CUDA policy
#:   on the NVIDIA classes that stated none; the MPS low watermark and the release rule are the Apple policies on the chips that stated neither;
#:   the page granule is the documented ROCm line on AMD (policies.yml for hip, below the HSA read on the Triton branch).
_COPIED_DRAIN = ("memory.deferred_drain_cliff_bytes", "memory.deferred_drain_floor_bytes",
                 "memory.deferred_drain_pressure_reserve_bytes", "memory.deferred_drain_freecheck_interval")
_RESOLVED_ANEW = {
    "amd": _COPIED_DRAIN + ("memory.async_release", "memory.state_page_granule_bytes"),   # the documented ROCm 128 B
    "intel": _COPIED_DRAIN + ("memory.async_release", "memory.state_page_granule_bytes"),   # the documented 64 B
    "nvidia": ("memory.compiled_conv3d_workspace_input_fraction", "memory.compiled_conv3d_workspace_floor_bytes"),
    "apple": ("memory.compiled_allocator_low_watermark_ratio", "memory.async_release"),
}
#: The classes whose resolved config must stay byte-identical with no diff named but the dead keys: the families
#: measured on a real card (V100, M4 Pro) and the two NVIDIA data-centre classes the fingerprint has always held.
_UNCHANGED = {("nvidia", "volta"), ("nvidia", "ampere"), ("nvidia", "hopper"), ("apple", "apple_m4_pro"),
              ("apple", "apple_silicon")}
#: - BY DESIGN: Ampere and Hopper stated the four Volta queue figures byte for byte (cliff 2 GB, floor
#:   256 MiB, reserve 6 GiB, interval 8; commit b9e6ff8c0), never measured on those cards: deleted. The cliff and the
#:   reserve now resolve from the policies (a fraction of the card's memory), the floor and the interval are owed by a
#:   measure; their fingerprints are main's less those four keys. Volta keeps its own.
_VOLTA_COPIES_DELETED = {("nvidia", "ampere"): _COPIED_DRAIN, ("nvidia", "hopper"): _COPIED_DRAIN}
_VOLTA_COPIES_DELETED_ARCH = {"8.0": _COPIED_DRAIN, "9.0": _COPIED_DRAIN}
#: - the measured figures each engine keeps under its own name ({compiled: x, triton: x}, the same figure both engines
#:   held before): unwrapped to main's single figure when both engines state it alike, so any moved value stays red.
def _one_figure_per_engine(cfg):
    from neurobrix.core.config import engine_facts as E
    for block, keys in (("measured", E.DEVICE_KEYED), ("host_measured", E.HOST_KEYED)):
        facts = cfg.get(block)
        for key in keys if isinstance(facts, dict) else ():
            value = facts.get(key)
            if isinstance(value, dict) and set(value) == set(E.ENGINES) and value["compiled"] == value["triton"]:
                facts[key] = value["triton"]


def _drop(cfg, dotted):
    *parents, leaf = dotted.split(".")
    node = cfg
    for part in parents:
        node = node.get(part) if isinstance(node, dict) else None
    if isinstance(node, dict):
        node.pop(leaf, None)


def _vendor_resolution_on(branch, vendor, arch):
    """One vendor class on one branch: (its profile as that branch's twin resolves it on a card of the class, the facts a
    first launch reads declared; its file by capability; its arena factor)."""
    import copy
    import importlib
    from neurobrix import branch_door
    from neurobrix.core.config.loader import declared_memory_fact, get_vendor_config, vendor_profile_for_device
    twin = importlib.import_module(f"neurobrix.{branch}.prism.hardware_facts")
    before, branch_door._CHOSEN[0] = branch_door._CHOSEN[0], branch
    try:
        cfg0 = get_vendor_config(vendor, arch)
        cc = str(cfg0.get("compute_capability", ""))
        # the page granule a CUDA card's first launch gives the Triton branch: the library's documented constant (its
        # backend table, the profile's `facts_documented:`); torch reads none (the PyTorch branch takes the same
        # documented figure from policies.yml)
        device = {"brand": vendor, "architecture": arch, "compute_capability": cc, "facts": {}}
        if branch == "triton" and vendor == "nvidia":
            from nbxtensor.backend import backend_constants
            device["facts_documented"] = dict(backend_constants.DOCUMENTED["cuda"])
        twin.declare([device], vendor_profile_for_device)
        try:
            cfg = copy.deepcopy(get_vendor_config(vendor, arch))
        finally:
            twin.forget()
        by_capability, arena = vendor_profile_for_device(vendor, arch, cc), declared_memory_fact("triton_arena_activation_factor", vendor, arch, cc)
    finally:
        branch_door._CHOSEN[0] = before
    return cfg, by_capability, arena


def _vendor_fingerprint(vendor, arch):
    """The fingerprint of one vendor class: the device whole (the engine's half and the library's) as the Triton side
    resolves it. The PyTorch side reads the engine's half alone (red line 34), held to this one by
    `test_the_pytorch_side_resolves_each_class_as_the_triton_side_less_the_library_half`."""
    cfg, by_capability, arena = _vendor_resolution_on("triton", vendor, arch)
    if (vendor, arch) in _ADDED_AUTOTUNE_BUCKETS_VENDORS and isinstance(cfg.get("autotune"), dict):
        cfg["autotune"].pop("buckets", None)
    for key in _DEAD_KEYS + _ADDED_KEYS + (() if (vendor, arch) in _UNCHANGED else _RESOLVED_ANEW.get(vendor, ())):
        _drop(cfg, key)
    for key in _VOLTA_COPIES_DELETED.get((vendor, arch), ()):
        _drop(cfg, key)
    if vendor != "apple":
        _drop(cfg, _ROOM_SHARE)
    _one_figure_per_engine(cfg)
    return _sha({"config": cfg, "by_capability": by_capability, "arena": arena})


#: The library's own pick of the device in force (nbxtensor ops/_configs._ACTIVE_PROFILE, the profile its kernels read),
#: by arch string, for the classes measured or always held. Named diff: the dead keys, and the page granule (read by no
#: library code: the engine's paged cache reads it, resolved with the read fact, core/state/price.paged_cache_params).
ACTIVE_ARCHES = ("7.0", "8.0", "9.0", "apple-m4-pro")


def _active_fingerprint(arch):
    import copy
    import neurobrix.core.config.loader  # noqa: F401 - the application's vendor directory, given to the library
    from nbxtensor import device as _nbx_device
    cfg = copy.deepcopy(_nbx_device.device_files().for_arch(arch))
    for key in _DEAD_KEYS + _ADDED_KEYS + ("memory.state_page_granule_bytes",) + _VOLTA_COPIES_DELETED_ARCH.get(arch, ()):
        _drop(cfg, key)
    _one_figure_per_engine(cfg)
    return _sha(cfg)


def _detected_fingerprint(twin, name, memory_mb, cc):
    """The fingerprint of the device one twin's detector makes of one nvidia-smi line."""
    import importlib
    detector = importlib.import_module(f"neurobrix.{twin}.prism.autodetect")
    line = f"0, {name}, {memory_mb}, {cc}, 00000000:01:00.0\n"
    real_run, real_pcie = detector.subprocess.run, detector._detect_pcie_version_sysfs
    detector.subprocess.run = lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=line, stderr="")
    detector._detect_pcie_version_sysfs = lambda bus: "4.0"
    try:
        (device,) = detector._parse_nvidia_smi()
    finally:
        detector.subprocess.run, detector._detect_pcie_version_sysfs = real_run, real_pcie
    if cc == AMPERE_86:
        device = dict(device, architecture="ampere")
    return _sha({"device": device})


def _shipped_fingerprint(hardware_id):
    """The fingerprint of a shipped hardware profile's devices as the engine's loader reads them."""
    import copy
    from neurobrix.pytorch.prism.loader import load_profile
    devices = [copy.deepcopy(vars(d)) for d in load_profile(hardware_id).devices]
    for device in devices:
        for key in _DEAD_KEYS:
            _drop(device, key)
    return _sha(devices)


def existing_classes():
    """(vendor, arch) of every vendor file of main's classes: today's files less the new classes."""
    return [(v, p.stem) for v in VENDORS for p in sorted((CONFIG_ROOT / "vendors" / v).glob("*.yml"))
            if p.stem not in NEW_CLASSES]


def shipped_profiles():
    """The id of every shipped hardware profile (config/hardware/*.yml)."""
    return [p.stem for p in sorted((CONFIG_ROOT / "hardware").glob("*.yml"))]


def fingerprints() -> dict:
    """Every fingerprint by its name: the vendor classes, the detected cards of both twins, the shipped profiles."""
    out = {f"vendor {v}/{a}": _vendor_fingerprint(v, a) for v, a in existing_classes()}
    out.update({f"detected {t} {cc}": _detected_fingerprint(t, n, m, cc)
                for t in ("pytorch", "triton") for n, m, cc in NVIDIA_CARDS})
    out.update({f"shipped {h}": _shipped_fingerprint(h) for h in shipped_profiles()})
    out.update({f"active {a}": _active_fingerprint(a) for a in ACTIVE_ARCHES})
    return out


#: main's fingerprints, written by running `fingerprints()` on main (beside this file)
MAIN_FILE = __import__("pathlib").Path(__file__).with_name("every_class_that_runs_today.main.yml")
MAIN = yaml.safe_load(MAIN_FILE.read_text()) if MAIN_FILE.exists() else {}


@pytest.fixture(autouse=True)
def _restore_hardware_file():
    from nbxtensor import tuning
    with tuning.bind_hardware_file(tuning.hardware_file(), exact=False):
        yield


@pytest.mark.parametrize("what", sorted(MAIN))
def test_the_class_builds_what_it_built_on_main(what):
    """One class builds the fingerprint main built for it."""
    assert fingerprints_cached().get(what) == MAIN[what], f"{what} differs from main"


def test_every_class_of_main_is_checked():
    """The classes fingerprinted here are exactly main's: none added, none lost."""
    assert MAIN, f"no fingerprint of main: {MAIN_FILE}"
    assert set(fingerprints_cached()) == set(MAIN), sorted(set(fingerprints_cached()) ^ set(MAIN))


def test_an_auto_detected_86_card_now_names_the_file_its_shipped_profiles_name():
    """cc 8.6 auto-detected names `ampere` in both twins, the architecture the shipped 8.6 hardware files carry."""
    for twin in ("pytorch", "triton"):
        detector = __import__(f"neurobrix.{twin}.prism.autodetect", fromlist=["_nvidia_cc_to_arch"])
        assert detector._nvidia_cc_to_arch(AMPERE_86) == "ampere", twin
    for hw in ("a10-24g", "rtx3060-12g", "rtx3080-10g", "rtx3090-24g"):
        devices = yaml.safe_load((CONFIG_ROOT / "hardware" / f"{hw}.yml").read_text())["devices"]
        assert {d["architecture"] for d in devices} == {"ampere"}, hw


_CACHE = {}


def fingerprints_cached() -> dict:
    """`fingerprints()` computed once per process."""
    if not _CACHE:
        _CACHE.update(fingerprints())
    return _CACHE


#: the keys the PyTorch side took from the library's half, answered there by policy (config/vendors/policies.yml)
_POLICY_ANSWERED = ("precision.kernels_carry_fp64.compiled", "precision.attention_operands",
                    "memory.sdpa_math_min_chunk_rows")


def _minus(cfg, half):
    """`cfg` with every key `half` states left out (a section emptied by it, too)."""
    for key, value in half.items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            _minus(cfg[key], value)
            if not cfg[key]:
                cfg.pop(key)
        else:
            cfg.pop(key, None)
    return cfg


@pytest.mark.parametrize("vendor,arch", existing_classes(), ids=lambda x: str(x))
def test_the_pytorch_side_resolves_each_class_as_the_triton_side_less_the_library_half(vendor, arch):
    """The PyTorch side's resolution of a class is the Triton side's with every key of the library's half left out
    (nbxtensor/backend/devices; red line 34), but the keys it answers by policy, which its readers still read; its
    file by capability and its arena factor are the Triton side's wherever the class names its own file."""
    from nbxtensor.backend import device_files
    torch_cfg, torch_file, torch_arena = _vendor_resolution_on("pytorch", vendor, arch)
    triton_cfg, triton_file, triton_arena = _vendor_resolution_on("triton", vendor, arch)
    for cfg in (torch_cfg, triton_cfg):
        _minus(cfg, device_files.read(vendor, arch))
        for key in _POLICY_ANSWERED:
            _drop(cfg, key)
    assert torch_cfg == triton_cfg
    assert torch_arena == triton_arena
    # intel/wcl's half of the library declares ptl_u's capability, which names ptl_u.yml on the Triton side; the
    # PyTorch side, which reads no capability, names the class's own file
    assert torch_file == (triton_file if triton_file == arch else arch)
