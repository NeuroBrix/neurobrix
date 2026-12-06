"""Answers of `nbxtensor.backend.device_facts.read(index)` (the 1815 contract), one per platform, as a first launch
receives them: `{"facts", "documented", "refused"}`, each `{fact: entry}` (`device`: the profile device entry a first
launch writes from one).

RECORDED on a real card: the V100 (the rack's V100-SXM2-16GB: attribute 97 = 98304, 80 SMs, NVML total
16945512448 B, VMM granularity 2 MiB) and the M4 Pro (the Mac's Metal reads of 2026-12-05: heap align 256 for
1 B..1 MiB, recommendedMaxWorkingSetSize 19069665280, unified). The others are SHAPED like their driver's answer, with
the vendor's documented figures (no such card here): they test the engine's handling of each backend's answer, never
a value of that card."""

from nbxtensor.backend.device_facts import facts_from


class Recorded:
    """A backend's raw driver answers for one device, as recorded: a method per wrapper call the library's reader
    makes (`nbxtensor.backend.device_facts`); the library turns them into facts (`facts_from`), as at a first launch."""

    def __init__(self, **answers):
        self._answers = answers

    def __getattr__(self, name):
        if name.startswith("_") or name not in self._answers:
            raise AttributeError(name)
        value = self._answers[name]
        if isinstance(value, Exception):          # the driver call failed here: that fact's refusal alone

            def refuse():
                raise value
            return refuse
        return lambda: value


def device(entry, answer):
    """The profile device `entry` as a first launch writes it from the library's `answer`: `facts:` (read),
    `facts_documented:` and `facts_refused:` (triton/prism/hardware_facts.ANSWER_BLOCKS)."""
    out = dict(entry, facts=answer["facts"])
    if answer["documented"]:
        out["facts_documented"] = answer["documented"]
    if answer["refused"]:
        out["facts_refused"] = answer["refused"]
    return out


def granule(answer):
    """The page granule an answer gives the Triton branch: the read, else the documented (None: neither)."""
    entry = answer["facts"].get("state_page_granule_bytes") or answer["documented"].get("state_page_granule_bytes")
    return None if entry is None else entry["value"]


# recorded
V100_SXM2_16GB = facts_from("cuda", Recorded(integrated=0, shared_memory_per_block=98304, multiprocessor_count=80,
                                             vmm_granularity=2097152, total_bytes=16945512448))
# shaped (Ada, cc 8.9)
RTX_4090 = facts_from("cuda", Recorded(integrated=0, shared_memory_per_block=101376, multiprocessor_count=128,
                                       vmm_granularity=2097152, total_bytes=25757220864))
# shaped (HIP / ROCm, CDNA3; the HSA agent's cache line)
MI300X = facts_from("hip", Recorded(integrated=0, shared_memory_per_block=65536, multiprocessor_count=304,
                                    cache_line_size=128, total_bytes=206141652992))
# shaped (Level Zero, Battlemage; a driver with the cache-line extension)
ARC_B580 = facts_from("xpu", Recorded(integrated=False, shared_memory_per_block=131072, multiprocessor_count=20,
                                      cache_line_size=64, total_bytes=12868124672))
# recorded (the Mac's Metal reads, 2026-12-05)
M4_PRO = facts_from("metal", Recorded(integrated=True, device_answers={
    "has_unified_memory": True, "max_threadgroup_memory": 32768, "working_set_bytes": 19069665280,
    "heap_aligns": {1: 256, 4096: 256, 1 << 20: 256}}))
# shaped (another Apple chip)
M1 = facts_from("metal", Recorded(integrated=True, device_answers={
    "has_unified_memory": True, "max_threadgroup_memory": 32768, "working_set_bytes": 5726633984,
    "heap_aligns": {1: 256, 4096: 256, 1 << 20: 256}}))

#: (vendor, vendor-file stem, profile device entry without facts, the answer) per platform
DEVICES = {
    "cuda volta": ("nvidia", "volta", {"brand": "nvidia", "architecture": "volta", "compute_capability": "7.0",
                                       "model": "Tesla V100-SXM2-16GB", "memory_mb": 16160}, V100_SXM2_16GB),
    "cuda ada": ("nvidia", "ada", {"brand": "nvidia", "architecture": "ada", "compute_capability": "8.9",
                                   "model": "NVIDIA GeForce RTX 4090", "memory_mb": 24564}, RTX_4090),
    "hip cdna3": ("amd", "cdna3", {"brand": "amd", "architecture": "cdna3", "compute_capability": "gfx942",
                                   "model": "AMD Instinct MI300X", "memory_mb": 196592}, MI300X),
    "level zero bmg": ("intel", "bmg", {"brand": "intel", "architecture": "bmg", "compute_capability": "bmg",
                                        "model": "Intel Arc B580", "memory_mb": 12272}, ARC_B580),
    "metal m4 pro": ("apple", "apple_m4_pro", {"brand": "apple", "architecture": "apple_silicon",
                                               "compute_capability": "0.0", "model": "Apple M4 Pro",
                                               "memory_mb": 18186}, M4_PRO),
    "metal m1": ("apple", "apple_m1", {"brand": "apple", "architecture": "apple_silicon", "compute_capability": "0.0",
                                       "model": "Apple M1", "memory_mb": 5461}, M1),
}
