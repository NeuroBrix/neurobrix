"""The sound and speech libraries of the creators (container contract `sound_loading`, `text_front_end`) are dependencies on EXACTLY the
platforms their wheels are published for: a marker too wide makes the whole install of neurobrix fail or build from
source, one too narrow leaves a sound at another rate refused where it could be read. The wheels are recorded as
published on PyPI: raising a floor means reading them again."""
import re
from pathlib import Path

import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[3]
LINUX = {("linux", "x86_64"), ("linux", "aarch64")}
ARM_MAC, INTEL_MAC, WIN, WIN_ARM = ("darwin", "arm64"), ("darwin", "x86_64"), ("win32", "AMD64"), ("win32", "ARM64")
PYTHONS = ("3.10", "3.11", "3.12", "3.13", "3.14", "3.15")
EVERY = {(p, m, v) for p, m in LINUX | {ARM_MAC, INTEL_MAC, WIN, WIN_ARM, ("linux", "ppc64le"), ("win32", "x86"),
                                        ("linux", "64"), ("darwin", "arm")} for v in PYTHONS}


def _on(platforms, pythons=PYTHONS):
    return {(p, m, v) for p, m in platforms for v in pythons}


PUBLISHED = {
    "soxr": (">=1.2.0", _on(LINUX | {ARM_MAC, INTEL_MAC, WIN})),
    # resampy is pure Python over numba 0.68.1, whose wheels these are
    "resampy": (">=0.4.3", _on(LINUX | {ARM_MAC, WIN}) | _on({WIN_ARM}, ("3.12", "3.13", "3.14"))),
    # spaCy 3.8.21's wheels, and espeakng_loader 0.2.4's: the version of misaki is the one the voice models name
    "misaki-ng": ("==0.9.4.post1", _on(LINUX | {ARM_MAC, INTEL_MAC, WIN}) | _on({WIN_ARM}, PYTHONS[1:])),
    # fugashi-ng 1.5.2.post1 wheels (benkelaya/fugashi, 6 targets cp310-cp315); jaconv is pure Python beside it
    "fugashi-ng": ("==1.5.2.post1", _on(LINUX | {ARM_MAC, INTEL_MAC, WIN, WIN_ARM})),
    "jaconv": (">=0.5.0", _on(LINUX | {ARM_MAC, INTEL_MAC, WIN, WIN_ARM})),
    # spacy-pkuseg 1.0.2's wheels and srsly's, which it calls; pykakasi and what it calls are pure Python
    "spacy-pkuseg": ("==1.0.2", _on(LINUX | {ARM_MAC, INTEL_MAC, WIN}) | _on({WIN_ARM}, PYTHONS[1:])),
    "pykakasi": ("==2.3.0", EVERY),
    "torchaudio": (">=2.11.0", _on(LINUX | {ARM_MAC, WIN})),
    "kenlm-ng": ("==0.3.0.post1", _on(LINUX | {ARM_MAC, INTEL_MAC, WIN, WIN_ARM})),
}


@pytest.mark.parametrize("name", PUBLISHED)
def test_each_library_is_asked_for_where_its_wheels_are(name):
    text = (ROOT / "pyproject.toml").read_text().split("adapter = [")[0]
    found = [Requirement(m) for m in re.findall(rf'^\s*"({name}\b[^"]*)",', text, re.M)]
    assert len(found) == 1, found
    floor, wheels = PUBLISHED[name]
    assert str(found[0].specifier) == floor
    held = {(p, m, v) for p, m, v in EVERY
            if found[0].marker is None or found[0].marker.evaluate({"sys_platform": p, "platform_machine": m, "python_version": v})}
    assert held == wheels, (sorted(held - wheels), sorted(wheels - held))
