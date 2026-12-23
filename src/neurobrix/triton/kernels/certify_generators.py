"""Every key a certification files is proven under each triton the engine pins, not only under the one running.

The engine pins one triton per Python line (pyproject.toml: `triton~=3.8.0` below Python 3.15, `triton==3.9.0` from
3.15) and serves a certified setting only to the generator that proved it (`entry_for_generator`). A pass that files a
key under one of them leaves it unserved under the other, which then sweeps it at its first launch: 264 Volta keys were
filed that way, the census cell `test_every_entry_on_disk_is_served_under_each_pinned_generator` red with them.

So a certification pass names, at entry, an interpreter for every OTHER pinned generator (`--generator-python`, the
interpreter of a virtual environment that holds it; each is asked which generator it runs, nothing is assumed from
its path) or says deliberately that it proves one generator (`--one-generator`), and is refused otherwise before any
key is measured. Every key it files, or finds proven already, that is still not served under one of those generators, or
is served there with another configuration proven before this one (`newer_setting`), is noted (`GeneratorCover.note`): one
key has one configuration under them all, the last one proven. A pass cut before its re-proof leaves keys of one
generator, which the resumed pass owes as it owes its own. After the pass, the same command re-proves exactly those keys under each such interpreter
(`--keys`, `--only-missing --recertify-shipped --reprove-generator`: the stored configuration proven again by the oracle
and one timing, whatever the shipped tables hold for the key: an older proof there is another setting's),
on the same card and into the same directory, its proof added beside the first one.

A generator the engine does not pin (a Metal build, whose proof label names its backend; a development triton) owes
nothing here: the pins are the Linux wheels' triton lines.
"""
from __future__ import annotations

import gc
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from nbxtensor import tuning

C = tuning.certified()

#: The generators the engine pins, as a proof names them (`proof_backend`): one per `triton` requirement of
#: pyproject.toml, recorded here verbatim (the engine reads no pyproject at run time; a test reads both).
PINNED_GENERATORS = ("triton 3.8.0", "triton 3.9.0")

#: What an interpreter is asked: the proof label of the generator it runs, through the library's one door.
_ASK = ("from nbxtensor.ops import autotune_certified as C; "
        "print(C.proof_backend({'backend': dict(C.generator_identity())}))")


def other_generators(running: Optional[str]) -> List[str]:
    """The pinned generators a pass under `running` leaves owed: every other pinned one, or none when `running` is
    not pinned itself."""
    if running not in PINNED_GENERATORS:
        return []
    return [g for g in PINNED_GENERATORS if g != running]


def newer_setting(cls: Optional[int], gen: Optional[str], others: Sequence[str], *held: Optional[dict]) -> Optional[Dict[str, Any]]:
    """The certification a card of memory class `cls` is served under one of the `others`, when it was proven after the one
    it is served under `gen` and its configuration is another; None when `gen` serves none, or the same, or the last one
    proven. `held`: the entries of the key, of one tree or of several. The matrix unit's tile is not compared: each
    generator measures its own."""
    def last(g):
        return max((c for entry in held if (c := C.served_for_memory_gb(entry, cls, g)) is not None), key=_proven, default=None)
    own = last(gen)
    if own is None:
        return None
    return max((c for g in others if (c := last(g)) is not None and _proven(c) > _proven(own) and c["config"] != own["config"]),
               key=_proven, default=None)


def _proven(cert: Dict[str, Any]) -> str:
    return str(cert["proof"].get("date", ""))


def interpreter_generator(python: str, run: Callable = subprocess.run) -> str:
    """The proof label of the generator `python` runs, read from it (never from its path); refused by name when the
    interpreter cannot say."""
    if not Path(python).exists():
        raise RuntimeError(f"--generator-python {python}: no such interpreter")
    got = run([python, "-c", _ASK], capture_output=True, text=True)
    label = (got.stdout or "").strip().splitlines()[-1:] if got.returncode == 0 else []
    if not label or label[0] in ("", "None"):
        raise RuntimeError(f"--generator-python {python}: it cannot name the generator it runs "
                           f"(rc {got.returncode}: {(got.stderr or '').strip()[-300:]})")
    return label[0]


def give_the_cards_back(say=print) -> None:
    """Every device this pass holds, given back whole before its child takes the card: the pass has measured its last
    key and only reads files afterwards. A 32 GB class pass held 32 456 MiB while it waited, and each of the nine keys
    of its child failed with no memory for a context (2026-12-22). A device not given back is said by name."""
    from neurobrix.triton.cli_support import release_all_device_contexts
    gc.collect()
    for index, status, reason in release_all_device_contexts():
        if status == "refused":
            say(f"[certify] device {index} is not given back before the re-proof: {reason}")


class GeneratorCover:
    """The pinned generators one certification pass owes, the interpreter of each, and the keys each is owed."""

    def __init__(self, pythons: Sequence[str] = (), one_generator: bool = False, run: Callable = subprocess.run):
        self.pythons, self.one_generator, self.run = list(pythons or ()), bool(one_generator), run
        self.running: Optional[str] = None
        self.interpreters: Dict[str, str] = {}
        self.owed: Dict[str, List[str]] = {}

    def bind(self, running: Optional[str]) -> None:
        """At entry, before any key is measured: an interpreter for each pinned generator other than `running`, or the
        deliberate `--one-generator`; refused by name otherwise."""
        named = {interpreter_generator(p, self.run): p for p in self.pythons}
        self.running = running
        if self.one_generator:
            return
        owed = other_generators(running)
        missing = [g for g in owed if g not in named]
        if missing:
            raise RuntimeError(
                f"this pass runs {running}, and the engine also pins {', '.join(missing)}: a key filed under one "
                f"generator only is not served under the other. Name an interpreter that runs "
                f"{' and '.join(missing)} with --generator-python (given: "
                + (", ".join(f"{p} runs {g}" for g, p in named.items()) or "none")
                + "), or say --one-generator deliberately")
        self.interpreters = {g: named[g] for g in owed}
        self.owed = {g: [] for g in owed}

    def note(self, cls: Optional[int], qual: str, ktext: str, *held: Optional[dict]) -> None:
        """A key the running generator is done with on a card of class `cls`: owed to every bound generator under which no
        entry `held` for it is served, or one is with another configuration, proven before the running generator's."""
        for gen, keys in self.owed.items():
            if (all(C.entry_for_generator(entry, gen) is None for entry in held)
                    or newer_setting(cls, gen, [self.running], *held) is not None):
                line = f"{qual}::{ktext}"
                if line not in keys:
                    keys.append(line)

    def reprove_owed(self, argv: Sequence[str], keys_dir: Path, say=print) -> Dict[str, int]:
        """After the pass: the owed keys re-proven under each generator's interpreter, by the same command with
        `argv` (its profile, vendor, directory and doors) plus the key list. The list is exact (`note` read all that
        serves each key), so the shipped tables are not asked again. {generator: return code}."""
        rcs: Dict[str, int] = {}
        for gen, keys in self.owed.items():
            if not keys:
                continue
            keys_dir.mkdir(parents=True, exist_ok=True)
            f = keys_dir / f"owed_{gen.replace(' ', '_')}_{time.strftime('%Y%m%dT%H%M%S')}.txt"
            f.write_text("".join(k + "\n" for k in keys), encoding="utf-8")
            cmd = [self.interpreters[gen], "-m", "neurobrix", "autotune", "certify", *argv, "--keys", str(f),
                   "--only-missing", "--recertify-shipped", "--reprove-generator", "--one-generator"]
            say(f"[certify] {len(keys)} key(s) are not served under {gen}: re-proven there ({f})")
            give_the_cards_back(say)
            rcs[gen] = self.run(cmd).returncode
            say(f"[certify] the re-proof under {gen} ended rc {rcs[gen]}")
        return rcs


def cover_for(args) -> Optional[GeneratorCover]:
    """The cover a `certify` command's pass owes: none for an epoch re-prove (a draft of stored configurations, merged
    by its own tool); every other pass owes each key it files to every pinned generator (`--generator-python`, or
    `--one-generator` deliberately)."""
    if getattr(args, "reprove_epoch_from", None):
        return None
    return GeneratorCover(getattr(args, "generator_python", None) or (), one_generator=getattr(args, "one_generator", False))


def reprove_after(cover: Optional[GeneratorCover], args, summary: Dict, say=print) -> bool:
    """After a pass that did not abort: the keys it owes re-proven under each other pinned generator, by the same
    command (`child_argv`), their key lists in the Triton branch's part of the engine home's cache (certify_owed/). A re-proof that does not end rc 0 is
    said by name. True when every re-proof passed or none was owed."""
    if cover is None or summary.get("aborted"):
        return True
    from neurobrix.core.paths import branch_cache
    bad = {g: rc for g, rc in cover.reprove_owed(child_argv(args), branch_cache("triton") / "certify_owed", say=say).items()
           if rc != 0}
    if bad:
        say("[certify] the re-proof under " + ", ".join(f"{g} ended rc {rc}" for g, rc in bad.items())
            + ": the keys it owed are named above, not served there until it passes")
    return not bad


def child_argv(args) -> List[str]:
    """The arguments of a certify command a re-proof under another generator repeats: where it writes and the doors
    the first pass was let through. Never what chooses its keys (`--keys`, `--kernels`, `--models`, `--limit`,
    `--skip-keys`, `--skip-proven-since`, `--reprove-unclocked`): the owed keys, listed one by one, replace it."""
    out = ["--profile", args.profile]
    if getattr(args, "vendor", None):
        out += ["--vendor", args.vendor]
    if getattr(args, "out", None):
        out += ["--out", args.out]
    if getattr(args, "working_set_mb", None):
        out += ["--working-set-mb", str(args.working_set_mb)]
    if getattr(args, "allow_uncheckpointed", False):
        out.append("--allow-uncheckpointed")
    if getattr(args, "allow_off_protocol_clock", False):
        out.append("--allow-off-protocol-clock")
    if getattr(args, "reprove_only", False):      # a pass that never sweeps owes no sweep under another generator either
        out.append("--reprove-only")
    return out


__all__ = ["PINNED_GENERATORS", "GeneratorCover", "child_argv", "cover_for", "interpreter_generator", "newer_setting", "other_generators",
           "reprove_after"]
