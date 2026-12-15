"""`neurobrix autotune`'s implementation in the Triton branch: the certified autotune directory's tool over
nbxtensor's certified settings. The command (`cli/commands/autotune.py`) picks the Triton branch and calls
`cmd_autotune` here with the CLI's JSON emitter and its checkpointer door (this branch imports no CLI)."""
from __future__ import annotations

import functools
import json
from pathlib import Path

print = functools.partial(print, flush=True)   # a run of hours is read while it runs


def cmd_autotune(args, *, emit, refuse_without_a_checkpointer) -> int:
    from nbxtensor import tuning as _tuning
    C = _tuning.certified()
    action = getattr(args, "action", None)
    if action == "certify":
        if not getattr(args, "profile", None):
            print("ERROR: --profile is required: a certification names the profile it was measured on.")
            return 2
        refusal = "" if args.out else refuse_without_a_checkpointer(getattr(args, "allow_uncheckpointed", False))  # --out: a draft
        if refusal:
            print(refusal)
            return 3
        from neurobrix.core.paths import BackendOnClearedStorage, refuse_a_backend_on_cleared_storage
        try:
            refuse_a_backend_on_cleared_storage()        # a certification measures: never on a backend a cleaner removes
        except BackendOnClearedStorage as exc:
            print(f"ERROR: {exc}")
            return 3
        from neurobrix.triton.kernels.autotune_certify import certify
        from neurobrix.triton.kernels.certify_generators import GeneratorCover, child_argv
        # an epoch re-prove writes a draft of stored configurations (its own merge tool); every other pass owes each
        # key it files to every pinned generator
        cover = None if getattr(args, "reprove_epoch_from", None) else GeneratorCover(
            getattr(args, "generator_python", None) or (), one_generator=getattr(args, "one_generator", False))
        print("=" * 70 + f"\nNeuroBrix autotune certify - profile {args.vendor + '/' if args.vendor else ''}{args.profile}")
        print("=" * 70)
        try:
            summary = certify(args.profile, vendor=args.vendor, census_path=args.census, out=args.out, limit=args.limit,
                              kernels=[k for k in (args.kernels or "").split(",") if k] or None,
                              only_missing=args.only_missing,
                              reprove_unclocked=getattr(args, "reprove_unclocked", False),
                              reprove_generator=getattr(args, "reprove_generator", False),
                              working_set_mb=getattr(args, "working_set_mb", None),
                              allow_off_protocol=getattr(args, "allow_off_protocol_clock", False),
                              models=[m for m in (getattr(args, "models", None) or "").split(",") if m] or None,
                              skip_proven_since=getattr(args, "skip_proven_since", None),
                              skip_keys=getattr(args, "skip_keys", None), keys_path=getattr(args, "keys", None),
                              reprove_epoch_from=getattr(args, "reprove_epoch_from", None), generators=cover)
        except RuntimeError as exc:
            print(f"ERROR: {exc}")
            return 1
        print(json.dumps({k: v for k, v in summary.items() if k != "started"}, indent=1))
        owed_rc = {}
        if cover is not None and not summary.get("aborted"):
            from neurobrix.core.paths import engine_home
            owed_rc = cover.reprove_owed(child_argv(args), engine_home() / "certify_owed")
        if summary.get("aborted"):
            print(f"ABORTED: the CUDA context died at {summary['aborted']['key']} - {summary['aborted']['reason'][:160]}; "
                  f"{summary['certified']} shape(s) certified before it stand, nothing after it was measured.")
            return 1
        # The gate, on what was just written: a file whose proof does not re-read is not left behind.
        bad = 0
        for path in C.files(Path(summary["directory"])):
            doc = json.loads(path.read_text(encoding="utf-8"))
            problems = C.validate(doc, path)
            if problems:
                bad += 1
                print(f"GATE: {path}: {problems[0]}")
        unreachable = summary.get("unreachable", 0)
        print(f"[certify] {summary['certified']} shape(s) certified, {summary['excluded_configs']} config(s) excluded, "
              f"{summary['failed']} failed, {unreachable} unreachable, {summary.get('oversize', 0)} too large for the "
              f"class (named in its refusal register), {summary.get('refused_known', 0)} refused before at this bound; "
              f"directory gate: {'every file re-reads' if not bad else f'{bad} file(s) refused'}")
        if unreachable:
            # Said in clear, and NOT folded into the exit code. The census
            # accumulates across engine versions and a key recorded under an
            # older rule can never be presented again, so refusing it is the
            # correct outcome, not a fault. Conflating the two made this command
            # exit 1 on every run of a healthy directory - a status that cries
            # wolf is a status nobody reads on the day it is right.
            print(f"[certify] {unreachable} census key(s) are unreachable to this engine - the debt "
                  f"D-CENSUS-HOLDS-KEYS-THE-ENGINE-CANNOT-PRODUCE, not a failure. Each is named above "
                  f"with both keys, and nothing was certified for it.")
        bad_gen = {g: rc for g, rc in owed_rc.items() if rc != 0}
        if bad_gen:
            print("[certify] the re-proof under " + ", ".join(f"{g} ended rc {rc}" for g, rc in bad_gen.items())
                  + ": the keys it owed are named above, not served there until it passes")
        return 0 if not bad and not summary["failed"] and not bad_gen else 1
    if action == "check":
        root = Path(args.dir) if getattr(args, "dir", None) else C.directory()
        n = bad = 0
        _json = getattr(args, "json", False)
        _files = []
        for path in C.files(root):
            n += 1
            if getattr(args, "restamp", False):
                try:
                    changed = C.restamp(path)
                except (OSError, ValueError) as exc:
                    changed = None; print(f"restamp {path}: unreadable ({exc})")
                if changed:
                    print(f"restamp {path}: format claim repaired to {changed} (entries untouched)")
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                bad += 1; _files.append({"path": str(path), "ok": False, "problems": [f"unreadable ({exc})"]})
                if not _json: print(f"REFUSED {path}: unreadable ({exc})")
                continue
            problems = C.validate(doc, path)
            if problems:
                bad += 1; _files.append({"path": str(path), "ok": False, "problems": problems[:10]})
                if not _json: print(f"REFUSED {path}: " + "; ".join(problems[:3]))
            else:
                _files.append({"path": str(path), "ok": True, "shapes": len(doc.get("entries") or {})})
                if not _json: print(f"ok      {path} ({len(doc.get('entries') or {})} shape(s))")
        # each profile directory's generator alias file (nbxtensor.tuning.certified().GENERATOR_ALIASES), its own gate
        for apath in sorted(root.glob(f"*/*/{C.GENERATOR_ALIASES}")):
            n += 1
            try:
                problems = C.validate_generator_aliases(json.loads(apath.read_text(encoding="utf-8")), apath.parent)
            except (OSError, ValueError) as exc:
                problems = [f"unreadable ({exc})"]
            if problems:
                bad += 1; _files.append({"path": str(apath), "ok": False, "problems": problems[:10]})
                if not _json: print(f"REFUSED {apath}: " + "; ".join(problems[:3]))
            else:
                _files.append({"path": str(apath), "ok": True})
                if not _json: print(f"ok      {apath} (generator aliases)")
        if _json:
            emit("autotune.check", {"directory": str(root), "files": _files, "refused": bad})
        else:
            print(f"{n} file(s), {bad} refused")
        return 0 if not bad else 1
    if action == "status":
        prof = C.active_profile()
        st = _status_counts(prof)
        here = C.executing_memory_gb()
        served_here = st["served"].get(here, 0) if here is not None else None
        if getattr(args, "json", False):
            emit("autotune.status", {"profile": f"{prof[0]}/{prof[1]}" if prof else None, "directory": str(C.directory()),
                                     "enabled": bool(C.enabled()), "files": st["files"], "shapes": st["shapes"],
                                     "proven_by_memory_class_gb": {str(k): v for k, v in sorted(st["proven"].items())},
                                     "served_by_memory_class_gb": {str(k): v for k, v in sorted(st["served"].items())},
                                     "proven_on_unknown_card": st["unknown"], "this_card_class_gb": here,
                                     "proofs_by_backend": dict(sorted(st["backends"].items())),
                                     "would_be_served_here": served_here})
            return 0
        print(f"profile in force: {prof[0] + '/' + prof[1] if prof else 'none resolved'}")
        print(f"directory: {C.directory()} ({'on' if C.enabled() else 'OFF (NBX_AUTOTUNE_CERTIFIED=off)'})")
        print(f"files for this profile: {st['files']}; shapes: {st['shapes']}")
        print("proven under (a setting is proven for one code generator; a Triton upgrade re-proves): "
              + (", ".join(f"{k}: {n}" for k, n in sorted(st["backends"].items())) or "none"))
        print("proven on memory class: " + (", ".join(f"{c} GB: {n}" for c, n in sorted(st["proven"].items())) or "none")
              + f"; proven on an unknown card (served to no card until re-proven): {st['unknown']}")
        print("served per memory class (the class's own proof first, else the profile's other class: one die; never "
              "a key refused by size on that class): "
              + (", ".join(f"{c} GB: {n}" for c, n in sorted(st["served"].items())) or "none"))
        print(f"this process's card class: {f'{here} GB' if here is not None else 'unknown (several classes visible, or no profile)'}"
              + (f" - {served_here} shape(s) would be served" if here is not None else ""))
        return 0
    print("usage: neurobrix autotune {certify,check,status} …")
    return 2


def _status_counts(prof) -> dict:
    """What `autotune status` says of the profile in force: its files and shapes, the shapes proven on each memory
    class, those SERVED on each (the class's own proof first, else the other class of the same profile; a key in
    that class's size-refusal register only by its own proof: `serving_heads`), the proofs per code generator, and
    those proven on a card no class names."""
    import json
    from nbxtensor import tuning as _tuning
    C = _tuning.certified()
    out = {"files": 0, "shapes": 0, "proven": {}, "served": {}, "unknown": 0, "backends": {}}
    if not prof:
        return out
    root = C.directory() / prof[0] / prof[1]
    mine = [p for p in C.files() if p.parent == root]
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in mine]
    out["files"] = len(mine)
    out["shapes"] = sum(len(d.get("entries") or {}) for d in docs)
    entries = [(d.get("kernel"), k, e) for d in docs for k, e in (d.get("entries") or {}).items()]
    for _q, _k, entry in entries:
        classes = C.covered_memory_gbs(entry)
        if not classes:
            out["unknown"] += 1
        for c in classes:
            out["proven"][c] = out["proven"].get(c, 0) + 1
        for lab in (C.proof_backends(entry) or {"unknown"}):
            out["backends"][lab] = out["backends"].get(lab, 0) + 1
    for cls in sorted(set(out["proven"]) | ({C.executing_memory_gb()} - {None})):
        refused = C.read_refused(C.refused_path(prof[0], prof[1], cls))
        out["served"][cls] = sum(1 for q, k, e in entries
                                 if C.serving_heads(e, cls, other_class=True, refused=(q, k) in refused))
    return out
