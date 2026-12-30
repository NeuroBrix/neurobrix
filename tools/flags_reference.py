#!/usr/bin/env python3
"""Write docs/reference/flags.md from the engine's declarative option catalog and CLI parsers.

Every compute-branch flag, every serving/Prism/memory/quantization flag of `serve`/`run`/`chat`,
and every request option in `neurobrix.core.runtime.request_options.FLAGS` + `OPTION_SPECS` +
`config/families/*.yml` is generated directly from the codebase. Nothing is hand-kept.

Usage:
    PYTHONPATH=src python tools/flags_reference.py            # write docs/reference/flags.md
    PYTHONPATH=src python tools/flags_reference.py --check    # exit 1 when docs/reference/flags.md differs
    PYTHONPATH=src python tools/flags_reference.py --stdout   # print the text (what the child process runs)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "docs" / "reference" / "flags.md"
REGENERATE = "PYTHONPATH=src python tools/flags_reference.py"

_MACHINE_PREFIXES = ("NEUROBRIX_", "NBX_")

_BRANCH_FLAGS = ("--triton", "--compiled", "--triton-sequential", "--sequential")
_DECODE_SERVE_FLAGS = (
    "--max-context",
    "--kv-quant",
    "--hicache-l2-mb",
    "--hicache-l3-dir",
    "--chunked-prefill-tokens",
    "--no-compact",
    "--speculative",
    "--rope-factor",
)
_STORAGE_SERVE_FLAGS = (
    "--quantize-weights",
    "--drop-original-weights",
    "--ssd-stream-budget-mb",
)


def _cell(text: object) -> str:
    """One markdown table cell: whitespace folded, pipes and angle brackets escaped."""
    return " ".join(str(text).split()).replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;")


def _value_name(action: argparse.Action) -> str:
    if action.nargs == 0:
        return ""
    if action.metavar is not None:
        return str(action.metavar) if not isinstance(action.metavar, tuple) else " ".join(action.metavar)
    if action.choices is not None:
        return "{" + ",".join(str(c) for c in action.choices) + "}"
    return action.dest.upper()


def _default_str(action: argparse.Action) -> str:
    if action.required:
        return "required"
    d = action.default
    if d is None or d is argparse.SUPPRESS:
        return "-"
    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
        return "off"
    if isinstance(action, argparse._CountAction):
        return str(d)
    return f"`{d}`"


def _subparsers(parser: argparse.ArgumentParser) -> argparse._SubParsersAction:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action
    raise RuntimeError("create_parser() has no subparsers")


def _actions_by_flag(parser: argparse.ArgumentParser) -> Dict[str, argparse.Action]:
    out: Dict[str, argparse.Action] = {}
    for action in parser._actions:
        for opt in action.option_strings:
            if opt not in ("-h", "--help"):
                out[opt] = action
    return out


def _commands_for_flag(flag: str, cmd_maps: Dict[str, Dict[str, argparse.Action]]) -> str:
    cmds = [cmd for cmd, mapping in cmd_maps.items() if flag in mapping]
    return ", ".join(f"`{c}`" for c in cmds) if cmds else "-"


def _flag_label(action: argparse.Action) -> str:
    val = _value_name(action)
    opts = ", ".join(f"`{o}`" for o in action.option_strings)
    return f"{opts} `{val}`" if val else opts


def _families_by_option() -> Dict[str, List[str]]:
    from neurobrix.core.runtime.capabilities import declared_flags
    from neurobrix.core.runtime.request_options import FLAG_OPTIONS

    fam_dir = REPO / "src" / "neurobrix" / "config" / "families"
    by_opt: Dict[str, set] = {}
    for path in sorted(fam_dir.glob("*.yml")):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        inp = cfg.get("inputs") or {}
        raw_sources = [inp.get("required"), inp.get("optional")]
        for mode_cfg in (inp.get("by_mode") or {}).values():
            if isinstance(mode_cfg, dict):
                raw_sources.extend([mode_cfg.get("required"), mode_cfg.get("optional")])
        for flag in set(declared_flags(raw_sources)):
            opt = FLAG_OPTIONS.get(flag)
            if opt:
                by_opt.setdefault(opt, set()).add(path.stem)
    return {opt: sorted(fams) for opt, fams in by_opt.items()}


def _render_flag_table(
    flags: Sequence[str],
    serve_map: Dict[str, argparse.Action],
    cmd_maps: Dict[str, Dict[str, argparse.Action]],
) -> List[str]:
    lines = [
        "| Flag | Commands | Default | Description |",
        "|------|----------|---------|-------------|",
    ]
    seen = set()
    for flag in flags:
        action = serve_map.get(flag)
        if action is None or id(action) in seen:
            continue
        seen.add(id(action))
        help_text = _cell(action.help or "")
        lines.append(
            f"| {_flag_label(action)} | {_commands_for_flag(flag, cmd_maps)} "
            f"| {_default_str(action)} | {help_text} |"
        )
    return lines


def render_here() -> str:
    """Render docs/reference/flags.md from the current process's parser and option catalog."""
    from neurobrix.cli import create_parser
    from neurobrix.core.runtime.request_options import API_FIELDS, FLAGS, OPTION_SPECS

    parser = create_parser(show_dev=True)
    sub = _subparsers(parser)
    cmd_maps = {name: _actions_by_flag(sub.choices[name]) for name in ("serve", "run", "chat", "upscale")}
    serve_map = cmd_maps["serve"]
    by_family = _families_by_option()

    out: List[str] = [
        "# NeuroBrix Engine Flags Reference",
        "",
        "Generated from `neurobrix.cli.create_parser(show_dev=True)`, `neurobrix.core.runtime.request_options`,",
        "and `src/neurobrix/config/families/*.yml`. Do not edit by hand; regenerate with",
        f"`{REGENERATE}`.",
        "",
        "Every container declares which options it reads. Inspect any installed model with",
        "`neurobrix inspect <model> --json` or query a running HTTP daemon at `GET /v1/capabilities`",
        "to obtain the exact `request_options` and `serve_options` tables (including `supported`,",
        "`reason`, `default`, `choices`, and `modes`) for that container.",
        "",
        "## 1. Compute branch and execution mode flags",
        "",
        "NeuroBrix ships two independent compute branches over the same `.nbx` container:",
        "`--triton` (nbxtensor, zero PyTorch) and `--compiled` (PyTorch). With no branch flag,",
        "`--triton` is the default on Linux and macOS when a GPU is available (even when PyTorch",
        "is installed); `--compiled` is selected by default on Windows or when no GPU is in sight.",
        "`--triton-sequential` and `--sequential` execute one operation at a time for debugging only.",
        "",
    ]
    out.extend(_render_flag_table(_BRANCH_FLAGS, serve_map, cmd_maps))
    out.append("")

    out.extend([
        "## 2. Serving, Prism placement, memory, and quantization flags",
        "",
        "These flags configure the daemon (`neurobrix serve`), placement, KV cache, long-context",
        "scaling, runtime weight quantization, and SSD streaming. Most also apply to `run` and `chat`.",
        "",
        "### Decode session, KV cache, and long-context flags",
        "",
        "Applicable when `serve_options.decode_session.supported` is `true` (and `--rope-factor` when",
        "`serve_options.rope_scaling.supported` is `true` for containers declaring YaRN long-context).",
        "",
    ])
    out.extend(_render_flag_table(_DECODE_SERVE_FLAGS, serve_map, cmd_maps))
    out.append("")

    out.extend([
        "### Runtime weight quantization and SSD streaming flags",
        "",
        "Applicable across neural containers (`serve_options.weight_quant` and `serve_options.ssd_streaming`).",
        "",
    ])
    out.extend(_render_flag_table(_STORAGE_SERVE_FLAGS, serve_map, cmd_maps))
    out.append("")

    classified = set(_BRANCH_FLAGS) | set(_DECODE_SERVE_FLAGS) | set(_STORAGE_SERVE_FLAGS)
    daemon_flags: List[str] = []
    for action in sub.choices["serve"]._actions:
        if not action.option_strings or action.option_strings == ["-h", "--help"]:
            continue
        primary = action.option_strings[-1]
        if not any(o in classified for o in action.option_strings):
            daemon_flags.append(primary)

    out.extend([
        "### Daemon, HTTP API, hardware, and consent flags",
        "",
    ])
    out.extend(_render_flag_table(daemon_flags, serve_map, cmd_maps))
    out.append("")

    request_cli_flags = {f for flag_str in FLAGS.values() for f in flag_str.split("/")} | {"--voice"}
    run_upscale_map = {**cmd_maps["upscale"], **cmd_maps["run"]}
    seen_ids = {id(a) for a in sub.choices["serve"]._actions}
    extra_run_flags: List[str] = []
    for cmd_name in ("run", "upscale"):
        for action in sub.choices[cmd_name]._actions:
            if not action.option_strings or action.option_strings == ["-h", "--help"]:
                continue
            if any(o in serve_map or o in request_cli_flags for o in action.option_strings):
                continue
            primary = action.option_strings[-1]
            if primary not in extra_run_flags and id(action) not in seen_ids:
                seen_ids.add(id(action))
                extra_run_flags.append(primary)

    out.extend([
        "### Execution, output, and plan flags (`run` and `upscale`)",
        "",
    ])
    out.extend(_render_flag_table(extra_run_flags, run_upscale_map, cmd_maps))
    out.append("")

    out.extend([
        f"## 3. Container request options ({len(FLAGS)} options)",
        "",
        "Every request option judged by `neurobrix.core.runtime.request_options` across CLI (`run`, `upscale`)",
        "and HTTP serving. An option not read by the loaded container is ignored with a single info line on CLI",
        "(or exposed with `supported: false` and `reason` in `GET /v1/capabilities` and `neurobrix inspect --json`).",
        "",
        "| Option | CLI Flag | API Field | Kind | Families | Container activation requirement |",
        "|--------|----------|-----------|------|----------|----------------------------------|",
    ])
    for opt, cli_flag in FLAGS.items():
        spec = OPTION_SPECS[opt]
        api_field = f"`{API_FIELDS[opt]}`" if API_FIELDS.get(opt) else "-"
        fams = ", ".join(by_family.get(opt, [])) or "-"
        req = spec.requirement
        if spec.conditional and spec.condition:
            req = f"{req} ({spec.condition})"
        out.append(
            f"| `{opt}` | `{cli_flag}` | {api_field} | `{spec.kind}` | {_cell(fams)} | {_cell(req)} |"
        )
    out.append("")
    return "\n".join(out)


def machine_free_env(base_env: Optional[dict] = None) -> dict:
    """Environment with every machine-specific NEUROBRIX_* / NBX_* variable removed."""
    env = {
        k: v for k, v in (base_env if base_env is not None else os.environ).items()
        if not k.startswith(_MACHINE_PREFIXES)
    }
    env["PYTHONPATH"] = str(REPO / "src")
    env["COLUMNS"] = "80"
    env["PYTHONUTF8"] = "1"
    return env


def render(base_env: Optional[dict] = None) -> str:
    """Render in a clean child process so the output is deterministic across machines."""
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--stdout"],
        cwd=str(REPO),
        env=machine_free_env(base_env),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if proc.returncode != 0:
        raise SystemExit(f"flags_reference: rendering failed (exit {proc.returncode}):\n{proc.stderr[-2000:]}")
    if not proc.stdout.strip():
        raise SystemExit("flags_reference: the rendering printed nothing")
    return proc.stdout


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--stdout", action="store_true", help="print the reference (this process)")
    g.add_argument("--check", action="store_true", help="exit 1 when docs/reference/flags.md differs")
    args = ap.parse_args(argv)
    if args.stdout:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stdout.write(render_here())
        return 0
    text = render()
    if args.check:
        current = DOC.read_text(encoding="utf-8") if DOC.exists() else ""
        if current != text:
            print(f"{DOC.relative_to(REPO)} differs from the engine catalog: run `{REGENERATE}`", file=sys.stderr)
            return 1
        print(f"{DOC.relative_to(REPO)} matches the engine catalog")
        return 0
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(text, encoding="utf-8")
    print(f"wrote {DOC.relative_to(REPO)} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
