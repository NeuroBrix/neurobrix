"""`neurobrix config get|set <key> [<value>]`: the engine settings a person chooses (`core.settings`).

Under --json one record on stdout: `{"key", "value", "default"}` for `get`, and for `set` the same record read back
after writing; a refusal (an unknown key, a value its type refuses, a missing value) is `{"error": ...}` and exit 1.
"""
from __future__ import annotations

import json
import logging

from neurobrix.core import settings

log = logging.getLogger(__name__)


def _say(value) -> str:
    return json.dumps(value)            # true / false, as typed on the command line


def _answer(args) -> dict:
    if args.action == "set":
        if args.value is None:
            raise settings.SettingRefused(f"config set {args.key} needs a value")
        settings.put(args.key, args.value)
    return settings.record(args.key)


def cmd_config(args) -> int:
    from neurobrix.cli.json_out import wants_json, emit
    from neurobrix.core.paths import PathNotConfigured
    try:
        rec = _answer(args)
    except (settings.SettingRefused, PathNotConfigured) as e:
        if wants_json(args):
            emit("config", {"error": str(e)})
        else:
            log.error(f"Error: {e}")
        return 1
    if wants_json(args):
        emit("config", rec)
    else:
        print(f"{rec['key']} = {_say(rec['value'])} (default: {_say(rec['default'])})")
    return 0
