"""The engine settings a person chooses, read and written through one door.

They live in the machine's one configuration file (`core.paths.CONFIG_FILE`, `~/.neurobrix/config/paths.json`), beside the
paths it already holds: one file every process of the engine (a command, the daemon, a client's subprocess) already
reads, never a second store. `neurobrix config get|set` is the command line of this module; Studio calls that command.

KNOWN is the whole list: a key is a name, a type, a default and one line saying what it changes. A key not in it is
refused by name, and so is a value its type refuses, on writing and on reading back a hand-edited file.
"""
from __future__ import annotations

from typing import Any, Dict

KNOWN: Dict[str, Dict[str, Any]] = {
    "keep_archive": {
        "type": bool, "default": False,
        "description": "keep the downloaded .nbx in the store after `import` installs the model "
                       "(default: removed, one copy per model)",
    },
}

_BOOL_WORDS = {"true": True, "false": False}


class SettingRefused(ValueError):
    """An unknown key, or a value its type refuses: the message names both and what is accepted."""


def _known(key: str) -> Dict[str, Any]:
    if key not in KNOWN:
        raise SettingRefused(f"unknown setting {key!r}; known: {', '.join(sorted(KNOWN))}")
    return KNOWN[key]


def parse(key: str, raw: str) -> Any:
    """The value `raw` (as typed on a command line) stands for, in the key's type."""
    spec = _known(key)
    if spec["type"] is bool:
        word = str(raw).strip().lower()
        if word not in _BOOL_WORDS:
            raise SettingRefused(f"{key} takes true or false, not {raw!r}")
        return _BOOL_WORDS[word]
    return spec["type"](raw)


def get(key: str) -> Any:
    """The key's value: the one written in the configuration file, else its default."""
    from neurobrix.core.paths import CONFIG_FILE, read_config
    spec = _known(key)
    config = read_config()
    if key not in config:
        return spec["default"]
    value = config[key]
    if type(value) is not spec["type"]:
        raise SettingRefused(f"{CONFIG_FILE}: {key} holds {value!r}, which is not a {spec['type'].__name__}; "
                             f"set it again with `neurobrix config set {key} <value>`")
    return value


def put(key: str, raw: str) -> Any:
    """Write the key's value (parsed from `raw`), keeping every other key of the file; returns the value written."""
    from neurobrix.core.paths import read_config, write_config
    value = parse(key, raw)
    config = read_config()
    config[key] = value
    write_config(config)
    return value


def record(key: str) -> Dict[str, Any]:
    """What `config get` answers: the key, its value now, its default."""
    return {"key": key, "value": get(key), "default": _known(key)["default"]}
