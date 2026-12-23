"""The container contract's one reader (red line 23): a model value is read from the container member the contract
places it in, at its declared type and in its declared closed set, or the run is refused by name.

The engine is a calculator: it never guesses, never generalises, never falls back. The model registry writes every
model value into the container (each with the creator's source); the engine reads it here. A key the contract
requires and the member lacks, a value of the wrong type, a value outside its closed set: each is a named refusal,
`(member, key)`, never a substituted value. Where the contract types a key `X | null`, the key must still be
PRESENT (the registry wrote "absent at the creator" as null): only its value may be null.

Pure Python (no tensor): one copy, shared by both engine branches (owner rule 08/12, brick without tensors)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Tuple, Type, Union

TypeSpec = Union[Type, Tuple[Type, ...]]


class ContractRefusal(RuntimeError):
    """A container that does not carry what the contract requires: the run is refused by name."""


def _type_name(kind: TypeSpec) -> str:
    kinds = kind if isinstance(kind, tuple) else (kind,)
    return " | ".join(k.__name__ for k in kinds)


def _is_kind(value: Any, kind: TypeSpec) -> bool:
    kinds = kind if isinstance(kind, tuple) else (kind,)
    if isinstance(value, bool):                   # a bool is an int to Python, never to the contract
        return bool in kinds
    if isinstance(value, int) and float in kinds and int not in kinds:
        return True                               # a JSON number written without a fraction is still a float
    return isinstance(value, kinds)


def read_fact(member: Mapping[str, Any], key: str, *, where: str, kind: TypeSpec,
              allowed: Optional[Iterable[Any]] = None, nullable: bool = False) -> Any:
    """The value of `key` in `member` (one parsed container file or one object of it), as the contract types it.

    `where` names the model and member for the refusal ("Allegro-TI2V modules/tokenizer/tokenizer_config.json").
    `kind` is the declared type, `allowed` the declared closed set (None: the type alone bounds it), `nullable` the
    contract's `| null` (the key present with a null value)."""
    if not isinstance(member, Mapping):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} is not an object; it cannot carry '{key}'.")
    if key not in member:
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): {where} has no '{key}'. The contract requires it; the model registry "
            f"writes it with the creator's source. The engine does not substitute a value.")
    value = member[key]
    if value is None:
        if nullable:
            return None
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} '{key}' is null; the contract types it "
                              f"{_type_name(kind)} (never null).")
    if not _is_kind(value, kind):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} '{key}' = {value!r} is a "
                              f"{type(value).__name__}; the contract types it {_type_name(kind)}.")
    if allowed is not None:
        closed = tuple(allowed)
        if value not in closed:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} '{key}' = {value!r} is outside its closed "
                                  f"set {sorted(map(repr, closed))}.")
    return value


def read_count(member: Mapping[str, Any], key: str, where: str) -> int:
    """A fact that counts something: a whole number above zero."""
    value = read_fact(member, key, where=where, kind=int)
    if value <= 0:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} '{key}' = {value}; it is a count.")
    return value


def read_member(path: Union[str, Path]) -> dict:
    """One container member (a JSON file the contract places values in), parsed, or a refusal naming the file: a
    member the run needs is never replaced by an empty object."""
    path = Path(path)
    if not path.is_file():
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {path} does not exist; the contract places the values "
                              f"this run reads in it.")
    with open(path, encoding="utf-8") as f:
        member = json.load(f)
    if not isinstance(member, dict):
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): {path} is not a JSON object.")
    return member


def component_config(cache_path: Union[str, Path, None], component: str, model: str = "") -> Tuple[dict, str]:
    """(`component`'s contract 2.2 config, its place for a refusal): the `config` object of
    `components/<component>/profile.json`. A missing container, profile or config is refused by name."""
    where = f"{model + ' ' if model else ''}components/{component}/profile.json"
    if cache_path is None:
        raise ContractRefusal(f"ZERO FALLBACK (red line 23): no container to read {where} from; contract 2.2 places "
                              f"'{component}' config in it.")
    config = read_fact(read_member(Path(cache_path) / "components" / component / "profile.json"), "config",
                       where=where, kind=dict)
    return config, f"{where} config"


def window_alignment_of(config: Mapping[str, Any]) -> int:
    """Tile window alignment for a component: required (`int | null`) for upscalers (`config['upscale']` present
    or `window_size` declared); optional (returns 1) for VAEs without window attention."""
    if config.get("upscale") is not None or "window_size" in config:
        ws = read_fact(config, "window_size", where="profile.json config", kind=int, nullable=True)
        if ws is None:
            return 1
        if ws < 1:
            raise ContractRefusal(f"ZERO FALLBACK: profile.json config.window_size must be >= 1 or null, got {ws!r}")
        return ws
    return 1
