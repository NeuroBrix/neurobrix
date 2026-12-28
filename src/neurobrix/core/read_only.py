"""One JSON value several readers share: read as the dict and the lists it is, refused to any writer."""

from __future__ import annotations

from typing import Any


def _refused(self, *_args, **_kwargs):
    raise TypeError(f"this {type(self).__name__} is shared by every reader of the plan: copy.deepcopy it to change it")


class ReadOnlyDict(dict):
    """A dict no reader can change; a copy of it (`copy.copy`, `copy.deepcopy`, pickle) is a plain dict."""
    __slots__ = ()
    __setitem__ = __delitem__ = __ior__ = _refused
    clear = pop = popitem = setdefault = update = _refused

    def __copy__(self):
        return dict(self)

    copy = __copy__

    def __deepcopy__(self, _memo):
        return writable(self)

    def __reduce__(self):
        return dict, (writable(self),)


class ReadOnlyList(list):
    """A list no reader can change; a copy of it is a plain list."""
    __slots__ = ()
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _refused
    append = clear = extend = insert = pop = remove = reverse = sort = _refused

    def __copy__(self):
        return list(self)

    copy = __copy__

    def __deepcopy__(self, _memo):
        return writable(self)

    def __reduce__(self):
        return list, (writable(self),)


def read_only(value: Any) -> Any:
    """`value` (what `json.loads` returns) with every dict and list in it refused to writers."""
    if isinstance(value, dict):
        return ReadOnlyDict((k, read_only(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return ReadOnlyList(read_only(v) for v in value)
    return value


def writable(value: Any) -> Any:
    """A plain copy of `value` its owner may change."""
    if isinstance(value, dict):
        return {k: writable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [writable(v) for v in value]
    return value
