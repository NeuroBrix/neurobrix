# core/module/cache/__init__.py
"""StateCacheFactory brick — declarative KV cache creation."""

__all__ = ["StateCacheFactory"]


# SEP-b scaffold: names of submodules split between the branches, read through the branch door on first use (the process's branch)
from neurobrix.branch_door import forward  # noqa: E402

__getattr__ = forward(__name__, members={"StateCacheFactory": "factory"})
