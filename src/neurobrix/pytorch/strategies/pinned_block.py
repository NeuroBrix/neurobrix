"""The PyTorch engine's host-held weights pinned in ONE block registered in place (cudaHostRegister, exact size), each
original dropped as its copy is made - per-weight pin_memory() made power-of-two-rounded pinned copies beside the
originals (Qwen3-Coder-30B native: 60.5 GB + 76.5 GB for 57.6 GB of weights, 2026-11-06). Unregistered with its holder.
zero3's host-held blocks, and the streamed pieces Prism holds in host RAM between runs (`GraphExecutor.
_load_weights_native`), which upload from it (`held_weights`).

Page-locking is the CUDA runtime's service (`page_locks`): a device of another type, or a torch built without CUDA,
keeps its weights pageable without ever asking the runtime. A registration the driver refuses is a named answer
(`PinnedHostBlock.pinned` False, its `reason`), never an error: the weights stay in the block, pageable, the same
bytes."""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch                    # the PyTorch engine only (imported by its strategies' native branch)

_ALIGN = 64


def page_locks(device) -> bool:
    """Whether host memory can be page-locked for `device` on this torch: a CUDA device of a torch whose CUDA runtime
    answers (`torch.cuda.is_available()`). A CPU, XPU or MPS device, or a torch built without CUDA (its `cuda.cudart()`
    raises an AssertionError), has none: its weights stay pageable."""
    return str(device).split(":", 1)[0] == "cuda" and torch.cuda.is_available()


class PinnedHostBlock:                  # owns the block; the weights are views of it
    """The one block the weights were gathered into, and what registering it did: `pinned` (page-locked, given back
    when the holder goes) or not, with the driver's `reason`."""

    def __init__(self, block, pinned: bool = True, reason: str = ""):
        self.block, self.pinned, self.reason = block, pinned, reason
        self.nbytes = int(block.numel())

    def __del__(self):          # torch held by the module: an import here fails while the interpreter shuts down
        if self.pinned:
            torch.cuda.cudart().cudaHostUnregister(self.block.data_ptr())


def in_one_block(weights: Dict[str, Any]) -> Optional[torch.Tensor]:
    """Gather the unpinned CPU torch tensors of `weights` into one owned block, in place in the dict; the block, None when
    none. A weight the container's loader handed is a view of its WHOLE shard, mapped private (copy-on-write): kept as
    it is, the shard stays mapped for as long as the weight lives, and Windows charges such a mapping to the commit
    limit whole. Gathered, each original goes with its assignment and the shard is unmapped when its read ends."""
    names = [n for n, t in weights.items() if isinstance(t, torch.Tensor) and t.device.type == "cpu" and not t.is_pinned()]
    if not names:
        return None
    sizes = {n: weights[n].numel() * weights[n].element_size() for n in names}
    total = sum(-(-s // _ALIGN) * _ALIGN for s in sizes.values())
    block, off = torch.empty(total, dtype=torch.uint8), 0
    for n, size in sizes.items():
        t = weights[n]
        view = block[off:off + size].view(t.dtype).view(t.shape) if size else torch.empty(t.shape, dtype=t.dtype)
        view.copy_(t)
        weights[n], off = view, off + -(-size // _ALIGN) * _ALIGN          # the original goes with this assignment
    return block


def register_block(block: torch.Tensor) -> PinnedHostBlock:
    """Page-lock `block` in place (cudaHostRegister, exact size). The caller has asked `page_locks` first. A refused
    registration answers a block that is not `pinned` (its `reason`): the weights are its views, pageable, the same
    bytes."""
    # Registered once filled: registering pins every page at once - registered empty, it held the weights twice while
    # loading (Qwen3-Coder-30B native: 118 GB anonymous at the first copy, 2026-11-06); filled, the host holds one copy.
    total = int(block.numel())
    rc = torch.cuda.cudart().cudaHostRegister(block.data_ptr(), total, 0)
    if int(getattr(rc, "value", rc)) != 0:
        return PinnedHostBlock(block, pinned=False, reason=f"cudaHostRegister of {total} host bytes refused ({rc}); "
                                                           f"the weights stay pageable")
    return PinnedHostBlock(block)


def pin_in_one_block(weights: Dict[str, Any]) -> Optional[PinnedHostBlock]:
    """Gather the unpinned CPU torch tensors of `weights` into one block (`in_one_block`) and register it with the CUDA
    runtime (`register_block`); None when none. The caller has asked `page_locks` first."""
    block = in_one_block(weights)
    return None if block is None else register_block(block)


def host_bytes(weights: Dict[str, Any]) -> int:
    """The bytes of the torch tensors of `weights`."""
    return sum(t.numel() * t.element_size() for t in weights.values() if isinstance(t, torch.Tensor))


def upload_held(weights: Dict[str, Any], device: str, pinned: bool) -> Dict[str, Any]:
    """The host-held `weights` copied to `device`: asynchronously from a page-locked block, a staged copy from pageable
    memory; the device's queue drained before they are read, as the disk path's load ends (`WeightLoader.
    load_component`). The host tensors stay where they are, for the next upload."""
    out = {k: t.to(device, non_blocking=pinned) if isinstance(t, torch.Tensor) else t for k, t in weights.items()}
    if not str(device).startswith("cpu"):
        from neurobrix.core.device_utils import device_sync
        device_sync(str(device))
    return out


def held_weights(piece, read, device: str) -> Dict[str, Any]:
    """A streamed piece Prism holds in host RAM (`piece`: `core/runtime/host_held.HeldPiece`) on `device`: at its first
    load `read()` lands it on the host - the disk path's own loader on "cpu", the same `held_dtype` conversion, the same
    bytes - gathered into one block of its own (`in_one_block`), pageable or page-locked: never views of the shards it
    was read from, which would keep each whole shard mapped while the piece is held (a pageable piece past the
    pinned-memory cap did). The block is page-locked when the plan meant it so (`register_block`; refused, it stays
    pageable: `HostHeldPieces.page_lock`) - only on a device that has page-locking (`page_locks`; elsewhere no pin is
    handed and the piece is pageable); every load uploads it from there (`upload_held`), the container untouched."""
    if piece.host is None:
        host = read()
        block = in_one_block(host)
        pin = (lambda _host: register_block(block)) if block is not None and page_locks(device) else None
        piece.keep(host, host_bytes(host), pin)
    return upload_held(piece.host, device, piece.pinned)
