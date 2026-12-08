"""Band-streamed residual chain — the PyTorch engine's, on torch (the Triton engine has its own): the sentinel a chain
intermediate answers, the chain weights read from the DAG and the executor's weights, and the band-streamed compute.

The chain pattern (detected by `OpLevelTilingEngine._detect_residual_chains`, validated on Sana 4Kpx VAE DC-AE blocks):

    T_base (fork output)
      |
      |--- (chain): conv -> silu -> conv -> permute -> rms_norm -> add -> permute
      |
      +--- merge_add: chain_output + T_base = output

Band by band along H: T_base sliced with the conv halo, the chain run on the band, the halo trimmed, the band added
into T_base in place. Live footprint per band: T_base (full) + ~1 band intermediate.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


class ChainSentinel:
    """Zero-allocation sentinel returned by chain intermediate interceptors. Carries no real data — the merge
    interceptor reads the precomputed merge output from the chain registry."""

    __slots__ = ("chain_id", "shape", "dtype", "device")

    def __init__(self, chain_id, shape, dtype, device):
        self.chain_id = chain_id
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device

    @property
    def ndim(self):
        return len(self.shape)

    def nbytes(self) -> int:
        """The bytes held: none (a slot's value answers one call, whatever it is)."""
        return 0

    def __repr__(self):
        return f"ChainSentinel(chain_id={self.chain_id}, shape={self.shape})"


def _arg_ints(arg) -> Optional[List[int]]:
    """The ints of a `list` argument of the DAG, None for any other argument."""
    if isinstance(arg, dict) and arg.get("type") == "list":
        return [int(v) if isinstance(v, int) else int(v.get("value", 1)) for v in arg.get("value", [])]
    return None


def _arg_scalar(arg) -> Any:
    """The value of a `scalar` argument of the DAG, None for any other argument."""
    if isinstance(arg, dict) and arg.get("type") == "scalar":
        return arg.get("value")
    return None


def _param(tid: Any, weights: Dict[str, Any]) -> Tuple[bool, Any]:
    """(whether `tid` names a `param::` weight, that weight or None when the executor holds none of the name)."""
    if isinstance(tid, str) and tid.startswith("param::"):
        return True, weights.get(tid[len("param::"):])
    return False, None


def _conv_entry(op: Dict[str, Any], weights: Dict[str, Any], out: Dict[str, Any], n: int) -> bool:
    """Fill conv `n`'s weight, bias, stride, padding, dilation and groups; False when its weight is not held."""
    in_tids = op.get("input_tensor_ids", [])
    if len(in_tids) >= 2:                       # input_tensor_ids: [activation, weight, optional bias]
        named, w = _param(in_tids[1], weights)
        if named:
            if w is None:
                return False
            out[f"conv{n}_weight"] = w
    if len(in_tids) >= 3:
        named, b = _param(in_tids[2], weights)
        if named:
            out[f"conv{n}_bias"] = b
    # args: [act, w, b, stride, padding, dilation, transposed, output_padding, groups]
    args = op.get("attributes", {}).get("args", [])
    for i, key in ((3, "stride"), (4, "padding"), (5, "dilation")):
        if len(args) >= i + 1:
            v = _arg_ints(args[i])
            if v:
                out[f"conv{n}_{key}"] = v
    if len(args) >= 9:
        v = _arg_scalar(args[8])
        if isinstance(v, int):
            out[f"conv{n}_groups"] = v
    return True


def _norm_entry(op: Dict[str, Any], weights: Dict[str, Any], out: Dict[str, Any]) -> bool:
    """Fill the rms_norm's weight and eps; False when its weight is not held."""
    in_tids = op.get("input_tensor_ids", [])
    if len(in_tids) >= 2:
        named, w = _param(in_tids[1], weights)
        if named:
            if w is None:
                return False
            out["norm_weight"] = w
    for arg in op.get("attributes", {}).get("args", []):
        if isinstance(arg, dict) and arg.get("type") == "scalar":
            v = arg.get("value")
            if isinstance(v, float):
                out["norm_eps"] = v
                break
    return True


def _permute_entry(op: Dict[str, Any], out: Dict[str, Any]) -> None:
    """Record the chain's NCHW -> NHWC or NHWC -> NCHW permutation."""
    args = op.get("attributes", {}).get("args", [])
    if len(args) >= 2 and isinstance(args[1], dict) and args[1].get("type") == "list":
        perm = [int(v.get("value", 0)) if isinstance(v, dict) else int(v) for v in args[1].get("value", [])]
        if perm == [0, 2, 3, 1]:
            out["permute_forward"] = perm
        elif perm == [0, 3, 1, 2]:
            out["permute_backward"] = perm


def resolve_chain_weights(chain_spec: Dict[str, Any], dag: Dict[str, Any], weights: Dict[str, Any]) -> Dict[str, Any]:
    """The weight tensors and arguments each chain op needs, shaped for `band_streamed_chain_torch`: the chain ops'
    `param::*` inputs (from the DAG) taken from the executor's `weights`, their convolution / norm / permutation
    arguments from the DAG. `{}` when a required weight cannot be resolved (the caller refuses the chain by name)."""
    ops = dag.get("ops", {})
    out: Dict[str, Any] = {
        "conv1_weight": None, "conv1_bias": None,
        "conv1_padding": [1, 1], "conv1_stride": [1, 1],
        "conv1_dilation": [1, 1], "conv1_groups": 1,
        "conv2_weight": None, "conv2_bias": None,
        "conv2_padding": [1, 1], "conv2_stride": [1, 1],
        "conv2_dilation": [1, 1], "conv2_groups": 1,
        "norm_weight": None, "norm_eps": 1e-6,
        "post_norm_bias": None,
        "permute_forward": [0, 2, 3, 1],
        "permute_backward": [0, 3, 1, 2],
    }
    conv_idx = 0
    for uid in chain_spec["chain_uids"]:
        op = ops.get(uid, {})
        op_type = op.get("op_type", "")
        if op_type == "aten::convolution":
            if not _conv_entry(op, weights, out, conv_idx + 1):
                return {}
            conv_idx += 1
        elif op_type == "custom::rms_norm":
            if not _norm_entry(op, weights, out):
                return {}
        elif op_type == "aten::add":
            # the post-rms_norm bias add, a learnable shift: input_tensor_ids [activation, bias_param]
            in_tids = op.get("input_tensor_ids", [])
            if len(in_tids) >= 2:
                named, b = _param(in_tids[1], weights)
                if named:
                    out["post_norm_bias"] = b
        elif op_type == "aten::permute":
            _permute_entry(op, out)
    if out["conv1_weight"] is None or out["conv2_weight"] is None:
        return {}
    return out


def band_streamed_chain_torch(
    t_base: torch.Tensor,
    chain_weights: Dict[str, Any],
    tile_factor: int,
    halo: int,
) -> torch.Tensor:
    """Execute the residual chain band-by-band, write result IN-PLACE
    into T_base's buffer, return T_base.

    t_base: [N, C, H, W] NCHW, the fork tensor (residual base). MODIFIED
        in place to hold the merge output. Caller's view of T_base is
        invalidated; the returned tensor is the merge output.
    chain_weights: dict from `resolve_chain_weights`.
    tile_factor: number of bands along H.
    halo: rows of halo on each side per band (sum of conv halo radii).

    The chain is hard-coded to the validated pattern:
      conv1 → silu → conv2 → permute(NCHW→NHWC) → rms_norm → bias_add →
      permute(NHWC→NCHW)
    Then add to T_base IN PLACE = output.

    Correctness invariant: a `halo_carry` buffer holds the rows the
    NEXT band needs as its top halo, captured before the current band
    overwrites them. The first band uses T_base directly (no top halo
    has been overwritten yet).

    Memory: T_base full (in-place), halo_carry tiny (halo × W × C × dt
    bytes ≪ 1 MiB for 4Kpx scales), band transient ~ 1 / tile_factor of
    the full intermediate size. No full-output allocation.

    Returns: t_base (modified in place).
    """
    N, C, H, W = t_base.shape
    band_h = (H + tile_factor - 1) // tile_factor  # ceil division

    halo_carry: Optional[torch.Tensor] = None

    for i in range(tile_factor):
        h_start = i * band_h
        h_end = min((i + 1) * band_h, H)
        if h_start >= h_end:
            break

        h_in_start = max(0, h_start - halo)
        h_in_end = min(H, h_end + halo)

        # Build the input band: top halo from halo_carry if any rows in
        # the top-halo region have been overwritten by previous bands;
        # rest from T_base. `.contiguous()` so the conv reads a packed
        # layout.
        if halo_carry is not None and h_in_start < h_start:
            top_size = h_start - h_in_start
            # halo_carry has the most recent `halo` rows of original T_base
            # right before they were overwritten. We need the LAST top_size
            # of them.
            top_band = halo_carry[:, :, -top_size:, :]
            rest_band = t_base[:, :, h_start:h_in_end, :]
            band = torch.cat([top_band, rest_band], dim=2).contiguous()
            del top_band, rest_band
        else:
            band = t_base[:, :, h_in_start:h_in_end, :].contiguous()

        # Save original rows that the NEXT band will need as its top halo,
        # BEFORE we overwrite them. The save is the last `halo` rows of
        # [h_start:h_end]; clone to detach from t_base storage.
        if i + 1 < tile_factor:
            halo_save_size = min(halo, h_end - h_start)
            halo_carry = t_base[:, :,
                                h_end - halo_save_size:h_end, :].clone()

        # conv1 (cast weights once per band for consistency with band's
        # dtype; PyTorch caches weight conversions in practice but the
        # wrapper stays explicit to avoid silent dtype drift).
        w1 = chain_weights["conv1_weight"]
        b1 = chain_weights["conv1_bias"]
        if w1.dtype != band.dtype:
            w1 = w1.to(band.dtype)
        if b1 is not None and b1.dtype != band.dtype:
            b1 = b1.to(band.dtype)
        new_band = F.conv2d(
            band, w1, b1,
            stride=tuple(chain_weights["conv1_stride"]),
            padding=tuple(chain_weights["conv1_padding"]),
            dilation=tuple(chain_weights["conv1_dilation"]),
            groups=chain_weights["conv1_groups"],
        )
        del band  # free conv1 input as soon as F.conv2d has it captured
        band = new_band

        # silu in-place
        band = F.silu(band, inplace=True)

        # conv2
        w2 = chain_weights["conv2_weight"]
        b2 = chain_weights["conv2_bias"]
        if w2.dtype != band.dtype:
            w2 = w2.to(band.dtype)
        if b2 is not None and b2.dtype != band.dtype:
            b2 = b2.to(band.dtype)
        new_band = F.conv2d(
            band, w2, b2,
            stride=tuple(chain_weights["conv2_stride"]),
            padding=tuple(chain_weights["conv2_padding"]),
            dilation=tuple(chain_weights["conv2_dilation"]),
            groups=chain_weights["conv2_groups"],
        )
        del band
        band = new_band

        # permute NCHW → NHWC (contiguous needed for the last-dim reduction)
        band = band.permute(*chain_weights["permute_forward"]).contiguous()

        # rms_norm along last dim (feature dim, per-pixel) — stay in
        # band's dtype throughout. PyTorch's bf16 rms is good enough for
        # diffusion VAE (the reference 32g run uses bf16 end-to-end and
        # produces coherent images). Avoiding the fp32 cast saves a
        # full intermediate per band.
        norm_w = chain_weights["norm_weight"]
        eps = float(chain_weights.get("norm_eps", 1e-6))
        if norm_w.dtype != band.dtype:
            norm_w = norm_w.to(band.dtype)
        rms = band.pow(2).mean(dim=-1, keepdim=True).add(eps).rsqrt()
        band = band.mul(rms).mul_(norm_w)
        del rms

        # bias add (post-norm shift), in-place when possible
        post_bias = chain_weights.get("post_norm_bias")
        if post_bias is not None:
            if post_bias.dtype != band.dtype:
                post_bias = post_bias.to(band.dtype)
            band = band.add_(post_bias)

        # permute NHWC → NCHW
        band = band.permute(*chain_weights["permute_backward"]).contiguous()

        # Trim halo and merge IN PLACE into T_base rows [h_start:h_end].
        # `t_base[h_start:h_end]` is the LAST consumer of original T_base
        # in this region (top halo for band i+1 was saved into halo_carry
        # above), so writing back here is correctness-safe.
        trim_top = h_start - h_in_start
        trim_h = h_end - h_start
        band_out = band[:, :, trim_top:trim_top + trim_h, :]
        t_base[:, :, h_start:h_end, :].add_(band_out)
        del band, band_out

    return t_base
