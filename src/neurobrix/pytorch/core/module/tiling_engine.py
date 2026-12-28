"""The PyTorch engine's spatial/video tiling (compiled and sequential modes), on torch: `TilingEngine`.
The Triton engine's is its own; a Triton mode reaching this module is refused by name.

TilingEngine - universal tiled execution for spatial components. Splits large spatial inputs into overlapping tiles,
executes each through the component's sequence at build size, then crossfades the results into the whole
(`neurobrix.pytorch.kernels.ops.tiles_torch.TileBlend`).

ZERO SEMANTIC: No domain knowledge. Handles any 4D spatial tensor [B, C, H, W] (and 5D video [B, C, T, H, W]).
ZERO HARDCODE: All parameters derived from graph.json + profile.json, the sizes from the PyTorch branch's own
`neurobrix.pytorch.tiling_sizes`.
ZERO FALLBACK: Crashes if config is incomplete.

Supports:
- VAE decoders (Sana 4K DC-AE: window attention seam artifacts)
- Upscalers (Swin2SR, Real-ESRGAN: trained at 64x64, must handle arbitrary)
- Any spatial component built at fixed resolution
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from neurobrix.pytorch import tiling_sizes
from neurobrix.pytorch.kernels.ops.tiles_torch import TileBlend

logger = logging.getLogger(__name__)


class TilingEngine:
    """
    Universal tiled execution engine for spatial components.

    Tiles large inputs into overlapping patches at build size,
    executes each tile, then blends via a crossfade.

    All parameters are derived from the component's graph and profile.
    """

    def __init__(
        self,
        build_size: int,
        overlap: int,
        scale_factor: int,
        window_alignment: int = 1,
        tile_size: Optional[int] = None,
        t_tile: Optional[int] = None,
        t_overlap: int = 0,
        t_scale: int = 1,
        downscale: bool = False,
        t_axis_out: int = 2,
    ):
        """
        Initialize tiling engine.

        Args:
            build_size: Spatial size the graph was built at (e.g., 128 for 128x128)
            overlap: Overlap between tiles in input space (e.g., 16)
            scale_factor: Output/input spatial ratio (e.g., 32 for DC-AE, 4 for Swin2SR x4)
            window_alignment: Tile positions must align to this (e.g., 8 for window_size=8)
            tile_size: Actual tile size for execution. When graph has symbolic spatial
                      dims, this can be smaller than build_size. Defaults to build_size.
            t_tile: Temporal tile extent (input/latent frames) for 5D video inputs.
                    None (default) = temporal axis carried through unchanged.
                    Only valid for components whose temporal input->output map is
                    LINEAR (t_out = t_scale * t_in, e.g. Allegro 4*s1): independent
                    temporal tiles then place at t_scale*pos exactly like spatial
                    tiles at scale_factor*pos. Components with an AFFINE causal map
                    (f*(t-1)+1: CogVideoX/Wan/Mochi - the first latent frame decodes
                    to ONE pixel frame) must NOT get a t_tile: a mid-clip tile would
                    re-apply the clip-start semantics and misalign by f-1 frames.
                    Prism reads the map from the graph symbolics and only emits
                    t_tile for the linear class.
            t_overlap: Temporal overlap between tiles in input frames.
            t_scale: Temporal output/input ratio (e.g. 4 for Allegro).
            downscale: D2-ENCODER direction. False (default) = the upsampling
                    law above. True = the component DOWNSAMPLES (VAE encoder:
                    pixel video -> latent, output = input / ratio). Tiles still
                    live in INPUT space and outputs still blend; only the
                    placement law flips (output position = input position //
                    ratio). Tile size, stride and overlap are kept on the ratio
                    lattice so every tile's latent lands exactly on the global
                    latent grid. scale_factor / t_scale are then the input/output
                    compression ratios (e.g. 8 and 4 for a 3D video VAE). Prism
                    emits this only for the LINEAR-DOWN temporal class (t_out =
                    t_in / t_scale exactly - causal encoders decline, same
                    doctrine as the decode-side gate).
            t_axis_out: Output axis carrying the temporal extent (downscale
                    mode only; encoders may permute the latent layout, e.g.
                    Allegro's [B, T, C, H, W]). Default 2 = the NCTHW law.
        """
        self.build_size = build_size
        self.tile_size = tile_size if tile_size is not None else build_size
        self.overlap = overlap
        self.scale_factor = scale_factor
        self.window_alignment = window_alignment
        self.t_tile = t_tile
        self.t_scale = t_scale
        self.downscale = downscale
        self.t_axis_out = t_axis_out

        if downscale:
            # D2-ENCODER: stride and overlap must stay on the compression-
            # ratio lattice so every tile position maps to an INTEGRAL
            # latent position (output = position // scale_factor). Prism
            # already sizes tile/overlap on the lattice; this snap is the
            # defensive mirror of the window alignment below.
            unit = max(1, int(scale_factor))
            self.stride = self.tile_size - overlap
            self.stride = max(unit, (self.stride // unit) * unit)
            self.overlap = self.tile_size - self.stride

            if t_tile is not None:
                t_unit = max(1, int(t_scale))
                self.t_stride = max(
                    t_unit, ((t_tile - t_overlap) // t_unit) * t_unit)
                self.t_overlap = t_tile - self.t_stride
            else:
                self.t_stride = None
                self.t_overlap = 0
        else:
            # Stride = tile_size - overlap
            self.stride = self.tile_size - overlap

            # Align stride to window_alignment
            if window_alignment > 1:
                self.stride = (self.stride // window_alignment) * window_alignment
                if self.stride == 0:
                    self.stride = window_alignment

            # Recalculate effective overlap from aligned stride
            self.overlap = self.tile_size - self.stride

            # Temporal stride (no window alignment on the T axis)
            if t_tile is not None:
                self.t_stride = max(1, t_tile - t_overlap)
                self.t_overlap = t_tile - self.t_stride
            else:
                self.t_stride = None
                self.t_overlap = 0

    @classmethod
    def from_component_config(
        cls,
        graph_path: Path,
        profile_path: Path,
    ) -> Optional["TilingEngine"]:
        """
        Create TilingEngine from component's graph and profile.

        DATA-DRIVEN: Reads build size from graph input shape, scale factor
        and window alignment from profile config.

        Returns None if the component has no tiling-relevant config
        (no 4D spatial input, no upscale/decoder config), or when either file is absent.
        """
        if not graph_path.exists() or not profile_path.exists():
            return None
        with open(graph_path, encoding="utf-8") as f:
            graph = json.load(f)
        with open(profile_path, encoding="utf-8") as f:
            profile = json.load(f)
        return cls.from_graph(graph, profile)

    @classmethod
    def from_graph(cls, graph: Dict[str, Any], profile: Dict[str, Any]) -> Optional["TilingEngine"]:
        """`from_component_config` on a graph and a profile already read. Only the graph's `input_tensor_ids`,
        `output_tensor_ids` and those tensors' metadata are read, so the inputs and outputs of the graph suffice
        (the executor keeps them when it reads a graph, before the graph is fused: parsing a 115 419-op graph.json
        again cost 6 s of one core, Qwen3-30B-A3B 2026-10-30)."""
        input_ids = graph.get("input_tensor_ids", [])
        tensors = graph.get("tensors", {})

        # NBX SYMBOLIC SHAPES - MASTER CONTRACT: a graph whose spatial input dims are symbolic
        # (`tensor["symbolic_shape"]["dims"]`) is spatial-adaptive by construction (the sequence's symbol binding
        # adapts every consumer op to the runtime shape) and does NOT need the TilingEngine, which is for graphs
        # with FULLY-CONCRETE spatial shapes (pure tile-only models like Swin2SR upscalers, or any graph that
        # hardcodes patch grids / spatial buffers). Reading only `tensor["shape"]` (the concrete build value)
        # tiled a DC-AE VAE whose H/W are symbolic. See docs/architecture/symbolic-shapes-contract.md.
        if any(_has_symbolic_spatial_dim(tensors.get(str(i), {})) for i in input_ids):
            return None

        # Spatial input is [B, C, H, W] (4D) or [B, C, T, H, W] (5D video): H is the second-to-last axis in both
        # layouts - tiling is over the trailing (H, W) pair, the temporal axis carried through.
        build_size = _first_spatial_extent(tensors, input_ids)
        if build_size is None:
            return None             # no 4D/5D spatial input - tiling not applicable

        # Downsampler guard (data-driven, no name/family match): a component whose OUTPUT spatial extent is
        # smaller than its INPUT (a VAE *encoder*) is never driven by this auto-detect path: the blend assembles
        # tiles at the component's UPSCALE, and a downsampler's peak is its input-resolution conv, owned by op-level
        # tiling (Prism). D2-ENCODER: the ENCODE direction (downscale=True) is PLAN-GATED ONLY - Prism emits a
        # component_tiling spec when the encoder's activation overflows the budget AND its temporal map is in the
        # LINEAR-DOWN class; this path has no overflow knowledge (an encoder that fits must run untiled).
        out_spatial = _first_spatial_extent(tensors, graph.get("output_tensor_ids", []))
        if out_spatial is not None and out_spatial < build_size:
            return None

        config = profile.get("config", {})
        # Scale factor: upscale (upscalers) or compression ratio (VAE decoders)
        scale_factor = config.get("upscale")
        if scale_factor is None:
            decoder_blocks = config.get("decoder_block_out_channels")
            if decoder_blocks:
                scale_factor = 2 ** (len(decoder_blocks) - 1)
        if scale_factor is None:
            return None             # no scale/compression info - tiling not applicable

        # Window alignment (for window-attention models); the overlap is the proportional law, aligned to it.
        from neurobrix.core.config.container_contract import window_alignment_of
        window_alignment = window_alignment_of(config)
        overlap = tiling_sizes.spatial_overlap(build_size)
        if window_alignment > 1:
            overlap = ((overlap + window_alignment - 1) // window_alignment) * window_alignment

        logger.debug(
            f"[TilingEngine] Data-driven init: trace_size={build_size}, "
            f"scale_factor={scale_factor}, overlap={overlap}, "
            f"window_alignment={window_alignment}"
        )
        return cls(build_size=build_size, overlap=overlap, scale_factor=scale_factor,
                   window_alignment=window_alignment)

    def should_tile(self, input_tensor: torch.Tensor) -> bool:
        """
        Check if input requires tiling.

        Returns True when input spatial dimensions exceed tile size.
        When tile_size < build_size (symbolic spatial graphs), this enables
        tiling even when input matches build size - producing overlapping
        tiles that eliminate grid artifacts via the crossfade.

        Both directions trigger on the INPUT extents: tile_size / t_tile are
        input-space in upscale AND downscale (D2-ENCODER) modes.

        Args:
            input_tensor: Input tensor [B, C, H, W] (4D) or [B, C, T, H, W]
                (5D video - spatial tiling over the trailing H, W; the temporal
                axis T is carried through each tile unchanged unless a t_tile is set).

        Returns:
            True if input is larger than tile size on either spatial axis
        """
        if input_tensor.dim() not in (4, 5):
            return False
        height, width = input_tensor.shape[-2], input_tensor.shape[-1]
        if height > self.tile_size or width > self.tile_size:
            return True
        # Temporal axis (5D only, when Prism sized a temporal tile - D2)
        if self.t_tile is not None and input_tensor.dim() == 5:
            return input_tensor.shape[2] > self.t_tile
        return False

    def tiled_execute(
        self,
        input_tensor: torch.Tensor,
        execute_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """
        Execute component on tiled input, the tiles' results crossfaded into the whole.

        1. Compute tile positions with overlap (stride < tile size)
        2. For each position, extract tile (pad if at edge)
        3. Execute tile through component
        4. Place the result in the whole, weighted by its crossfade
        5. Divide the whole by the summed weights

        Args:
            input_tensor: Input tensor [B, C, H, W] (or [B, C, T, H, W])
            execute_fn: Function to execute a single tile: fn(tile) -> result

        Returns:
            Blended output tensor [B, C_out, H*scale, W*scale] (H/scale, W/scale when downscaling)
        """
        # Trailing two dims are H, W (4D NCHW or 5D NCDHW). Leading dims (B, C[, T]) are carried through each tile
        # unchanged - except the temporal axis when a t_tile is set (D2), valid only for the LINEAR temporal map
        # class (Prism gates on the graph symbolics).
        height, width = input_tensor.shape[-2], input_tensor.shape[-1]
        sf = self.scale_factor
        temporal = self.t_tile is not None and input_tensor.dim() == 5
        t_extent = input_tensor.shape[2] if temporal else None
        if self.downscale:
            self._check_on_lattice(height, width, t_extent)

        h_positions, w_positions = self._compute_tile_positions(height, width)
        t_positions = (self._compute_axis_positions(t_extent, self.t_tile, self.t_stride)
                       if temporal else [None])

        # The first tile gives the output's leading dims: C_out for 4D, (C_out, T_out) for 5D video.
        first_result = execute_fn(self._extract_tile(input_tensor, h_positions[0], w_positions[0], t_positions[0]))
        out_shape, weight_shape = self._blend_shapes(first_result, height, width, t_extent)

        # The blend's accumulators live where the tiles compute (first_result's device, not the input's: under
        # component_placement the two can differ). Each tiled axis: every tile's output start, a tile's output length.
        def _out(p: int, scale: int) -> int:
            return p // scale if self.downscale else p * scale
        axes = [(-2, [_out(p, sf) for p in h_positions], _out(self.tile_size, sf)),
                (-1, [_out(p, sf) for p in w_positions], _out(self.tile_size, sf))]
        if temporal:     # tiled in time only for a LINEAR temporal map (Prism's gate): a causal decoder never is
            axes.append((self.t_axis_out if self.downscale else 2, [_out(p, self.t_scale) for p in t_positions],
                         _out(self.t_tile, self.t_scale)))
        blend = TileBlend(first_result, out_shape, weight_shape, axes)
        tile_count = 0
        for it, t in enumerate(t_positions):
            for iy, y in enumerate(h_positions):
                for ix, x in enumerate(w_positions):
                    result = first_result if tile_count == 0 else execute_fn(self._extract_tile(input_tensor, y, x, t))
                    blend.add(result, (iy, ix, it) if temporal else (iy, ix))
                    tile_count += 1
        logger.debug(f"[TilingEngine] Processed {tile_count} tiles, output shape {tuple(out_shape)}")
        return blend.result()

    def _check_on_lattice(self, height: int, width: int, t_extent: Optional[int]) -> None:
        """ZERO FALLBACK: encoder inputs must sit on the compression lattice - the same divisibility the untiled
        encoder requires. Off-lattice extents would shift every tile's latent grid."""
        sf = self.scale_factor
        if height % sf or width % sf:
            raise ValueError(
                f"[TilingEngine] downscale input spatial extents "
                f"({height}, {width}) are not multiples of the "
                f"compression ratio {sf}")
        if t_extent is not None and t_extent % self.t_scale:
            raise ValueError(
                f"[TilingEngine] downscale input temporal extent "
                f"{t_extent} is not a multiple of the temporal "
                f"compression ratio {self.t_scale}")

    def _blend_shapes(self, first_result: torch.Tensor, height: int, width: int,
                      t_extent: Optional[int]) -> Tuple[List[int], List[int]]:
        """(the whole's shape, the summed weights' shape). The lead dims are the first tile's result minus its
        trailing (h, w), the spatial ones the full output. The weight carries C=1 so it broadcasts across the channel
        (and temporal) axes; under temporal tiling the T axis of both is the FULL output extent and the weight
        carries the real T (tiles overlap on T, so the weight counts per-frame contributions)."""
        sf = self.scale_factor
        out_h, out_w = (height // sf, width // sf) if self.downscale else (height * sf, width * sf)
        lead_dims = list(first_result.shape[:-2])          # [B, C_out] | [B, C_out, T_out]
        if t_extent is not None and self.downscale:
            # D2-ENCODER: latent temporal extent = input frames / ratio; the output layout may permute T off axis 2
            # (t_axis_out - Allegro encodes to [B, T, C, H, W]). The weight carries the real T at that axis and
            # size 1 everywhere else in the lead so it broadcasts on the final divide.
            lead_dims[self.t_axis_out] = t_extent // self.t_scale
            weight_shape = ([lead_dims[0]]
                            + [lead_dims[i] if i == self.t_axis_out else 1 for i in range(1, len(lead_dims))]
                            + [out_h, out_w])
        elif t_extent is not None:
            out_t = t_extent * self.t_scale
            lead_dims[2] = out_t                           # full temporal extent
            weight_shape = [lead_dims[0], 1, out_t, out_h, out_w]
        else:
            weight_shape = [lead_dims[0], 1, *lead_dims[2:], out_h, out_w]
        return [*lead_dims, out_h, out_w], weight_shape

    def _compute_tile_positions(self, height: int, width: int) -> Tuple[List[int], List[int]]:
        """(h_positions, w_positions): the tile start positions in input space, stride < tile size, the last tile
        of each axis reaching the boundary."""
        ts = self.tile_size
        stride = self.stride
        return self._compute_axis_positions(height, ts, stride), self._compute_axis_positions(width, ts, stride)

    @staticmethod
    def _compute_axis_positions(extent: int, tile: int, stride: int) -> List[int]:
        """Start positions along one axis: stride-spaced grid with the last
        tile snapped to the boundary (same law for H, W and T)."""
        positions = list(range(0, max(1, extent - tile + 1), stride))
        last = max(0, extent - tile)
        if not positions or positions[-1] != last:
            positions.append(last)
        return positions

    def _extract_tile(self, input_tensor: torch.Tensor, y: int, x: int, t: Optional[int] = None) -> torch.Tensor:
        """
        The tile at (y, x) (and frame t), tile_size x tile_size on H, W: sliced, edge-replicated on H, W where the
        tensor ends (`replicate` takes one pad pair per spatial dim of the rank: 6 values for a 5-D tile, time never
        padded), made CONTIGUOUS - a slice strides across its parent's rows, and a flat-indexed kernel handed it
        reads the wrong addresses (the Sana 4Kpx conv::55 incident).

        t: start frame (5D temporal tiling only; None = full T carried). Temporal edge tiles are boundary-snapped by
        position (never padded): temporal tiling requires a symbolic-T graph, which accepts any tile extent - and
        the temporal positions guarantee t + t_tile <= T by construction.
        """
        ts = self.tile_size
        starts, sizes = ((t, y, x), (self.t_tile, ts, ts)) if t is not None else ((y, x), (ts, ts))
        lead = input_tensor.dim() - len(starts)
        tile = input_tensor[(slice(None),) * lead + tuple(slice(s, s + n) for s, n in zip(starts, sizes))]
        pad_h, pad_w = ts - tile.shape[-2], ts - tile.shape[-1]
        if pad_h or pad_w:
            pads = (0, pad_w, 0, pad_h, 0, 0) if tile.dim() == 5 else (0, pad_w, 0, pad_h)
            tile = F.pad(tile, pads, mode='replicate')
        return tile.contiguous()

    def __repr__(self) -> str:
        return (
            f"TilingEngine("
            f"trace_size={self.build_size}, "
            f"tile_size={self.tile_size}, "
            f"stride={self.stride}, "
            f"overlap={self.overlap}, "
            f"scale_factor={self.scale_factor}, "
            f"window_alignment={self.window_alignment}"
            + (f", t_tile={self.t_tile}, t_stride={self.t_stride}, "
               f"t_scale={self.t_scale}" if self.t_tile is not None else "")
            + (f", downscale=True, t_axis_out={self.t_axis_out}"
               if self.downscale else "")
            + ")"
        )


def _has_symbolic_spatial_dim(tensor: Dict[str, Any]) -> bool:
    """Whether a graph tensor declares a symbol on a spatial axis (index 2 on: 4D NCHW H, W; 5D NCDHW D, H, W)."""
    symbolic_dims = tensor.get("symbolic_shape", {}).get("dims", [])
    return any(isinstance(d, dict) and d.get("type") == "symbol" for d in symbolic_dims[2:])


def _first_spatial_extent(tensors: Dict[str, Any], ids) -> Optional[int]:
    """The H (second-to-last) extent of the first 4D / 5D tensor among `ids`, None when there is none."""
    for tid in ids:
        shape = tensors.get(str(tid), {}).get("shape", [])
        if len(shape) in (4, 5):
            return shape[-2]
    return None
