"""
TilingEngine - Universal Tiled Execution for Spatial Components. The Triton branch's: it tiles the library's tensors
(`nbxtensor`, zero torch). The PyTorch branch's twin (`neurobrix.pytorch.core.module.tiling_engine`) tiles torch's.

Splits large spatial inputs into overlapping tiles, executes each tile through
the component's fixed-size compiled graph, and stitches results using
accumulate-and-divide averaging.

ZERO SEMANTIC: No domain knowledge. Handles any 4D spatial tensor [B, C, H, W].
ZERO HARDCODE: All parameters derived from graph.json + profile.json.
ZERO FALLBACK: Crashes if config is incomplete.

Supports:
- VAE decoders (Sana 4K DC-AE: window attention seam artifacts)
- Upscalers (Swin2SR, Real-ESRGAN: trained at 64x64, must handle arbitrary)
- Any spatial component built at fixed resolution

Algorithm: Accumulate-and-divide (SwinIR/Swin2SR pattern)
- Each tile contributes weight=1 to output accumulator
- Overlapping pixels get averaged (sum / count)
- Proven across window-attention models, numerically stable
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import nbxtensor
from neurobrix.triton import tiling_sizes as _tiling_sizes   # the Triton branch's own sizes (red line R34)
from neurobrix.core.runtime.tensor_compat import is_nbx_tensor as _is_nbx_tensor

logger = logging.getLogger(__name__)


def _refuse(what: str, x: Any) -> None:
    raise TypeError(f"ZERO FALLBACK: the Triton branch's {what} takes the library's tensors, not {type(x).__name__}")


class TilingEngine:
    """
    Universal tiled execution engine for spatial components.

    Tiles large inputs into overlapping patches at build size,
    executes each tile, then blends via accumulate-and-divide.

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
            trace_size: Spatial size the graph was built at (e.g., 128 for 128x128)
            overlap: Overlap between tiles in input space (e.g., 16)
            scale_factor: Output/input spatial ratio (e.g., 32 for DC-AE, 4 for Swin2SR x4)
            window_alignment: Tile positions must align to this (e.g., 8 for window_size=8)
            tile_size: Actual tile size for execution. When graph has symbolic spatial
                      dims, this can be smaller than trace_size. Defaults to trace_size.
            t_tile: Temporal tile extent (input/latent frames) for 5D video inputs.
                    None (default) = temporal axis carried through unchanged - the
                    pre-D2 behavior, byte-identical. Only valid for components whose
                    temporal input->output map is LINEAR (t_out = t_scale * t_in,
                    e.g. Allegro 4*s1): independent temporal tiles then place at
                    t_scale*pos exactly like spatial tiles at scale_factor*pos.
                    Components with an AFFINE causal map (f*(t-1)+1: CogVideoX/Wan/
                    Mochi - the first latent frame decodes to ONE pixel frame) must
                    NOT get a t_tile: a mid-clip tile would re-apply the clip-start
                    semantics and misalign by f-1 frames. Prism reads the map from
                    the graph symbolics and only emits t_tile for the linear class.
            t_overlap: Temporal overlap between tiles in input frames.
            t_scale: Temporal output/input ratio (e.g. 4 for Allegro).
            downscale: D2-ENCODER direction. False (default) = the upsampling
                    law above, byte-identical. True = the component DOWNSAMPLES
                    (VAE encoder: pixel video -> latent, output = input /
                    ratio). Tiles still live in INPUT space and outputs still
                    blend by accumulate/divide; only the placement law flips
                    (output position = input position // ratio). Tile size,
                    stride and overlap are kept on the ratio lattice so every
                    tile's latent lands exactly on the global latent grid.
                    scale_factor / t_scale are then the input/output
                    compression ratios (e.g. 8 and 4 for a 3D video VAE).
                    Prism emits this only for the LINEAR-DOWN temporal class
                    (t_out = t_in / t_scale exactly - causal encoders decline,
                    same doctrine as the decode-side gate).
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
        (no 4D spatial input, no upscale/decoder config).

        Args:
            graph_path: Path to component's graph.json
            profile_path: Path to component's profile.json

        Returns:
            TilingEngine instance, or None if tiling not applicable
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
        # --- Step 1: Read build size from graph input shape ---

        input_ids = graph.get("input_tensor_ids", [])
        tensors = graph.get("tensors", {})

        # NBX SYMBOLIC SHAPES - MASTER CONTRACT
        # ────────────────────────────────────────────────────────────────
        # The build-toolchain builder marks dims that the runtime can rebind as symbolic
        # in `tensor["symbolic_shape"]["dims"]`. CompiledSequence's symbol
        # binding pass adapts every consumer op to the actual runtime
        # shape, so a graph with symbolic spatial dims is spatial-adaptive
        # by construction and does NOT need TilingEngine.
        #
        # TilingEngine is for graphs with FULLY-CONCRETE spatial shapes
        # (typical: pure tile-only models like Swin2SR upscalers, or any
        # graph that hardcodes patch grids / spatial buffers).
        #
        # Reading only `tensor["shape"]` (the concrete build value) and
        # ignoring `tensor["symbolic_shape"]` is THE pattern that produced
        # the Sana 4Kpx triton crash - TilingEngine activated on a DC-AE
        # VAE whose H/W are symbolic, fed an NBXTensor into the torch-only
        # accumulator path, and TypeError'd. The fix is upstream: never
        # instantiate TilingEngine for spatial-adaptive graphs.
        #
        # See docs/architecture/symbolic-shapes-contract.md for the full
        # contract and why every site that inspects an NBX graph shape
        # must consult symbolic_shape before drawing conclusions from the
        # concrete build value.
        for input_id in input_ids:
            tensor = tensors.get(str(input_id), {})
            symbolic_dims = tensor.get("symbolic_shape", {}).get("dims", [])
            if not symbolic_dims:
                continue
            # Spatial dims start at index 2 (skip batch and channels).
            # 4D NCHW: indices 2 (H), 3 (W). 5D NCDHW: 2 (D), 3 (H), 4 (W).
            for idx in range(2, len(symbolic_dims)):
                dim_spec = symbolic_dims[idx]
                if isinstance(dim_spec, dict) and dim_spec.get("type") == "symbol":
                    return None  # spatial-adaptive graph - no tiling

        build_size = None
        for input_id in input_ids:
            tensor = tensors.get(str(input_id), {})
            shape = tensor.get("shape", [])
            # Spatial input is [B, C, H, W] (4D) or [B, C, T, H, W] (5D video).
            # H is the second-to-last axis in both layouts - tiling is over the
            # trailing (H, W) pair, the temporal axis carried through.
            if len(shape) in (4, 5):
                build_size = shape[-2]
                break

        if build_size is None:
            # No 4D/5D spatial input - tiling not applicable
            return None

        # --- Downsampler guard (data-driven, no name/family match) ---
        # A component whose OUTPUT spatial extent is smaller than its INPUT
        # (a VAE *encoder*: image -> compressed latent) does not overflow VRAM
        # on its output and must never be driven by this engine. The accumulate
        # path assembles tiles at the component's UPSCALE (output > input); fed
        # a downsampler it tries to fill an upscale-sized accumulator with the
        # small encoded tiles -> shape mismatch (CogVideoX-5b-I2V vae_encoder:
        # 264 vs 4 at the W axis). Tiling reduces an UPSAMPLER's output-side
        # peak; a downsampler's peak is its input-resolution conv, owned by
        # operation split (Prism), not this component tiler.
        #
        # D2-ENCODER: the ENCODE direction (downscale=True, output = input /
        # ratio) is supported by this engine but is PLAN-GATED ONLY - Prism's
        # solver emits a component_tiling spec when the encoder's profiled
        # activation overflows the budget AND its temporal map is in the
        # LINEAR-DOWN class. This auto-detect path has no overflow knowledge
        # (an encoder that fits must run untiled), so the guard stays.
        out_spatial = None
        for oid in graph.get("output_tensor_ids", []):
            osh = tensors.get(str(oid), {}).get("shape", [])
            if len(osh) in (4, 5):
                out_spatial = osh[-2]
                break
        if out_spatial is not None and out_spatial < build_size:
            return None  # downsampler (encoder) - not a tiling target

        # --- Step 2: Read scale factor and window config from profile ---

        config = profile.get("config", {})

        # Scale factor: upscale (upscalers) or compression ratio (VAE decoders)
        scale_factor = config.get("upscale")

        if scale_factor is None:
            # Try VAE compression ratio from decoder blocks
            decoder_blocks = config.get("decoder_block_out_channels")
            if decoder_blocks:
                scale_factor = 2 ** (len(decoder_blocks) - 1)

        if scale_factor is None:
            # No scale/compression info - tiling not applicable
            return None

        # Window alignment (for window-attention models)
        from neurobrix.core.config.container_contract import window_alignment_of
        window_alignment = window_alignment_of(config)

        # Overlap: the TilingEngine's proportional law (`tiling_sizes.spatial_overlap`)
        overlap = _tiling_sizes.spatial_overlap(build_size)

        # Align overlap to window_alignment
        if window_alignment > 1:
            overlap = ((overlap + window_alignment - 1) // window_alignment) * window_alignment

        logger.debug(
            f"[TilingEngine] Data-driven init: trace_size={build_size}, "
            f"scale_factor={scale_factor}, overlap={overlap}, "
            f"window_alignment={window_alignment}"
        )

        return cls(
            build_size=build_size,
            overlap=overlap,
            scale_factor=scale_factor,
            window_alignment=window_alignment,
        )

    def should_tile(self, input_tensor: Any) -> bool:
        """
        Check if input requires tiling.

        Returns True when input spatial dimensions exceed tile size.
        When tile_size < trace_size (symbolic spatial graphs), this enables
        tiling even when input matches build size - producing overlapping
        tiles that eliminate grid artifacts via accumulate-and-divide blending.

        Both directions trigger on the INPUT extents: tile_size / t_tile are
        input-space in upscale AND downscale (D2-ENCODER) modes - for an
        encoder the oversized side IS the pixel input, so no direction
        branch is needed here.

        Args:
            input_tensor: Input tensor [B, C, H, W] (4D) or [B, C, T, H, W]
                (5D video - spatial tiling over the trailing H, W; the temporal
                axis T is carried through each tile unchanged, the only safe
                option for a causal 3D VAE where frames have cross-dependencies).

        Returns:
            True if input is larger than tile size on either spatial axis
        """
        if input_tensor.dim() not in (4, 5):
            return False

        # Spatial axes are always the trailing two (H, W) for both 4D NCHW
        # and 5D NCDHW. Tiling is dimension-agnostic on the trailing pair.
        height, width = input_tensor.shape[-2], input_tensor.shape[-1]
        if height > self.tile_size or width > self.tile_size:
            return True
        # Temporal axis (5D only, when Prism sized a temporal tile - D2)
        if self.t_tile is not None and input_tensor.dim() == 5:
            return input_tensor.shape[2] > self.t_tile
        return False

    def tiled_execute(
        self,
        input_tensor: Any,
        execute_fn: Callable[[Any], Any],
    ) -> Any:
        """
        Execute component on tiled input with accumulate-and-divide blending.

        Algorithm (SwinIR/Swin2SR pattern):
        1. Compute tile positions with overlap (stride < trace_size)
        2. For each position, extract tile (pad if at edge)
        3. Execute tile through component
        4. Accumulate result into output buffer, increment weight
        5. Divide output by weight → averaged where tiles overlap

        Args:
            input_tensor: Input tensor [B, C, H, W]
            execute_fn: Function to execute a single tile: fn(tile) -> result

        Returns:
            Blended output tensor [B, C_out, H*scale, W*scale]
        """
        # Trailing two dims are H, W (4D NCHW or 5D NCDHW). Leading dims
        # (B, C[, T]) are carried through each tile unchanged - except the
        # temporal axis when a t_tile is set (D2): T is then tiled like the
        # spatial axes, valid only for the LINEAR temporal map class
        # (t_out = t_scale * t_in; Prism gates on the graph symbolics).
        height, width = input_tensor.shape[-2], input_tensor.shape[-1]
        sf = self.scale_factor
        ts = self.tile_size
        temporal = self.t_tile is not None and input_tensor.dim() == 5
        t_extent = input_tensor.shape[2] if temporal else None
        down = self.downscale

        if down:
            # ZERO FALLBACK: encoder inputs must sit on the compression
            # lattice - the same divisibility the untiled encoder requires.
            # Off-lattice extents would shift every tile's latent grid.
            if height % sf or width % sf:
                raise ValueError(
                    f"[TilingEngine] downscale input spatial extents "
                    f"({height}, {width}) are not multiples of the "
                    f"compression ratio {sf}")
            if temporal and t_extent % self.t_scale:
                raise ValueError(
                    f"[TilingEngine] downscale input temporal extent "
                    f"{t_extent} is not a multiple of the temporal "
                    f"compression ratio {self.t_scale}")

        # Compute tile positions
        h_positions, w_positions = self._compute_tile_positions(height, width)
        t_positions = (
            self._compute_axis_positions(t_extent, self.t_tile, self.t_stride)
            if temporal else [None]
        )

        # Execute first tile to determine the output's leading dims: C_out
        # for 4D, (C_out, T_out) for 5D video - the graph produces the full
        # temporal extent per spatial tile (a spatial tile is a full causal
        # decode at reduced H, W). Under temporal tiling the first tile's
        # T_out covers t_scale * t_tile only; the accumulator's temporal
        # extent is the full t_scale * T.
        first_result = execute_fn(self._extract_tile(input_tensor, h_positions[0], w_positions[0], t_positions[0]))

        # Output accumulators. lead_dims = first_result minus its trailing
        # (h, w); spatial replaced by the full output (out_h, out_w). Weight
        # carries C=1 so it broadcasts across the channel (and temporal) axes.
        # Under temporal tiling the T axis of both accumulators is the FULL
        # output extent and the weight carries the real T (tiles overlap on T,
        # so the weight must count per-frame contributions - it cannot
        # broadcast a size-1 T).
        if down:
            out_h = height // sf
            out_w = width // sf
        else:
            out_h = height * sf
            out_w = width * sf
        lead_dims = list(first_result.shape[:-2])          # [B, C_out] | [B, C_out, T_out]
        if temporal and down:
            # D2-ENCODER: latent temporal extent = input frames / ratio; the
            # output layout may permute T off axis 2 (t_axis_out from the
            # graph symbolics - Allegro encodes to [B, T, C, H, W]). The
            # weight carries the real T at that axis and size-1 everywhere
            # else in the lead so it broadcasts on the final divide.
            out_t = t_extent // self.t_scale
            lead_dims[self.t_axis_out] = out_t             # full latent extent
            out_shape = [*lead_dims, out_h, out_w]
            weight_shape = ([lead_dims[0]]
                            + [lead_dims[i] if i == self.t_axis_out else 1
                               for i in range(1, len(lead_dims))]
                            + [out_h, out_w])
        elif temporal:
            out_t = t_extent * self.t_scale
            lead_dims[2] = out_t                           # full temporal extent
            out_shape = [*lead_dims, out_h, out_w]
            weight_shape = [lead_dims[0], 1, out_t, out_h, out_w]
        else:
            out_shape = [*lead_dims, out_h, out_w]
            weight_shape = [lead_dims[0], 1, *lead_dims[2:], out_h, out_w]

        # The blend's accumulators live where the tiles compute (first_result's device, not the input's: under
        # component_placement the two can differ). Each tiled axis: every tile's output start, a tile's output length.
        def _out(p: int, scale: int) -> int:
            return p // scale if down else p * scale
        axes = [(-2, [_out(p, sf) for p in h_positions], _out(ts, sf)),
                (-1, [_out(p, sf) for p in w_positions], _out(ts, sf))]
        if temporal:     # tiled in time only for a LINEAR temporal map (Prism's gate): a causal decoder never is
            axes.append((self.t_axis_out if down else 2, [_out(p, self.t_scale) for p in t_positions],
                         _out(self.t_tile, self.t_scale)))
        blend = nbxtensor.tuning.TileBlend(first_result, out_shape, weight_shape, axes)
        tile_count = 0
        for it, t in enumerate(t_positions):
            for iy, y in enumerate(h_positions):
                for ix, x in enumerate(w_positions):
                    result = first_result if tile_count == 0 else execute_fn(self._extract_tile(input_tensor, y, x, t))
                    blend.add(result, (iy, ix, it) if temporal else (iy, ix))
                    tile_count += 1
        logger.debug(f"[TilingEngine] Processed {tile_count} tiles, output shape {tuple(out_shape)}")
        return blend.result()

    def _compute_tile_positions(self, height: int, width: int) -> Tuple[List[int], List[int]]:
        """
        Compute tile start positions with overlap.

        Creates a grid of positions where stride < trace_size,
        ensuring the last tile reaches the boundary.

        Args:
            height: Input height in input space
            width: Input width in input space

        Returns:
            (h_positions, w_positions) lists of start coordinates
        """
        ts = self.tile_size
        stride = self.stride
        h_positions = self._compute_axis_positions(height, ts, stride)
        w_positions = self._compute_axis_positions(width, ts, stride)
        return h_positions, w_positions

    @staticmethod
    def _compute_axis_positions(extent: int, tile: int, stride: int) -> List[int]:
        """Start positions along one axis: stride-spaced grid with the last
        tile snapped to the boundary (same law for H, W and T)."""
        positions = list(range(0, max(1, extent - tile + 1), stride))
        last = max(0, extent - tile)
        if not positions or positions[-1] != last:
            positions.append(last)
        return positions

    def _extract_tile(
        self, input_tensor: Any, y: int, x: int, t: Optional[int] = None,
    ) -> Any:
        """
        Extract a tile from input tensor, padding if at edge.

        Tiles are tile_size x tile_size. When graph has symbolic spatial dims,
        tile_size can be smaller than trace_size. Otherwise tiles match trace_size.

        Args:
            input_tensor: Input tensor [B, C, H, W] or [B, C, T, H, W]
            y: Start row
            x: Start column
            t: Start frame (5D temporal tiling only; None = full T carried).
               Temporal edge tiles are boundary-snapped by position (never
               padded): temporal tiling requires a symbolic-T graph, which
               accepts any tile extent - and t_positions guarantees
               t + t_tile <= T by construction.

        Returns:
            Tile tensor [B, C, tile_size, tile_size] (+ leading T slice for 5D)
        """
        ts = self.tile_size
        starts, sizes = ((t, y, x), (self.t_tile, ts, ts)) if t is not None else ((y, x), (ts, ts))
        if not _is_nbx_tensor(input_tensor):
            _refuse("tiling", input_tensor)
        from nbxtensor.nn.functional import tile_window
        return tile_window(input_tensor, starts, sizes)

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
