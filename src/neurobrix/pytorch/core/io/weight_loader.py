"""
Weight Loader for NeuroBrix Executor.

Loads weights from .nbx files directly to GPU.
Supports sharded weights (multiple blocks).

ZERO HARDCODE: All paths from shard_map, no assumptions.
ZERO FALLBACK: Missing file = explicit error, not silent skip.
ZERO CPU BOTTLENECK: Uses cache + direct GPU loading.

PERFORMANCE OPTIMIZATION:
  OLD: ZIP → temp file → CPU RAM → GPU = slow, ~0.33 GB/s
  NEW: Cache → CPU mmap → pinned DMA (non-blocking) → batch sync = fast

NBX Support:
- Uses weights_index.json as SOURCE OF TRUTH for tensor names
- Tensors stored with NeuroTax normalized keys
- Semantic metadata available for optimization hints
"""

import os
import json
import zipfile
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from typing import Set
import torch

try:
    from safetensors.torch import load_file as safetensors_load_file
    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False
    safetensors_load_file = None  # type: ignore

# Import cache system
try:
    from neurobrix.nbx.cache import ensure_extracted, get_cache
    HAS_CACHE = True
except ImportError:
    HAS_CACHE = False
    ensure_extracted = None  # type: ignore
    get_cache = None  # type: ignore


# Paths patterns to search for weights_index.json
WEIGHTS_INDEX_PATTERNS = [
    "components/{component}/weights_index.json",
    "{component}/weights_index.json",
    "weights/{component}/weights_index.json",
]

# PARALLEL LOADING: the shards are read by the process's weight reader (core.workspace), whose
# parallel reads start at one and grow by their own measure on this load
from neurobrix.core.workspace import (
    weight_reader as _weight_reader, apply_host_mmap_threshold, apply_host_huge_pages,
    pinned_uploads_in_flight as _pinned_in_flight)
#: Non-blocking uploads one loader worker keeps outstanding (`_load_with_pinned_dma`, system.yml
#: io.pinned_uploads_in_flight): the pinned host bytes of a load are bounded by workers x this.
PINNED_IN_FLIGHT = _pinned_in_flight()

# Centralized dtype conversion - single source of truth
from neurobrix.core.device_utils import device_sync
from neurobrix.pytorch.core.runtime.torch_allocator import require_compiled_torch
from neurobrix.pytorch.core.dtype.converter import safe_dtype_convert
# The absent-weight rule and the safetensors header reader: the container layer's, torch-free -
# one rule and one message for both engines and the validator (R30).
from neurobrix.nbx.weight_presence import (
    AbsentWeightError, absent_weights, refuse_absent_weights, read_safetensors_header,
    read_safetensors_header_from,
)


def listed_files(root) -> List[str]:
    """Every file under an extracted container, as ZIP-style forward-slash paths. os.walk follows a linked directory
    (a container whose components/ is a symlink into a shared store); Path.rglob does not, and the compiled load found
    no weight file there."""
    root = Path(root)
    return [(Path(d) / n).relative_to(root).as_posix() for d, _, names in os.walk(root, followlinks=True) for n in names]


class WeightLoader:
    """
    Loads model weights from .nbx container.

    ZERO HARDCODE: Device assignments from Prism shard_map.
    ZERO FALLBACK: Missing files raise explicit errors.

    NBX: Uses weights_index.json as source of truth for tensor names.

    Usage:
        loader = WeightLoader("/path/to/model.nbx")
        weights = loader.load_component("transformer", device="cuda:0")
        loader.close()
    """

    def __init__(self, nbx_path: str, use_cache: bool = True):
        """
        Initialize loader with .nbx file path.

        Args:
            nbx_path: Path to .nbx file
            use_cache: Use extracted cache for fast loading (default: True)

        Raises:
            FileNotFoundError: If nbx_path does not exist
        """
        # Each tensor's host temporaries are freed as the next is read: they must go back to the OS.
        apply_host_mmap_threshold()
        apply_host_huge_pages()     # and a fragmented host never compacts under them
        self.nbx_path = Path(nbx_path)
        if not self.nbx_path.exists():
            raise FileNotFoundError(
                f"NBX container not found: {nbx_path}\n"
                f"Verify the model was imported correctly."
            )

        self._zip: Optional[zipfile.ZipFile] = None
        self._manifest: Optional[Dict] = None
        self._file_list_cache: Optional[List[str]] = None
        self._weights_index_cache: Dict[str, Optional[Dict]] = {}  # component → index
        self.evict_streamed_pages: bool = False

        # Cache system for fast loading
        self.use_cache = use_cache and HAS_CACHE
        self._cache_path: Optional[Path] = None
        # The keys to load, or None for every key in the shards. Set by the
        # public load methods' `only=`; the same capability the triton loader
        # has, so the plan (sized on the weights the graph consumes) and the
        # load agree in BOTH engines (2026-09-13: four native MoE cells died
        # loading 30-57 GB onto a card planned at 5-19 GB).
        self._only: Optional[Set[str]] = None

        if self.use_cache:
            # Extract NBX to cache (fast if already cached)
            if HAS_CACHE and ensure_extracted is not None:
                self._cache_path = ensure_extracted(self.nbx_path)

    def open(self) -> None:
        """Open the .nbx container (ZIP file or extracted directory)."""
        if self.nbx_path.is_dir():
            # Extracted cache directory - no ZIP needed
            self._zip = None
            self._cache_path = self.nbx_path
            self.use_cache = True
            self._file_list_cache = listed_files(self.nbx_path)
            manifest_file = self.nbx_path / "manifest.json"
            if manifest_file.exists():
                with open(manifest_file, encoding="utf-8") as f:
                    self._manifest = json.load(f)
            else:
                self._manifest = {"components": {}}
            return

        self._zip = zipfile.ZipFile(self.nbx_path, 'r')
        self._file_list_cache = self._zip.namelist()

        # Load manifest
        try:
            manifest_data = self._zip.read("manifest.json")
            self._manifest = json.loads(manifest_data)
        except KeyError:
            # No manifest - structure must be inferred
            self._manifest = {"components": {}}

    def close(self) -> None:
        """Close the container."""
        if self._zip:
            self._zip.close()
            self._zip = None
        self._file_list_cache = None

    def _get_file_list(self) -> List[str]:
        """Get cached file list from ZIP or cache directory."""
        if self._file_list_cache is None:
            if self.use_cache and self._cache_path:
                # Get file list from cache directory
                # Normalize to forward slashes (ZIP convention) for cross-platform matching
                self._file_list_cache = listed_files(self._cache_path)
            else:
                # Get file list from ZIP
                if self._zip is None:
                    self.open()
                assert self._zip is not None
                self._file_list_cache = self._zip.namelist()
        return self._file_list_cache

    def _find_weight_files(self, component_name: str) -> List[str]:
        """
        Find all weight files for a component.

        ZERO HARDCODE: Searches multiple path patterns.

        Args:
            component_name: Component name

        Returns:
            List of weight file paths in ZIP
        """
        file_list = self._get_file_list()

        # Path patterns to try (ordered by priority)
        patterns = [
            f"components/{component_name}/weights/",
            f"{component_name}/weights/",
            f"weights/{component_name}/",
        ]

        for pattern in patterns:
            found = [
                name for name in file_list
                if name.startswith(pattern) and
                (name.endswith(".safetensors") or name.endswith(".bin"))
            ]
            if found:
                return sorted(found)

        return []

    # ════════════════════════════════════════════════════════════════════════
    # NBX: weights_index.json support
    # ════════════════════════════════════════════════════════════════════════

    def _find_weights_index_path(self, component_name: str) -> Optional[str]:
        """
        Find weights_index.json path for a component.

        ZERO HARDCODE: Tries multiple path patterns from WEIGHTS_INDEX_PATTERNS.

        Args:
            component_name: Component name

        Returns:
            Path in ZIP if found, None otherwise
        """
        file_list = self._get_file_list()

        for pattern in WEIGHTS_INDEX_PATTERNS:
            path = pattern.format(component=component_name)
            if path in file_list:
                return path

        return None

    def _load_weights_index(self, component_name: str) -> Optional[Dict[str, Any]]:
        """
        Load weights_index.json for a component.

        NBX Format:
        {
            "version": "0.1.0",
            "tensors": {
                "block.0.attn.query.weight": {
                    "shard": "shard_000.safetensors",
                    "dtype": "bfloat16",
                    "shape": [3072, 3072],
                    "size_bytes": 18874368,
                    "semantic": {...},
                    "hints": {...}
                }
            }
        }

        Args:
            component_name: Component name

        Returns:
            Parsed weights_index dict or None if not found
        """
        # Check cache first
        if component_name in self._weights_index_cache:
            return self._weights_index_cache[component_name]

        index_path = self._find_weights_index_path(component_name)
        if not index_path:
            self._weights_index_cache[component_name] = None
            return None

        try:
            # FAST PATH: Load from cache directory
            if self.use_cache and self._cache_path:
                cache_file = self._cache_path / index_path
                if cache_file.exists():
                    with open(cache_file, encoding="utf-8") as f:
                        index = json.load(f)
                    self._weights_index_cache[component_name] = index
                    return index

            # SLOW PATH: Load from ZIP
            if not self._zip:
                self.open()
            assert self._zip is not None
            data = self._zip.read(index_path)
            index = json.loads(data)
            self._weights_index_cache[component_name] = index
            return index
        except (KeyError, json.JSONDecodeError, FileNotFoundError) as e:
            # An index that is there and cannot be read is not "no index": every weight's
            # presence is then unverifiable. Refused by name (was a warning and None).
            raise AbsentWeightError(
                f"component '{component_name}': its weights index {index_path} in "
                f"{self.nbx_path} cannot be read ({e}) \u2014 refused: without it no weight can "
                f"be verified present.") from e

    def _shard_header(self, rel_path: str):
        """The safetensors header of the container file `rel_path`, read from disk (the
        extracted cache) or from the archive, without loading data; None when the file is
        absent. A `.bin` shard has no header to read: True when present (the post-load door
        then checks its keys). The container layer's reader, the triton loader's too."""
        if self.use_cache and self._cache_path:
            p = self._cache_path / rel_path
            if not p.is_file():
                return None
            if not rel_path.endswith(".safetensors"):
                return True
            return read_safetensors_header(str(p))[0]
        if self._zip is None:
            self.open()
        assert self._zip is not None
        try:
            info = self._zip.getinfo(rel_path)
        except KeyError:
            return None
        if not rel_path.endswith(".safetensors"):
            return True
        with self._zip.open(info) as f:
            return read_safetensors_header_from(f)[0]

    def _where(self, rel_path: str) -> str:
        """`rel_path` as a reader finds it: the file on disk, or `archive!member`."""
        if self.use_cache and self._cache_path:
            return str(self._cache_path / rel_path)
        return f"{self.nbx_path}!{rel_path}"

    def _read_source(self, rel_path: Optional[str]) -> Optional[Path]:
        """The file on disk a read of the container file `rel_path` reads: the extracted cache's file, else the
        archive itself; None for no file. What the weight reader keys its kept width on (`kept_launch_facts.read_key`
        stats it): a container-relative name resolves against no directory (every first launch ended rc 1 on
        `os.stat('components/model/weights/shard_000.safetensors')` in its reload probe, 2026-11-22)."""
        if rel_path is None:
            return None
        if self.use_cache and self._cache_path:
            return self._cache_path / rel_path
        return self.nbx_path

    def _weights_prefix(self, component_name: str) -> str:
        """The container directory holding this component's shards - where they are, else
        where the index's shards are expected (`components/<c>/weights/`)."""
        found = self._find_weight_files(component_name)
        if found:
            return found[0].rsplit("/", 1)[0] + "/"
        return f"components/{component_name}/weights/"

    def _verify_weights_present(self, component_name: str,
                                only: Optional[Set[str]]) -> Optional[Dict[str, Any]]:
        """Pre-flight, before any tensor is read: every weight this load is asked for (`only`,
        else every key the index lists) sits in the shard the index places it in, and that
        shard is in the container. Returns the index tensor table (None for a component that
        stores no weights). The rule and its message are the container layer's
        (`neurobrix.nbx.weight_presence`), the triton loader's too (R30)."""
        index = self._load_weights_index(component_name)
        if index is None:
            files = self._find_weight_files(component_name)
            if files:
                raise AbsentWeightError(
                    f"component '{component_name}': {len(files)} weight file(s) in "
                    f"{self.nbx_path} (e.g. {files[0]}) but no weights_index.json \u2014 refused: "
                    f"without the index no weight the graph binds can be verified present.")
            return None
        tensors = index.get("tensors")
        if not isinstance(tensors, dict):
            raise AbsentWeightError(
                f"component '{component_name}': its weights index in {self.nbx_path} carries "
                f"no `tensors` table \u2014 refused: without it no weight can be verified present.")
        prefix = self._weights_prefix(component_name)
        refuse_absent_weights(
            component_name, self._where(prefix),
            self._where(self._find_weights_index_path(component_name) or ""),
            absent_weights(tensors, tensors.keys() if only is None else only,
                           lambda shard: self._shard_header(prefix + shard)))
        return tensors

    def _refuse_undelivered(self, component_name: str, tensors: Optional[Dict[str, Any]],
                            only: Optional[Set[str]], weights: Dict[str, Any]) -> None:
        """Post-load door: a key the pre-flight found and the load did not deliver (its file
        changed between the two reads) is refused by name, never returned missing."""
        if tensors is None:
            return
        wanted = tensors.keys() if only is None else only
        missing = sorted(k for k in wanted if k not in weights)
        if not missing:
            return
        prefix = self._weights_prefix(component_name)
        refuse_absent_weights(
            component_name, self._where(prefix),
            self._where(self._find_weights_index_path(component_name) or ""),
            [(k, (tensors.get(k) or {}).get("shard"),
              "the pre-flight found it and the load did not deliver it (the file changed "
              "under the load)") for k in missing])

    # A component's neurotax_map.json (the neurotaxe's rule 2) is a RECORD of where each key came
    # from, never read by the engine: weights are bound by the container's keys alone. The loaders
    # below used to add every source name of that map as an alias of its tensor ("graph.json uses
    # HF names in parent_module" - no longer true, the graphs carry the parser's names); no
    # container carried a map before 2026-10-04, and with them that would have put the keys of the
    # partial vocabulary back beside the complete ones.
    def load_component(
        self,
        component_name: str,
        device: str,
        dtype: Optional[torch.dtype] = None,
        only: Optional[Set[str]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Load the weights of a component to a single device - every weight in
        the shards, or, with `only`, exactly the named keys.

        ARCHITECTURE:
        - Weights stored as fp32 (preserves precision)
        - Prism determines optimal dtype for hardware
        - Weights converted to Prism dtype during load

        Args:
            component_name: Name of component (e.g., "transformer", "vae")
            device: Target device (e.g., "cuda:0", "hip:0", "xpu:0")
            dtype: Target dtype from Prism (e.g., torch.float16, torch.bfloat16)

        Returns:
            Dict of weight name -> tensor (with Prism-specified dtype)

        Raises:
            RuntimeError: If no weight files found
        """
        from neurobrix.core.state.quant_cache_layout import refuse_if_shards_dropped, shared_component_lock
        with shared_component_lock(str(self.nbx_path), component_name):
            refuse_if_shards_dropped(
                str(self.nbx_path), component_name,
                requested_mode="none", requested_dtype=str(dtype) if dtype is not None else None,
            )
            return self._load_component_locked(component_name, device, dtype, only)

    def _load_component_locked(
        self,
        component_name: str,
        device: str,
        dtype: Optional[torch.dtype] = None,
        only: Optional[Set[str]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Load component weights under the shared component lock."""
        self._only = only
        if not self._zip:
            self.open()

        index_tensors = self._verify_weights_present(component_name, only)
        weight_files = self._find_weight_files(component_name)

        if not weight_files:
            raise RuntimeError(
                f"No weight files found for component '{component_name}'.\n"
                f"Expected path: components/{component_name}/weights/*.safetensors\n"
                f"Available in container: {self._get_file_list()[:10]}..."
            )

        weights = {}

        # The shards read by the process's weight reader: its parallel reads grow by their own measure on this load
        for block_weights in _weight_reader(self._read_source(weight_files[0] if weight_files else None)).map(
                lambda wf: self._load_weight_file(wf, device, dtype),
                                                  weight_files, self._stored_bytes):
            weights.update(block_weights)

        # Batch sync: ensure all GPU transfers complete before returning
        if device.startswith("cuda") or device.startswith("hip"):
            torch.cuda.synchronize(torch.device(device))      # the device loaded, never the runtime's current one
            # Every upload is done: the pinned blocks back in PyTorch's host cache go back to the OS, so a
            # streamed plan's next load starts from none (that cache never frees on its own).
            torch.accelerator.empty_host_cache()
        self._refuse_undelivered(component_name, index_tensors, only, weights)


        return weights

    def _is_fgp_shard_map(self, shard_map: Dict[str, str]) -> bool:
        """
        Detect if shard_map is FGP-style (key patterns) or file-style (file paths).

        FGP shard_map format: {"block.0.*": "cuda:0", "non_block": "cuda:1", ...}
        File shard_map format: {"shard_000.safetensors": "cuda:0", ...}
        """
        if not shard_map:
            return False

        # Check first few keys
        sample_keys = list(shard_map.keys())[:3]
        for key in sample_keys:
            # File-style: has file extension
            if key.endswith(('.safetensors', '.bin', '.pt', '.pth')):
                return False
            # FGP-style: NOT a file path → it's a weight key pattern
            # Matches: "block.0.*", "non_block", "encoder.block.0.*", etc.
            if not ('/' in key or '\\' in key):
                return True

        return False

    def _match_fgp_key(self, weight_key: str, shard_map: Dict[str, str]) -> Optional[str]:
        """
        Match a weight key to the correct device using FGP shard_map.

        FGP shard_map contains actual weight keys mapped to devices:
        {"block.0.cross_attn.key.weight": "cuda:0", "time_embed.proj.bias": "cuda:0", ...}

        Args:
            weight_key: Weight key like "block.0.cross_attn.key.weight"
            shard_map: FGP key map {weight_key: device}

        Returns:
            Device string for this weight, or None if key not in this stage's map
        """
        # Direct lookup - FGP shard_map contains actual weight keys
        return shard_map.get(weight_key)

    def _load_component_fgp(
        self,
        component_name: str,
        shard_map: Dict[str, str],
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Load weights using FGP (Fine-Grained Pipeline) mode with DIRECT GPU loading.

        ZERO CPU INTERMEDIATE: For each weight file, determine which device its
        contents belong to, and load directly to that GPU using safetensors mmap.
        This avoids 64GB CPU memory peak on MoE models.

        Strategy for mixed-device files:
        - If all keys in a file go to same device -> load directly to GPU
        - If keys go to different devices -> load to CPU, route per-key

        Args:
            component_name: Component name
            shard_map: FGP key map {"model.layers.0.self_attn.q_proj.weight": "cuda:0", ...}
            dtype: Target dtype from Prism

        Returns:
            Dict of weight name -> tensor (on correct device, with Prism dtype)
        """
        import gc

        file_list = self._get_file_list()

        # Find all weight files for this component
        weight_files = []
        weight_paths = [
            f"components/{component_name}/weights/",
            f"{component_name}/weights/",
            f"weights/{component_name}/",
        ]

        for f in file_list:
            if f.endswith(('.safetensors', '.bin', '.pt', '.pth')):
                for prefix in weight_paths:
                    if f.startswith(prefix):
                        weight_files.append(f)
                        break

        if not weight_files:
            raise FileNotFoundError(
                f"No weight files found for component '{component_name}'.\n"
                f"Searched paths: {weight_paths}\n"
                f"Available files: {file_list[:10]}..."
            )

        # Collect unique devices + determine default device for non-block weights
        devices = set(shard_map.values())
        if not devices:
            raise RuntimeError("ZERO FALLBACK: shard_map has no devices \u2014 Prism allocation missing")
        default_device = sorted(devices)[0]

        # ── Phase 1: Pre-read metadata to classify files ──
        # Build {file → {key → device}} map and classify as direct/mixed/unknown
        file_meta = {}  # weight_file → ("direct", target_device) | ("mixed", {key: device}) | ("unknown",)
        for weight_file in sorted(weight_files):
            file_keys = None
            if self.use_cache and self._cache_path:
                cache_file = self._cache_path / weight_file
                if cache_file.exists() and str(cache_file).endswith('.safetensors'):
                    try:
                        from safetensors import safe_open
                        with safe_open(str(cache_file), framework="pt") as f:
                            file_keys = list(f.keys())
                    except Exception:
                        pass

            if file_keys:
                key_devices = {}
                for key in file_keys:
                    target = self._match_fgp_key(key, shard_map)
                    key_devices[key] = target if target else default_device
                unique_devices = set(key_devices.values())
                if len(unique_devices) == 1:
                    file_meta[weight_file] = ("direct", list(unique_devices)[0])
                else:
                    file_meta[weight_file] = ("mixed", key_devices)
            else:
                file_meta[weight_file] = ("unknown",)

        # ── Phase 2: Parallel file loading ──
        weights = {}

        def _load_one_fgp_file(weight_file):
            """Load a single FGP file (runs in thread). Returns list of (key, tensor) pairs."""
            shard_name = weight_file.split("/")[-1]
            meta = file_meta[weight_file]
            results = []

            if meta[0] == "direct":
                target_device = meta[1]
                block_weights = self._load_weight_file(weight_file, target_device, dtype)
                for key, tensor in block_weights.items():
                    results.append((key, tensor))

            elif meta[0] == "mixed":
                key_devices = meta[1]
                block_weights = self._load_weight_file(weight_file, "cpu", None)
                for key, tensor in list(block_weights.items()):
                    target_device = key_devices.get(key, default_device)
                    if dtype is not None and self.held_dtype(tensor.dtype, dtype) != tensor.dtype:
                        tensor = safe_dtype_convert(tensor, dtype)
                    tensor = tensor.to(target_device)
                    results.append((key, tensor))
                    del block_weights[key]
                del block_weights

            else:
                # unknown - CPU load + route
                block_weights = self._load_weight_file(weight_file, "cpu", None)
                for key, tensor in list(block_weights.items()):
                    target_device = self._match_fgp_key(key, shard_map) or default_device
                    if dtype is not None and self.held_dtype(tensor.dtype, dtype) != tensor.dtype:
                        tensor = safe_dtype_convert(tensor, dtype)
                    tensor = tensor.to(target_device)
                    results.append((key, tensor))
                    del block_weights[key]
                del block_weights

            return results

        for pairs in _weight_reader(self._read_source(min(weight_files) if weight_files else None)).map(
                _load_one_fgp_file, sorted(weight_files), self._stored_bytes):
            for key, tensor in pairs:
                weights[key] = tensor

        gc.collect()


        return weights

    def load_component_with_shard_map(
        self,
        component_name: str,
        shard_map: Dict[str, str],
        dtype: Optional[torch.dtype] = None,
        only: Optional[Set[str]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Load weights respecting Prism shard_map (`only`: exactly these keys).

        Standard mode: the shard_map is the component's WHOLE file-path map (Prism builds it
        over every shard of the component); each file is read onto the device it names.
        Every weight the index lists (or `only` names) is verified present first, whatever the
        map holds: a map built from the files on disk never lists a missing one.

        FGP MODE: When shard_map contains key patterns (block.N.*),
        loads all files and routes per-key based on pattern matching.

        ARCHITECTURE (ZERO HARDCODE):
        - Weights stored as fp32 in NBX (preserves precision)
        - Prism determines optimal dtype from hardware profile (supports_dtypes)
        - Weights converted to Prism dtype during load

        ZERO FALLBACK: File not found = explicit error with details.

        Args:
            component_name: Name of component (for error messages)
            shard_map: Prism shard_map {zip_path: device} for the whole component
            dtype: Target dtype from Prism (embedded from hardware profile)

        Returns:
            Dict of weight name -> tensor (on correct device, with Prism dtype)

        Raises:
            RuntimeError: If shard_map is empty
            FileNotFoundError: If any shard file not found in container
            AbsentWeightError: If a weight the index lists (or `only` names) is absent
        """
        from neurobrix.core.state.quant_cache_layout import refuse_if_shards_dropped, shared_component_lock
        with shared_component_lock(str(self.nbx_path), component_name):
            refuse_if_shards_dropped(
                str(self.nbx_path), component_name,
                requested_mode="none", requested_dtype=str(dtype) if dtype is not None else None,
            )
            return self._load_component_with_shard_map_locked(component_name, shard_map, dtype, only)

    def _load_component_with_shard_map_locked(
        self,
        component_name: str,
        shard_map: Dict[str, str],
        dtype: Optional[torch.dtype] = None,
        only: Optional[Set[str]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Load sharded component weights under the shared component lock."""
        self._only = only
        if not self._zip:
            self.open()

        # === ZERO FALLBACK: Empty shard_map is an error ===
        if not shard_map:
            raise RuntimeError(
                f"Empty shard_map for component '{component_name}'.\n"
                f"Prism must provide device assignments for all shards.\n"
                f"Check that Prism allocation completed successfully."
            )

        # Pre-flight over the WHOLE index (`only` aside): Prism builds a file-path map from
        # the shards it found on disk, so a shard the index names and the disk lacks is
        # simply not in the map - loading "only the files in the map" would skip it in silence.
        index_tensors = self._verify_weights_present(component_name, only)

        # === FGP MODE: Detect key-pattern shard_map ===
        if self._is_fgp_shard_map(shard_map):
            weights = self._load_component_fgp(component_name, shard_map, dtype)
            self._refuse_undelivered(component_name, index_tensors, only, weights)
            return weights

        # === STANDARD MODE: File-path shard_map ===
        weights = {}
        file_list = self._get_file_list()

        # Resolve all paths first
        shard_items = []
        for shard_path, device in sorted(shard_map.items()):
            actual_path = self._resolve_shard_path(shard_path, component_name, file_list)
            shard_items.append((actual_path, device))

        # === Read every file of the map, each onto its device, by the process's weight reader ===
        for block_weights in _weight_reader(self._read_source(shard_items[0][0] if shard_items else None)).map(
                lambda item: self._load_weight_file(item[0], item[1], dtype),
                                                  shard_items, lambda item: self._stored_bytes(item[0])):
            weights.update(block_weights)

        # Batch sync: ensure all GPU transfers complete before returning
        devices_used = set(d for _, d in shard_items)
        if any(d.startswith("cuda") or d.startswith("hip") for d in devices_used):
            [device_sync(_d) for _d in sorted(devices_used)]   # each device loaded, never the runtime's current one
            # Every upload is done: the pinned blocks back in PyTorch's host cache go back to the OS, so a
            # streamed plan's next load starts from none (that cache never frees on its own).
            torch.accelerator.empty_host_cache()
        self._refuse_undelivered(component_name, index_tensors, only, weights)


        return weights

    def _resolve_shard_path(
        self,
        shard_path: str,
        component_name: str,
        file_list: List[str],
    ) -> str:
        """
        Resolve shard path to actual path in container.

        ZERO HARDCODE: Tries multiple path formats from shard_path.
        ZERO FALLBACK: Not found = explicit error with suggestions.

        Args:
            shard_path: Path from shard_map (may be full or partial)
            component_name: Component name for building alternate paths
            file_list: List of files in container

        Returns:
            Actual path in container

        Raises:
            FileNotFoundError: If shard not found in container
        """
        # Try exact path first
        if shard_path in file_list:
            return shard_path

        # Extract filename from path
        shard_filename = shard_path.split("/")[-1]

        # Build alternate paths to try
        alternate_paths = [
            f"components/{component_name}/weights/{shard_filename}",
            f"{component_name}/weights/{shard_filename}",
            f"weights/{component_name}/{shard_filename}",
            f"weights/{shard_filename}",
        ]

        for alt_path in alternate_paths:
            if alt_path in file_list:
                return alt_path

        # === ZERO FALLBACK: Explicit error with helpful info ===
        # Find similar files for suggestion
        similar_files = [
            f for f in file_list 
            if shard_filename in f or component_name in f
        ][:5]

        raise FileNotFoundError(
            f"Shard not found in NBX container:\n"
            f"  Requested: {shard_path}\n"
            f"  Component: {component_name}\n"
            f"  Tried paths:\n"
            f"    - {shard_path}\n" +
            "\n".join(f"    - {p}" for p in alternate_paths) +
            f"\n  Similar files in container: {similar_files}\n"
            f"  Verify Prism shard_map matches NBX structure."
        )

    def _stored_bytes(self, zip_path: str) -> int:
        """The bytes the weight file `zip_path` holds, as stored (the cache's file, else the container's entry): what a
        read of it reads, the measure the weight reader judges its width on."""
        if self.use_cache and self._cache_path:
            cache_file = self._cache_path / zip_path
            if cache_file.exists():
                return cache_file.stat().st_size
        if self._zip is None:
            self.open()
        return self._zip.getinfo(zip_path).file_size

    def _load_weight_file(
        self,
        zip_path: str,
        device: str,
        dtype: Optional[torch.dtype],
    ) -> Dict[str, torch.Tensor]:
        """
        Load a single weight file from the container.

        ARCHITECTURE (ZERO HARDCODE):
        - Format detected from file extension
        - dtype from Prism (embedded from hardware profile)

        Args:
            zip_path: Path within ZIP container
            device: Target device
            dtype: Target dtype from Prism

        Returns:
            Dict of weight name -> tensor (with Prism dtype)

        Raises:
            RuntimeError: If file format not supported
        """
        if zip_path.endswith(".safetensors"):
            return self._load_safetensor_block(zip_path, device, dtype)
        elif zip_path.endswith(".bin"):
            return self._load_pytorch_block(zip_path, device, dtype)
        else:
            # === ZERO FALLBACK: Unknown format is error ===
            raise RuntimeError(
                f"Unsupported weight file format: {zip_path}\n"
                f"Supported formats: .safetensors, .bin"
            )

    def _load_safetensor_block(
        self,
        zip_path: str,
        device: str,
        dtype: Optional[torch.dtype],
    ) -> Dict[str, torch.Tensor]:
        """
        Load a single safetensor block with high-performance pinned memory DMA.

        ARCHITECTURE (ZERO HARDCODE):
        - Weights stored in original dtype in NBX
        - Prism determines target dtype from hardware profile (supports_dtypes)
        - Convert dtype on CPU (fast) then DMA transfer to GPU (16GB/s)

        OPTIMIZATION (CPU Conversion + Pinned Memory DMA):
        - Load to CPU first (mmap, fast)
        - Convert dtype on CPU (uses AVX/SSE, much faster than GPU for bf16->fp32)
        - Pin memory for PCIe DMA transfer (16GB/s vs 8GB/s regular copy)
        - Non-blocking transfer to GPU

        This approach is 4-5x faster for bf16 models on V100 (no native bf16).
        """
        if not HAS_SAFETENSORS:
            raise ImportError(
                "safetensors library required for weight loading.\n"
                "Install with: pip install safetensors"
            )

        # Determine if we're loading to GPU
        is_cuda = device.startswith("cuda") or device.startswith("hip")
        if is_cuda:
            require_compiled_torch(torch)       # before this file's first byte (core/runtime/torch_allocator.py)

        # FAST PATH: Load from cache (no ZIP extraction needed)
        if self.use_cache and self._cache_path:
            cache_file = self._cache_path / zip_path
            if cache_file.exists():
                return self._load_with_pinned_dma(str(cache_file), device, dtype, is_cuda)

        # FALLBACK PATH: Extract from ZIP to temp file
        if self._zip is None:
            self.open()
        assert self._zip is not None

        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tmp:
            tmp.write(self._zip.read(zip_path))
            tmp_path = tmp.name

        try:
            return self._load_with_pinned_dma(tmp_path, device, dtype, is_cuda)
        finally:
            os.unlink(tmp_path)

    def _load_with_pinned_dma(
        self,
        file_path: str,
        device: str,
        dtype: Optional[torch.dtype],
        is_cuda: bool,
    ) -> Dict[str, torch.Tensor]:
        """
        Load a shard's weights by streaming each tensor from the file to the device.

        Per tensor: read on the host, converted to the plan's dtype on the CPU
        (faster than a V100's bf16->fp16), pinned, and sent by non-blocking DMA.
        The caller synchronises once, after every shard.
        """
        if not HAS_SAFETENSORS or safetensors_load_file is None:
            raise ImportError("safetensors library is required")

        # One tensor at a time: read, converted, pinned, uploaded, dropped - the host holds the tensors in
        # flight, not the shard. Reading the whole shard, then converting it into a second dict, then
        # pinning it into a third held three copies of every shard the workers had open: deepseek-moe
        # layer_streaming peaked at 75-87 GB of RSS against 62 GB priced (2026-10-10). Each tensor is held
        # in the dtype `held_dtype` names - the one `_convert_weights_dtype` applies.
        from safetensors import safe_open
        only = getattr(self, "_only", None)
        weights: Dict[str, torch.Tensor] = {}
        # At most PINNED_IN_FLIGHT uploads outstanding per worker: a pinned block returns to PyTorch's host
        # cache only once its copy is done, so unbounded non-blocking uploads let the cache grow with the
        # disk-vs-PCIe race (deepseek-moe layer_streaming: RssShmem 1.0 -> 3.7 GB over one run, 2026-10-10).
        in_flight: List[torch.cuda.Event] = []
        with safe_open(file_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                if only is not None and k not in only:
                    continue
                t = f.get_tensor(k)
                if dtype is not None:
                    want = self.held_dtype(t.dtype, dtype)
                    if want != t.dtype:
                        t = safe_dtype_convert(t, want)
                if is_cuda:
                    # Pinned for the non-blocking DMA; the caller syncs once after every shard.
                    if len(in_flight) >= PINNED_IN_FLIGHT:
                        in_flight.pop(0).synchronize()
                    with torch.cuda.device(device):     # the pinned block and the copy's event on the card written:
                        t = t.pin_memory().to(device, non_blocking=True)    # on the current device (card 0 in a
                        ev = torch.cuda.Event()                             # fresh process) they made a context
                        ev.record()                                         # there and the event ordered nothing
                    in_flight.append(ev)
                elif device != "cpu":
                    # MPS/XPU: direct .to() transfer (no pinned DMA - unified memory)
                    t = t.to(device)
                weights[k] = t

        if getattr(self, "evict_streamed_pages", False):
            from neurobrix.pytorch.mapped_pages import evict_path_pages
            evict_path_pages(file_path)

        return weights

    def _transfer_with_pinned_memory(
        self,
        weights: Dict[str, torch.Tensor],
        device: str,
    ) -> Dict[str, torch.Tensor]:
        """
        Transfer CPU tensors to GPU using pinned memory for maximum throughput.

        Pinned memory enables DMA (Direct Memory Access) transfers at ~16GB/s
        compared to ~8GB/s for regular CPU->GPU copies.
        """
        result = {}
        for name, tensor in weights.items():
            if tensor.is_cuda:
                # Already on GPU (shouldn't happen, but handle gracefully)
                result[name] = tensor
            else:
                # Pin memory and transfer with non-blocking DMA
                pinned = tensor.pin_memory()
                result[name] = pinned.to(device, non_blocking=True)

        # NOTE: No synchronize here - caller handles batch sync after all shards loaded.
        # Per-shard sync was the main bottleneck (prevented overlapped transfers).
        return result

    def _load_pytorch_block(
        self,
        zip_path: str,
        device: str,
        dtype: Optional[torch.dtype],
    ) -> Dict[str, torch.Tensor]:
        """
        Load a PyTorch .bin file with high-performance pinned memory DMA.

        ARCHITECTURE (ZERO HARDCODE):
        - Weights stored in original dtype in NBX
        - Prism determines target dtype from hardware profile (supports_dtypes)
        - Convert dtype on CPU (fast) then DMA transfer to GPU (16GB/s)

        OPTIMIZATION (CPU Conversion + Pinned Memory DMA):
        Same approach as safetensors - load to CPU, convert, pin, transfer.
        """
        # Determine if we're loading to GPU
        is_cuda = device.startswith("cuda") or device.startswith("hip")
        if is_cuda:
            require_compiled_torch(torch)       # before this file's first byte (core/runtime/torch_allocator.py)

        # FAST PATH: Load from cache
        if self.use_cache and self._cache_path:
            cache_file = self._cache_path / zip_path
            if cache_file.exists():
                return self._load_pytorch_with_pinned_dma(str(cache_file), device, dtype, is_cuda)

        # FALLBACK PATH: Extract from ZIP
        if self._zip is None:
            self.open()
        assert self._zip is not None

        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tmp:
            tmp.write(self._zip.read(zip_path))
            tmp_path = tmp.name

        try:
            return self._load_pytorch_with_pinned_dma(tmp_path, device, dtype, is_cuda)
        finally:
            os.unlink(tmp_path)

    def _load_pytorch_with_pinned_dma(
        self,
        file_path: str,
        device: str,
        dtype: Optional[torch.dtype],
        is_cuda: bool,
    ) -> Dict[str, torch.Tensor]:
        """
        Load PyTorch weights using CPU conversion + pinned memory DMA transfer.
        """
        # Step 1: Load to CPU
        weights = torch.load(file_path, map_location="cpu", weights_only=True)
        only = getattr(self, "_only", None)
        if only is not None:
            weights = {k: v for k, v in weights.items() if k in only}

        # Step 2: Convert dtype on CPU (fast - uses AVX/SSE vectorization)
        if dtype is not None:
            weights = self._convert_weights_dtype(weights, dtype)

        # Step 3: Transfer to GPU with pinned memory DMA
        if is_cuda:
            weights = self._transfer_with_pinned_memory(weights, device)

        return weights

    def _convert_weights_dtype(
        self,
        weights: Dict[str, torch.Tensor],
        dtype: torch.dtype,
    ) -> Dict[str, torch.Tensor]:
        """
        Every weight in the dtype `held_dtype` names under the placement dtype `dtype`
        (bfloat16 → float16 with safe clamping, `safe_dtype_convert`).

        Decided per TENSOR. A shard-wide shortcut stood here - no tensor of a shard converted when its
        FIRST floating tensor already had `dtype`. Shards mixing fp32 and bf16 exist (Wan2.1-VACE's
        transformer and openaudio's codec start with an fp32 tensor): under an fp32 plan (a host
        placement) their bf16 weights stayed bf16, while Prism priced and the expert-file views held
        every floating weight at the plan's dtype. Under the half plans the V100 profiles give them,
        the first tensor already differed and every weight was converted, as now.
        """
        converted = {}
        for name, tensor in weights.items():
            want = self.held_dtype(tensor.dtype, dtype)
            converted[name] = tensor if want == tensor.dtype else safe_dtype_convert(tensor, want)
        return converted

    @staticmethod
    def held_dtype(stored: torch.dtype, dtype: torch.dtype) -> torch.dtype:
        """The dtype this loader holds a weight stored as `stored` in, under the placement dtype
        `dtype` - `core/dtype/config.compiled_weight_dtype`, the rule Prism's width pass and the
        expert-file views read: every floating weight at `dtype`, every other as stored."""
        from neurobrix.core.dtype.config import compiled_weight_dtype
        name = str(stored).replace("torch.", "")
        want = compiled_weight_dtype(name, str(dtype).replace("torch.", ""))
        return stored if want == name else dtype

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
