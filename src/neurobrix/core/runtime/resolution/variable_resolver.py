"""Dynamic variable resolver: evaluates request, loop, and component variables from variables.json."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union
import logging
from neurobrix import branch_door
_log = logging.getLogger(__name__)

def to_engine_container(value: Any, mode: str) -> Any:
    """Arrays (the tokenizer engine's output, the media processors' output)
    become the executing engine's tensors: torch's on the PyTorch branch
    (its own module), NBXTensor.from_numpy on the Triton branch (R33: that
    branch never imports torch). Nested dicts are walked; anything else passes."""
    import numpy as np
    if isinstance(value, dict):
        return {k: to_engine_container(v, mode) for k, v in value.items()}
    if not isinstance(value, np.ndarray):
        return value
    return branch_door.module("core", "runtime.resolution.variable_resolver", mode=mode).from_numpy(
        np.ascontiguousarray(value))



def dump_init_latent(name, tensor_to_numpy):
    """Write a synthesized `randn` variable to `NBX_DUMP_INIT_LATENT=<dir>`, if armed.

    The vendor-correctness cell's PRIMARY gate for a diffusion family needs both
    arms to denoise the SAME starting noise - otherwise two independent RNG
    streams give two valid samples and PSNR can never be a bound. Ours renders
    and dumps here; the vendor pipeline is handed the file through its
    `latents=` argument.

    The array is written BEFORE the scheduler's `init_noise_sigma` scaling,
    because diffusers applies that itself to a latent it is given: each arm
    scales exactly once. `NBX_FIXED_LATENT` is the mirror of this seam, reading
    a latent back in.

    Diagnostic, default off, one `.npy` per variable name. It never touches the
    NBX container (R18) and never changes what the run computes.
    """
    import os
    d = os.environ.get("NBX_DUMP_INIT_LATENT")
    if not d:
        return
    import numpy as np
    try:
        arr = tensor_to_numpy()
    except Exception as exc:                      # a dump must never break a run
        _log.debug(f"[init-latent] {name}: not dumped ({exc})")
        return
    os.makedirs(d, exist_ok=True)
    safe = "".join(c if (c.isalnum() or c in "._-") else "_" for c in str(name))
    path = os.path.join(d, f"{safe}.npy")
    np.save(path, np.ascontiguousarray(arr))
    _log.debug(f"[init-latent] {name} {tuple(arr.shape)} {arr.dtype} -> {path}")


_NO_DEFAULT = object()   # get() was given no default: an absent variable raises


class VariableResolver:
    """
    NeuroBrix Variable Resolver v0.1
    Mechanical implementation of the NBX v0.1 Variables Contract.
    ZERO SEMANTIC: No knowledge of model types or domains.
    """

    def __init__(
        self,
        variables_contract: Dict[str, Any],
        runtime_defaults: Dict[str, Any],
        cache_path: Optional[Union[str, Path]],
        modules: Dict[str, Any],
        loop_state: Dict[str, Any],
        device: str = "cuda",
        mode: str = "compiled",
    ):
        self.contract = variables_contract
        # The executing engine: module outputs (arrays from the tokenizer
        # engine) enter its container here - torch on the ATen branch,
        # NBXTensor on the Triton branch (R33).
        self.mode = mode
        self.defaults = runtime_defaults
        # the extracted container: a `component.<c>.config.<key>` pointer reads its components/<c>/profile.json
        self.cache_path = cache_path
        self.modules = modules
        self.loop_state = loop_state
        self.device = device
        self.resolved: Dict[str, Any] = {}
        self.module_handlers: Dict[str, Any] = {}

    def to_engine_container(self, value: Any) -> Any:
        """Module outputs enter the executing engine's container (see the
        module-level ``to_engine_container``)."""
        return to_engine_container(value, self.mode)

    def _allocate_nbx(self, name: str, init_type: str, shape: tuple, dtype_str: str,
                      resolver_node: Dict[str, Any]):
        """Delegate Triton-branch tensor allocation and seeded draws to `triton.core.runtime.resolution.variable_resolver`."""
        return branch_door.module("core", "runtime.resolution.variable_resolver", mode="triton").allocate_nbx(
            name, init_type, shape, dtype_str, self.device, dump_init_latent, resolver_node
        )

    def register_module_handler(self, module_name: str, handler: Any):
        """Registers a custom handler for a module (e.g. neural component executor)."""
        self.module_handlers[module_name] = handler
        self.modules[module_name] = handler

    def set(self, var_name: str, value: Any):
        """Manually sets a resolved variable value (e.g. user input)."""
        self.resolved[var_name] = value

    def get(self, var_name: str, default: Any = _NO_DEFAULT) -> Any:
        """A variable's value: the resolved one, else the contract's, resolved now.

        A variable found in neither is answered by `default` when the caller gives one, None included: an explicit
        None is the caller saying "absent is a legitimate answer and I handle it" (a request that sets no flag, an
        optional port). With no default given, the absence raises KeyError naming the variable."""
        if var_name in self.resolved:
            return self.resolved[var_name]

        if var_name in self.contract:
            self.resolved[var_name] = self._resolve_single(var_name, self.contract[var_name])
            return self.resolved[var_name]

        if default is not _NO_DEFAULT:
            return default

        # SPRINT 0 - R0.3: Enhanced error messages for debugging
        # Show available variables to help identify typos or missing setup
        available_resolved = list(self.resolved.keys())[:15]  # Limit to avoid spam
        available_contract = list(self.contract.keys())[:15]

        raise KeyError(
            f"Variable '{var_name}' not found.\n"
            f"  Resolved variables ({len(self.resolved)} total): {available_resolved}\n"
            f"  Contract variables ({len(self.contract)} total): {available_contract}\n"
            f"  Tip: Check if variable was set via vr.set() or defined in runtime/variables.json"
        )

    def resolve_pointer(self, pointer: Union[str, int, float]) -> Any:
        """
        Resolves a NBX v0.1 pointer (without $ prefix).

        Formats supported:
        - "runtime.batch_size" -> global.batch_size if set, else ENGINE_BATCH_SIZE (1)
        - "component.vae.config.latent_channels" -> components/vae/profile.json `config.latent_channels` (contract
          2.2; amendment 17: the runtime.json `attributes` copies are gone)
        - "module.scheduler.config.noise_dtype" -> modules/scheduler/scheduler_config.json `noise_dtype` (contract
          2.4, amendment 29)
        - Literal int/float -> returned as-is
        """
        # Literal numeric
        if not isinstance(pointer, str):
            return pointer

        # Try parsing as int
        try:
            return int(pointer)
        except ValueError:
            pass

        # Try parsing as float
        try:
            return float(pointer)
        except ValueError:
            pass

        parts = pointer.split(".")
        root = parts[0]

        if root == "runtime":
            if len(parts) < 2:
                raise RuntimeError(f"Malformed runtime pointer: {pointer}")
            key = parts[1]
            if key == "batch_size":
                from neurobrix.core.runtime_values import ENGINE_BATCH_SIZE
                raw_bs = self.resolved.get("global.batch_size")
                return int(raw_bs) if raw_bs is not None else ENGINE_BATCH_SIZE
            if key not in self.defaults:
                raise RuntimeError(f"Key '{key}' not found in runtime/defaults.json")
            return self.defaults[key]

        if root == "component":
            return self._component_fact(pointer, parts)

        if root == "module":
            return self._scheduler_fact(pointer, parts)

        raise RuntimeError(f"Unknown pointer root '{root}' in: {pointer}")

    def _component_fact(self, pointer: str, parts: list) -> Any:
        """`component.<c>.config.<key>`: the key of component `<c>`'s profile config (contract 2.2), at its JSON
        type, or a refusal naming the file and the key. The profile's `config` is the one section a pointer reads."""
        from neurobrix.core.config.container_contract import ContractRefusal, read_fact, read_member
        if len(parts) != 4 or parts[2] != "config":
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): runtime/variables.json pointer '{pointer}' is not "
                                  f"'component.<component>.config.<key>', the one place a component fact lives.")
        if self.cache_path is None:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): pointer '{pointer}' is resolved with no container "
                                  f"to read components/{parts[1]}/profile.json from.")
        where = f"components/{parts[1]}/profile.json"
        member = read_member(Path(str(self.cache_path)) / "components" / parts[1] / "profile.json")
        config = read_fact(member, "config", kind=dict, where=where)
        return read_fact(config, parts[3], kind=(int, float, str, list, bool), where=f"{where} config")

    def _scheduler_fact(self, pointer: str, parts: list) -> Any:
        """`module.scheduler.config.<key>`: the key of modules/scheduler/scheduler_config.json (contract 2.4), or a
        refusal naming the file and the key."""
        from neurobrix.core.config.container_contract import ContractRefusal, read_fact, read_member
        if len(parts) != 4 or parts[1:3] != ["scheduler", "config"]:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): runtime/variables.json pointer '{pointer}' is not "
                                  f"'module.scheduler.config.<key>', the one place a scheduler fact lives.")
        if self.cache_path is None:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): pointer '{pointer}' is resolved with no container "
                                  f"to read modules/scheduler/scheduler_config.json from.")
        where = "modules/scheduler/scheduler_config.json"
        return read_fact(read_member(Path(str(self.cache_path)) / where), parts[3],
                         kind=(int, float, str, list, bool), where=where)

    def _allocated_dtype(self, name: str, rule: Dict[str, Any]) -> str:
        """The dtype an `allocate` rule declares (amendment 29), in exactly one of two places: `dtype`, or
        `dtype_source`, the pointer of the fact that holds it."""
        from neurobrix.core.config.container_contract import ContractRefusal, read_fact
        where = f"runtime/variables.json '{name}' resolver"
        declared = [key for key in ("dtype", "dtype_source") if key in rule]
        if len(declared) != 1:
            raise ContractRefusal(f"ZERO FALLBACK (red line 23): {where} declares {' and '.join(declared) or 'neither'}"
                                  f" of 'dtype' and 'dtype_source'; an allocated variable carries its dtype in exactly "
                                  f"one of them.")
        value = read_fact(rule, declared[0], where=where, kind=str)
        return value if declared[0] == "dtype" else self.resolve_pointer(value)

    def _resolve_value(self, val_spec: Any) -> Any:
        """Resolves a value reference ($global.*, $loop_state.*) or returns literal."""
        if not isinstance(val_spec, str) or not val_spec.startswith("$"):
            return val_spec

        parts = val_spec[1:].split(".")
        root = parts[0]

        if root == "global":
            var_name = ".".join(parts)
            if var_name not in self.resolved:
                if var_name not in self.contract:
                    raise RuntimeError(f"Variable reference '{var_name}' not found in contract")
                self.resolved[var_name] = self._resolve_single(var_name, self.contract[var_name])
            return self.resolved[var_name]

        if root == "loop_state":
            if len(parts) < 2:
                raise RuntimeError(f"Malformed loop_state pointer: {val_spec}")
            key = ".".join(parts[1:])
            if key not in self.loop_state:
                raise RuntimeError(f"Key '{key}' not found in loop_state")
            return self.loop_state[key]

        if root == "defaults":
            if len(parts) < 2:
                raise RuntimeError(f"Malformed defaults pointer: {val_spec}")
            key = parts[1]
            if key not in self.defaults:
                raise RuntimeError(f"Key '{key}' not found in runtime/defaults.json")
            return self.defaults[key]

        return val_spec

    def _resolve_single(self, name: str, spec: Dict[str, Any]) -> Any:
        """Executes the specific resolution method defined in the contract."""
        resolver_node = spec.get("resolver")
        if not resolver_node:
            raise RuntimeError(f"Variable '{name}' has no 'resolver' definition")

        method = resolver_node.get("method")

        if method == "allocate":
            # UNIVERSAL TENSOR ALLOCATION
            # NBX v0.1: Supports multiple initialization strategies via "init" field
            #
            # Supported init types:
            #   - "empty"  : Uninitialized memory (fast, for intermediate buffers)
            #   - "zeros"  : Zero-filled (for accumulators, padding, RNN initial states)
            #   - "ones"   : One-filled (for multiplicative masks, attention)
            #   - "randn"  : Gaussian noise N(0,1) (for diffusion latents, VAE sampling)
            #   - "uniform": Uniform [0,1) (for dropout masks, random sampling)
            #   - "full"   : Constant value via "fill_value" param
            #
            # This is ZERO HARDCODE: init type is declared in NBX contract, not assumed.

            shape_source = resolver_node.get("shape_source", {})
            if not shape_source:
                raise RuntimeError(f"Variable '{name}' has allocate but no shape_source")

            # Sort axes by name (axis_0, axis_1, axis_2, axis_3)
            sorted_axes = sorted(shape_source.keys())
            shape = []
            for axis_key in sorted_axes:
                pointer = shape_source[axis_key]
                val = self.resolve_pointer(pointer)
                if not isinstance(val, (int, float)):
                    raise RuntimeError(f"Shape axis '{axis_key}' resolved to non-numeric: {val}")
                shape.append(int(val))

            dtype_str = self._allocated_dtype(name, resolver_node)
            shape_tuple = tuple(shape)

            # Get initialization type (ZERO FALLBACK: must be declared)
            init_type = resolver_node.get("init")
            if init_type is None:
                raise RuntimeError(
                    f"Variable '{name}' uses 'allocate' method but 'init' type not specified.\n"
                    f"Supported: empty, zeros, ones, randn, uniform, full"
                )

            if self.mode in ("triton", "triton_sequential"):
                return self._allocate_nbx(name, init_type, shape_tuple, dtype_str, resolver_node)

            return branch_door.module("core", "runtime.resolution.variable_resolver", mode=self.mode).allocate(
                self, name, init_type, shape_tuple, dtype_str, resolver_node)

        if method == "module_output":
            # NBX v0.1: module and output_key are at resolver level
            module_name = resolver_node.get("module")
            if not module_name:
                raise RuntimeError(f"Variable '{name}' has module_output but no module specified")

            if module_name not in self.modules:
                raise RuntimeError(f"Module '{module_name}' required by '{name}' not found in active modules")

            module_instance = self.modules[module_name]

            # Bind module inputs (if any)
            inputs = {}
            for k, v in resolver_node.get("inputs", {}).items():
                inputs[k] = self._resolve_value(v)

            # Execute module as a black box
            try:
                outputs = module_instance(**inputs)
            except Exception as e:
                raise RuntimeError(f"Failed to execute module '{module_name}' for variable '{name}': {str(e)}")
            outputs = self.to_engine_container(outputs)

            # Extract specific key if defined
            output_key = resolver_node.get("output_key")
            if output_key:
                if not isinstance(outputs, dict):
                    raise RuntimeError(f"Module '{module_name}' did not return a dict, cannot extract key '{output_key}'")
                if output_key not in outputs:
                    raise RuntimeError(f"Key '{output_key}' missing from module '{module_name}' output")
                return outputs[output_key]

            return outputs

        if method == "loop_state":
            # NBX v0.1: uses "loop_id" as key (ZERO FALLBACK, ZERO HARDCODE)
            loop_id = resolver_node.get("loop_id")
            if not loop_id:
                raise RuntimeError(f"Method 'loop_state' for '{name}' requires 'loop_id'")

            # loop_state is indexed by loop_id, not by a hardcoded key like "timestep"
            if loop_id not in self.loop_state:
                raise RuntimeError(
                    f"Loop '{loop_id}' not found in loop_state for variable '{name}'. "
                    f"Available loops: {list(self.loop_state.keys())}. "
                    f"Is the execution loop running?"
                )

            return self.loop_state[loop_id]

        if method == "alias":
            # NBX v0.1: alias to another variable
            target = resolver_node.get("target")
            if not target:
                raise RuntimeError(f"Method 'alias' for '{name}' requires 'target'")
            return self.get(target)

        raise RuntimeError(f"Unsupported resolver method '{method}' for variable '{name}'")

    def resolve_all(self) -> Dict[str, Any]:
        """Resolves all variables defined in the contract and returns the global store."""
        for var_name, var_spec in self.contract.items():
            # Skip internal metadata keys
            if var_name.startswith("_"):
                continue
            if var_name not in self.resolved:
                self.resolved[var_name] = self._resolve_single(var_name, var_spec)
        return self.resolved
