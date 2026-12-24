# Vendor Hardware Configurations

These YAML files are the runtime source of truth for architecture-dependent parameters
(block sizes, precision capabilities, memory budgets, and allocator policies). They are loaded by
`core/config/loader.py` (`get_vendor_config(vendor, architecture)`), which raises
`FileNotFoundError` when a requested file is missing rather than falling back to hardcoded values.

## Layout

One file per architecture under `vendors/<vendor>/<architecture>.yml`:
- `nvidia/`
- `amd/`
- `apple/`
- `intel/`
- `cpu/`

Shared engine-wide policies live in `policies.yml` and are overridden whenever an architecture
file declares its own value.

The per-machine detected hardware profile is a separate artifact generated at first run by
hardware autodetection, not one of these files.

## Source of Values (`validation_status`)

Each architecture file declares a `validation_status` in its top comment block:

| status | meaning |
|---|---|
| `validated_empirical` | Values measured on hardware; inline comments record the measurement provenance. |
| `hand_curated_from_docs` | Values derived from manufacturer documentation; inline comments cite the documentation basis. |

## Per-Key Source Annotation

Every non-obvious key carries an inline comment recording its rationale or source (hardware
measurement or manufacturer documentation). Do not mark a documentation-derived value as
empirically measured.

## Adding a New Vendor or Architecture

1. Create `vendors/<vendor>/<architecture>.yml` following the schema of an existing architecture
   file for the same vendor family.
2. Set the `validation_status` comment accurately (`validated_empirical` or `hand_curated_from_docs`).
3. Fill values from hardware measurement or manufacturer documentation, citing sources inline.
4. Ensure hardware autodetection maps the detected compute capability or architecture string to
   this file name.
