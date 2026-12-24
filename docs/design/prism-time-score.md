# Prism Candidate Plan Time Score

Status: design note aligned with `src/neurobrix/pytorch/prism/work.py`,
`src/neurobrix/pytorch/prism/time_estimate.py`, `src/neurobrix/triton/prism/work.py`,
`src/neurobrix/triton/prism/time_estimate.py`, and `src/neurobrix/config/vendors/`.

## 1. Measured Machine Facts

Each vendor hardware profile (`config/vendors/<vendor>/<arch>.yml`, e.g. `apple_m4_pro.yml`)
records measured device constants: compute throughput by dtype, device memory bandwidth, host-to-
device transfer bandwidth, and inter-device link bandwidth. Prism reads these facts directly from
the active hardware profile.

## 2. Component Work Derivation

`work.py` (in both `pytorch/prism/` and `triton/prism/`) walks each component graph using the same
symbolic shape resolution as peak activation profiling. For each op it sums:

- Floating-point operations (GEMMs, convolutions, attention, elementwise ops).
- Memory traffic bytes (weight reads, activation reads and writes).

No device execution or benchmark run is required during planning.

## 3. Candidate Plan Time Estimate and Ranking

`time_estimate.py` combines the component work (section 2) with the machine facts (section 1) and
the candidate strategy placement (resident, multi-GPU sharded, tiled, or streamed) to estimate wall
seconds for a request:

- Compute time = FLOPs / device throughput at the op compute width.
- Memory time = bytes / device memory bandwidth.
- Transfer time = cross-link bytes / link bandwidth (host-to-device for streamed layers or experts,
  device-to-device for sharded or pipelined components).

Prism stores the estimated seconds on the chosen plan and alongside every ranked candidate
(`solver.py`) so plan selection is auditable and prefers the fastest strategy that fits in memory.
