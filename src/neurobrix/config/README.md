# Hardware Profiles, Families, and Certified Tuning Tables

Sub-engine #16 (Certified settings and machine facts):
- `vendors/`: per-architecture hardware facts (throughput, bandwidth, KV page size, memory rules).
- `hardware/`: machine profile templates.
- `families/`: per-modality default configuration schemas.
- `autotune/` and `census/`: certified kernel tuning tables and derived launch censuses per GPU
  architecture so inference launches without runtime autotuning delays.
