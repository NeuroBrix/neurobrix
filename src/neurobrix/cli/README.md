# Command-Line Interface

Sub-engine #17 (CLI door): user entry point (`run`, `serve`, `chat`, `upscale`, `inspect`,
`coverage`, `import`, `list`, `remove`). Delegates execution to the same runtime sub-engines as the
HTTP serving door so CLI and server produce identical results.
