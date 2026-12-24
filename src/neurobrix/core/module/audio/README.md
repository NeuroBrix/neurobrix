# Core Audio Domain (`core/module/audio/`)

Sub-engine #14 (Domain bricks - audio) - pure-Python audio I/O, DSP, and speech helpers.

- `sound_loading.py`, `sound_as_made.py`, `mel_dsp.py`, `vlm_sound.py`: audio loading, streaming output, mel spectrograms, and multimodal audio helpers.
- `spoken_voice.py`, `voice_index.py`: voice selection and voice catalog indexing.
- `beam_search.py`, `stt_timing.py`, `stt_longform.py`, `stt_formats.py`: speech-to-text beam search, timestamps, long-form chunking, and transcript formatting.

Note: text-to-phoneme front-ends live in `core/components/`.
