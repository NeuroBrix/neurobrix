# NeuroBrix Engine Flags Reference

Generated from `neurobrix.cli.create_parser(show_dev=True)`, `neurobrix.core.runtime.request_options`,
and `src/neurobrix/config/families/*.yml`. Do not edit by hand; regenerate with
`PYTHONPATH=src python tools/flags_reference.py`.

Every container declares which options it reads. Inspect any installed model with
`neurobrix inspect <model> --json` or query a running HTTP daemon at `GET /v1/capabilities`
to obtain the exact `request_options` and `serve_options` tables (including `supported`,
`reason`, `default`, `choices`, and `modes`) for that container.

## 1. Compute branch and execution mode flags

NeuroBrix ships two independent compute branches over the same `.nbx` container:
`--triton` (nbxtensor, zero PyTorch) and `--compiled` (PyTorch). With no branch flag,
`--triton` is the default on Linux and macOS when a GPU is available (even when PyTorch
is installed); `--compiled` is selected by default on Windows or when no GPU is in sight.
`--triton-sequential` and `--sequential` execute one operation at a time for debugging only.

| Flag | Commands | Default | Description |
|------|----------|---------|-------------|
| `--triton` | `serve`, `run`, `chat`, `upscale` | off | Triton-pure compiled mode (NeuroBrix Triton kernels; the default) |
| `--compiled` | `serve`, `run`, `chat`, `upscale` | off | PyTorch fused graph + cuDNN/cuBLAS (the PyTorch branch; the default engine is --triton) |
| `--triton-sequential` | `serve`, `run`, `chat`, `upscale` | off | Triton-pure eager op-by-op (debug Triton) |
| `--sequential` | `serve`, `run`, `chat`, `upscale` | off | PyTorch eager op-by-op (no fusion, debug) |

## 2. Serving, Prism placement, memory, and quantization flags

These flags configure the daemon (`neurobrix serve`), placement, KV cache, long-context
scaling, runtime weight quantization, and SSD streaming. Most also apply to `run` and `chat`.

### Decode session, KV cache, and long-context flags

Applicable when `serve_options.decode_session.supported` is `true` (and `--rope-factor` when
`serve_options.rope_scaling.supported` is `true` for containers declaring YaRN long-context).

| Flag | Commands | Default | Description |
|------|----------|---------|-------------|
| `--max-context` `MAX_CONTEXT` | `serve`, `run`, `chat` | - | Cap the serving KV cache context window in tokens (e.g. 4096; clamped to model max_position_embeddings) |
| `--kv-quant` `KV_QUANT` | `serve`, `run`, `chat` | `none` | KV cache quantization mode: none, int8, fp8, or int4_asymmetric (default: none) |
| `--hicache-l2-mb` `HICACHE_L2_MB` | `serve`, `run`, `chat` | `0` | Cap in MB on the host RAM KV prefix cache (0 = default break-even gate: uses the profile budget only where restoring beats recomputing; &gt; 0 forces on with that cap; serving.kv_host_tier_mb: 0 turns it off) |
| `--hicache-l3-dir` `HICACHE_L3_DIR` | `serve`, `run`, `chat` | - | Directory for L3 disk KV prefix cache (optional) |
| `--chunked-prefill-tokens` `CHUNKED_PREFILL_TOKENS` | `serve`, `run`, `chat` | `0` | Chunk size in tokens for chunked prefill (0 = off) |
| `--no-compact` | `serve`, `run`, `chat` | off | Refuse a conversation that reaches the context limit, with a clear error, instead of replacing its oldest messages with a summary |
| `--speculative` `SPECULATIVE` | `serve`, `run`, `chat` | `none` | Lossless speculative decoding mode: none or ngram (default: none) |
| `--rope-factor` `ROPE_FACTOR` | `serve`, `run`, `chat` | - | YaRN RoPE scaling factor &gt;= 1.0 for long-context models (overrides automatic step) |

### Runtime weight quantization and SSD streaming flags

Applicable across neural containers (`serve_options.weight_quant` and `serve_options.ssd_streaming`).

| Flag | Commands | Default | Description |
|------|----------|---------|-------------|
| `--quantize-weights` `QUANTIZE_WEIGHTS` | `serve`, `run`, `chat` | `none` | Runtime 2D linear weight quantization: none, int8, int4, int4_hadamard (default: none) |
| `--drop-original-weights` | `serve`, `run`, `chat` | off | Drop extracted unquantized weight shards after NBXQ1 cache write (requires --quantize-weights) |
| `--ssd-stream-budget-mb` `SSD_STREAM_BUDGET_MB` | `serve`, `run`, `chat` | `0` | Chunk buffer budget in MB for disk-backed tensor streaming (0 = off) |

### Daemon, HTTP API, hardware, and consent flags

| Flag | Commands | Default | Description |
|------|----------|---------|-------------|
| `--model` `MODEL` | `serve`, `run`, `chat`, `upscale` | required | Model name |
| `--hardware` `HARDWARE` | `serve`, `run`, `chat`, `upscale` | - | Hardware profile ID. Auto-detected if omitted. |
| `--timeout` `TIMEOUT` | `serve` | - | Idle timeout in seconds (overrides configured idle_timeout_s for this launch) |
| `--keep-alive` `KEEP_ALIVE` | `serve` | - | Idle VRAM auto-unload TTL in seconds (0 = unload after each request, -1 = stay resident until --timeout/stop) |
| `--max-concurrent` `MAX_CONCURRENT` | `serve` | `1` | Requests whose decode steps interleave on the one model (default 1: one at a time). Above 1, greedy text requests that keep no session run side by side; every other request still runs alone, in its place in the queue |
| `--accept-slow` | `serve`, `run`, `chat` | off | Proceed without prompting when Prism selects a slow execution plan (CPU offload or full CPU execution). |
| `--foreground` | `serve` | off | Run in foreground (block terminal, for debugging) |
| `--ready-fd` `READY_FD` | `serve` | - | POSIX: an inherited pipe fd; the ready record (one JSON line) is written there once the daemon accepts, then the fd is closed |
| `--http` | `serve` | off | Also serve the OpenAI-compatible HTTP API (/v1/...) on this daemon (default address: serving.http_host:http_port in config/system.yml) |
| `--http-host` `HTTP_HOST` | `serve` | - | Address of the HTTP API (with --http); a non-loopback one needs --api-key-file |
| `--http-port` `HTTP_PORT` | `serve` | - | Port of the HTTP API (with --http) |
| `--api-key-file` `API_KEY_FILE` | `serve` | - | A file holding the API key the HTTP API requires (Authorization: Bearer) |
| `--ready-file` `READY_FILE` | `serve` | - | A file the ready record (one JSON line) is written to, whole, once the daemon accepts (the Windows launcher reads it there) |
| `-v`, `--verbose` | `serve`, `run`, `chat`, `upscale` | - | -v: the engine's developer lines; -vv: and the traceback of an error (NBX_LOG=debug: both) |

### Execution, output, and plan flags (`run` and `upscale`)

| Flag | Commands | Default | Description |
|------|----------|---------|-------------|
| `--explain-plan` | `run` | off | Print the placement plan - the strategy, why it won and what it beat, every component with its device and memory - then exit without loading anything |
| `--json` | `run` | off | with --explain-plan: the plan as one JSON record on stdout |
| `--input` `INPUT` | `run`, `upscale` | - | Input file path routed by family declaration |
| `--no-resolution-binning` | `run` | off | Generate at the size asked. A model whose vendor bins its sizes (the container records it) otherwise generates at its nearest trained size and resizes back, said on the launch line |
| `--output` `OUTPUT` | `run`, `upscale` | - | Output file path (default: output.png) |
| `--seed` `SEED` | `run` | - | Random seed for reproducibility |
| `--set` `KEY=VALUE` | `run` | - | Set arbitrary runtime variable (e.g., --set global.cfg=7.5) |
| `--ephemeral` | `run` | off | Run one-shot in-process without starting or using a serving daemon (frees VRAM on exit). |
| `--certified-only` | `run` | off | Confirmation run: every autotuned kernel is served from the certified directory, or the run fails naming the missing key and its census row - never a runtime sweep, never the local replay cache (NBX_AUTOTUNE_CERTIFIED_ONLY=1). |
| `--no-condition-on-previous-text` | `run` | off | Disable conditioning on previous window text (stt: Whisper) |
| `--no-score-norm` | `run` | off | Disable beam hypothesis length normalization (stt: Parakeet TDT) |
| `--mode` `{auto,text,chat,image,audio,video,t2i,img2img,inpainting,t2v,i2v,v2v}` | `run`, `upscale` | - | Execution mode. Required for multimodal (text\|image). Auto-deduced for other families from inputs provided. |
| `--profile-kernels` `JSON` | `run` | - | Time every GPU kernel of the request on its own (Triton modes only; Metal) and print them ranked by GPU time (with JSON: the whole table written there); each kernel runs alone, so the table ranks kernels and is not the run's speed |
| `--proof-card` `N` | `run` | - | A spare card the run is given for the element-wise proofs of its first launch (a visible ordinal, numbered as the plan numbers its cards; Triton modes): declared to the library with the plan's own cards, the proof's worker runs on the freest of them. Without it, only the plan's cards |

## 3. Container request options (131 options)

Every request option judged by `neurobrix.core.runtime.request_options` across CLI (`run`, `upscale`)
and HTTP serving. An option not read by the loaded container is ignored with a single info line on CLI
(or exposed with `supported: false` and `reason` in `GET /v1/capabilities` and `neurobrix inspect --json`).

| Option | CLI Flag | API Field | Kind | Families | Container activation requirement |
|--------|----------|-----------|------|----------|----------------------------------|
| `prompt` | `--prompt` | `prompt` | `string` | audio_llm, embedding, image, llm, multimodal, stt, tts, video, vlm | Container reads a text prompt (all text/media families except transducer-only STT). |
| `turns` | `--turns` | - | `string` | llm, multimodal, vlm | Container family supports multi-turn text conversations. |
| `system` | `--system` | - | `string` | audio_llm, llm, multimodal, vlm | Container chat template writes a system turn or runtime/defaults.json declares system_prompt. |
| `chat_mode` | `--chat/--no-chat` | - | `boolean` | audio_llm, llm, multimodal, vlm | Container family supports toggling chat-template formatting. |
| `thinking` | `--thinking/--no-thinking` | `enable_thinking` | `boolean` | llm, multimodal, vlm | Container chat template declares enable_thinking. |
| `temperature` | `--temperature` | `temperature` | `number` | audio_llm, llm, multimodal, stt, tts, vlm | Container flow uses temperature sampling (sampling_contract.FLOW_SAMPLING). |
| `top_k` | `--top-k` | `top_k` | `integer` | audio_llm, llm, multimodal, tts, vlm | Container flow uses top-k sampling (sampling_contract.FLOW_SAMPLING). |
| `top_p` | `--top-p` | `top_p` | `number` | audio_llm, llm, multimodal, tts, vlm | Container flow uses top-p sampling (sampling_contract.FLOW_SAMPLING). |
| `min_p` | `--min-p` | `min_p` | `number` | tts | Container flow uses min-p sampling (sampling_contract.FLOW_SAMPLING). |
| `repetition_penalty` | `--repetition-penalty` | `repetition_penalty` | `number` | audio_llm, llm, multimodal, stt, tts, vlm | Container flow uses repetition penalty (sampling_contract.FLOW_SAMPLING). |
| `presence_penalty` | `--presence-penalty` | `presence_penalty` | `number` | audio_llm, llm, multimodal, vlm | Container flow uses presence penalty (sampling_contract.FLOW_SAMPLING). |
| `documents` | `--documents` | `documents` | `object` | audio_llm, llm, multimodal | Container chat template declares a documents block. |
| `citations` | `--citations` | - | `boolean` | audio_llm, llm, multimodal | Container chat template declares grounded citation controls. (Active when --documents is passed.) |
| `hallucinations` | `--hallucinations` | - | `boolean` | audio_llm, llm, multimodal | Container chat template declares hallucination controls. (Active when --documents is passed.) |
| `clear_thinking` | `--clear-thinking/--no-clear-thinking` | - | `boolean` | audio_llm, llm, multimodal | Container chat template declares clear_thinking. |
| `reasoning_effort` | `--reasoning-effort` | `reasoning_effort` | `string` | audio_llm, llm, multimodal, vlm | Container chat template declares reasoning_effort. |
| `template_args` | `--template-arg` | `chat_template_kwargs` | `object` | audio_llm, llm, multimodal, vlm | Container ships a chat template. |
| `rope_factor` | `--rope-factor` | `rope_factor` | `number` | llm, multimodal, vlm | Container declares YaRN long-context RoPE scaling in runtime/defaults.json. |
| `max_tokens` | `--max-tokens` | `max_tokens` | `integer` | audio_llm, llm, multimodal, stt, tts, vlm | Container flow decodes a token sequence (autoregressive, VLM, audio_llm, dual_ar, tts_llm, next_token_diffusion, encoder_decoder). |
| `audio` | `--audio` | `audio` | `file_audio` | audio_llm, multimodal, stt, tts, vlm | Container has an audio encoder or speech-to-speech input. |
| `input_image` | `--input-image` | `input_image` | `file_image` | image, multimodal, upscaler, video, vlm | Container has a vision encoder, VAE encoder, upscaler input, or image-to-video conditioning. |
| `last_image` | `--last-image` | `last_image` | `file_image` | video | Video container declares last-frame image conditioning. |
| `input_video` | `--input-video` | `input_video` | `file_video` | multimodal, upscaler, vlm | Container accepts an input video for visual understanding or upscaling. |
| `messages` | `--messages` | `messages` | `object` | audio_llm, multimodal, vlm | Container supports structured multimodal conversations (VLM or audio_llm). |
| `mask_image` | `--mask-image` | `mask_image` | `file_image` | image, video | Container accepts an inpainting, masked-start, or clip-folding mask. |
| `reference_image` | `--reference-image` | `reference_image` | `file_image` | image, video | Container accepts a reference image for masked editing or clip-folding video generation. |
| `video` | `--video` | `video` | `file_video` | video | Container supports video-to-video conditioning. |
| `video_at` | `--video-at` | `input_video_at` | `string` | video | Video container declares clip-conditioning placement. (Active when --video is passed.) |
| `video_frames` | `--video-frames` | `input_video_frames` | `integer` | video | Video container declares clip-conditioning frame count. (Active when --video is passed.) |
| `reference_audio` | `--reference-audio` | `reference_audio` | `file_audio` | multimodal, tts | Container supports voice cloning from a reference audio recording. |
| `reference_text` | `--reference-text` | `reference_text` | `string` | multimodal, tts | Container pairs a reference audio recording with its transcript. (Active when --reference-audio is passed.) |
| `speaker` | `--speaker` | `voice` | `string` | multimodal, tts | Container declares named voices or a shipped voicepack. |
| `no_voice` | `--no-voice` | `no_voice` | `boolean` | tts | Container uses next-token diffusion speech that can select voices automatically. |
| `exaggeration` | `--exaggeration` | `exaggeration` | `number` | tts | Container uses speech-code TTS (flow.type='tts_llm'). |
| `tts_model` | `--tts-model` | `tts_model` | `string` | tts | Container declares multiple language speech models. |
| `text_reading` | `--text-reading` | `text_reading` | `string` | tts | Container declares multiple text-reading presets. |
| `language` | `--language` | `language` | `string` | audio_llm, multimodal, stt, tts | Container declares selectable languages (STT language tokens, phoneme front-end, voice tasks, or multilingual TTS). |
| `task` | `--task` | `task` | `string` | multimodal, stt | Container declares selectable tasks (encoder-decoder STT translate/transcribe or voice tasks). |
| `steps` | `--steps` | `steps` | `integer` | image, multimodal, tts, video | Container runs iterative denoising steps or a diffusion vocoder. |
| `cfg` | `--cfg` | `guidance_scale` | `number` | image, multimodal, tts, video | Container runs classifier-free or embedded guidance. |
| `cfg_2` | `--cfg-2` | `guidance_scale_2` | `number` | video | Diffusion container declares dual-denoiser CFG experts. |
| `image_cfg` | `--image-cfg` | `image_guidance_scale` | `number` | multimodal, video | Container supports three-pass image/video guidance or reference image editing. (Active when an image or video input is passed.) |
| `reference_guidance` | `--reference-guidance` | `reference_guidance` | `string` | multimodal | Multimodal container declares reference-image editing guidance formulas. (Active when an image is passed in image mode.) |
| `translate_prompt` | `--translate-prompt` | `translate_prompt` | `boolean` | multimodal | Container declares prompt_translation in runtime/defaults.json. |
| `control_scale` | `--control-scale` | `control_scale` | `number` | video | Video container declares clip-folding control conditioning. |
| `height` | `--height` | `size` | `integer` | image, multimodal, video | Container generates images or videos with configurable output height. |
| `width` | `--width` | `size` | `integer` | image, multimodal, video | Container generates images or videos with configurable output width. |
| `num_frames` | `--num-frames` | `num_frames` | `integer` | video | Video container generates a configurable number of frames. |
| `fps` | `--fps` | `fps` | `number` | multimodal, upscaler, video, vlm | Video generator or visual container reads a frame rate. |
| `negative_prompt` | `--negative-prompt` | `negative_prompt` | `string` | image, multimodal, video | Diffusion container runs multi-pass classifier-free guidance (guidance_mode='cfg' or guidances.classifier_free). |
| `strength` | `--strength` | `strength` | `number` | image, video | Container supports noised-latent img2img, v2v, or masked-start denoising. (Active when an input image, reference image, or input video is passed.) |
| `speed` | `--speed` | `speed` | `number` | tts | Phoneme TTS container supports adjustable speech speed. |
| `split_pattern` | `--split-pattern` | `split_pattern` | `string` | tts | Phoneme TTS container splits text before phonemization. |
| `tagger` | `--tagger` | `tagger` | `string` | tts | Phoneme TTS container declares part-of-speech taggers. |
| `phonemes` | `--phonemes` | `input_type` | `boolean` | tts | Container uses a phoneme TTS front-end. |
| `phonemes_only` | `--phonemes-only` | `phonemes_only` | `boolean` | tts | Container uses a phoneme TTS front-end. |
| `as_made` | `--stream` | `stream` | `boolean` | tts | TTS container supports incremental chunked audio streaming. |
| `word_timestamps` | `--word-timestamps` | `word_timestamps` | `boolean` | stt, tts | Container supports timed STT decoding or phoneme TTS word timing. |
| `output_format` | `--output-format` | `output_format` | `string` | stt | STT container supports timed transcript output formats. |
| `temperature_increment_on_fallback` | `--temperature-increment-on-fallback` | `temperature_increment_on_fallback` | `number` | stt | Container uses encoder-decoder STT fallback decoding. |
| `max_line_width` | `--max-line-width` | `max_line_width` | `integer` | stt | STT container supports timed subtitle formatting. |
| `max_line_count` | `--max-line-count` | `max_line_count` | `integer` | stt | STT container supports timed subtitle formatting. |
| `max_words_per_line` | `--max-words-per-line` | `max_words_per_line` | `integer` | stt | STT container supports timed subtitle formatting. |
| `highlight_words` | `--highlight-words` | `highlight_words` | `boolean` | stt | STT container supports timed word highlighting. |
| `num_images` | `--num-images` | `n` | `integer` | image, video | Container family supports multi-output batch generation (image or video). |
| `pag_scale` | `--pag-scale` | `pag_scale` | `number` | image | Container declares skipped_attention guidance in runtime/defaults.json. |
| `guidance_type` | `--guidance-type` | `guidance_type` | `string` | video | Container declares selectable guidances in runtime/defaults.json. |
| `apg_mode` | `--apg-mode` | `apg_mode` | `string` | video | Container declares adaptive_projected guidance in runtime/defaults.json. |
| `stg_scale` | `--stg-scale` | `stg_scale` | `number` | video | Container declares skipped_attention guidance in runtime/defaults.json. |
| `stg_layers` | `--stg-layers` | `stg_layers` | `string` | video | Container declares skipped_attention guidance in runtime/defaults.json. |
| `step_spacing` | `--step-spacing` | `step_spacing` | `string` | video | Container declares selectable step_spacings in runtime/defaults.json. |
| `motion_score` | `--motion-score` | `motion_score` | `string` | video | Container declares motion_score presets in runtime/defaults.json. |
| `lora_path` | `--lora-path` | `lora_path` | `string_list` | image, multimodal, video | Diffusion or image-generation container supports runtime LoRA adapters. |
| `lora_scale` | `--lora-scale` | `lora_scale` | `number` | image, multimodal, video | Diffusion or image-generation container scales attached LoRA adapters. (Active when --lora-path is passed.) |
| `guidance_mode` | `--guidance-mode` | `guidance_mode` | `string` | image | Container declares classifier_free guidance modes in runtime/defaults.json. |
| `decoder` | `--decoder` | `decoder` | `string` | image | Container declares selectable decoders in runtime/defaults.json. |
| `scheduler` | `--scheduler` | `scheduler` | `string` | image, video | Container declares selectable schedulers in runtime/defaults.json. |
| `flow_shift` | `--flow-shift` | `flow_shift` | `number` | image, video | Container uses a flow-matching scheduler with configurable shift. |
| `style` | `--style` | `style` | `string` | image | Container declares style presets in runtime/defaults.json. |
| `cfg_normalization` | `--cfg-normalization` | `cfg_normalization` | `number` | image | Container declares cfg_normalization in runtime/defaults.json. |
| `cfg_truncation` | `--cfg-truncation` | `cfg_truncation` | `number` | image | Container declares cfg_truncation in runtime/defaults.json. |
| `guidance_interval` | `--guidance-interval` | `interval_guidance` | `string` | image | Container declares guidance_interval in runtime/defaults.json. |
| `outscale` | `--outscale` | `outscale` | `number` | upscaler | Container belongs to the upscaler family. |
| `alpha_upsampler` | `--alpha-upsampler` | `alpha_upsampler` | `string` | upscaler | Container belongs to the upscaler family. |
| `ext` | `--ext` | `ext` | `string` | upscaler | Container belongs to the upscaler family. |
| `tile` | `--tile` | `tile` | `integer` | upscaler | Container belongs to the upscaler family. |
| `tile_pad` | `--tile-pad` | `tile_pad` | `integer` | upscaler | Container belongs to the upscaler family. |
| `tile_overlap` | `--tile-overlap` | `tile_overlap` | `integer` | upscaler | Container belongs to the upscaler family. |
| `pre_pad` | `--pre-pad` | `pre_pad` | `integer` | upscaler | Container belongs to the upscaler family. |
| `patches_size` | `--patches-size` | `patches_size` | `integer` | upscaler | Container belongs to the upscaler family. |
| `padding` | `--padding` | `padding` | `integer` | upscaler | Container belongs to the upscaler family. |
| `pad_size` | `--pad-size` | `pad_size` | `integer` | upscaler | Container belongs to the upscaler family. |
| `beam_size` | `--beam-size` | `beam_size` | `integer` | audio_llm, stt | Container uses beam search (encoder_decoder, rnnt, or audio_llm). |
| `best_of` | `--best-of` | `best_of` | `integer` | stt | Container uses encoder-decoder STT decoding. |
| `patience` | `--patience` | `patience` | `number` | stt | Container uses encoder-decoder STT beam search. |
| `length_penalty` | `--length-penalty` | `length_penalty` | `number` | audio_llm, stt | Container uses encoder-decoder or audio_llm beam decoding. |
| `condition_on_previous_text` | `--condition-on-previous-text` | `condition_on_previous_text` | `boolean` | stt | Container uses encoder-decoder STT decoding. |
| `compression_ratio_threshold` | `--compression-ratio-threshold` | `compression_ratio_threshold` | `number` | stt | Container uses encoder-decoder STT decoding. |
| `logprob_threshold` | `--logprob-threshold` | `logprob_threshold` | `number` | stt | Container uses encoder-decoder STT decoding. |
| `no_speech_threshold` | `--no-speech-threshold` | `no_speech_threshold` | `number` | stt | Container uses encoder-decoder STT decoding. |
| `clip_timestamps` | `--clip-timestamps` | `clip_timestamps` | `string` | stt | Container uses encoder-decoder STT decoding. |
| `hallucination_silence_threshold` | `--hallucination-silence-threshold` | `hallucination_silence_threshold` | `number` | stt | Container uses encoder-decoder STT decoding. |
| `suppress_tokens` | `--suppress-tokens` | `suppress_tokens` | `string` | stt | Container uses encoder-decoder STT decoding. |
| `carry_initial_prompt` | `--carry-initial-prompt` | `carry_initial_prompt` | `boolean` | stt | Container uses encoder-decoder STT decoding. |
| `prepend_punctuations` | `--prepend-punctuations` | `prepend_punctuations` | `string` | stt | Container uses encoder-decoder STT decoding. |
| `append_punctuations` | `--append-punctuations` | `append_punctuations` | `string` | stt | Container uses encoder-decoder STT decoding. |
| `decoding_strategy` | `--decoding-strategy` | `decoding_strategy` | `string` | stt | Container uses RNN-T transducer STT decoding. |
| `score_norm` | `--score-norm` | `score_norm` | `boolean` | stt | Container uses RNN-T transducer STT decoding. |
| `softmax_temperature` | `--softmax-temperature` | `softmax_temperature` | `number` | stt | Container uses RNN-T transducer STT decoding. |
| `maes_num_steps` | `--maes-num-steps` | `maes_num_steps` | `integer` | stt | Container uses RNN-T transducer MAES decoding. |
| `maes_prefix_alpha` | `--maes-prefix-alpha` | `maes_prefix_alpha` | `integer` | stt | Container uses RNN-T transducer MAES decoding. |
| `maes_expansion_gamma` | `--maes-expansion-gamma` | `maes_expansion_gamma` | `number` | stt | Container uses RNN-T transducer MAES decoding. |
| `maes_expansion_beta` | `--maes-expansion-beta` | `maes_expansion_beta` | `integer` | stt | Container uses RNN-T transducer MAES decoding. |
| `segment_gap_threshold` | `--segment-gap-threshold` | `segment_gap_threshold` | `integer` | stt | Container uses RNN-T transducer STT decoding. |
| `ngram_lm_model` | `--ngram-lm-model` | `ngram_lm_model` | `string` | stt | Container uses RNN-T transducer n-gram LM decoding. |
| `ngram_lm_alpha` | `--ngram-lm-alpha` | `ngram_lm_alpha` | `number` | stt | Container uses RNN-T transducer n-gram LM decoding. |
| `image_tokens` | `--image-tokens` | `image_tokens` | `integer` | multimodal, vlm | Container visual preprocessor accepts an image token budget. (Active when an image input is passed.) |
| `video_tokens` | `--video-tokens` | `video_tokens` | `integer` | multimodal, vlm | Container visual preprocessor accepts a video token budget. (Active when a video input is passed.) |
| `image_min_pixels` | `--image-min-pixels` | `image_min_pixels` | `integer` | multimodal, vlm | Container visual preprocessor accepts minimum image pixels. (Active when an image input is passed.) |
| `image_max_pixels` | `--image-max-pixels` | `image_max_pixels` | `integer` | multimodal, vlm | Container visual preprocessor accepts maximum image pixels. (Active when an image input is passed.) |
| `video_min_pixels` | `--video-min-pixels` | `video_min_pixels` | `integer` | multimodal, vlm | Container visual preprocessor accepts minimum video pixels. (Active when a video input is passed.) |
| `video_max_pixels` | `--video-max-pixels` | `video_max_pixels` | `integer` | multimodal, vlm | Container visual preprocessor accepts maximum video pixels. (Active when a video input is passed.) |
| `max_slices` | `--max-slices` | `max_slices` | `integer` | multimodal, vlm | Container visual preprocessor accepts a slice limit. (Active when an image or video input is passed.) |
| `sampled_frames` | `--sampled-frames` | `sampled_frames` | `integer` | multimodal, vlm | Container video preprocessor accepts a sampled frame count. (Active when a video input is passed.) |
| `min_sampled_frames` | `--min-sampled-frames` | `min_sampled_frames` | `integer` | multimodal, vlm | Container video preprocessor accepts a minimum sampled frame count. (Active when a video input is passed.) |
| `max_sampled_frames` | `--max-sampled-frames` | `max_sampled_frames` | `integer` | multimodal, vlm | Container video preprocessor accepts a maximum sampled frame count. (Active when a video input is passed.) |
| `stack_frames` | `--stack-frames` | `stack_frames` | `integer` | multimodal, vlm | Container video preprocessor accepts a frame-stacking factor. (Active when a video input is passed.) |
| `video_sound` | `--video-sound` | `video_sound` | `boolean` | multimodal, vlm | Container video preprocessor hears the audio track of input videos. (Active when a video input is passed.) |
| `frame_sampling` | `--frame-sampling` | `frame_sampling` | `string` | multimodal, vlm | Container video preprocessor accepts a frame sampling strategy. (Active when a video input is passed.) |
| `duplex` | `--duplex` | - | `boolean` | multimodal | Container declares topology.json flow.duplex. |
| `duplex_window` | `--duplex-window` | `window` | `string` | multimodal | Container declares topology.json flow.duplex. |
