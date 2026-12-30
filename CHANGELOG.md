# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.2] - 2026-12-30
### Added
- **The catalogue counts 65 models, each validated on both engines**: Gemma 4 (E4B, 12B, 26B-A4B, 31B), MedGemma 2 (E4B, 26B-A4B), Qwen3.8-27B, GLM-4.7-Flash, Phi-4-reasoning, DeepSeek-Prover-V2-7B, Qwen2.5-Coder (7B, 14B), Devstral-Small-2-24B, Z-Image-Turbo, SwinIR real-world x4 and DRCT x4 join it.
- **`neurobrix serve` keeps the weights warm between requests, and does so by default**: the model stays in GPU memory until `neurobrix stop`, and `run` and `chat` use the running daemon. `neurobrix run --ephemeral` frees everything as soon as the request ends.
- **KV cache quantization**: `--kv-quant int8|fp8|int4_asymmetric` on both engines; positions that overflow to host memory stay in the quantized format.
- **Weight quantization at load**: `--quantize-weights int8|int4|int4_hadamard`.
- **`ExpertStore` for mixture-of-experts layers whose experts are stored stacked in one tensor**: the experts a request uses sit on the card, the others stay in host memory or are streamed from the SSD.
- **Operation splitting (`OperationSplitter`) under `zero3`**: an operation too large for the card runs in slices, with the same result.
- **`tools` reach the prompt on every multimodal flow**, as they do for a text model.

### Fixed
- **A replayed plan of the Triton engine (`FrozenPlan`) isolates its inputs**: the caller's tensors and the slots at its boundary are held apart from the plan's own memory.
- **`residual_rms_norm_fused` computes in the weight width its component declares** on the Triton engine.

### Fixed
- Chatterbox reads a text as either of its creator's programs does: `--text-reading capitals_kept` with `--tts-model v3` (`text_reading` over HTTP) keeps its capitals, as his demonstration of v3 does; without it, the text is read as before.
- The program that stresses Russian is installed with the data and the packages the engine names itself, each package and all it asks for held to its version and its digest; a container that asks for others is refused, and an archive never writes over a file already there. It leaves no file of its own in the folder the engine is called from. `neurobrix run` through a running server reads `--reference-audio`, `--audio`, `--reference-image`, `--mask-image`, `--ngram-lm-model` and each repeated `--speaker` file from the folder of the command. An empty `reference_text` or `reference_audio` list over HTTP is a 400 that names its key.
- A voice that holds two readers of its text (Kokoro-82M) is planned for the one the request uses, on both engines; every
  request to it was refused.
- NVIDIA V100: 6 051 kernel settings of the Triton branch are chosen again on the time of the card alone, 2 523 of them for sizes that had none.
- VACE video conditioning: float64 timestamp arithmetic in `spread_to_last_indices`, unified video/mask geometry resolution, strict `fit` filter validation (`antialias`, `align_corners`, unknown `resample`), and preserved `.mkv` extension for `video/x-matroska` data URLs.
- YaRN long context: `yarn_inv_freq` requires explicit `beta_fast` and `beta_slow` parameters (no silent defaults), and unit tests skip cleanly without Torch.
- Torch-free Triton unit test infrastructure: pure-NumPy `HostTensor` (exact IEEE-754 `bfloat16` ties-to-even) enabling Triton stream/CFG/PAG tests without Torch or GPU.


### Added
- **VACE video/mask control, serving, `control_scale`, and dual-expert `guidance_scale_2`** on both branches, CLI (`run`), and HTTP serving (`/v1/videos/generations`): VACE `--video` now follows the creator's aspect-preserving source-clip sizing, `spread_to_last` frame sampling, rotation, all-active video-only mask, greyscale mask preservation in folded masks, single-image mask broadcast, and first/last image conditioning through one shared brick used by both CLI and serving; `--control-scale` / `control_scale` reads `runtime/defaults.json` `control_scale` with no silent default; dual-expert video models honor `--cfg-2` / `guidance_scale_2` for the low-noise expert (`t < boundary`), apply `--cfg` alone to both experts, and run a single pass when neither scale guides.
- STT transcription: Whisper segment and cross-attention DTW word timestamps, Parakeet NeMo 2.2.0 TDT token/word/segment timestamps, CLI/HTTP output formats (`txt`, `srt`, `vtt`, `tsv`, `json`, `verbose_json`, `timestamp_granularities`), Whisper beam search (`beam_size`, `best_of`, `patience`, `length_penalty`) with per-beam KV cache cloning on both branches, Parakeet TDT `beam` and `maes` (with optional KenLM shallow fusion `ngram_lm_model`/`ngram_lm_alpha`), Canary `audio_llm` beam search on both branches, full Whisper request settings (`clip_timestamps`, `hallucination_silence_threshold`, `carry_initial_prompt`, `suppress_tokens`, `condition_on_previous_text`, thresholds, `max_tokens`), and Prism memory pricing for beam caches and uncached 448-token alignment reread.
- Architectural clean-up: moved `custom::gated_delta_rule` FP32 decay/state precision contract into `core/dtype/calibration.py` + `core/runtime/precision_contract.py`, moved unified-memory `ExpertStore` cap into vendor policy `memory.unified_expert_store_room_fraction` (`policies.yml`, `apple_m4_pro.yml`) and both `host_ram_ledger.py` twins, ported `_streamable_non_block_sizes` to Triton `disk_stream_plan.py`, and shared VLM prompt/image-token expansion in `core/flow/shared_steps.py`.

### Added
- **A voice for each speaker of a script**: `--reference-audio` and `--speaker` are repeated, one a speaker in the order
  of their numbers, on the command line and over HTTP; without one, the voices the model ships are taken as its creator
  takes them, and `--no-voice` speaks in none.
- **A model that hears answers a text alone**, a question about a sound, or transcribes the sound, as its creator's
  program does; the part of the model that serves the sound is set aside for a text.
- **A video told by its first image, its last one, or a clip to continue** (`--video`, `--video-at`, `--video-frames`),
  where the model's creator offers it.
- **A voice that reads phonemes takes all its creator offers**, on the command line and over HTTP: `--speed`, a number or a
  table by length; several voices mixed, or one in a file; `--split-pattern`; `--tagger transformer`; a text given in
  phonemes, or its phonemes alone; and when each word is said (`--word-timestamps`). Without `--language`, the text is read
  in the language of its voice. Its plan holds the longest sound the speed asked can give.
- **A sound given while it is made**: `--stream` writes its file, and `stream: true` sends it over HTTP, piece by piece, for
  the voices whose creators give theirs so: a segment, a window of audio tokens or a token at a time. The samples are the
  whole sound's own.
- **A voice drawn code by code takes all its creator offers**, on the command line and over HTTP: a text in any of the
  languages its model holds (`--language`), each read as its creator reads it, and which of its speech models speaks
  (`--tts-model`); how strongly it acts the text (`--exaggeration`); `--min-p` beside the other draws; a sound said again in
  another voice (`--audio`, `input_audio`); several recordings of the voice to copy, each with its words, given in one
  load of the encoder; and a text in no voice (`--speaker none`). `neurobrix import` and `neurobrix setup` install the
  programs a language is read with, each checked file by file, in a folder no other program sees.
- **Japanese in Kokoro**, read by its creator's own programs, with a dictionary installed beside the model that asks for
  it (`neurobrix setup --dictionary` installs it later).
- **An image model starts from the picture of its request** at the `--strength` asked, from 0 to 1.
- **Past-turn reasoning, document RAG, and presence penalty** on both branches, CLI (`run`, `chat`), and HTTP serving:
  assistant `reasoning_content` is preserved across multi-turn chats and `clear_thinking` can be controlled when the
  chat template declares it; document-capable templates receive `documents` plus `citations` and `hallucinations`
  controls (validating required document keys and reporting ignored options to the caller); `presence_penalty` in
  `[-2.0, 2.0]` penalizes tokens already generated in the current response in vLLM order (repetition, presence, then
  greedy/temperature, top-k, top-p), and containers declaring `without_thinking` apply that sampling profile when
  thinking is disabled.
- **Long-context YaRN extension** on both branches, CLI (`run`, `chat`, `serve`), and HTTP serving: containers
  declaring `lm_config.long_context` (`method: "yarn"`) automatically select the smallest declared window that fits
  the prompt and requested `max_tokens` (leaving native prompts untouched and bounding container `max_tokens` to the
  native window), or honor an explicit `--rope-factor` / `rope_factor` >= 1.0 from the first token. The scaled
  `inv_freq` table and attention scale are written into the component graph before optimization passes and
  compilation, and a factor change rebuilds the component and re-prefills the conversation.

### Fixed
- A video decoded in its creator's tiles fits larger requests on one card: the convolutions a tile's memory peaks at run
  a few images at a time, with the same result, and the plan counts them as they run. A refusal names `neurobrix
  calibrate` when measuring the model on a smaller request would make room.
- **Certifying a matrix product times what its launch can run.** Where the hardware's matrix unit takes the product, only its
  own tiles are timed: the settings of the kernel it replaces were timed too, 17 of 19 candidates for a 16-bit product on a V100.
  A product with a single tile has nothing to choose and asks for no certified setting.
- **Far fewer settings to certify**: each kernel family classes its lengths by the fraction of an octave it was measured to
  need. For the matrix products, norms, softmax, reductions and paged decodes the tables hold 7549 keys where they held 19052
  (V100 16 GB) and 5928 where they held 17392 (M4 Pro).
- **A certificate says how its times were taken** (`proof.timer`): on the device alone, where they held the host's submission.
  A certificate without it is still served.
- Certifying a short kernel on a card whose clock is held times every setting briefly, then the close ones at length;
  the certificate says how many were timed at length (`proof.benched_at_length`).
- A shape certified again is proven again under every Triton version the engine pins, also where the shipped tables already hold
  an older proof of it (`neurobrix autotune certify --generator-python`): the second version skipped it. A shape ends with one
  setting under all of them, the last one proven; proven again with the setting it had, its other proofs stand.
- A census that walks a decode meets every class of every ladder: it stepped to the farthest class end and missed short ones.
- **The frames of a video of variable rate are read once each**, as the models' creators read them: a phone's clip had some
  repeated, so a part asked at its end was not its end.
- A video model told a part of a clip (`--video-at`, `--video-frames`) starts from noise alone and asks for no `--strength`;
  over HTTP, a part it cannot be told is answered 400 with the name of the field.
- Perturbed-attention guidance (`--pag-scale`) also guides when `--cfg` is 1.0.
- A transcription asked with several beams (`--beam-size`) never writes the ids its model forbids.
- A voice asked by a name the model does not have is matched as the model's creator matches it, and the voice that speaks is
  said; so is the voice of a speaker that was given none.
- `neurobrix setup --plan-only` names the dictionaries it would install and installs none, and `--json` lists them; one
  model that cannot be read no longer stops the setup of the others.
- **A request that changes how an image model is guided is planned at the passes it makes**: a negative prompt given
  to a model that then runs two passes, and a skipped-attention guidance the model applies by default, are counted
  before the run, not only when their option is written.
- A model one of whose networks stores no weight of its own and reads those of another (Ming-Lite-Omni-1.5) is planned
  by the PyTorch engine, and both are computed in the same precision.
- A video file's rotation is applied only where the model's creator applies it, and a clip padded to the model's length
  keeps each image at its own place.
- A plan counts the guidance passes the engine makes: a scale that guides nothing makes one. It no longer prints lines
  about inputs the request did not give, and a spoken question is planned at the pace of the voice asked.
- A model that answers with no limit asked says where its answer stopped when the room for it ended.
- Container metadata readers (`capabilities`, `info`, `calibrate`, `tied_weights`, `flow_reads`, `spoken_text`, and
  `text_to_phonemes`) refuse a missing or malformed `manifest.json`, `topology.json`, `topology.flow`,
  `topology.flow.type`, family contract, or component `weights_index.json` by name instead of substituting empty
  defaults (`neurobrix list` continues past a damaged installed manifest after reporting it on `stderr`), `"janus"`
  is no longer accepted as an autoregressive generator class name, and every operation-attribute reader in
  `recurrent_spec`, `moe_fusion`, `sdpa_layout`, `dead_causal_mask`, `rope_fusion`, `runtime_widths` (both branches),
  and `sequence_graph_reserve` reads arguments through `core/runtime/op_arguments.py`.
- Long prompts are no longer truncated silently to `tokenizer_config.model_max_length`: every door (CLI, `/v1/completions`, `/v1/chat/completions`, `--turns`, image, sound, voice) on both engines checks the full rendered prompt against `lm_config.max_position_embeddings` and refuses excess length by name, while diffusion text encoders keep their declared truncation and warn when a prompt is cut.
- An upscaler is planned at the size its network receives: the image with the border its creator adds, or the creator's
  patch when the network runs over patches. `serve` loads one: no image is known at that moment, and it was refused for
  want of a size. Each image is now planned at its own size, the first one included, before anything runs.
- A model that sees or hears is planned at the length its language model reads, the text and what stands for the image,
  the video or the sound together: an image alone can take twice the room that was counted. Whisper's decoder is planned
  at the length of its encoder's window, and a video that starts from an image at the one image its encoder receives,
  when the model's file says so.
- A part of a model is no longer sent to the processor because the plan that keeps it on the card had no time to be
  compared with: Sana 4K on a 32 GB V100 is planned on the card. `--explain-plan` says which measure a plan's time lacks.
- A text model whose creator fixes no answer length runs without `--max-tokens`: it answers to the end of its window, or of
  the memory its plan keeps for the conversation. Such a request was refused.
- The memory kept for a conversation counts the whole prompt - what stands for an image or a sound with the text - and the
  `--max-tokens` asked for; a long prompt could leave no room for the answer.
- The parts that turn an answer into speech are planned at the longest answer the request allows, Qwen3-Omni's among them;
  a served request that gives a longer recording to imitate is planned again before it runs.
- Janus-Pro is planned for what it is asked: an image it draws, or an answer about one, each with its own length and
  guidance. Ming-Lite-Omni 1.5's picture is planned at the size its creator rounds it to.
- `--speaker` finds a voice whatever the case of its name.
- A model run in slices gives a short request and the longer one after it the same care: the second was refused when the
  first had four rows or fewer.
- The licence accepted at an import is read in the folder in use at that moment, when `NEUROBRIX_HOME` changes.
- **A setting proven on one card of a kind is proven for every card of that kind**, whatever its memory: `neurobrix autotune
  certify` on a 16 GB V100 no longer searches again for what a 32 GB V100 has proven, also after a change of Triton
  version, and says so when it starts.
- A component run in slices sums what each slice contributes in 32 bits from its first launch: the first slice ran once in
  half precision for nothing, under a setting no certificate covers.
- What a model's creator computes in 64-bit floats is computed in 64 bits on every card that has them, on both engines:
  the positions of Flex.1-alpha, Z-Image-Turbo, PixArt and Sana 4K, the rotation of Wan 2.1. On a chip without them (Apple's),
  the table goes where its creator computes it, as the container says: on the processor, in 64 bits or in 32, or on the chip,
  in 32, with a line that says so. A 64-bit value a model stores or is handed is read there in 32 bits in the operation by
  operation mode too, which stopped on it.
- A request for speech that brings no recording is planned without the two encoders that copy a voice.
- A model that answers aloud in voices of its own, given `--reference-audio` and `--reference-text`, says the prompt as it is
  written in the voice of the recording and does not answer it; one line says so, and names what such a request leaves
  unread. A recording without its words is refused.
- **Ming-Lite-Omni 1.5 answers aloud** (`--mode audio`), on both engines: its talker hears the whole question, the image and
  the sound with it, and says the answer in the voice of its language, or in the one `--speaker` names. Its answers never
  write the same run of ten tokens twice, those of the question counted, as its creator has it.
- A recording sampled slower, or lasting longer, than the creator of a voice model takes to copy a voice is refused, with both
  figures.
- **Ming-Lite-Omni 1.5's voice has its text front end**: numbers, dates, hours and amounts are read in the Chinese words its
  creator writes, in every language, and a text is cut in pieces where the creator cuts it.
- A character the vocabulary of a model cannot write no longer keeps the two around it apart when a text is cut into tokens.
- s1-mini is planned at the length of the prompt it reads, the voice of the recording with it: the plan priced its first
  pass at a fixed 128 positions, whatever the text and the voice.
- The text-to-phoneme program ends by itself when it is asked nothing more, and what it writes (a copy of the eSpeak NG library,
  a dictionary) stays in a folder of its own that goes with it, even when it has to be stopped.
- A text the model could not name the words of leaves the next one its place: the text-to-phoneme program was kept waiting
  for the first and refused the second.
- A model computed in 16-bit floats keeps in 32 bits what a base-10 or base-2 logarithm reads, as it did for the natural one.
- `neurobrix autotune certify`, stopped before it proved its keys under the second code generator and started again, now
  proves them there too: a key found done already is checked under every generator, and a pass that leaves one owed ends
  in error.
- An upscaler runs again on both engines: its plan took it for an image encoder and refused it, and before that sized it for
  a 224x224 image whatever the one given. It is planned at the size of its own image.
- A component too large to have its weights streamed around it on a card is cut in slices there too: on the Triton engine
  the plan kept the first way as possible until its last check refused it, and tried no other (Sana 4K on a 24 GB card).
- The size a model runs at is read under the four rules its file may state: one fixed size, any multiple, the creator's own
  list, or the size of the image given. A speech recognition model is planned from its own decoder, without the settings
  of a language model, and a served text cut into tokens follows the pattern the model's file carries.
- An image or a video given to start from is made anew as far as `--strength` says, or as far as the model's file says; 0.75
  is no longer supposed when neither does: the run asks for `--strength`.
- A plan sizes the tower of a language model that hears, the projection after it, and the encoders of the voice a speech
  model imitates, on the sounds of the request, by the functions the run calls: windowed towers at the windows they
  receive, the others at the longest sound.
- **MiniCPM-o hears the voice it is asked to speak in**, as its creator has it: a request for speech opens with the sound
  of the voice, the recording given with `--reference-audio` or the one its creator provides with the voice named by
  `--speaker`, between the two sentences its creator writes around it; a `--system` text stands in the place of the
  second. A container without these facts refuses the request, naming the one that is missing.
- **`--system` is read by every model whose chat template has a place for it**: a language model and a model that sees or
  hears read the text before the prompt, in a run of its own as through the daemon; `run` accepted it and left it unread
  outside a `--turns` session. Over HTTP, a system message may stand before the one user message of a model that sees or
  hears. A model whose template has no place for it (Phi-4-reasoning writes a text of its own) ignores it, with one line.
- **Open-Sora 2.0 makes a video from an image.** `--input-image` gives the image the video starts on, `--last-image` the
  one it ends on (`last_image` over HTTP), together or alone. The image fills the frame and is cut at its centre, pulls
  the video more on its later frames than on its first and less at each step, and stands untouched in the result, as the
  creator does. `--image-cfg` (`image_guidance_scale` over HTTP) says how strongly it pulls. With no image the model makes
  its video from the prompt alone, as before.
- **An image or a video follows its prompt as the model's creator guides it.** CogVideoX and Open-Sora change how strongly
  the prompt pulls at each step; the engine pulled the same at every step. The words a creator adds around a prompt
  (Open-Sora's frame rate and motion score, SANA-Video's motion score) are now added, Mochi's empty negative prompt is
  masked whole as its creator does, and a model with two text encoders reads the prompt through both of their tokenizers.
- s1-mini speaks in the voice of a recording: `--reference-audio FILE` with `--reference-text "..."`, the words it says
  (`reference_audio` and `reference_text` on `/v1/audio/speech`), on both branches. One of the two alone is refused, naming
  the other; a recording longer than the model's encoder reads, or a prompt past the model's bound, is refused with both
  lengths. The model's text is also cut into tokens where its creator cuts it: a run of blanks, two punctuation marks in
  a row and an apostrophe between two words gave other tokens before.
- A model that also reads images, given a sound, is planned at the length of that sound, not at the length its container
  was built at.
- **Kokoro reads a text as its creator does, in eight languages**: words, numbers, names and letters are turned into
  phonemes by the creator's own programs (misaki 0.9.4 and eSpeak NG 1.52.0), installed with neurobrix and run in a
  process of their own; the nature of each English word is named by the network the model carries. American and
  British English, Spanish, French, Hindi, Italian, Brazilian Portuguese and Mandarin are read with `--language`
  (`language` on `/v1/audio/speech`); a voice of another language than the text is told in one line. A long text is
  cut where the creator cuts it and each part is spoken in the voice's style for its own length. The commands
  `neurobrix processor fetch`, `install` and `list` are gone: nothing is downloaded apart from the model any more.
- **The image encoder of an image-to-video model reads the whole photo.** The view it is handed is resized to the
  size its creator declares, whatever the photo's proportions, instead of being cropped to the centre. Every setting
  of that view comes from the model file; a missing one is an error that names it.
- **A video or image decoder is handed its latent in the space its creator trained it on, once.** Whether the scale is
  the engine's step or already in the decoder is read from the model file; a model whose decoder scales by itself was
  scaled a second time.
- **Components are fed and read by the names their own graph gives.** An input or an output is no longer looked for
  under a list of usual names, and a missing setting is an error that names it.
- **A recording is transcribed by Whisper as its creator does it, on both engines.** Every recording, short ones
  included, is decoded with timestamps. A window that comes out repetitive or unlikely is decoded again at the higher
  temperatures the model declares, one where nobody speaks is passed over, and the text already written is given to the
  next window. When no language is named it is recognised once, on the first 30 seconds, and kept for the whole recording.
  `--prompt` gives a text the recording continues. A model file that lacks one of these rules is refused by name.
- **An option a model does not read is ignored, and one line says so.** `--steps` given to a language model, a
  `negative_prompt` sent to a model with no guidance pass, or `--language` on a model that is told none, used to stop the
  run; the run now goes on and names the option and the model, on the command line, through the daemon and over HTTP
  alike. An option with an impossible value stays an error, and so does a component the container holds that the engine
  cannot run. A model that makes its video from an image and is given none answers `pass --input-image <file>` before
  anything loads (400 naming `input_image` over HTTP), and `/v1/capabilities` no longer announces text-to-video for it.
  A served request that gives a video in place of the image runs, as it does on the command line.
  `--steps` now reaches the image a multimodal model draws, which always ran its own count.
- **A voice to imitate is heard as its creator hears it, on both engines.** The windows, the filterbank, the speaker vector and the codes made from the recording follow the model file and equal the creator's. Text is prepared by the rules the model states, a text longer than the model's table of positions is refused instead of repeating its last position, and the creator's watermark is put on the whole sound. A value the model file does not state is refused by name.
- **A sound is opened, brought to the model's rate and turned into its filterbank as its creator does it, on both engines.** Which library opens the file, which channel is kept, and which resampler runs with which settings are read from the model file; each result equals the creator's own function. The engine used one resampler of its own for every model. A sound of any length is read whole. A web address, a video given as a sound, and a rate change whose library publishes no build for the platform are refused by name. `soxr` and `resampy` install with the engine, and `neurobrix setup --branch pytorch` installs `torchaudio` beside torch.
- Media files are read and written with the FFmpeg program that installs with the engine, and no other. When it was missing the engine asked to install it, or used whatever FFmpeg the system had; it is now refused by name.
- The PyTorch engine no longer carries checks for a tensor of the other engine, which it never receives.
- **A sum that scales one of its terms keeps the scale when it is written in place or cut into bands.** On large images
  such a sum could lose its scale (`--triton`) or scale the wrong term (both engines), and nothing said so.
  Nor is it absorbed any more by an operation that adds its terms as they are: a mixture-of-experts router with such a
  sum is refused by name, and a gated recurrent layer keeps it in its graph.
- **The position tables and the steps of a model keep their creator's precision on every card.** Flex.1-alpha, PixArt,
  Sana 4K and Z-Image compute the frequencies of their positions in double precision, and Sana, Wan, PixArt, VibeVoice and
  MiniCPM-o those of a sampling step in single precision; both engines brought part of these computations down to half
  precision, which moved the positions and the steps. What reads no weight, no image and no text state now keeps the
  precision its creator wrote (the widest an engine holds, for double precision), a step enters the model with the
  precision its creator gives it, and the memory plan counts it so. The speech decoder of Chatterbox and MiniCPM-o takes
  that precision from its container, and refuses a container that does not name it.
- A served image or video request of another size, frame count or batch than the one the daemon planned is planned again before its first step, on both engines, or refused by name before it when no plan holds it. It used to run every step under the first plan and could be refused at the decoder. A request at the planned size plans nothing.
- **A mixture-of-experts model is planned on the expert layer it runs.** The time and hand-over estimates still read the
  experts one by one as they were written at build time, and a short prompt was refused.
- A model whose creator sets its tokenizer no length is read as such: its text is neither cut nor padded.
- **A recording is transcribed whole by a transducer model.** It was cut into windows whose texts were joined again, which
  the model's creator does not do; words at the joins could be lost or said twice. Its decoder and its joint network now run
  from the container like every other part.
- **A photo is turned upright only when the model's creator turns it.** Pictures were turned by their camera's orientation
  mark for every model; the model now says whether its creator does it, and a model that does not say is refused by name.
- A model that makes a length while it runs (the frames of a voice, the rows a mask keeps) is planned and tuned at the
  greatest length it declares. The size of the example it was built with is never used in its place.
- A request that names no seed, on a model that names none, now tells the seed it drew: ask for that seed to make the
  same picture or sound again.
- **A norm run in bands keeps the model's own epsilon, and a plan measures the shapes the model states.** A large image
  or video decoder whose normalization is cut into bands was computed with an epsilon of 1e-6 whatever its creator
  wrote; it now uses the value of the model (1e-5 for Sana's image decoder), on both engines. The planner reads every
  size of a request from the container and refuses by name a size it does not state, where it used to guess one from its
  position. What a run goes back to at each step or each segment stays loaded, whatever its name.
- **A model that answers about an image or a video sees it as its creator prepares it, on both engines.** The size, the resize function, the frames taken from a video, the patches, the sound's passes, the tokens written around each picture and the order of the picture, the sound and the text are read from the model file, one reader for every model. The engine used to carry a preparation of its own for each family and to fill in what a file left out, so some models saw a picture at another size, with other filters, or after the text instead of before it. A setting that is missing is now refused by name. `--fps` chooses the rate a video is read at, for a model whose creator reads by rate; a video handed to a model that takes none is refused.
- **Every decoding model reads its words and gives its answer through the parts its model file names.** The decoder, the part that turns its last row into word scores, the table its words are looked up in and the factor its creator multiplies that table by are read from the model file, by one reader the memory plan, the streaming and every decoding path of both execution branches share. They used to be found by their names or their shapes, and some answers were computed from the word table rather than from the creator's own output layer. A model file that leaves one of them out is refused by name. The factor is applied as written, in whichever precision the table is held. The plan now counts the reading of a recording, then its answer, as two phases.
- An operation of a model's graph is computed with its whole argument list, whichever overload the graph names: weights, a requested number type, an unbiased deviation or an ignored index used to be read as something else or lost on the Triton engine.
- A plan on a card that computes in float16 counts the memory of a product the engine widens to float32 to keep it from overflowing: the square of a tensor (Triton engine) and a tensor times a number above 1 (both engines). It counted float16, half of what the step holds.
- On a Mac, a new hardware profile measures the memory the PyTorch engine takes before any model with the GPU's own work in it, as on an NVIDIA card. It measured the imports alone, 162 MB instead of 289 MB on an M4 Pro. A profile already written keeps its figure.
- **Gemma 4 and MedGemma 2 models listen to a sound, on both engines, alone or beside a picture.** The frames, the mask of the real ones and the raw samples are made as each creator makes them; only the vectors the creator keeps are read, between the sound's opening and closing tokens, before or after the text as the model asks. A sound given to these models used to be left out without a word; a model that does not describe its sound, or a video given to them, is now refused by name.
- **A diffusion model steps, draws its noise and holds its latents as its creator does, on both engines.** Its scheduler is computed from the whole configuration the model declares, by one set of equations for both engines, each checked against the creator's own; a value it does not declare is refused by name, where the engine used to fill in its own. The starting noise and the noise of each step come from one random stream seeded by the request, in the precision the creator draws them in, and the denoiser reads its timestep in the creator's precision. A model with two denoisers says itself which one runs where. A model that declares no fixed seed gets a fresh one per request, recorded with the run. The LCM scheduler, which no published model uses, is removed.
- A render resumed after a cut goes on from the picture it had reached. It used to go on from fresh noise, and ended on another picture.
- A length that only the computation gives, such as the number of frames a speech model's duration predictor asks for or the rows a mask keeps, is read when the operation that makes it returns, in both execution branches. Such a model used to run with the length of the example it was prepared on, or was refused. The memory plan counts the greatest length the model declares and says by name when it declares none; a model file that names such a length in any other form is refused when it is loaded.
- A model reads and writes its sound as its creator does, on both execution branches. Orpheus speech is decoded window by window, keeping the samples its creator keeps, and a stream with a code its creator drops goes on without it. Canary and Parakeet read only the audio vectors that hold sound, not the padding after them. Chatterbox starts its speech with the two start tokens its creator writes. Devstral reads an image with the token that closes each of its rows. A request that gives a sound together with an image or a video, to a model that would read only one of them, is refused by name, and so is a weight the model declares and does not hold.
- **A video model cuts a picture into tiles when its creator does, and only then.** CogVideoX tiles a picture larger than one tile and decodes any smaller one whole, in its chunks of time; Allegro tiles every one. A container that does not say which is refused by name, as is a run whose picture is not the one its plan was made for. What the creator computes once on the joined tiles (the last layer of Allegro's image encoder) runs there, and the plan counts its memory.
- A graphics card given back and used again keeps every live tensor's memory: a tensor left from before the release could free the block of a new one at the same address, and that memory was handed out twice.
- A tuned setting kept from an earlier version and too wide for the device's launch counters is thrown away and measured again, with a warning, instead of refusing every launch of that shape.
- A replay is measured with the memory the library keeps parked given back first, so its plan is sized on what the step needs.
- Next-token-diffusion speech (VibeVoice) decodes and re-encodes its sound as its creator does, on both engines: each step gives the acoustic decoder its one new latent and the semantic encoder the samples just made, with the states the open speech segment left, and both start afresh when the segment closes. Each step used to run without the sound before it. A package that carries no chunked form of these two parts is refused by name, and the sampler's timestep is rounded to the dtype the creator gives it whatever the card computes in.
- Next-token-diffusion speech (VibeVoice) guides each speech segment as its creator does, on both engines: the prompt-free context opens afresh at every speech start and advances only on the steps that sample sound. It used to run on every token and to keep all earlier segments, so the guidance of a second segment was measured against the first one.
- Each component of a model computes in the dtype its creator runs it in, read on the component's own profile. float32 stays float32 on every card, float16 stays float16, and bfloat16 runs in bfloat16 where the hardware computes it, else in float16 with float32 accumulators, or in float32 when one of its weights does not fit float16. A hardware profile's preferred dtype, the `--dtype` planning option and the engine's per-model float32 flags are gone: a container that does not state its creator's dtype is refused by name. A tensor handed to a component, a decoder's cache and a component's price, its large operations' working memory and its sliced stretches included, all follow that component's own dtype instead of one dtype for the whole model, and the float32 operations a precision record names stay float32 on a bfloat16 card on both execution branches. A plan drawn before the weights are downloaded says which components run in float16 without their range having been checked.
- A model file that writes every argument of an operation runs as one that leaves out the defaults. The fusion passes, both memory planners and the compiled attention looked for an argument in one place, by keyword or by position, or took any extra argument for an unusual request. An operation written out in full lost its fusion, or was priced on the wrong stride, dimension or number type. Each reader now takes the argument at its position, then by its name, and compares its value; a null value is an absent one. Two plans change, both towards what the run really holds: a cast to float32 written by position is priced at four bytes instead of two, and a convolution with a null padding is priced where it stopped the planner.
- A kernel shape too large to certify on a device is reported with the models that form it, read in that device's census, and stays listed as owed; the tool used to say that no model needs it. A large softmax or norm is priced with one window of its reference in memory instead of three, so the largest norm of a 4096 x 4096 image decoder can be certified on an 18 GB Mac. The library refuses by name a native module compiled from an older source: a source checkout of the library is recompiled once.
- 2,562 more kernel shapes on NVIDIA Volta and 11 on the Apple M4 Pro start from a certified setting instead of a search at first launch. The Volta ones are proven under Triton 3.8.0 and 3.9.0.
- An input whose length differs from the fixed length a model's graph declares is refused by name on both execution branches, before anything is computed: the message gives the input, the axis, the length received and the length declared. A graph that declares its length as variable takes any length.
- `--reprove-only` leaves a setting that is already proven as it is, even where the device's matrix unit was never timed beside it: that timing chooses a setting, which this option promises never to do.
- A kernel certification that owes its keys to a second code generator gives its device back before it starts that proof. It used to keep the memory of its last key, and on a full card every key of the second proof failed for lack of room.
- `neurobrix autotune certify --reprove-generator --reprove-only --out DRAFT` proves the settings a draft already stores again under the running Triton version and never searches for new ones: a setting that fails, or a shape with none stored for this card's memory class, is listed in the draft's ledger with its reason. Without it, such a shape was searched in full.
- A diffusion encoder's chat template is formatted with the arguments the model declares and no other; a dual-voice decode stops on any of its declared stop tokens through one shared check; a video model's temporal compression must be a positive count; a container built before the current format is refused when a validation tool opens it, as it is when a run loads it.
- A decoder reads the keys its model declares, on both engines: a layer with a sliding window attends to its last keys only, at the prompt, over cached pages, over positions moved to host memory and at every generated token, and the positions of one image read each other both ways where the model says so. A graph's own attention mask is checked against that declaration and refused by name when it says anything else; the prompt's mask is no longer dropped and a step's mask is no longer accepted on its width alone. A model that declares part of the pattern is refused by name. The memory plan counts one attention mask for each pattern a decoder alternates.
- A diffusion denoiser steps by the convention it declares: every flow-matching scheduler hands out its raw timestep and keeps its schedule for its own step, and the denoiser's input timestep, the sign of its prediction and the way its two guidance passes combine are read on the denoiser's own configuration. The image generation leg of a unified model reads its steps, guidance, size, scheduler and VAE values where the model declares them. A denoiser that declares no convention is refused by name; the engine no longer infers one from the scheduler, the graph or the model family.
- A model's generation values are read where the model declares them: the guidance scale under its one name, the diffusion step count under its one name, a speech model's latent width and scaling on its acoustic tokenizer's configuration, its scheduler from the scheduler configuration it carries, and an audio-token model's vocabulary on its decoder's configuration; the decoder a plan prices is the one its flow names. A value the model does not declare is refused by name.
- A model's latent sizes come from what its VAE declares: the spatial and temporal compressions are read on the VAE's own configuration, the run size is the size the model declares or the request names, and the latent channel axis is read from the VAE as the model's variables point to it. The engine no longer derives a size from a built latent, a scale from a block count or a channel count, or a compression from a family convention; a model that needs a compression and declares none is refused by name. A served image-to-video model is planned with no size until its request brings the image. The plan's memory estimate no longer applies a second attention correction on top of the measured activations.
- Asking a model to think or not to think is checked at plan time against the chat template its tokenizer declares, in the one place the model states it; a model without its tokenizer file is refused by name.
- A decoder's cache is sized from the model's declared language-model geometry alone, and a package that declares none is refused by name instead of borrowing numbers recorded elsewhere. A diffusion plan prices each text encoder at the length its own tokenizer declares. The census and request tools read a model's tiling probe, envelope, confirmation and gate values from its manifest, say plainly when one is not declared, refuse a container that predates them, and no longer give a family's probe size to a model that states none.
- An image-to-video or video-control model reads its conditioning where the container declares it: the conditioning image's fit on the one VAE encoder that carries it, the image and control specs with every key on the denoiser's own profile, the latent statistics and frame ratio on the VAE the spec names, and the graph's symbolic revision on its component. A missing key or file is refused by name; no model's numbers, no default VAE name and no table filled when a container is opened stand in for them any more.
- A diffusion prompt is encoded by its tokenizer's declared facts alone: the truncation length, the length an instruction-prefixed prompt is encoded at, the instruction itself, the text cleaning (none, strip and lower case, the DeepFloyd caption cleaning or the Wan whitespace cleaning, applied to the prompt and to the negative prompt alike), the embedding padding (none, padded to the length, or trimmed then zero-padded), whether the attention mask is passed and whether the chat template formats the prompt. Each is refused by name when absent or outside its set; the encoder no longer runs at the build's sample length, a second text encoder finalizes with its own tokenizer, and an input made without a tensor to copy takes the dtype the plan chose for its component.
- A two-stage speech model reads its semantic start, its modality marker and its stop ids where the container declares them, on both branches and in the shape census; the engine no longer looks control tokens up by name, and every declared stop id ends the decode.
- A placement plan prices the request it serves: asked for a plan with no request, the planner refuses by name instead of assuming a 1024x1024 image at a batch of two, and the Apple budget tool plans each model at the request a run makes.
- A vision-language or audio language model decodes as far as its container says: the request's bound, else the declared one, and a declared null is the room the prompt leaves in the model's window. The patch-position flow no longer reads an alias nor stops at an engine-chosen 128 tokens; a capability report reads the denoisers' declared guidance mode.
- Whether a plan needs a decode cache is read from the container's declared state alone; no family file says it any more, and the planner's model category comes from that state and the generation type, alike on both execution branches.
- A guidance decision is its component's: a diffusion loop guides by its denoisers' declared mode, a speech model's or an image head's decode guides when its declared mode is two passes and the scale is not the neutral one of its own combination (1.0 or 0.0), so a speech model guides at its creator's weight of 0.5; a next token diffusion keeps its negative context by the same neutral scale; the fixed threshold of 1.0 and the topology's copy of the scale are gone; an image generation's components and a written waveform's rate are read from the container alone, refused by name when absent.
- The guidance embedding finder names the callers it really has; the shared reader tests no longer ask the Triton guidance engine for a function it stopped carrying, so their whole folder runs again.
- The upscaler's patch run is one step both execution branches share, each giving only its tensor conversions; an unused copy of the container path finder is removed from the Triton audio flow.
- An audio front end is its container's: the whisper, conformer and raw waveform front ends read their type and every value from the container's preprocessor configuration, refuse a missing or impossible one by name, and are never chosen from the shape of the model's input; the audio of a vision-language model is read over the whole clip from its container's audio block. The compiled audio flow uses the same front end as the other audio flows.
- A speech decode reads its own values from its container, the request first where the user may choose: the T3 speech sampling (no more 0.8, 0.95, 0.05, 1.2 written in the flow), the Kokoro lexicon language (no more American English by default), an audio-LLM prompt's prefix and suffix ids, and the Whisper repetition penalty; each absent value is refused by name.
- The family files no longer carry generation values (sampling, sizes, steps, guidance, negative prompt, sample rate) and nothing in the engine reads one from them: each value is the request's or the container's, and a value neither declares stops the run with an error naming it. Whether a diffusion model runs its two guidance passes is its denoiser's declared `guidance_mode`, no longer a threshold on the scale.
- The family files no longer carry model architecture values (RoPE base, head size, KV heads) and the two helpers that read them with a universal default are gone: a model's rotary values are its own, computed by its graph.
- An upscaler whose creator runs its network over patches (the container's `patches` fact: size, padding, edge completion) is run over the same patches by both engines, the outputs stripped of their scaled margin and put back side by side as the creator does; it was refused at load before. Any other container runs whole.
- An upscaler's input is built by its creator's steps from the container's `modules/processor/preprocessor_config.json` on every entry point: the rescale, the border its creator mirrors on the four sides, and the alignment pad with its creator's mode (the edge repeated or not) and its rule for an image already aligned; the output is cut back by the same facts and by the scale its component's profile declares. The reflect pad to a window read from build values, else 8, the default 1/255 rescale and the scale read from build values or the manifest are removed; a missing fact is refused by name, and a creator that runs its network over patches is refused, never run on the whole image.
- An image or a video frame is written from the decoded array by the container's own output facts on both engines: its output range, the clamp its creator runs before the normalisation and that clamp's range, the normalisation, the gamma, and the rounding to integers its creator runs (numpy's round with halves to even, 0.5 added then truncated, or truncation). Every image and frame was truncated, the output range came from a family file when the container had none, and the clamp was chosen from a table of VAE class names; all three are removed, and a missing fact is refused by name.
- The NeMo mel (Parakeet, Canary) reads every value from the container's `modules/processor/preprocessor_config.json` and computes what NeMo's FilterbankFeatures computes at inference, on both engines from one numpy DSP: a slaney filterbank, the log's own zero guard, a per-feature standard deviation over n - 1, the model's Hann window and STFT padding, no noise at inference, and a masked last frame where the model masks it. A missing or out-of-set value is refused by name; the engine holds no NeMo value of its own. The PyTorch branch's separate torch mel is removed. The TDT decode reads its blank id, durations, symbols per frame and subsampling factor from `runtime/defaults.json`, refused by name when absent; the token logits are the ids up to the blank id, never a vocabulary size of the engine's own.
- A weight binds to its graph by its exact name, or by the tie its container declares (`topology.json` `tied_weights`), on both engines: the suffix and prefix reconcile that joined a stored name to a graph name by guess is removed, and a name neither held nor declared is refused at the weight bind, naming the parameter and the op that reads it. A declared tie is held by reference beside its stored weight in the component's own weight dict, so the library's device blocks stay alive, and it follows a stored weight replaced in place.
- An `aten::expand` whose graph size does not broadcast its input is refused by name on the PyTorch branch (both the op-by-op dispatcher and the compiled resolver), naming the axis and both shapes, instead of being given the input's own extent: that repair hid every dimension frozen in a container at its build-time value. The unreached `pytorch/kernels/metadata_ops.py` (its one export had no caller) is deleted with its report instrument.
- A Triton run starts only on the nbxtensor its engine pins: the commit or version the engine names in its own dependencies is compared with the library the process imports (what pip recorded of a git install, else the git tree it is imported from, refused when a tracked file differs from that commit), and a difference is refused by name before anything loads, with both named. The run log names the library it computes with (`library: nbxtensor <version> at commit <sha>`). Asked by `run` and `serve`, census included.
- The two speech decoders read their creator facts from the container, refused by name when absent, on both engines. VibeVoice takes its speech start, end and diffusion ids from `runtime/defaults.json` instead of token names written in the engine, and builds its prompt from the container's system prompt (tokenized with the tokenizer's special tokens), text header, speaker line (speaker 0, the text stripped) and speech header, closed by the speech start id. s1-mini samples with the container's temperature, top-p and repetition penalty unless the request sets them, masks its semantic head to the container's `codebook_size`, draws `residual_codebook_size` codes per residual codebook, and penalizes every codebook, the residual ones included, over the creator's `repetition_window` of 16 steps, including the creator's zero-filled start; before, only the semantic head was penalized, over 32 steps written in the code. A `max_tokens: null` (the creator fixes no number) bounds the decode by what the declared window `lm_config.max_position_embeddings` leaves after the prompt, tightened for VibeVoice by its `max_length_times`; a request's `--max-tokens` still comes first, and an absent key stays a named refusal. The dual-AR speaker tag and the grid's codebook-row count are read, never assumed.
- The batch a request is planned with is an engine setting: the request's own batch, else its single input item, else one item; a container's or a family file's `batch_size` is no longer read, and a container without it now plans instead of being refused. Both engines.
- The two guidance branches are combined by the component's own declared formula (`config.cfg_formula` in its `profile.json`: unconditional plus scale times the difference, or conditional plus scale times the difference), read once and refused by name when absent or unknown, by the diffusion CFG engine, the chatterbox speech LM, the VibeVoice prediction head and the Janus image head, on both engines; no combination is assumed any more. chatterbox's creator weight 0.5 under its own formula gives the logits the engine reached before with 1.5. The PyTorch image-generation flow reads its guidance weight through the same reader as the Triton one.
- Each guidance branch of a denoiser that reads a text mask gets its own row, unconditional then conditional, in the single pass and in each half when the plan splits the guidance; a missing row, or a row whose length is not its embedding's, is refused by name. Before, the pair was built only when the conditional mask happened to match its embedding, the conditional mask fell back on another encoder's, and a missing negative mask became a row of ones: otherwise nothing was built and the unconditional branch silently attended under the prompt's mask. A denoiser without a text-mask input is staged no mask. Both engines, one shared rule.
- Three ids and texts a flow writes first are the creator's own facts, read by the container contract and refused by name when absent: the Whisper decoder starts with `decoder_start_token_id` instead of falling back on the EOS id; the chatterbox speech stream starts and stops with the T3 model's `speech_start_token_id` and `speech_stop_token_id`, a vocabulary apart from its text tokenizer, instead of `bos_token_id` and `eos_token_id` read from `runtime/defaults.json`; a VLM prompt with an image writes `image_token`, `boi_token` and `eoi_token` from its `tokenizer_config.json`, never an empty string and never the text decoded from the image id. Both engines.
- Every tokenizer fact is read from the text encoder's `tokenizer_config.json` by the container contract, at its declared type and in its closed set, or the run is refused naming the model, the file and the key: no tokenizer keeps a default of its own any more (pad, BOS and EOS ids, lengths, padding side, special-token texts), the runner is the class the file declares (`tokenizer_class`), a special token whose text and id disagree with the vocabulary is refused, and the special tokens, truncation and padding follow the creator's `add_bos_token`, `add_eos_token`, `truncation_side` and `padding_side`. The image-generation prompt of an SFT format reads its image-start id from `lm_config` and its BOS and pad from the tokenizer. Containers built before the registry writes these keys are refused until rebuilt.
- Every BOS, EOS, pad and unk id a flow uses (autoregressive text, VLM, audio LLM, encoder-decoder, dual-AR, next-token diffusion, speech CFM, constrained decoding) is read from its tokenizer's contract facts (`tokenizer_config.json`), on both engines, never from `runtime/defaults.json` or a chain through `special_token_ids`; the fixed-square VLM prompt reads its image bounds from `lm_config` and its BOS from the tokenizer, and a use that needs a null id is refused naming the key.
- The dual-AR speech flow stops on the special-token table's `<|im_end|>` as its creator does, and a container without it is refused by name instead of decoding to the length bound, on both engines.
- A tokenizer's `added_tokens_decoder` is a contract fact of its `tokenizer_config.json` (null when the creator declares none), read with every field of each entry and refused by name when absent or malformed, by the tokenizer and by the served capabilities alike; `add_prefix_space` is no longer read from that file. The ByteLevel and Metaspace steps of `tokenizer.json` take only the deserializer defaults of the pinned `tokenizers` 0.22.2, a field it requires is refused by name, and their encode and decode now match it: the prefix goes on every split, an empty split gets none, a legacy Metaspace `add_prefix_space: false` against its scheme is refused, and the decoders map tokens as it does.
- The prompt cleaning a diffusion creator runs before tokenizing is one common brick, chosen by the model's `text_normalization` (none, lower-case and strip, the DeepFloyd caption cleaning of Allegro, the whitespace cleaning of Wan) and equal to the creators' functions on the tested texts; the two libraries the creators clean with, ftfy and beautifulsoup4, are now installed with the engine.
- `neurobrix autotune certify --only-missing --out DIR` no longer certifies again the shapes the engine already ships: a shape counts as missing only when neither the draft folder nor the shipped tables cover it for this card's memory class, the library's bits epoch and the running code generator. `--recertify-shipped` certifies them again on purpose. `tools/bucket_loss.py` measures a row reduction (`--kernel sum --dim batch`), evaluates a ladder that stops classing past a size (`--ladder sat:N`), finds kernels by their declared names again, and refuses by name a size where nothing was benched instead of writing another size's times.
- `neurobrix import` names a model already installed and run once: the component lock the engine writes beside a component's shards (`.weights.lock`) is not container content (its name comes from `quant_cache_layout`, read by `container_files`). An installed model whose original shards `--drop-original-weights` deleted is refused by that cause, naming its components, instead of a missing file, with the command that puts the hub's container back. The comparison and the name record are one step under the entry's install lock, so an install over the entry cannot swap another tree in between, and an archive member at the lock's path follows the same rule as the installed file.
- `list --json` and `info --json` read each installed model's manifest through one core reader: a manifest that cannot be read (I/O, encoding, JSON) or is not a JSON object is said on stderr with the model's name and the model is still listed with empty facts, instead of `info --json` stopping on a non-UTF-8 file or the damage being hidden; a manifest that is not an object gives `specialties: []` with one stderr line.
- Triton: each product's store width (half under the component's calibrated contract, fp32 otherwise) is decided by the Triton DtypeEngine per op from its record and bound into the call at sequence compile, as the library's new explicit `contract_half` argument. The engine no longer pushes a contract flag into the library: the sequence, the sequential dispatcher, the KV prefill, the fused indexed bmm, the tiled and band-streamed convolutions, the recurrent causal conv and the quantized fallbacks pass the bound width; products called by a flow outside the graph (VLM, audio LLM, encoder-decoder, next-token diffusion, disk tensor stream) ask the DtypeEngine (`out_of_graph_store_half`, conservative); autotune certify passes the width per key; the fp32-class cast back follows the engine's own store contract.
- The engine's user folder keeps its extracted models in `cache/` and its downloaded containers in `store/` as before, its settings and machine facts in `config/` (paths.json, the license acceptances, the generated hardware profiles, the setup probe, common to both engines) and everything it writes while it works in `.cache/`: `.cache/pytorch/` and `.cache/triton/` hold what each engine wrote (precision and routing records, runtime growth, out-of-memory demand, the float16 range scan, render checkpoints, and on Triton the replay cache and certification owed keys); neutral work files (update check, provisioned interpreters, drift reports) sit in `.cache/`. The default daemon's socket, pid and log stay at the folder itself, where clients look for them. Nothing is read at its old place: what an engine measured is measured again. The processors' folder and the quantized weights (`cache/quant/<engine>/`, the only weights of a model imported with `--drop-original-weights`) stay in `cache/` with the models, where they always were. `neurobrix info` and every CLI reader ask the cache and store of the one door at each call (a value frozen at import or by a test was read instead). The files a person wrote at the folder's root (paths.json, the license acceptances, the rig protocols, the generated hardware profiles of `hardware/`) are moved once into `config/` by the configuration's own door, before its first read in any process (the CLI, the daemon, or a Python caller such as `NBXCache`); a symlink is moved as a link to the file it names; once `config/` holds a file the root copy is never read, and a root copy written later is left untouched. A render's checkpoint at the old `checkpoints/` is moved into its engine's `.cache/<engine>/checkpoints/` when the same render starts again. The float16 range scan, filed by model name, records the container it scanned and is applied only to that container: another container declaring the same name is scanned again.
- A census enrolled inside a request names that request's own stimulus (held per unit in `calibration.container_scope`, never per container): two requests interleaved on one container no longer swap their stimulus, and a request that fails during its setup leaves none behind. Each branch twin reads its expert routing frequency from its own branch, as it reads its curve.
- `neurobrix run` refuses an answer with no visible text instead of printing an empty line and exiting 0: the cold run, the answer of a warm daemon and each `--turns` turn fail with the number of tokens generated, and nothing is written to `--output`. The line naming the precision record a run applies is logged at info, as the line of a run that measures one. A text answer from a warm daemon is never read as a saved file.
- The PyTorch and Triton engines no longer read each other's measured records under the engine home: the precision calibration record and the routing reuse record are kept per engine (`calibration/<model>/<pytorch|triton>/`), and an out-of-memory demand measured by `--triton-sequential` is filed under the Triton engine; records kept before this change are no longer read, and the next run of each engine measures its own again. Every store the engine keeps under its home is declared once with how it keeps the two engines apart. Each branch also writes its routing record and its measured precision record under its own branch, the one of the engine that measured it.
- A Triton run's precision record names the request it measured and counts its decode steps, as a PyTorch run's does, and its measurement ends at the first decode step that adds no operation instead of at the end of the request; this holds as well for the first request of a cold run, whose measurement starts during that request, for a routed component whose expert store holds a card-held tail, and for a decode step re-run over the whole context (`NBX_KV_RECOMPUTE=1`). Each engine's placement reads the routing reuse curve its own engine measured, whichever engine the process runs.
- `neurobrix serve` binds the served model name to the artefact it loaded: an edit of the container's name on disk after load no longer renames the running model in `/v1/models` while requests stay admitted under the old one.
- A container whose own name (manifest `model_name`) is not one URL path segment of letters, digits, `.`, `_` and `-` is refused by name instead of being served under an id `/v1/models/<id>` cannot read back.
- `/v1/models` counts the grammar engine `nbxgrammar` as present only when it imports, as the forced-call path does: a package found but failing to import is withheld with that reason instead of advertising `required` and answering 501.
- `neurobrix import <org>/<name>` names a model it finds already installed only once the installed files match the hub's container (paths, sizes, CRC32): with `--container <file.nbx>` the entry is compared member by member with the verified file and refused, naming the hub's sha256 and the first difference, when its content differs; with no file nothing is downloaded and nothing recorded, and one line says how to record the name. A tree that never came from the hub no longer receives the hub's name and sha256; only the name record and its temporary file at the entry's root are left out of that comparison.
- `/v1/models` names each `tool_choice` a model's tool format allows that the server does not hold, with why (`tool_choice_withheld`: the grammar engine `nbxgrammar` not installed), so a client no longer meets a silent `auto` in place of a forced call.
- `neurobrix serve --model <directory>` (an extracted container outside the cache) serves the model under its one name, its recorded hub name or else the container's own name, in `/v1/models`, `/v1/capabilities` and every answer, instead of the local path; a background daemon's child still loads the directory it was given.
- Cap Prism busy re-plan `_busy_caps` by the current live `reading.free_mb` in `_prepare_devices()` on both PyTorch and Triton solvers so downward unified-memory `vm_stat` drift with measured `runtime_growth` never shuts the re-plan execution door.
- Fix `layer_streaming` cross-segment handoff when an intermediate tensor also carries a declared `output_name` (such as `hidden_tap` in `Qwen3-Omni-30B`), aliasing both `output_name` and tensor id in `values` across both PyTorch and Triton twins.
- Decoder cache opener (`core/flow/decoder_cache.py` and `triton/flow/decoder_cache.py`): attach and reset hybrid recurrent state (`custom::gated_delta_rule` + causal `conv1d` rolling buffers) for multimodal VLM decoders that mix self-attention with Gated DeltaNet layers.
- Fix `NBXExpertStore.release()` to detach `self.host_homes = {}` instead of clearing the shared Prism plan dictionary in place.
- Fix Triton cold-serving lifecycle: delegate `LazySequentialStrategy.uninstall_for_executor` to its zero3 brick (both Triton and PyTorch twins), clear `NBXExpertStore.hosts`/`host_homes` on release, and use public `Tensor.is_cpu` in `_bind_fp32_constants`.
- RuntimeExecutor and Prism (PyTorch and Triton): persist per-component OOM activation floors beside `runtime_growth.json` (subtracting actual on-card resident+window weights for `zero3`/`expert_store` instead of full component weights), load them in `PrismSolver.solve_smart`, and retire the Triton replay size cache for any component that hits device OOM.
- DtypeEngine (PyTorch and Triton): promote fp16 tensors multiplied by a scalar with `|s| > 1.0` to `float32` on fp16-only hardware (Volta), preventing `+-inf` overflow and downstream RMSNorm `NaN` in bfloat16-trained vision towers (e.g. Gemma 4 26B/31B).
- Prism unified-memory ExpertStore (PyTorch and Triton): cap expert cache at 50% of post-dense room (never below floor_mb) so wired Metal buffers leave headroom for multi-turn KV growth and SDPA activations.
- Triton `custom::gated_delta_rule`: promote narrowed `g` (decay) and recurrent `state` tensors to `float32` before calling `nbxtensor.nn.functional.gated_delta_rule`.
- Fixed VLM `_execute_patch_pos_ple_vlm` (PyTorch and Triton twins) to read unconsumed container-declared `param::token_embed.embed_scale` scalars even when `per_layer_inputs` is absent.
- Auto-stream oversized flow-read non-block embedding/head tables under tight unified memory in twin Prism branches (`pytorch/` and `triton/`), add `DiskStreamEmbedRef.shape`, and register sequential `audio_llm` and VLM stage/image_gen residency phases.
- Unified VLM soft-token prompt margin (`processor_config.json`) across Prism KV reservation and KV cache sizing on both PyTorch and Triton branches, and enabled multi-table 2D embedding disk streaming (including `ple_token_embed.weight`) for 24 GB unified-memory devices.
- Fused single-consumer vectorized 3D-expert `aten::index -> aten::bmm` into chunked `custom::indexed_bmm` on PyTorch and Triton, selected `pooler_output` (`output_1`) for `BaseModelOutputWithPooling` vision towers, used per-layer KV head dims in Triton private KV pool restore, and guarded CPU-resident tensors in `triton/range_census.py`.
- Register `Qwen2VLImageProcessorFast` in `ImageInputProcessor` (native patch grid).
- Solve tiny UniPC order-2/3 linear systems on CPU in `unipc_multistep.py` to avoid `CUSOLVER_STATUS_INTERNAL_ERROR` on full GPUs.
- Recognize dynamic vectorized 3D expert-parameter `aten::index` MoE routing in `moe_fusion.unfused_routers`.


### Added
- Image & upscaler completeness: Sana PAG (`--pag-scale`) and `guidance_interval`, Flex.1-alpha `guidance_embedding_switch` + CFG, PixArt-XL `masked_start` inpainting/reference and `consistency_decoder`, Z-Image CFG norm/truncation, `SASolverScheduler` and `IDDPMScheduler` (`--scheduler`, `--flow-shift`), multi-image single-seed batch `-n` and `--style`, upscaler tiling (`patches`, `crop_margin`, `average_overlap`), `--outscale` (OpenCV LANCZOS4), alpha/grayscale/16-bit/`--ext`, folder & FFmpeg video upscaling, and `--face-enhance` across both PyTorch and Triton branches.
- `neurobrix list --json`, `neurobrix info --json` (each model) and the daemon's `GET /v1/capabilities` carry `specialties`: the list of strings the container's manifest declares (`[]` when it declares none), read by one core reader for both branches. A value that is not a list of strings is reported as `[]` with one stderr line naming the model; the engine exposes the declaration and does not judge it against a vocabulary.
- Patch-position vision preprocessing (`patch_pos_grid_np` / `Gemma4ImageProcessor`) and Per-Layer Embeddings (PLE) VLM flow twins across `core`, `pytorch/`, and `triton/` (zero Torch in `triton/`).

### Fixed
- Hybrid per-layer KV cache head dimensions (e.g. 256 sliding / 512 global) across `decoder_kv`, `paged_kv_cache` (including host-tier offload/restore), and Prism `max_soft_tokens` prompt margin sizing.
- Triton `Zero3Strategy` ratchet budget now accounts for GPU-resident flow-only non-block embedding weights (`executor._weights`).

- Prism `_held_as_planned_mb` in both `pytorch/` and `triton/` prices multi-GPU sharded components (`alloc.shard_map` across >=2 cards) by each card's weight share (`fgp_sequential.sharded_weight_share`) plus live activations instead of charging 100% of component weights onto every card at the execution door (unblocking 2x V100-32GB `pipeline_parallel` models such as `Wan2.1-I2V-14B-480P`); `_place_block_across_gpus` and `place_component_fgp_sequential` honor `act_reserve_mb` on single-block key spills.
- Prism `weight_sharding` co-locates MoE `(in_slab, out_slab)` pairs and `(gate, up, down)` expert triplets (including quantized `.qweight`/`.scales`/`.qzeros`/`.qmins`/`.weight_scale` tensors) on the same GPU (`colocate_moe_weight_shards` in both `pytorch/` and `triton/`), preventing `CUDA 700` cross-card pointer bucketing on multi-GPU MoE models such as `Qwen3-VL-30B-A3B-Thinking`; also syncs `select` + `select_for_launch` to `op.device_idx` in `triton/moe.py::run_moe_held_on_card` and aligns `choice_bias` onto `gate_scores`'s GPU before `choice_route_triton`.
- `InputSynthesizer._symbolic_dims` reads `dag.tensors['input::<name>'].symbolic_shape` (and `input_name` matches in `input_tensor_ids`) directly instead of failing when `topology.components.<comp>.shapes` differs from the two-point build concrete shape, preventing false truncation of symbolic inputs such as `thinker.model.visual_pos_masks` on `Qwen3-Omni-30B-A3B-Instruct`.
- `core/flow/vlm_fixed_square._encode_no_special` passes `padding=False` to `tokenizer.encode` (unwrapping `.input_ids`/nested lists), preventing embedded tokenizers from padding each half of a fixed-square VLM prompt to `model_max_length` (16384 -> 33347 positions).
- Prism `_place_component_fgp` and `_build_plan` in both `pytorch/` and `triton/` apply compute-dtype scaling (`QP.blocks_at_held_width` + `_dtype_scale`), single `packing_overhead = 1/fgp_target`, balanced sequential `pipeline_parallel` block fill, and `fgp:<devices>` -> `pipeline_parallel` under `lazy_sequential`.
- `VLMEngine.execute` and `TritonVLMEngine.execute` guard M-RoPE `h // merge` segment math on `merge is not None`, preventing `TypeError` on 1-D RoPE fixed-square VLMs (e.g. `Janus-Pro-7B --mode text --input-image`) that declare no `spatial_merge_size`.
- `_request_decode_tokens` unwraps `FlowBindings.flow` before checking `flow.vlm`, fixing `AttributeError` on dual-mode `autoregressive_image` + `flow.vlm` `--mode text` CLI runs.
- `is_conditioning_image` recognizes top-level `topology.flow.vlm.preprocessing` dicts (in addition to `flow.vlm.input.preprocessing`) and `request_decode_bound` receives `resolve_mode(family, args)`, unblocking `--mode text --input-image` on dual-mode `autoregressive_image` + `flow.vlm` containers.
- Prism arena_probe subprocesses explicitly bind `branch_door.choose(engine)` before importing `core`/`pytorch`/`triton` modules, preventing PyTorch `--compiled` probes from defaulting to `triton` and importing `nbxtensor`.
- Universal dual-mode `autoregressive_image` + `flow.vlm` readiness: `build_refuses_mode`, `/v1/capabilities`, `unloaded_by_request`, `decode_sequences`, `cli/commands/run.py`, `pad_square_resize` vision preprocessing, symmetric `pytorch/` + `triton/` executor dispatch to VLM on `--mode text`/`chat`, and direct-logits `[B, S, V]` backbone support in both `VLMEngine._compute_logits` and `TritonVLMEngine._compute_logits`.
- Data-driven multi-encoder `--reference-audio` DSP (`ve_linear_mel`, `kaldi_fbank`, `whisper_log_mel` with 1- or 2-input graphs, `ref_fmin`/`ref_fmax`, `up_rate` prompt mel/token alignment, and `speech_tokenizer_dsp.t3_cond_prompt_len` -> `cond_enc`) across `core/`, `pytorch/`, and `triton/`.
### Changed
- The certified kernel settings are written with one line for each key, by one writer: a change of one key is a change of one line. Their content and their format are unchanged.
- Japanese MeCab dependency switched to `fugashi-ng==1.5.2.post1` across all 6 targets and Python 3.10-3.15 (enabling Python 3.15 and Windows ARM64 without a compiler).
- **Derived catalogue census tables:** Re-derived `apple/apple_m4_pro/18g`, `nvidia/volta/16g`, and `nvidia/volta/32g` census tables across all catalogue models on CPU with `nbxtensor` fused launch keys, normalized `home:` input paths, and produced the certified-directory diff lists (`to_certify` / `dead_certified`).
- **Triton calibrated fp16 self-managed GEMM/conv & first-run auto-calibration**: Wired first-run precision calibration in `triton/` and applied `_wrap_lower_precision` to self-managed `AMP_FP16_OPS` (`mm`, `bmm`, `addmm`, `conv2d`, `_convolution`, fused epilogues) when `activations_fp16_safe=True` (mirrored in `triton/prism/runtime_widths.py`), eliminating `fp32_split` leakage on diffusion spatial GEMMs and SDPA (Wan2.1-T2V-1.3B Volta `flash_attention_m8n8k4` 92.15 ms -> 17.21 ms, warm execution 178.9 s -> 84.39 s).
- **CFGEngine purity and PyTorch/Triton lockstep**: extracted `_synthesize_position_ids` (`txt_ids`/`img_ids`) and `global.guidance` tensor injection out of `CFGEngine` / `TritonCFGEngine` into dedicated conditioning bricks (`core/runtime/resolution/guidance_conditioning_spec.py`, `pytorch/core/runtime/resolution/guidance_conditioning.py`, `triton/guidance_conditioning.py`) invoked unconditionally in both executors so guidance-embedding denoisers work at `guidance_scale <= 1.0`; aligned `TritonCFGEngine.from_topology` on `core.guidance_cascade.guidance_cascade` (`MissingRuntimeValue` + `NBX_CFG_SEQUENTIAL=1`), aligned `_get_encoder_hidden_states_key` (Pass 1 `"image" not in ti` and Pass 2 `global.encoder_hidden_state`), and aligned `CFGEngine._execute_batched_cfg` post-CFG `resolved[output_0]`.

### Removed
- **Symbolic runtime cleanup and unified strict `SymbolResolver`**: deleted runtime graph promotion (`core/runtime/graph/promotion.py`, `CompiledSequence._promote_seq_len_scalars_to_symbolic`, `GraphExecutor._patch_seq_len_in_ops`, `_apply_sequential_spatial_promotion`, `_sum_sA_sB`), legacy `constant_T_*` seq-len narrowing (`_identify_seq_dependent_constants`, `update_seq_dependent_constants`, `_adapt_seq_dependent_weights`, `_find_inv_freq_in_arena`, `_recompute_rope_constant`, `recompute_rope_seq_dependent`), blind `-1` view/reshape volume-guessing fallbacks (`compiled_ops.py`, `tensor_resolver.py`), the `time_embed`/`timestep`/`freq` module-name heuristic, and legacy base64 pickle `constant_data` execution (now raising explicit `ZERO FALLBACK` errors on both branches); consolidated pure-Python strict `SymbolResolver` into `core/runtime/symbols.py` and deleted `core/runtime/shape_resolver.py` and dead `core/runtime/symint.py`.

### Added
- **NeuroTax 5.4 vocabulary twin sync:** bumped `NEUROTAX_VERSION` to `5.4` byte-identically across `pytorch/neurotax` and `triton/neurotax` (canonical sha256 `5fa5ff56e7537ed6a650930cf91a4df8392178850cc66f7070deb35ec2b18984`), adding dense-Swin RDG canonical stems (`adjust` -> `adjust_conv` for `adjust1..adjust5`, `swin` -> `swin_block` for `swin1..swin5`).
- **NeuroTax 5.3 vocabulary twin sync:** bumped `NEUROTAX_VERSION` to `5.3` byte-identically across `pytorch/neurotax` and `triton/neurotax` (canonical sha256 `ec8f830d70c10f66d3a3396df572d182e36050b1c8a7fc701869b61a001be438`), adding 5 Gemma 4 `embed_vision` canonical synonyms (`multimodal_embedder`, `patch_dense`, `patch_ln1`/`patch_ln2` via `patch_ln` stem, `pos_norm`).
- **NeuroTax 5.2 vocabulary twin sync:** bumped `NEUROTAX_VERSION` to `5.2` byte-identically across `pytorch/neurotax` and `triton/neurotax`, adding all 37 Gemma 4 / MedGemma 2 multimodal, per-layer embedding (PLE), MoE scale, conformer audio, and clipped-linear tokens.
- **Universal `longest_edge_patch_grid` VLM brick**: added variable-aspect 2-D NCHW patch-grid DSP (`longest_edge_patch_grid_np` in `core/module/vision/image_dsp.py`) and lockstep `image_sizes` + `vision_projection_component` routing across PyTorch (`pytorch/core/flow/vlm_longest_edge.py`) and zero-Torch Triton (`triton/flow/vlm_longest_edge.py`) VLM flows for Pixtral / Mistral3 VLM containers.
- **Symbolic algebra lockstep (`ceildiv`, `constraints.multiple_of`, and symmetric value-source binding)**: add `ceildiv` (`-(-a // b)`) and `operands` product support to `core/runtime/symexpr.py` (propagating to both `pytorch/` and `triton/` executors, `core/runtime/graph/promotion.py`, and twin `prism/{profiler,loop_state,chunked_region}.py`), enforce declared `constraints.multiple_of` divisibility in both `core/runtime/symbols.py` and `core/runtime/shape_resolver.py`, and align list/tuple `input::<name>::val_<i>_fd<d>` divisor and out-of-range checks in `shape_resolver.py` with `symbols.py`.
- **Computable buffer `computation_spec` reads `constant_key` and `constant_inline` on both branches**: both buffer readers of `core/runtime/graph_executor.py` now resolve built tensors via `stored_constants.spec_constant` from `components/<component>/constants.safetensors` (`constant_key`, batched once per component through the active branch's safetensors reader with `ZERO FALLBACK` on missing files or keys), `constant_inline` (`<= 64` bytes raw little-endian base64), or the older in-graph bytes (backward compatibility for published `v0.2` containers).
- **Universal container capability discovery and HTTP daemon parity**: added pure-Python `core/runtime/capabilities.describe_container_capabilities` exposed as an additive `capabilities` field in `neurobrix inspect --json` (`inspect/1`, preserving `neurobrix info --json` on `neurobrix.info/2`), `GET /v1/models`, `GET /v1/models/<id>`, and `GET /v1/capabilities` (cached once per model load in `InferenceEngine`), plus HTTP route parity for `POST /v1/videos/generations` (`t2v`/`i2v`), `POST /v1/audio/translations`, `enable_thinking` on `/v1/chat/completions`, `negative_prompt`/`input_image`/`strength`/upscaler on `/v1/images/generations`, `reference_audio`/`steps`/`guidance_scale` on `/v1/audio/speech`, and `language`/`task` on `/v1/audio/transcriptions` with `ZERO FALLBACK` HTTP 400 gates.
- **PyTorch causal codec AR sequence bucketing (`speech_cfm`)**: port power-of-two causal sequence bucketing (`_run_codec_backbone_step` driven by `is_causal_backbone_dag` and `causal_backbone_max_positions`) to `pytorch/core/flow/speech_cfm.py` so compiled codec AR legs reuse fixed sequence shapes with zero-padded suffix rows and cached `position_ids`.
- **Contract-gated `--reference-audio` path**: removed `--reference-audio` from `UNREAD_FLAGS`; `speech_cfm` and `tts_llm` enforce upfront `ZERO FALLBACK` unless `topology.flow.speech.components` declares both `speaker_encoder` and `speech_tokenizer` with container-declared vocoder reference DSP (no published container declares both yet, so `--reference-audio` refuses cleanly by name until containers pack them), while Dual-AR, Next-Token-Diffusion, preset-only TTS, and non-speech families refuse by name.
- **Universal `--voice`/`--speaker` selection for prompt-voiced, voicepack, and Dual-AR TTS containers**: `--voice` is wired alongside `--speaker`, `apply_tts_template` formats `{voice}` and validates against `defaults.voices` (allowing `modules/voices/` voicepacks and refusing explicit `--voice` on containers that declare none), `dual_ar_prompt_ids` formats `speaker_tag_template`, and `voice_listing` / `voices_to_choose` surface prompt-voiced containers.
- **Universal multilingual STT (`--language`, `--task`, `/v1/audio/translations`) and free user prompts on `audio_llm`**: `neurobrix run` and HTTP serving accept `--language` (ISO code, name, or `auto`) and `--task transcribe|translate`; `whisper_forced_map` resolves special tokens via `HFTokenizer.token_to_id` and refuses unknown languages/tasks and monolingual flows (`ZERO FALLBACK`). Both `pytorch/` and `triton/` `audio_llm` flows frame custom `--prompt` and `--system` around projected audio embeddings using the container tokenizer and turn markers.
- **Universal diffusion conditioning, `--negative-prompt`, and `--thinking` / `--no-thinking` bricks**: add `--negative-prompt` on `neurobrix run` and `negative_prompt` on `/v1/images/generations` with an upfront and runtime ZERO FALLBACK honesty gate refusing non-CFG flows or `guidance_scale <= 1.0`; add public `set_begin_index()` and scheduler-specific `add_noise()` (VP, EDM, Flow) across all PyTorch and Triton schedulers plus twin `vae_encoder` latent conditioning bricks (`pytorch/core/flow/latent_conditioning.py` and zero-Torch `triton/flow/latent_conditioning.py`) driven by container VAE profiles/configs for `img2img`/`v2v` with `--strength` in `(0.0, 1.0]`, streaming `image_dsp.v2v_vae_condition_np`, and honest upfront refusals for `--strength` on VACE containers and `--mode inpainting`/`--mask-image` without `inpaint_mask`; add `--thinking` and `--no-thinking` on `neurobrix run` (validated upfront at plan time before weight load) plus top-level `enable_thinking` on `/v1/chat/completions`, validated against the container chat template (`validate_thinking_toggle`) and reflected in family YAML declarations.
- **Model-agnostic `--input` routing, `--voice` alias, and redundant `--mode <family>`**: `neurobrix run` and `neurobrix plan` accept `--input <path>` and route it strictly by the wired file-input flags declared in `config/families/<family>.yml` (disambiguated by `--mode`, refusing conflicts, unwired `--reference-audio`, and ambiguous multi-modality families by name); `--voice` aliases `--speaker`; and `--mode <family>` (e.g. `--mode image` on `image`) falls through to normal optional-flag/default mode resolution instead of refusing.
- **The first `--compiled` run of a model measures its precision record**: a component that computes in fp16 and has no usable precision record runs the conservative path as before, and that run now measures the record `neurobrix calibrate` measures (the same per-op magnitude census) and writes it to the engine store, `<engine home>/calibration/<model>/<component>.json`, when its measurement ends; later loads read it and take the precision contract. The run log names the record and where it is written. A serving daemon's warmup request measures nothing: the first real request measures the record and it takes effect at the next load. Two models loaded in one process measure their own records even when their components share a name (each census is held per container and component, in `neurobrix calibrate` too). A component whose measurement observed no op (a path the census does not see) writes no record: the log names the model and the component once per run and the next run measures it again. A stored record measured on another graph, or one that observed no op, is refused as before and measured again on that run, then overwritten; a record the container carries keeps precedence and is never measured over; `NBX_ACTIVATIONS_FP16_SAFE` set to 0 or 1 measures nothing; a failed request writes nothing; a record is written through a temporary file of its own and moved over in one step, so two processes measuring the same model never tear it. While it measures, the run observes every op, so it runs the ops the fusion store would merge one by one and replays no decode graph, as `neurobrix calibrate` does; on an autoregressive model the measurement stops at the first decode step that observes no op the census had not already seen (the prefill and the decode steps before it hold every op the request runs), and a component run outside the decode step (the head run once per token) stops at its first pass after the request began decoding that observes no op it had not seen: each record is written there, the log names how many passes and decode steps it took, and the component runs as a run with no measurement does from then on, its compiled sequence rebuilt with the fusion store and its decode step captured, so the cost of the measuring run no longer grows with the number of tokens. Such a request runs its measurement first, on a prefill and greedy decode steps of its own whose tokens are never sampled, emitted or committed (at most the request's own length, where a measurement still running ends), then its own prefill and decode on the conservative path: its output equals that of a run with no measurement, at the cost of one prefill and the one or two decode steps the measurement needs (a serving request that continues a cached prefix measures inline as before). Other models (diffusion, speech) measure the whole request, as before. When the store cannot be written the run still ends normally and the log names the path and the error. The Triton branch is unchanged.
- **A speech model's g2p reads the context rules its container ships next to the lexicon**: both branches' text front end applies `modules/g2p/<lang>_context.json`, named by `modules/g2p/index.json` with the alphabet of its lexicon: the -s, -ed and -ing inflections of a known stem are written by the container's stem and suffix rules (they replace the rules written in the engine, which now read a lexicon shipped without a context file in the same data shape), a function word takes the form the next word's first sound calls for (vowel, consonant or pause, the text read from the right), a Capitalized or ALL CAPS word takes the declared case stress, and a word read by the letter-to-sound guess is converted into the lexicon's alphabet by the container's table; a context file written in another alphabet than the one declared for its lexicon is refused by name.
- **`aten::bucketize` runs on both branches with the flags its graph op records**: `out_int32` and `right` are read once per op at their schema position, then in the op's kwargs, then as its named attributes, so a flag recorded positionally or only as a named attribute reaches the kernel (before, torch refused the positional form and both branches dropped a flag carried only as a named attribute). The PyTorch branch runs `torch.bucketize`, the Triton branch the library's public `nbxtensor.functional.bucketize`; the index keeps its int64 dtype (int32 under `out_int32`) whatever the compute dtype.
- **A multi-voice speech model keeps every voice in one file, listed by its voice index**: both branches choose the voice from `modules/voices/index.json` and read its own bytes in one read from the voices file the index names (for example `modules/voices/voices.safetensors`) (when the request names no voice, the voice the container's `runtime/defaults.json` names wins over the index's default, which is taken only when `runtime/defaults.json` names none), and read the text with the pronunciation lexicon of that voice's language (a British voice is read with the British lexicon; a language the model holds no lexicon for is refused by name, and so is a language other than English while the text front end writes numbers and reads unknown words by English rules; a word with accented letters is looked up whole, and a word the lexicon does not hold and the letter rules cannot read, such as an English word written with accents the lexicon spells without them, is refused by name rather than spoken wrong). `GET /v1/audio/voices` and `neurobrix inspect --json` list the voices and the default, with each voice's language for a model with a voice index (a model with one file per voice lists its voice names only); an index that is not a readable file or not version 1, whose voices file or lexicon is missing or lies outside the container, a lexicon that gives a word no pronunciation, a voice stored in a layout no loader binds, or a `runtime/defaults.json` voice the index does not list, is refused by name. Models with one file per voice run as before.
- **`--quantize-weights` runs through torch's native weight-only GEMMs on the PyTorch branch, and takes `int4` and `int4_hadamard`**: a quantized linear weight is bound once, when it reaches its device, to the fused kernel that device has for the compute dtype, chosen by one rule from the device type, its compute capability and the dtype: `_weight_int8pack_mm` (CPU in fp32, fp16 or bf16; CUDA in fp32), `_weight_int4pack_mm_for_cpu` (CPU in fp32, fp16 or bf16) and the `_weight_int4pack_mm` tinygemm kernel (CUDA in bf16 from compute capability 8.0). The kernel reads the int8 or packed int4 weight directly instead of a dequantized copy built at every GEMM. `int4` is symmetric with one scale per 64 input columns, the Triton branch's format; `int4_hadamard` rotates each group of 64 by the orthonormal Hadamard matrix in the weight and in the activations. Where the device has no such kernel, an `int8` weight is dequantized at each GEMM as before and the load log names the reason; an `int4` mode is refused by name with the reason before any weight is read. The GEMM computes in the dtype that holds both the activation and the bound scales unrounded; a weight whose scales round to zero or overflow in the dtype its kernel reads them in, and an activation its kernel would round (an fp32 one at the bf16 tinygemm kernel), are refused by name; `addmm`'s `alpha` scales the kernel's scales, so the product is scaled before it is stored, and `beta` 0 reads no bias. A weight whose input columns do not divide by 64, or that a GEMM reads as `[K, N]`, stays dense under `int4`. The run log states the kernel per device (`[RuntimeQuant] gemm: ...`).
- **Faster `--compiled` text decode**: a text decode step is captured once as a device sequence graph and replayed at every later token, the ops that read the cache's length (the attention over the KV cache) and anything a graph cannot hold running eagerly between its segments; each op's arguments are resolved once per step shape instead of at every token, through the sequence's public decode-step methods; the next token's step is queued on the card before the host reads the current token, and the step past the last token is dropped from the cache; the token, its position and the repetition penalty's ids stay on the card; a component's weight keys are bound to the graph's names once and bound again only when its weight dict's keys change. The generated tokens are unchanged. Where a graph or the run-ahead cannot be used (a device torch does not drive as `cuda`, a recurrent state, a batch, a KV host tier) the decode runs as before and says once why; `NBX_DISABLE_SEQUENCE_GRAPH=1` and `NBX_DISABLE_DECODE_RUN_AHEAD=1` turn each off.
- **Two text requests can interleave their units on one executor**: a request now runs as a generator at the executor level on both branches (`execute` is its drain, the same operations in the same order), and each unit of a request reads the state of its own request: the variable resolver and helpers it set up, the KV cache interceptors its attention ops call, and on the PyTorch branch the run's random streams. The state changes hands only when the request that runs is not the one that ran last, so one request alone pays nothing. A request that cannot share its executor (a serving session, a sampling request, speculative decoding, a recurrent state, a cache that is not paged) is refused by name when another request is running, or refuses the next one, never silently serialised; on the Triton branch a request that starts while another is running owns a KV cache of its own, admitted only when the card has room for both requests, and refused by name when its prompt and decode budget reserve more positions than the plan priced.
- **The decode loop builds the repetition penalty's context only when a penalty reads it**: with no penalty the token context is no longer rebuilt and uploaded at every step; with one, the penalty reads each distinct id seen so far once, which gives the same logits as the whole sequence did. On the Triton branch a pure greedy step (no temperature, penalty, constraint or `NBX_DECODE_TOPK`) takes the argmax of the logits at the width they have instead of widening them first. The generated tokens are unchanged.
- **`--kv-quant fp8` on the Triton branch**: the opt-in 8-bit KV cache (float8 e4m3fn codes, one fp32 scale per row, half the bytes of the fp16 cache, the same footprint as `int8`) now runs with `--triton` through the library's paged KV pool; before, the request was refused by name. It is lossy compression like `int8`: the generated text can differ from the `none` text, and it does not claim to be lossless. The library pin moves to the commit that adds the mode.
- **`--speculative ngram` on the Triton branch**: lossless n-gram (prompt lookup) speculative decoding now runs with `--triton` as it does with `--compiled`: up to four drafted tokens are checked in one forward pass over the paged KV cache and the rejected rows are dropped, so the greedy output is the one the one-token loop gives. The check is a decode step of several rows on the paged cache (the library's `decode_rows`), so it replays like a one-token step and reserves no page per pass. It needs one sequence at temperature 0 with no grammar constraint and a non-recurrent text model; anything else is refused by name. The op-by-op `--triton-sequential` branch still refuses it by name.
- **adaLN modulation in one kernel on the Triton branch**: `norm * (scale + 1) + shift` chains of diffusion transformer blocks run as the library's single `fused_adaln_modulate` kernel, bit for bit what the three separate ops give (`NBX_DISABLE_ADALN_FUSION=1` keeps them separate); the same Sana run went from 53 s to 44 s with a byte-identical image. The PyTorch branch rewrites the same chains to one op computed with the same three roundings.
- **Prefix reuse is counted and reported while the host cache is on**: the reused prompt positions of the requests that carry a KV session (held on the card or restored from host memory) are logged on one line per request and returned by the daemon's `status` under `kv_prefix` (requests, requests with a hit, positions asked, reused and restored, reuse rate); with the host cache off (`serving.kv_host_tier_mb: 0`) nothing is counted or reported. The `--hicache-l2-mb` help now documents what 0 does (see the host KV prefix tier break-even gate under `Changed`); `serving.kv_host_tier_mb: 0` in `system.yml` turns it off.
- **Bounded prefix-affinity job ordering in InferenceWorker**: prefer queued text-generation requests sharing the longest prompt/message prefix ahead of strict FIFO lifecycle barriers (`max_skips=4` starvation bound) across socket and HTTP serving doors.
- **Triton --drop-original-weights, cache inspector, and --purge-quant-cache**: add --drop-original-weights support to the Triton runtime quantization path with atomic shard removal, .shards_dropped.json markers, and nonquant.npz persistence; extend quant_cache_layout._scan_quant_caches to report Triton caches under cache/quant/triton/; and add --purge-quant-cache to neurobrix remove under per-component exclusive locks.
- **A layer-streamed component can load its next pieces while one computes (`--compiled`)**: a device's vendor file states how many streamed pieces it holds at once (`memory.layer_stream_prefetch_depth`; `NBX_PRISM_PREFETCH_DEPTH` sets it for one process). Prism cuts the component so that any that many consecutive pieces fit beside the activations, each piece's weights at its share of the room, and falls back to one piece at a time when that cut does not fit; the plan says how many pieces it holds. On a CUDA or HIP card the pieces after the one computing load in order on a transfer stream by one loader thread: the compute waits only for the copies of the piece it runs, and a piece takes a released piece's place only after that piece's compute has finished, so the device never holds more pieces than the plan priced. Every vendor file states 1 today (one piece at a time, each loaded when its turn comes), and a device with unified memory, Apple silicon, the CPU and the Triton branch always hold one piece; the outputs are unchanged.
- **Model constants load from one file in one read**: a container can keep its graph constants (rotary tables, windows, frequency grids) in one `constants.safetensors` per component, each tensor naming its entry by key, and small ones (64 bytes or less) as their raw bytes in the graph itself. Both branches read every key a load needs in one positioned read and place identical constants once, shared by every tensor that uses them; containers that embed their constants load as before. On an M4 Pro, 148 constants of a 54-layer model load in 6.4 ms instead of 129.9 ms on the PyTorch branch and in 9.1 ms instead of 128.1 ms on the Triton branch, and 42 tensors are placed instead of 148.

### Changed
- **Host KV prefix tier default break-even gate**: when `serving.kv_host_tier_mb` is `null` and neither `--hicache-l2-mb > 0` nor `--hicache-l3-dir` is set, the serving engine computes `host_tier_pays_off(...)` from the container `lm_config` and the machine hardware profile (`recompute_us_per_pos` vs asymmetric host round-trip `kv_bytes / d2h_gbps + kv_bytes / h2d_gbps`) and enables the profile budget only where restoring from host memory beats recomputing (overridden by `--hicache-l2-mb > 0`, `serving.kv_host_tier_mb > 0`, or `--hicache-l3-dir`).
- **71 more kernel shapes the catalogue runs form on Volta are certified**: matrix, batched-matrix, softmax, normalisation, reduction and paged-decode-attention keys that catalogue runs on V100 swept at runtime now carry a proven setting (36 on the 32 GB class, 35 on the 16 GB class), so those runs no longer sweep them on first use. Nine directory files are now stored with their entries sorted by key, the order the certifier writes them.
- **A speech-token TTS model speaks through the speech CFM leg's token2wav, and `--steps` sets its solver steps**: on both branches the speech LM's codes go to the leg's flow encoder, CFM solver and vocoder components named in the container's `speech` block, as MiniCPM-o's do; the reference voice comes from the container's speaker constants, an encoder that takes the reference mel returns the CFM condition itself, and the solver integrates on the time schedule `vocoder.t_scheduler` names, keeps or cuts the encoder's look-ahead frames by `vocoder.finalize`, and takes its step count from `--steps` before the container's `vocoder.n_timesteps`; a block with an unknown `t_scheduler` (or `finalize: false` without `pre_lookahead_len`/`up_rate`) is refused by name, while published v0.2 containers omitting `t_scheduler` or `finalize` keep cosine/True compatibility. The speech LM's sampler and the leg's noise run under the request's one seed (`--seed`, else the container's) instead of a fixed sampler seed, and a request with neither is refused by name before any decode, as is a TTS container with no `speech` block.
- **`neurobrix autotune certify` proves each key it files under every triton the engine pins**: a pass names, with `--generator-python`, the interpreter of an environment that runs each other pinned triton (each is asked which one it runs), and after the pass every key it filed that is not yet served under that triton is re-proven there, on the same card and into the same directory (the stored configuration proven again by the oracle and one timing). A pass without one is refused by name before any key is measured; `--one-generator` proves under the running triton only, deliberately. An epoch re-prove into a draft is unchanged.
- **An uncalibrated `--compiled` fp16 GEMM reads its weight once**: where no calibration record lifts the conservative fp32 matmul rule, `mm`, `addmm` and `bmm` with half operands on a CUDA device run torch's `out_dtype` overload (fp16 operands read as they are, fp32 accumulate, fp32 output) instead of copying every operand, the weight included, to a contiguous fp32 tensor before an fp32 GEMM; an fp32 operand keeps the fp32 GEMM without the contiguous copy. The precision class is unchanged; the accumulation order is cuBLAS's, so an uncalibrated run can differ from before in its last bits. Calibrated runs are unchanged. Prism prices the same: on a CUDA plan it reserves no fp32 operand copy for these GEMMs, and where the operands are still upcast (a host plan, an fp32 operand, a GEMM without the overload) it prices one copy in the operand's own layout, no contiguous copy after it.
- **A fused residual RMS norm and the fp32-output vector GEMV are certified on Volta for the decode shapes they now take**: the `rmsnorm.residual_fused` keys at batch buckets 8 and 32 (fp16 and fp32 outputs) and the `gemv_vec` key fed an fp16 vector carry a proven setting for the 16 GB and 32 GB V100 classes, so a first decode no longer sweeps them at runtime.
- **The Triton branch (`--triton`) reads weight files without mapping them, in runs, through a page-locked staging ring**: each shard's tensors are grouped into runs of adjacent bytes and each run is read by positioned reads split across the process's weight reader, instead of one tensor at a time. Onto a card with its own memory a run is read into a ring of page-locked slots and uploaded without blocking, a slot reused once its copies have completed, so the read of the next run overlaps the upload of the last; on a card that shares the host's memory a run is read straight into the weights' bytes, and a weight held on the host lands in its slice of the one page-locked block. The read size and the ring's depth are the ones the `--compiled` loader reads at (`io.direct_read_chunk_bytes` and `io.pinned_uploads_in_flight` in `config/system.yml`). A bf16 weight held as fp16 is held at +-65504 past the fp16 range (an infinity included); a NaN stays a NaN. Prism prices a Triton load's host memory as what the reader holds, no longer as two copies of the largest tensor. For B the read size (never above the largest tensor) and X the host workspace of a conversion with bfloat16 on one side (float32 bytes per stored byte, once more when narrowing to bfloat16, nothing for the other casts): onto cards that all have their own memory, (`io.pinned_uploads_in_flight` + 1 + X) times B, the ring, one read buffer and the workspace (bf16 held as fp16 converts on the card there); when every card the plan places on shares the host's memory, (1 + X) times B. A weight placed whole (a streamed piece held in host memory, a convolution weight stored channels-innermost) is read alone when larger than B and its held or channels-innermost copy is made beside it: for W the largest such weight and w its held to stored width ratio, max(B, W) + w W, and max(B, W) + (w + max(w, X)) W when its component converts on the host; the price is the largest of these.
- **The compiled engine's captured decode step is named a SequenceGraph**: `DecodeCommandGraph` is now `DecodeSequenceGraph` (`pytorch/core/runtime/graph/sequence_graph.py`, its reserve priced in `pytorch/prism/sequence_graph_reserve.py`), the plan's `command_graph*` fields are `sequence_graph*` (`sequence_graph_bytes`, `sequence_graph_fit`), the measured profile keys are `memory.compiled_sequence_graph_driver_mb` and `memory.compiled_sequence_graph_driver_kb_per_node`, and the switch that turns the capture off is `NBX_DISABLE_SEQUENCE_GRAPH=1` (was `NBX_DISABLE_COMMAND_GRAPH`).
- **A bf16 weight past the fp16 range is held at ±65504 when converted to fp16 (`--compiled`)**: the conversion clamped in bf16, where the bound 65504 itself rounds to 65536, so a bf16 value of 65520 or more (or an infinity) still became an infinity in fp16. It now clamps once converted, in fp16, on the host and on the card in the weight's own bytes; a NaN stays a NaN.
- **The PyTorch branch (`--compiled`) reads weight files without mapping them**: each shard's header is read once, the tensors a load asks for are grouped into runs of adjacent bytes and each run is read by the process's weight reader, its positioned reads split across the width it grows to on the load, for a host target in one buffer the tensors are views of, and for a card through a ring of `io.pinned_uploads_in_flight` pinned staging slots of `io.direct_read_chunk_bytes` (64 MiB, never more than the largest tensor read), the next read overlapping the previous non-blocking upload. A weight held on a card in a dtype of its stored width (bf16 held as fp16 on a V100) is uploaded as stored and converted on the card in its own bytes by the same conversion, with no device buffer beside it, so the host no longer converts it first; a weight held in a dtype of another width is converted on the host straight into its staging slot. Prism prices a load's host memory as each worker's read and pinned ring, no longer as mapped file pages and per-tensor copies. The tensors, their dtypes and their values are the ones the mapped reader gave (a NaN converted on the card is a NaN with the card's own bits); a header range outside the file's payload or not its shape's size, overlapping tensors, and a read size or staging depth that is not a positive integer are refused by name; the flows' small constant files (image-generation query tokens, speech speaker constants, default TTS conditioning) are read the same way.
- **`--compiled` prefill hands attention its causal flag instead of building the graph's causal mask**: an attention fed by the causal mask a graph spells out (a square `ones`, `tril`, `logical_not`, `where` of -inf and 0.0) now runs with `is_causal=True` and no mask, as on the Triton branch, and the mask's ops leave the sequence, so a prefill no longer builds an [N, N] mask and no longer hands SDPA an explicit one, which kept it off its causal kernels. Where the queries are fewer than the keys (a prefill after a cached prefix) the flag reads them as the last of the keys, each query seeing every key up to its own position, and a causal attention with more queries than keys is refused by name. The KV cache reads every causal prefill over cached keys this way, an attention the graph built with its own causal flag included, where torch's flag alone aligned the queries with the first keys. Prism plans `--compiled` on the graph without those ops; `--sequential` runs the graph as loaded. The attention computed is the same; the SDPA kernel it now takes can differ from before in its last bits.
- **`--compiled` rotates a layer's queries and keys in one RoPE op**: the rotate_half chain a graph spells on the queries and on the keys (per side `slice`, `slice`, `neg`, `cat`, `mul`, `mul`, `add`) now runs as one `custom::rope_fused` op per layer, as on the Triton branch, 14 ops fewer a layer; it computes each product and each sum as the chain did, in the chain's dtype, so the outputs are the chain's bit for bit, with 6 kernel launches a layer where the chain made 10. Only the exact chain is fused (both cuts at the middle of the last dim of a [B, H, S, D] tensor, the Q and K sides reading one cos/sin pair); an op the engine runs in fp32 or through an interceptor keeps its chain, cos and sin tables of another shape or dtype than each other are refused by name, and `NBX_DISABLE_ROPE_FUSION=1` keeps every chain. Prism plans `--compiled` on the fused graph under the same rule the sequence applies: an op the plan-time precision contract pins in fp32 keeps its chain in the plan too, and a component its run measures (a precision calibration, or a run enrolling a census for want of a record) keeps every chain in the plan and in the run, so a streamed plan cuts the op ids its pieces build; the plan only asks whether a census measures a component and installs none, so a `neurobrix calibrate` session holds only the censuses its runs bind; `--sequential` runs the graph as loaded.
- **`--compiled` replays a served request's repeated prefill bucket as a device sequence graph**: in a served request (its executor held warm between requests) a text decoder's prefill run is captured the way its decode step is, with keys of its own: the first run of a bucket (the binding of the shape symbols and the shapes of its inputs; a prefill in chunks runs each full chunk at the plan's chunk rows, so the chunks of one size share a bucket) runs as before, the second is captured segment by segment between the ops that keep Python state (the KV cache's attention and positions run eagerly between replays) and checked op by op, and every later run of the bucket replays, as the Triton branch replays every run per bucket. The outputs are the normal path's bytes. One prefill bucket is kept beside the one decode step, and Prism prices it for a served request at the request's prompt rows in the reserve it already held for the decode step (`sequence_graph_bytes`); a bucket of another length releases the least recent one before its own capture. Every case it does not replay keeps the normal path and is said once by name (no sequence-graph backend, `NBX_DISABLE_SEQUENCE_GRAPH=1`, several devices, a per-op callback, an invariant partition, deferred inputs, a calibration, a per-op diagnostic switch, shapes that never repeat, an op its capture refuses). The captured keys outlive the request that captured them: the end of a served request drops its inputs and intermediates and keeps the held executor's weights bound, so a prefill bucket seen in one request is captured in the next and replayed after, and the decode step is no longer captured again at every request; a weight that moved since drops its captured run at the next replay. A one-shot `neurobrix run`, in one pass or in chunks, never captures its prefill (said once: a one-shot run prefills each key once) and its plan holds no prefill reserve, so it runs and is placed as before.

### Removed
- **The PyTorch branch's Prism prices the compiled engine only**: `neurobrix.pytorch.prism.host_footprint.host_footprint` no longer takes an engine, a block-key test or the weights a Triton load sits beside, and `triton_load_copies_bytes` is gone; the PyTorch solver no longer carries the Triton engine's arena, deferred-drain cliffs, card room beside the KV cache, host placements computed on a card or certified prefill times, and `neurobrix.pytorch.prism.memory_budget` no longer holds the deferred-drain policy (`deferred_drain_policy_of`, `planned_drain_cliff_bytes` and their siblings), `per_card_kv` no longer holds `kv_card_room_map` or `compute_fgp_drain_costs_mb`, `slow_plan` no longer holds `cpu_plan_refusal`, and the layer partitioner, the expert-file rules, `estimate_op_workspace_bytes`, `prefetch_depth` and `weight_transposes_free` no longer take an engine, a mode or an arena bound: a `--triton` run is planned by the Triton branch's Prism, so the PyTorch branch never priced one. `apply_thread_config` of each Prism now refuses the other branch's mode by name before it writes any thread variable, so a refusal leaves `OMP_NUM_THREADS` and the others as they were, and the PyTorch solver's `_live_activation_mb` takes no device. The `--compiled` plans are unchanged.

### Fixed
- **Prism `weight_sharding` MoE co-location load balance:** `colocate_moe_weight_shards` in both `pytorch/` and `triton/` now reads `size_bytes` (the `nbx-weights-index` schema key) and balances split MoE groups by post-move device load instead of piling all split blocks onto `cuda:0`.
- **Reference-audio encoder direct execution (`comp_exec.run`):** Passed explicit input dictionaries directly to `comp_exec.run(inputs)` for unrouted `--reference-audio` encoders (`ve`, `speaker_encoder`, `speech_tokenizer`) in `pytorch/core/flow/{tts_llm,speech_cfm}.py` and `triton/flow/{tts_llm,speech_cfm}.py` instead of calling `_execute_component(..., None)` with empty topology `args`.
- **Audio TTS voicepack guard (`has_shipped_voicepack`):** Guarded `has_voicepack` lookup in `pytorch/`, `triton/`, and CLI prompt-templating paths via shared `core/flow/audio_utils.has_shipped_voicepack()` so prompt-templated TTS containers without `modules/voices` (such as `dual_ar` speaker-tag models) do not fail with `ZERO FALLBACK`, while voice-style frontends retain strict `shipped_voices()` enforcement.
- **PyTorch vendor tiling blend ramp on non-fp64 devices**: computed the 1D `float64` blend ramp in `pytorch/core/module/vendor_tiling.py::_blend_edge` on CPU before moving `float32` weights to `tile.device`, matching the Triton twin and avoiding `float64` device allocation failures on Apple MPS.
- Harden `longest_edge_patch_grid` VLM preprocessing and flow guards: reject explicit `merge_size <= 0`, `longest_edge < patch_size * merge_size`, unsupported resample codes (adding PIL `BOX=4`), non-finite normalized pixels, missing projector `graph.json`, and align `is_longest_edge_vlm` precedence with `input_processor.py`.
- **DtypeEngine fp32-island pinning for attention ops on fp16-only hardware**: kept scaled-dot-product and multi-head attention ops pinnable in `core/dtype/calibration.py::pinnable` so an over-range fp32 Q/K/V operand is pinned in fp32 instead of being downcast to fp16 (`+Inf -> NaN`) under narrowest operand alignment.
- Protect wider-dtype (`float32`/`bfloat16`) convolution contractions in `float32` on the `float16` conservative path (`activations_fp16_safe=False`) across `pytorch/` (`DtypeEngine._conv_needs_fp32`), `triton/` (`Compute.graph_dtype` binding), and both Prism `runtime_widths` estimators, preventing Volta `sm_70` fp16 store overflow (> 65504) while preserving fp16 VRAM on vendor-native fp16 graphs and calibrated runs.
- **Prism KV pre-admission floor for uncapped large-window models**: aligned `kv_estimate_tokens` with `kv_cache_size` when a model omits `max_tokens` so GPU placement is admitted at the 64-position floor and `max_cache_len` scales dynamically to remaining GPU memory across both PyTorch and Triton branches.
- **Causal mask elimination, audio prompt tokenization, and served KV cache reuse**: recognized direct `tril(0) -> where(0.0, -inf)` and `triu(1)` causal mask spellings in `dead_causal_mask`, disabled default padding in `audio_utils._encode_no_special`, and reused the executor idle prewarm KV cache across served sessions in `pytorch/core/flow/autoregressive.py` so two `PagedKVCache` instances are never co-resident.
- **Apple unified-memory compiled runtime growth double-counting**: measure MPS compiled runtime growth as `max(driver) - max(live)` (`SampledDevicePeak.peak_excess`, `COMPILED_MPS_METHOD` v2) instead of `max_t(driver(t) - live(t))`, preventing freed recyclable MPS pool buffers between multi-component stages (e.g. `Wan2.1` `text_encoder`) from being double-counted against the unified budget on subsequent runs while preserving genuine concurrent driver overhead.
- **Zero3 rebuilds and re-primes its ratchet when a component recompiles its sequence (`--compiled` and `--triton`)**: when `DtypeEngine` calibration settles or fusion recompiles a new `CompiledSequence` / `TritonSequence` between passes, `Zero3Strategy` detects the replaced sequence handle on the next pass, evicts stale GPU-cached blocks from the dead sequence, rebuilds block/op mappings against the new sequence, and re-runs `mark_cpu_weighted_ops_for_transfer` and `override_weightless_op_devices` so host-resident weights (such as `aten.embedding` on 14B+ models on 32 GB cards) no longer hit a CPU/CUDA device mismatch.
- **Triton `SpeechCFMLeg` buckets causal codec AR sequences to powers of two**: when a speech backbone DAG passes a strict topological causal proof (allow-listed ops, sequence-axis contraction/transpose/slice/cat checks, and every SDPA or softmax proved causal via `is_causal=True`, `triu(full(-inf/dtype_min), diagonal=1)`, or `tril(0) -> logical_not -> where(-inf, 0.0)`), `_generate_codec_codes` zero-pads the sequence tail to the next power-of-two bucket (32, 64, 128, ...), respects learned `position_ids` embedding table bounds, caches `position_ids` per bucket, and reads `hidden[:, S - 1 : S]`, enabling `SequenceGraph` replay across AR steps and eliminating per-length runtime autotune sweeps.
- **Triton `audio_llm` never injects a disk-streamed embedding reference as a tied weight**: when a weight-tied audio-LLM streams its embedding table from disk (`DiskStreamEmbedRef`), `TritonAudioLLMEngine` skips injecting it into `executor._weights` and computes tied logits through `stream_logits`, matching the PyTorch twin.
- **Prefix reuse stays active under concurrent serving (`--max-concurrent > 1`) on both branches**: single-sequence batched stateless text requests now restore matching parked prefixes from the KV host tier into their paged cache before prefill (`KVTier.restore_into`), park their pages back into the host tier (after prefill and before cleanup on Triton so in-flight peers can reuse them immediately; at request finalization on PyTorch so concurrent requests reuse a prefix once an earlier request finishes without adding latency to time-to-first-token), keep a larger captured prefill sequence graph in place (any shorter prefill runs eagerly with a one-time log line while a larger one is kept), update the daemon prefix-reuse counters, and report `cached_tokens` in the turn reply instead of 0.
- **A Triton serving daemon cleans up without raising on `_weight_map_held`**: `GraphExecutor.__init__` now initializes `_weight_map_held = None` and `cleanup()` clears it only when not persistent, so a Triton executor (which never builds a PyTorch compiled sequence) no longer raises `AttributeError` during daemon warm-up.
- **A long audio clip is no longer cut at the fixed length of its speech encoder graph (`--compiled` and `--triton`)**: the audio front end now reads which dims of the first stage's graph input are symbolic, so a clip runs at its own length on a symbolic dim (every clip on granite-speech-3.3-8b was zero-padded or cut to the 700 frames, 14 s, of its graph, so a 22 s clip lost its last 8 s; it is now transcribed whole). Only a time axis the graph freezes is fitted: a shorter input is zero-padded up to it, and a longer one is refused with an error that names the dim and both lengths instead of being cut; a feature axis the graph freezes (the mel bins) must equal the features' own, else the input is refused, never zero-padded. Both branches read the graph input's dims through one reader of the symbolic vocabulary, so a frozen extent the graph records as a literal wrapped in a dict is read as frozen, not as variable.
- **A declared mixture-of-experts model is planned on the graph the engines run, at any request size**: on both branches the activation walk, the op-level tiling check and the tiled peak read the graph after the runtime's own declared-MoE fusion, so the build's per-expert slices (whose bounds are the build's routing) are never evaluated or priced; the fused MoE op is priced, in the activation walk and in the expert cards' reserve, with what its branch's executor holds while it runs, at its experts' width (its output is written at the experts' dtype, never at its fp32 routing scores'): on the PyTorch branch the expert loop's one expert, which can receive every token, beside the previous expert's tensors until they are rebound, and the routing tables; on the Triton branch the library's grouped passes, every routed row padded per expert to the kernel's row block held through the gate, up, SwiGLU and down products together and through their sum over the routed experts (its contiguous copy of the routed rows and its fp32 accumulator), beside the routing's alignments and the flat routing. On both branches a hidden state that reaches the op at another dtype than its experts' is priced as the copy the executor casts it to, held while the op runs, and a card taking routed experts reserves the op as the activation walk prices it: its activations at their runtime widths, its intermediates and that copy. On the PyTorch branch the fused op counts as an eager op of the captured decode step. Before, the compiled plan of such a model with a short request (one decode token) was refused when a frozen slice evaluated to a negative size, and the Triton plan priced those slices at their build sizes.
- **`neurobrix setup` exits non-zero when a step it asks consent for is not consented to**: provisioning a covered CPython or installing the PyTorch build, answered by anything but yes or with no terminal to answer (stdin closed, no `--yes`), now exits 1 and says on stderr what was not done and the command that does it (`neurobrix setup --yes`, with the `--branch` asked for), instead of printing "Cancelled." and exiting 0.
- **A hardware profile is never written without its devices' facts**: when the PyTorch branch's torch sees no accelerator on a machine that lists devices (a CUDA 13.0 torch build under an NVIDIA driver older than 580.65.06, for one), the first launch refuses by name instead of writing a profile the planner then refused for a missing `runtime_context_mb`: the refusal names the torch build's CUDA, the NVIDIA driver and the driver floor of that CUDA from the runtime matrix (said whether or not the driver meets it, the driver called too old when it is under it), and the torch build and wheel index the setup plan installs for this machine (`neurobrix setup --branch pytorch`). A profile an earlier engine marked unread is read again. On the Triton branch, a library that sees no GPU backend for any listed device refuses the profile by name in the library's words.
- **The engine environment `neurobrix setup` provisions runs the engine setup was run from**: it installs the running engine's source tree (editable when it was installed editable), else the commit of a git install or the archive as pip recorded them (`direct_url.json`), an archive held to the hash pip recorded of it so changed bytes are refused, and the release from the index only for an engine installed from the index; any other record is refused by name before a step runs, an editable tree's URL is read with the platform's path rules (a Windows drive path), and a reused environment's engine is removed before the install so a different engine of the same version number replaces it; before, it always installed `neurobrix==<version>` from the index, which replaced an engine installed from a commit by the release of the same number.
- **A model served on a card another process already holds is planned for what is free there, the runtime's growth during the run held back from it**: when a card's free memory is below what the plan of the card's facts needs, the re-plan on what is free now keeps beside its components the same room for what the runtime grows to on the card as a plan on the idle card keeps (the measured growth where the device states it, else the part of the card the whole-component fraction keeps for it), and the execution door lets a plan run only when that plan and that room fit what is free. Where nothing fits the card, the model is placed on the host under `--compiled` (through the slow-plan consent) or refused at load under `--triton`, the refusal naming the card, the memory free, the memory other processes hold and what the plan needs; before, the re-plan took what is free as its whole budget, and a second daemon on a card another daemon held ran out of device memory at its first request.
- **A vision-language run's KV cache holds the positions its image takes**: `neurobrix run --input-image` on a VLM whose vision tower is fed a patch grid now prices the language model's cache for the request's `--max-tokens`, its prompt and the image's merged patches (each grid row t x h x w gives t x (h / merge) x (w / merge) positions, read from the image the build's processor prepares, the count the flow checks its vision output against), and a run's own need past the container's `max_tokens` plus the prompt margin is no longer cut to it (bounded by the declared window). Before, the cache was sized at the container's `max_tokens` plus the margin whatever the image, and a 256-token answer after a 424-position image prompt was refused at its 217th token for exceeding the plan's 640 positions.
- **The engine requires an nbxtensor whose mixed-dtype element-wise ops promote by one rule, whose failed stream or event calls raise, whose autotune sweep flushes caches through one scratch per device and decides its memory gates without a device, whose native pool forgets a replaced runtime's blocks, whose concatenation copies each view from where it starts and joins many inputs in fewer launches, whose multi-row decode step refuses a cache that can spill to the host before it reserves, whose unified tensor exposes its host view in place, whose scalar first operand keeps its side, whose runtime reset drops the attention bias caches, and whose bfloat16 widening uses one temporary on every Python**: an element-wise op on operands of two dtypes takes its result dtype from the library's single promotion rule (a `--triton` speech run no longer drifts from a narrowed intermediate), and a failed asynchronous copy, event record or wait raises by name instead of letting the host read stale bytes. A runtime autotune sweep flushes the device caches through one scratch per device sized from its last-level cache, instead of allocating and clearing 256 MiB before every timed call. On Apple GPUs a concatenation of views (a narrowed, selected or offset tensor) copies each view from its own start rather than from its storage base, so the elements land where NumPy puts them. The autotune memory gates decide on a host with no GPU runtime (the device is asked which scratch it holds only once one is held), and a replaced device runtime leaves no free block of the old one in the native pool, so the first allocation after a Metal runtime reset is no longer served a dead address. `cat` joins many inputs in fewer launches, a unified tensor exposes its host view in place, a binary op with a scalar first operand keeps its side, a runtime reset drops the attention bias caches, `bfloat16` widening keeps one temporary on every Python, and a multi-row decode step refuses a cache with a host spill attached before it reserves. `nbxtensor.ops.launch_keys` exposes `residual_rms_norm_launches` and `elementwise_launches` so fused kernel autotune entries can be certified ahead of time. `nbxtensor.io.ShardMaps.give_back(view, *, forget=False)` supports one-shot span release (`forget=True`).
- **A Triton verify pass is not offered to a paged KV cache with a host spill attached**: `rows_supported` and `decode_multi_step` refuse a cache whose `host_spill` is set even when nothing has spilled yet, matching the library's multi-row decode step check so a verify pass is refused by name before it reserves.
- **The `--compiled` text decode reads its first token before any decode step, so the decode's run-ahead no longer delays the first token**: the decoder queued the first decode step (the one whose step is compiled and captured) before it read the first token, which put that step's host work in the time to the first token; the first token is now read as the per-token loop reads it, and the run-ahead (the next token's step queued before the current token is read) starts at the second token, as `--triton` already reads its first token before its first decode step.
- **The derived autotune census names the kernels a `--triton` run really launches after its fusions**: the census now derives its keys from the graph as the Triton sequence rewrites it (the same fusion passes behind the same switches, sparing the same precision islands), keys the fused residual RMS norm and the element-wise fusions as they launch, reads each output of a fused op at its own dtype and reads a cached prefill's attention at the cache's dtype, so a model's certified entries are the ones its run reads.
- **A speech-capable multimodal model answers an audio input inside its speakable span (`--compiled` and `--triton`)**: on a model whose speech contract merges the language model's hidden states into its voice (`hidden_text_merge`), the assistant prefix now ends with the model's tts-bos marker whenever the request carries audio, not only when it asks for speech, and a text answer to that audio ends at the tts-eos marker, as the model's own chat does. A transcription request on such a model answered the single word "I" and now returns the transcript. The rule is stated once and both branches read it.
- **Under an imposed memory rung (`NBX_PRISM_BUDGET_MB`) the `--compiled` engine's torch pool is the budget the plan was sized against**: the pool is bounded at the rung itself, as Prism budgets the device and as the Triton branch limits its allocator. Before, the pool was bounded at the rung less the runtime's context, one context smaller than the plan, so a streamed language model whose plan holds most of its pieces between tokens ran out of device memory loading a later piece (TinyLlama-1.1B at the 2 048 MB rung: a 1 815 MB window in a 1 739 MB pool).
- **A model served with `--compiled` is planned with every component resident, and its out-of-memory re-plan is priced at the failure's own figures**: the PyTorch branch's Prism now prices a warm daemon's plan with no component transient (the daemon releases none between a request's stages), so its lifecycle rung reads the same room as its tiling rung. A device out-of-memory at a component records what that component was seen to need (the bytes live on the device plus the failed allocation, read from torch's message and allocator, less the weights the other loaded components hold there, the KV cache the plan prices for them on that device, and the bytes in captured sequence graphs' private pools, which the plan prices apart), and the re-plan is solved served for a daemon, as its load was, with that demand as the component's floor for that solve only: a vendor's tiles or chunks are priced at least at it wherever a rung prices them, and a guidance split keeps it for the components outside its loop. The pricing of an observed demand moves to `core/memory/observed_demand.py`, which both branches' Prism read.
- **`--compiled` plans count the device memory the captured decode step holds**: the PyTorch branch's Prism now prices, beside the text decoder's weights, what its captured decode step keeps on the card: the graphs' private memory pool, the blocks of the stream each segment is warmed up on, and the buffers each segment copies a graph input or an eager op's output into, each the bytes torch's caching allocator reserves for the step's allocations at one decode token, replayed from the graph in execution order (block reuse, the allocator's segment and page sizes, fixed or expandable segments as the run sets them; the outputs and the operand copies the precision wrapper makes, a transposed weight copied twice; the eager attention, positions and fused MoE outside the pools; a tensor read past its segment held by the graph), and the driver's graph memory outside torch's pool. That driver memory is priced as a base plus a cost per captured node times the step's captured ops, two facts of the card measured once per card model at the first `--compiled` launch on a generated profile (`memory.compiled_sequence_graph_driver_mb`, `memory.compiled_sequence_graph_driver_kb_per_node`: two chains of elementwise ops of different lengths captured and replayed against the card's used memory less torch's reserved bytes); a profile measured with the base alone measures both again; unmeasured, the plan states it unpriced. One step key is priced, the planned request's, and the engine keeps that one key: a decode step of another shape releases it before its own capture. The step is priced from the vendor file of each card model that captures it and the largest price is kept; the plan note marks a card model whose driver share is unmeasured. An allocator setting the replay does not model (`max_split_size_mb`, `roundup_power2_divisions`, `garbage_collection_threshold`, `large_segment_size_mb`, a `backend` other than `native`, ...) is refused by name, and a dimension of the step that does not evaluate at the request is refused by name instead of read at its build value. The reserve is counted in the component's total, in the figure that holds a component whole on a card, in the single-card rung's and the lifecycle rung's resident sums and in the resident sums the KV cache is sized from, and only where a decode step is captured: the text decoder under `--compiled`, on a device type the engine captures on, with `NBX_DISABLE_SEQUENCE_GRAPH` unset. The engine and the planner read that condition, and the ops the cache's wrapper runs, from one place each. `neurobrix plan --json` states the figure and what it holds per component (`sequence_graph_bytes`, `sequence_graph`). The step's price also holds the contiguous copy an fp32 wrapper makes of an fp32 operand that reaches it strided (a transposed fp32 weight), a fixed large block keeps a rest of 1 MiB or less unsplit as torch's allocator does, and a captured op's outputs no later op reads are released before the next op of its capture runs. Where a card model's driver share is unmeasured, the plan names it (`sequence_graph_fit`): no fit that holds the step is a bound there. A view counts as strided where the strides torch gives it are: they are computed from its input's, along its whole chain of views (a transpose undone by another is contiguous again), and the arguments of its call as the graph records them (a slice's step, the dimensions a transpose or permute moves); a view whose layout arguments are not numbers is refused by name, and a half operand whose cast already gives a contiguous copy (a stepped slice) is priced one copy, not two; a promoted operand adds no layout copy.
- **`--quantize-weights` refuses by name what its fused GEMMs would compute wrong (`--compiled`)**: an fp16 activation the Hadamard rotation takes past fp16 (`int4_hadamard`), an `addmm` alpha that rounds the bound scales to zero, and a row whose product is past fp16 where its bias would have brought it back are refused by name; `alpha=0` gives the scaled bias without reading the activation (a non-finite row included), and the bias is scaled and added in float32 at least before the result returns to the activation's dtype. An out-of-memory re-plan subtracts the KV cache another component has actually allocated on the failing card (a served autoregressive session's included, and one whose weights are unloaded), not the cache its plan priced; the token-axis slices keep the demand observed for every component they do not cut, but not for a component a guidance split adopted before them runs one branch per pass. A vendor tile run in its vendor's chunks is floored once, over the whole tile, at the demand observed under it. A legacy dimension no symbol of the request binds is refused by name instead of read as 1.
- **A served image model no longer runs out of device memory in its decoder on the Triton branch for a plan priced as if its encoder were released**: a daemon serves a resident plan warm and releases no component between a request's stages, so Prism now prices such a plan with every component's weights resident beside the one that runs, the room its tiling rung already read; a model whose decoder overflows that room is served with its components loaded one stage at a time. When a component still runs out of device memory, the Triton daemon's re-plan is priced as its load was (the PyTorch branch's re-plan keeps its own lifecycle pricing), and the request it ran out of memory at is priced with what the component was seen to need there (the bytes live on the card and the failed request, less the weights the other components hold on that card; a vendor's declared tiles never lower it, and the arena factor scales only the estimate), so Prism never gives again the estimate the card refused.
- **A streamed piece held in host RAM no longer keeps its weight files mapped (`--compiled`)**: a held piece now holds its own bytes in one block and keeps no weight file mapped. Before, a held piece outside the page-locked share kept a copy-on-write mapping of every whole weight file it was read from, which Windows charges to the commit limit whole: 4.5-6.5 GB of commit per ~1.2 GB piece on a 30B MoE run on a 12 GB card, ending in 0xC0000005.
- **`neurobrix plan` names the strategy `neurobrix run` takes on a busy machine**: when other applications hold memory (a virtual machine, a browser), a run re-plans on the memory free now, while `neurobrix plan` answered the plan of the machine's stated memory, so it could say `single_gpu` for a run that took `layer_streaming`. A plan for this machine (no `--hardware`) now re-plans the same way, and the `neurobrix.plan/1` record gains a `busy_replan` key: the fast plan, the memory free now, what other applications hold and the sentence the run says, or `null` when the machine was not busy. A plan for another profile (`--hardware`) and the daemon's `/v1/plan` route still plan on the stated memory, so their `busy_replan` is always `null`.
- **The slow-plan consent of a streamed plan says what the plan does, with its estimate**: a layer-streaming plan was always described as "weights streamed from disk" with "no estimate" and the very-long-time warning. The description now comes from the plan: whether its weights stay on the accelerator or are streamed from system RAM or from disk, and how many stretches run in slices of a token axis. A one-shot `neurobrix run` and `neurobrix plan` (and the daemon's `/v1/plan` route, which shares the plan record) now keep the estimate the plan priced for the request even when the request has no token or step count (an upscale says `estimated: ~3s`); this replaces the rule that an estimate is given only with the rate of the request's work, which still holds for a serving daemon's own plan, priced for its whole session. Both engines, PyTorch and Triton.
- **A speech-token TTS run (chatterbox) writes its audio once, where `--output` asks, and no file into the working directory**: both branches also saved a peak-normalised copy of every waveform as `output_chatterbox.wav` in the directory the run started from, overwriting any file of that name.
- **`GET /v1/models` lists a model that has no decode session, and `/v1/images/generations` takes the OpenAI client's `output_format` and `quality`**: an image model whose text encoder carries a chat template (Sana with Gemma-2) crashed the model list because its plan has no KV cache; its `context_length` is now `null`. The image route accepts `output_format` `png` and `quality` `auto` or `standard` (or none) and refuses any other value by name.
- **The last two fused residual RMS norm keys of a 1.1B Llama-class first request are certified on a V100 (width 2048: 80 and 128 rows in fp32 with an fp16 weight; proved on a V100 16 GB)**: the library's reference for this kernel now judges a half-rounded normalised row against a band at rounding midpoints (the library pin moves to the commit that carries it), so both keys certify under the unchanged 1e-4 tolerance (deviation 0 on 14 of 14 configurations each). TinyLlama-1.1B and granite-3.1-1b-a400m then run with `--triton` and with `--triton --speculative ngram` with no setting swept at run time (0 sweeps, two runs each).
- **A compiled prefill's last chunk pads to a page multiple, not to the plan's whole chunk**: a short prompt or the tail after a reused prefix no longer runs a 32 768-row forward (about 54 s on a V100 for a 13-row tail; first token in 0.7 to 3 s on Qwen2.5-Coder-7B); the chunks before it keep the plan's size. The tail now runs at another row count, and an fp16 matmul sums in an order that depends on it: a reply can differ in the last place from the one the plan's chunk gave, a near-tie token flipping to an equivalent word (one request of ten did, in a ten-request session test; the other nine and a second ten-request session were byte-identical).
- **More V100 tail buckets are certified (proved on a V100 16 GB)**: six baddbmm fp32 keys (query rows 40 and 48 against 2048 keys, both products, and 48 rows against 2176 keys), matmul fp32 (40/48/64 rows), softmax forward fp32 (608/640/672 rows) and the fused residual RMS norm at fp16 (8/40/48/64/2048/2176 rows) are served from the certified directory instead of being swept at run time.
- **The fused residual RMS norm with an fp32 output and an fp16 weight is certified on a V100 (rows 8, 40, 48, 64; proved on a V100 16 GB)**: those keys are served from the certified directory instead of being swept at run time. The 2048 and 2176 row keys are not certified yet.
- **More fused residual RMS norm keys are certified on a V100 (width 2048: 8, 24, 80 and 128 rows in fp16, 8 and 24 rows in fp32; width 1024: 112 rows in both; proved on a V100 16 GB)**: a first request of a 1.1B Llama-class chat model no longer sweeps those at run time. The fp32 keys at width 2048 and 80 or 128 rows stay uncertified: every config deviates from the fp64 reference by about twice the fp32 tolerance, which is not widened, so they are still swept at run time.
- **`--chunked-prefill-tokens` also bounds the tail of a request whose prefix is reused and a short first turn (compiled)**: the tail (or the short prompt) was prefilled in the plan's whole window (a 13-row tail after a 1 861-position reuse ran a 32 768-row forward, 54 s of time to first token on a V100), slower than the same prompt with no reuse (3.3 s); it now takes the requested chunk.
- **`neurobrix calibrate` always measures in its own process**: the reference run is now forced in-process, so it can no longer be handed to a serving daemon (auto-started when none ran), which spent a full reference run and measured nothing.
- **`neurobrix calibrate --time-arms` times its runs in its own process**: the timed conservative and calibrated runs are no longer handed to a serving daemon, which printed no timing line and left the arms untimed.
- **Windows: the streamed-segment log line says the host commit**: with `-vv`, each `segment N computed` line now ends with the machine's commit charge against its limit and this process's private bytes (Windows only), so a run that stops with `os error 1455` (commit refused, whatever RAM is free) shows what it had committed beside what the plan held.
- **Windows `--triton` runs no longer fail with `WinError 10038`**: the `nbxtensor` dependency moves to a revision whose element-wise proof worker waits for its replies without `select` on a pipe (Windows allows `select` on sockets only).
- **Runtime messages of the `nbxtensor` library print ASCII punctuation**: the dependency moves to a revision whose autotune, oracle, launcher and allocator messages no longer contain the U+2014 character, so the Triton logs print a hyphen.

## [0.8.1] - 2026-12-12
### Fixed
- **Dense-component memory plan check**: fixed a crash in both execution branches when a non-streamed dense component without mixture-of-experts layers overflows the card during lazy sequential planning; such components now decline that plan cleanly.

## [0.8.0] - 2026-12-11
### Added
- **Mixture-of-experts head residency and Volta batched-matmul certificates**: a mixture-of-experts model whose language model and output head fit the card one at a time but not together now keeps the head on the card and serves its experts from the expert store, instead of streaming the head; Volta cards start without tuning for three more batched-matmul shapes on both card sizes.
- **A streamed model's plan holds pieces in host RAM when the free memory allows**: when a language model is too large for the card and its pieces are re-read every token, the plan now chooses the streamed pieces the free RAM can hold (the largest first, within the free memory rounded down to its memory rung, less what the plan already needs on the host) and the disk serves only the rest. The plan's host memory line counts them (`held N MB`), `--explain-plan` says how many pieces are held and how much is still read from the disk per run, and the serving residency reads `host_partial` instead of `disk_stream`. Each held piece is read from the disk once, at its first run, and every later run uploads it from RAM with the same bytes (the pieces meant page-locked are held page-locked, within one page-locked memory limit for the whole process; when the system refuses to page-lock them, or the device has no page-locking, they stay in ordinary memory, the run goes on and the log says so once). `neurobrix serve` keeps the held pieces in RAM between requests, whether or not it keeps the card's share of the model loaded, and gives the RAM back when the model is unloaded, when the server stops, or when the plan changes after an out-of-memory; a single run gives it back when the model is released. Both engines, PyTorch and Triton, hold and page-lock them the same way.
- **A streamed model decodes its pieces' constants once and counts them in its host memory**: when a model is too large for the card and its pieces are loaded again at every token, each piece's built-in constants (a rotary table, for instance) are now decoded at its first load and kept in host RAM until the model is released, instead of being decoded again at every load; a piece run in slices keeps one copy whatever its number of passes. The plan counts these bytes once, in the same host memory figure as the pieces it holds in RAM: a plan whose host memory fits only without them is not chosen, and the pieces held in RAM are chosen within what they leave. `neurobrix serve` gives them back with the held pieces, when the model is unloaded, when the server stops or when the plan changes after an out-of-memory. Both engines, PyTorch and Triton.
- **Pre-download placement planning (`neurobrix plan <target> --json` and `/v1/plan`)**: inspect memory requirements, card capacity, placement strategy, and slow-plan consent from a local `.nbx` container, a compact `plan-inputs` payload, or the registry before downloading or loading model weights.
- **`/v1/models` `chat_template_kwargs` discovery (`core/module/tokenizer/chat_template.py`, `serving/openai_api/routes.py`)**: each model record returned by `GET /v1/models` and `GET /v1/models/{id}` now includes a sorted `chat_template_kwargs` list of extra variables referenced by the model's embedded chat template (e.g. `["enable_thinking"]`, or `[]` when absent or declaring no extra keys), so clients can discover supported template toggles without probing.
- **Slow-plan consent gate (`{pytorch,triton}/prism/slow_plan.py`, `core/slow_consent.py`, `cli/slow_consent.py`, `serving/`)**: Prism now flags last-resort slow plans (CPU offload, layer streaming, full CPU execution, or estimated duration >= 1 hour) with honest hardware-measured duration/rate estimates (`"unknown"` when hardware facts are absent). Added `--accept-slow` to `neurobrix run`, `neurobrix chat`, and `neurobrix serve` with named exit code `EXIT_SLOW_PLAN_CONSENT_REQUIRED = 75`, plus the HTTP `409 Conflict` (`slow_plan_consent_required`) contract on inference routes with `X-NeuroBrix-Accept-Slow` header and `"accept_slow": true` body consent retry while keeping `/v1/models` and `/health` exempt.

### Changed
- **Release dependency floors**: requires `nbxtensor>=0.2.0` and `nbxgrammar>=0.1.2`.
- **Triton Prism planning fixes**: remove the 20,000 MB component-placement floor, use max rather than sum for persistent lifecycle activation memory, price KV cache and component work at each decoder component's runtime dtype, evaluate `link_seconds` in flow execution order, and record an explicit decline reason when component placement uses fewer than two devices.
- **The Triton placement strategies use public tensor properties and release per-device caches properly**: `unload_sharded_weights` releases the device cache for every device in the sharded loop, `CPUExecutionStrategy` reuses `execute_whole_component`, `LayerStreamingStrategy` inherits from `TritonStrategy` and reads public `.nbytes()`, and `Zero3Strategy` and `TritonStrategy` read public `.device.kind`, `.nbytes()`, and `self.exec_device` for non-CUDA backends.
- **PyTorch Prism planning uses per-component dtypes and flow link order**: KV cache sizing (`_compute_kv_cache_plan`) and component compute/decode time estimates (`plan_seconds`) now use each component's resolved runtime dtype (`component_dtypes`) rather than the global plan dtype, and `link_seconds` evaluates cross-device transfers in flow execution order.
- **Per-solve Triton Prism solver caches**: add plan-identical per-solve caches for `_compute_memory`, device sharing, `_force_fp32_components`, `dag_last_uses`, `runtime_widths` dtype lookups, and single-pass `ActivationProfiler` overflow profiling, keeping all `nvidia-smi` queries in `autodetect.py`.
- **Triton `tts_llm`, `encoder_decoder`, eager transient unload, and `RectifiedFlowScheduler` factory mapping**: `tts_llm` narrows the final hidden token on device before `speech_head` projection and avoids per-step `np.concatenate` when KV caching is active; `encoder_decoder` adds an on-device `nbxtensor.argmax` greedy fast-path, drops dead `.detach()` duck-typing, and avoids redundant `np.array(..., copy=True)` before `apply_whisper_logit_rules`; `TritonAudioEngine` and `TritonIterativeProcessHandler` unload `plan.transient_components` under eager Prism plans; and `TritonSchedulerFactory` maps `RectifiedFlowScheduler` and `rectified_flow` to `TritonFlowEulerScheduler`.
- **Triton spatial tiling passes non-spatial conditioning and rejects matching secondary spatial tensors**: `triton/core/runtime/executor.py` passes full component inputs through `_execute_component_inputs` during spatial tiling while refusing any secondary tensor whose trailing spatial dimensions match the tiled input.
- **PyTorch spatial tiling forwards all component inputs**: with `--compiled` or `--sequential`, spatially tiled components receive all declared conditioning and auxiliary inputs per tile and route through managed placement strategies instead of passing only the first input directly to `executor.run`.
- **`neurobrix setup --branch triton` plans with the Triton engine first**: on a machine where no GPU is visible, a setup plan asked for the Triton branch by name no longer loads the PyTorch engine's planner before handing over; the branch named on the command line answers first, and only `auto` follows the branch the process runs
- **The engine installs the tensor library's current main, and checks that it calls only the library's public, documented names**: the engine's pinned `nbxtensor` moves to the library commit that carries every name it reads, and a new test fails when the engine reads a library name (an import, or an attribute read on an imported name such as `Tensor.cat`) that is private, missing, absent from the library's public list, or undocumented; a diagnostic zero constant of a `--triton --sequential` run uses the library's `zeros`, which replaced `Tensor.zeros`; the test reads the repository's tools too, and ten measurement tools nothing ran any more (on retired library internals) are removed
- **The engine's tests read the tensor library's public names**: tests that named the library's retired types and errors (`NBXTensor`, `NBXDtype`, `NBXEvent`, `NBXStream`, `DeviceOOMError`, `DeviceQueryError`) now use the public ones (`Tensor`, `DType`, `Event`, `Stream`, `OutOfDeviceMemory`, `DeviceQueryFailed`); no behaviour changes
- **The engine's tests read the tensor library's public names**: tests that named the library's retired types and errors (`NBXTensor`, `NBXDtype`, `NBXEvent`, `NBXStream`, `DeviceOOMError`, `DeviceQueryError`) now use the public ones (`Tensor`, `DType`, `Event`, `Stream`, `OutOfDeviceMemory`, `DeviceQueryFailed`), including the tests that also reach a library internal elsewhere; no behaviour changes
- **The engine package no longer carries the torch copy-back bridge**: copying a Triton tensor back into torch, and naming its dtype and device for torch, served only tests and diagnostic tools and now lives in `tools/nbx_torch_bridge.py`; the engine keeps only its torch-to-Triton entry, which never loads torch
- **A SNAC audio-token model decodes only with the codec built into its container**: with `--compiled` or `--sequential`, a text-to-speech container that declares SNAC audio tokens but carries no built-in codec is now refused by name with its remedy, as the Triton engine already does, instead of downloading and running the separate `snac` package; `snac` leaves the `adapter` extra
- **The shared engine code no longer calls torch directly**: the run's device peak, out-of-memory test and seed, the synthesized model inputs, the text encoder's joins, the temporal stream's buffers and parked states, the precision calibration's measurements, and the allocated, seeded and converted run variables of a `--compiled` or `--sequential` run are now made by the PyTorch engine's own code, with the same results; a `--triton` run is unchanged.
- **The graph executor's PyTorch path lives in the PyTorch engine**: with `--compiled` or `--sequential`, the op-by-op dispatch, the fused MoE step, the constants and computed positional tables, the tensor resolver, the input placement, the per-run peak and the device helpers (synchronize, cache release, seeding, memory figures, sampling) run from the PyTorch engine's own code, with the same results; the shared executor and device helpers no longer call torch, and a Triton mode handed to the PyTorch path is refused by name.
- **`neurobrix setup` plans the Triton engine in one place**: the PyTorch engine's setup planner hands a Triton plan to the Triton engine's planner instead of keeping its own copy, so the Apple GPU wheel check runs only on the Triton side
- **The PyTorch engine keeps its own dtype map**: the map from a dtype name to a torch dtype and the graph dtype parse with its half-precision remap now live in the PyTorch engine alone; the common dtype rules carry names only and never load torch
- **The PyTorch engine tiles large images with its own torch code**: with `--compiled` or `--sequential`, the tiled decode and upscale of a large image or video, the fused upsample and convolution, the banded convolutions and norms and the band-streamed residual blocks run on the engine's own torch implementation, with the same results; the engine no longer needs the Triton kernel library for them, and a Triton mode handed to it is refused by name.
- **The PyTorch engine's own code holds no Triton paths**: its copies of the vendor tiling, the text and audio output steps, the list-batched denoiser step and the tiled convolutions now work on torch tensors only, and the Triton-only measurements its hardware detection carried (the Triton runtime base, the growth reading, the census explainer) are left to the Triton engine.
- Stored kernel settings and the certification tools name each kernel by the name it declares in the library; served settings are unchanged.
- **The PyTorch engine draws a seeded run's noise from torch's own CPU generator**: with `--compiled` or `--sequential`, a seeded run's initial noise, the random operations inside the model and the scheduler's noise now come, in order, from one CPU `torch.Generator` seeded with the run's seed, as the reference pipelines draw them. The initial noise is the reference draw for that seed byte for byte; the Triton engine's own draw stays within 4 units in the last place of it.
- **The Triton engine never loads torch to build a scheduler**: the Triton engine's executor builds every scheduler with its own torch-free scheduler, and it refuses a PyTorch mode (`--compiled`, `--sequential`) by name instead of running it on the Triton engine's code; an unused copy of the image-generation leg, an unused re-export that reached the PyTorch engine and the executor's unused imports are removed from the Triton engine. A `--triton` run computes the same outputs.
- **`neurobrix doctor` on Windows reports the missing C++ runtime even when it cannot read torch's library folder**: when torch failed to load and the search of its `torch/lib` folder itself failed (a folder it may not read), `doctor` stopped with that error; it now checks System32 alone and names the Microsoft C++ runtime DLLs missing there.
- **The engine's shared code reaches each engine's own modules in one form**: the shared modules ask for an engine's module by its place in that engine's branch instead of by its full import path, and code only the PyTorch engine runs moved out of the shared modules into the PyTorch branch: the causal-mask check, the gated-delta-rule recurrence, the diffusion-scheduler and autoregressive-generator factories, the choice-score routing of mixture-of-experts layers with the reading of its bias slot, and the search for torch's library folder that `neurobrix setup` and `neurobrix doctor` run on Windows (on an install without the PyTorch engine, `neurobrix doctor` still checks Windows' own folder for the VC++ runtime); the shared tokenizers answer token ids and arrays only, and the PyTorch engine builds its own tensors from them (an audio model's prompt keeps the same unpadded ids); the Triton engine's copies of the scheduler and sampler modules drop the config constructors and the rectified-flow scheduler that nothing in that engine reached; nothing changes for a run or for its outputs.
- **`neurobrix upscale` runs the engine its flag asks for, whatever the machine's default engine**: `--triton` on a machine whose default is the PyTorch engine (no GPU in sight, Windows) ran part of the PyTorch engine's upscale, and `--compiled` or `--sequential` on a GPU machine part of the Triton engine's; the engine is now chosen first and only that engine's upscale runs. On the PyTorch engine, an embedding model's vectors are now pooled with PyTorch itself, without nbxtensor (the same vectors, within float32 rounding).
- The engine's PyTorch branch describes itself in its own comments; nothing changes for a run.
- The engine's PyTorch and Triton branches each keep their own files and their own copy of the shared code they use, leaving out what they never run; nothing changes for a run.
- `neurobrix run` loads nothing of either engine before the engine is chosen, then only the chosen engine's code: several engine flags are refused with the same message as before without loading either engine, and a census run (`NBX_CENSUS=1`) is set up when the Triton engine starts, recording the same keys as before.
- The PyTorch engine's dtype engine (`DtypeEngine`), compiled sequence, compiled operations, sequential dispatcher and attention helpers moved into the PyTorch branch: import them from `neurobrix.pytorch.core.dtype.engine` and `neurobrix.pytorch.core.runtime.graph.*` instead of `neurobrix.core...`; nothing changes for a run.
- **A pinned-noise run (`NBX_FORCE_RAND_SEED`) on the PyTorch engine draws from the engine's own pin**: under `--compiled` or `--sequential`, the pinned draws of the graph's random operations and the Euler ancestral scheduler's pinned noise come from the PyTorch engine's own copy of the pin instead of nbxtensor's, with the same values as before and as the Triton engine's for the same seed.
- **The GPU's own facts are read from the machine at the first launch, not copied into a hardware file**: the KV-cache page size, the shared memory per block, whether the GPU shares the host's memory, its compute units, its memory and its allocation granularity are read once, written into the generated hardware profile with the call that gave each one, and printed once. The Triton engine asks the driver through nbxtensor; the PyTorch engine asks PyTorch itself (`torch.cuda.get_device_properties`, `torch.xpu.get_device_properties`, `torch.mps.recommended_max_memory`, also for the memory an Apple GPU may hold) and never goes through nbxtensor for them. PyTorch has no query for the KV-cache page size or the allocation granularity: there the PyTorch engine uses the page size the vendor documents (128 bytes on NVIDIA and AMD, 64 on Intel), stated once in `config/vendors/policies.yml`, unless the hardware file states its own; AMD GPUs therefore get a KV-cache page size on the PyTorch engine too. On Apple silicon the PyTorch engine reads the KV-cache page size at the first launch: it is Apple silicon's memory page size. On AMD the Triton engine reads the page size from the GPU's cache line; when only that read fails (a system without the HSA runtime), the hardware profile records that one value as not read, with the reason, the documented 128 bytes is used, and the other values are still read. The Triton engine now resolves each value through nbxtensor's own rule, in one place, and the policies are written in its form (per backend: `cuda`, `hip`, `xpu`, `metal`). A value a hardware file states for a GPU it was measured on still wins; when the driver reads something else, a warning names both and the hardware file that states it, on both engines. Values that had been written from documentation for GPUs never measured are removed, so the driver's answer is used there. The engine's policies (how much freed memory the Triton engine may hold before releasing it, as a share of the GPU's memory; how a released cache page is reused; the convolution workspace under cuDNN) are now stated once in `config/vendors/policies.yml` instead of being copied into every hardware file, and the values copied from the V100 into the Ampere, Hopper, AMD and Intel files are gone. The first `--compiled` run on a GPU whose hardware file does not state what its operations hold beyond their tensors (the working memory of normalisations, softmax and 3-D convolutions; on Apple silicon, the memory the Metal backend keeps for itself) measures it once on a small fixed set of operations, writes it into the generated hardware profile and prints it; a measurement that fails is reported by name and nothing is written in its place. A hardware profile written by an earlier version is completed once, on the next run. When nbxtensor cannot read the driver (Triton engine), or PyTorch sees no GPU (PyTorch engine), the profile says so once for that version of the engine and of nbxtensor or PyTorch, and the next launches do not try again; an error of nbxtensor that is not its named refusal is no longer hidden. The memory kept free before the Triton engine releases freed memory early is a tenth of the GPU's memory unless the GPU's own hardware file states what was measured on it (the V100's 6 GiB), as vLLM's default of 0.9 GPU memory utilization does. Three settings that nothing read are removed from the hardware files. A tool that loads a hardware profile without choosing an engine reads the hardware files with the values of the engine that loaded the profile, and loads nothing of the other engine. The time the compiled memory figures were measured is written in UTC (ISO 8601), never in the local time-zone name. Each engine keeps its own reading of the GPU in the generated hardware profile, so a launch on one engine no longer stands in for the other engine's reading. The first `--compiled` run measures what its operations hold in a process that loads PyTorch alone, with nothing of the engine or of nbxtensor; on a machine with GPUs of two models it measures each model on its own first GPU, and one model's figures are never used for the other. When the memory an Apple GPU may hold cannot be read, the hardware detection stops with a message naming the reading that failed and what to install, instead of recording the host's whole memory as the GPU's. An error of nbxtensor in the process that reads the GPU (Triton engine) now stops the launch with that error, instead of being reported as facts not read. Requires the matching nbxtensor change.
- **`--certified-only` proves an untested element-wise kernel variant at its first launch instead of refusing it**: a run that serves only certified kernel settings now checks, once and on synthetic data, an element-wise variant no shipped proof covers and keeps the result, as an ordinary first launch does; it still never tunes. The first `--certified-only` run of such a variant on a machine includes that short check, so warm up once before timing it (docs/BENCHMARKS.md). The memory measure taken while planning stops with the library's message when that check fails, instead of treating it as a setting the certified directory lacks.
- **Mixture-of-experts models whose experts exceed host RAM no longer fall back to streaming every layer**: when the dense part and the card's expert cache fit on the accelerator, the engine pins the most frequently used experts (or the first layers when routing statistics are not recorded) up to the host RAM budget, reads the remaining experts directly from the container files, and fills the card's expert cache from the memory free on the card in that same order.
- **A mixture-of-experts model whose experts do not all fit on the card no longer uploads an expert's weights for each new token on the PyTorch engine**: at decode, an expert that is not on the card is computed on the host from its weights, so only the token's activations cross to the host and back, and a long prompt still uploads the expert to the card as before. The token count that separates the two is one setting, `experts.host_compute_max_tokens` in `config/system.yml`.
- **The PyTorch engine reads every dtype rule with its own reader**: a dtype's width, how two dtypes promote and the precision a contraction's accumulator takes are now computed with PyTorch itself, the operations that compute in float32 are read from the engine's own table, and the precision of an attention's operands from the hardware profile, in planning and at run time, so a `--compiled` or `--sequential` run no longer loads the Triton engine's tensor library for them; both engines give every dtype the same width and promote every pair of dtypes a model computes in alike.
- **The PyTorch engine's planning reads the host's memory, the storage read rate, the display devices and the weights' value range with the engine's own readers**: these plain system reads no longer go through nbxtensor; what a card is shown in its own process is still decided by nbxtensor's backend, as on the Triton engine. The stored and held widths of a model's weights are read with the PyTorch engine's own reader too, taken from torch itself, with the same dtype names and byte widths as the Triton engine's.
- **The PyTorch engine sizes its tiles, attention chunks and KV cache pages with its own rules**: a `--compiled` or `--sequential` run no longer goes through nbxtensor for the bands of a tiled convolution, the overlap of a tiled image, the chunks of an attention cut to fit the card or the page size and page bookkeeping of its KV cache; its planner and its run read one table of the engine's own, with the same values, so the plans and outputs are the same as before.
- **A mixture-of-experts prompt sorts its routing in linear time on the Triton engine**: grouping a long prompt's tokens by expert cost time in the square of its length (a 32k-token prompt of a 128-expert model spent about 0.4 s per layer on an M4 Pro); it is now a stable counting sort with the same result to the byte (2.5 ms there). The certified settings of the two kernels it replaces are retired; until the new kernels have theirs, a `--triton` run tunes them on first use. Requires the matching nbxtensor change.
- **`neurobrix import` keeps one copy of each model**: the downloaded `.nbx` archive stayed in the store after the install, doubling the disk a model takes. Once the archive is verified against the hub's sha256 and the model is installed, the downloaded archive is now removed, with one line saying so (and `archive_kept` / `archive_removed` on the `--json` `done` event). Keep it with `neurobrix import --keep`, or for every import with the new `neurobrix config set keep_archive true` (`neurobrix config get keep_archive` reads it; `--json` answers `{"key", "value", "default"}`); `--no-keep` removes it whatever the setting says. A failed extraction keeps the archive for the next try, a kept archive is still reused when it is the hub's, and a container you give with `--container` is never deleted. A `keep_archive` value written by hand that is not true or false keeps the archive and says so; it never fails the import.
- **The PyTorch engine reads a GPU's memory and its own context on the GPU through torch**: planning under `--compiled` or `--sequential` no longer goes through nbxtensor to read a card's free and total memory, and a hardware profile generated on that engine now records the memory torch itself holds on the card, so a newly generated profile can budget each card a little below the earlier figure; hardware profiles already written and the profiles shipped with NeuroBrix are read as before.
- **The PyTorch engine measures a new machine with torch and keeps its facts under its torch release**: at the first launch of `--compiled` or `--sequential` on a machine its hardware profile does not describe, the device copies, the matrix multiply and the host's matrix multiply and copy are now timed with torch, as the engine itself runs them, and the Triton engine's memory-pool chunk, which a PyTorch run never reads, is no longer timed, so that first launch ends sooner. Each engine's measured facts in the machine's generated profile are now its own: its context on each GPU (`runtime_context_mb`), its device copies and matrix multiply (`memory_gbps`, `h2d_gbps`, `d2h_gbps`, `h2d_pageable_gbps`, `matmul_tflops`) and its host matrix multiply and copy (`host_matmul_gflops`, `host_memory_gbps`) are kept per engine (`{compiled: ..., triton: ...}`, as `gemv_gbps` already was), and its reload rates carry that engine's own runtime release, so a launch on one engine never plans with, replaces or discards the other engine's figures. A generated profile written by an earlier version measures these figures again once, at each engine's next launch; the profiles and vendor files shipped with NeuroBrix state each figure for both engines with the same values, so their plans do not change, and a hardware profile you wrote yourself must state them the same way (a single figure is refused by name). `tools/profile_facts.py` measures each engine through that engine's own measures, the ones its first launch uses, and prints both.
- **A PyTorch run reads its card's memory and synchronises it through torch alone**: the shared device helpers, the runtime-growth record and the `run`, `doctor` and `upscale` commands no longer load nbxtensor on the PyTorch engine (`--compiled`, `--sequential`); they load it only for a Triton run. The storage read-rate helper keeps only the readings the engine takes.
- **A PyTorch run reads its hardware's description files without nbxtensor**: under `--compiled` or `--sequential`, the device description files are now read without the part nbxtensor keeps for its own kernels, and importing the PyTorch engine's planner no longer loads nbxtensor; the few settings the PyTorch engine took from that part (whether float64 kernels exist, how attention inputs of mixed precision are aligned, the row block of a cut attention on Apple GPUs) are now stated once in the engine's own policies, with the same values, so plans do not change. An Apple chip's own description file is found from the chip's name as before, and a Triton run or a tool that runs neither engine still reads the whole files.
- **A PyTorch run that streams a model in pieces no longer loads nbxtensor to share a weight between pieces**: under `--compiled` or `--sequential`, a piece that takes a weight its base already holds finds it by the weight's own name alone; only the Triton engine, which runs encoded (quantized) builds, also looks for the tensor an encoded weight was assembled into.
- **The PyTorch engine's planner no longer carries the Triton allocator's parked-memory pricing**: the PyTorch engine (`--compiled`, `--sequential`) never applied it, so its plans are unchanged; the Triton engine's plans price it as before.
- **A PyTorch first launch on an NVIDIA GPU whose NVML cannot start stops with NVML's own error**: under `--compiled` or `--sequential`, reading the memory the engine holds on a card no longer takes an NVML that fails to start for a card without a figure; the launch now names the failure and its status.
- **The shipped V100 and Apple M4 Pro descriptions no longer state a PyTorch-engine runtime footprint**: that figure was measured under an nbxtensor release, which the PyTorch engine never matches, so it was never read; a first `--compiled` or `--sequential` launch measures the engine's own footprint under its torch release, as before. Plans are unchanged.
- **Reading a device's description without an engine chosen is refused by name**: a program that reads a hardware description file through `neurobrix.core.config.loader` before choosing the PyTorch or the Triton engine now stops with "NO BRANCH CHOSEN" instead of reading it as the Triton engine does; `neurobrix autotune` chooses the Triton engine itself, and the `neurobrix` commands that run a model choose theirs as before. `neurobrix info`, which chooses no engine, still lists an Intel GPU with its precision: each engine's device detection reads the description on its own side.
- **A first PyTorch launch on a machine with several GPUs, or on an Intel GPU, reads each GPU without nbxtensor**: the short process that reads one GPU's memory and context for the hardware profile is now shown that GPU alone through the variable PyTorch's own runtime reads (`CUDA_VISIBLE_DEVICES`, ROCm's `ROCR_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES`, Intel's `ZE_AFFINITY_MASK`), by the same rule as before, instead of asking nbxtensor for it; a PyTorch build for none of these runtimes is refused by name.
- **The PyTorch engine detects an Intel GPU through torch, without the Level Zero loader**: under `--compiled` or `--sequential`, an Intel GPU is now read with `torch.xpu` (its name, its memory, whether it is integrated) and named by the engine's own table of PCI ids, so a PyTorch build without Intel GPU support plans on the CPU and says so; a GPU the Triton engine refused at run time is no longer left out of PyTorch plans, and the Triton engine reads the GPU's largest single allocation from Level Zero itself when the hardware profile lacks it.

### Removed
- **Pre-download plan inputs keep their fixed limits only**: the plan-input readers (`fetch_hub_plan_inputs`, `fetch_plan_inputs_url`, `fetch_remote_nbx_plan_inputs`, `extract_plan_inputs`, `extract_plan_inputs_from_zip`, `summarize_weights_index`) no longer take a timeout, size-limit, graph or per-tensor switch that no command used; they always apply the published limits (`MAX_HUB_JSON_BYTES`, `MAX_CENTRAL_DIR_BYTES`, `MAX_METADATA_MEMBER_BYTES`, `MAX_GRAPH_MEMBER_BYTES`, a 15 s wait) and always keep the graph and the per-tensor index.
- **The engine switch after a refused Triton plan starts again with the command's own arguments only**: its internal helper no longer takes a list of arguments to start again with; it always uses the arguments of the running command, as every command already did.
- **`NBXContainer.get_graph()`, its deprecated alias `get_topology()`, and `WeightLoader.get_graph()`**: nothing in the engine called them, and the container's two always answered `None` (the graph they named was never loaded into it). A component's graph is read from `NBXContainer.get_neural_components()` (`component.graph`).
- **`neurobrix.core.config` no longer exports `get_block_sizes`, `get_bmm_config` and `get_sdpa_block_size`**: nothing read them, and they answered a tile size of their own (64/64/32/4) for any profile that did not state one.

### Fixed
- **Hybrid recurrent models pass constant padding and keep stateful operations unsplit on both engines**: `TritonHybridRecurrentState` now passes `mode="constant"` and `value` by keyword to `nbxtensor.pad` during causal convolution prefill and decode, both Prism planners mark KV-cached attention and stateful gated-delta-rule / causal-conv operations as unsplitable, and `inputs_embeds` language-model graphs bind their batch dimension to the request batch size.
- Normalize prompts with `lower().strip()` when `complex_human_instruction` is configured and retain leading positions when finalizing CFG negative embeddings without a CHI prefix.
- **A Mac whose Apple GPU limits cannot be read is told the right fix on the PyTorch engine**: the refusal now says to install the Metal binding (`pip install pyobjc-framework-Metal`) instead of pointing at the Triton engine's installer
- **Every Apple chip from M1 to M6 can hold a chat's memory on both engines**: the profiles of the Apple chips other than the M4 Pro did not state the page size unit and the page release rule the chat memory needs, so a chat on them was refused by name; each chip's profile now states them, with the low watermark of the PyTorch engine's memory pool and where each value comes from. The M5 and M6 profiles now name their GPU family (Apple10, Apple11). The M4 Pro is unchanged.
- **A serving daemon stops at once when it is told to stop while still loading its model**: a SIGTERM or Ctrl-C received during the load was set aside until the model had finished loading, and the daemon then went on serving and kept the GPU until it was told to stop again. It now ends during the load, releases the GPU, removes its socket and process files and tells the program that started it that it was stopped while loading.
- **A plan that runs on the cards no longer asks for the slow-plan consent**: the consent (`--accept-slow`, the HTTP `409` `slow_plan_consent_required`) is now asked only when the plan falls to the host, a CPU offload or full CPU execution on a machine with a GPU, whatever the estimate says. Before, any plan estimated at one hour or more asked too, and `neurobrix serve` of a large language model on two idle GPUs (planned `pipeline_parallel`) reached ready and then refused its first chat request with a `409` reading "~7h 48m". That figure was the plan's cost for the server's whole session (the full context and the default token limit), not for a request: an estimate is now given only with the rate of the request's own work (tokens or steps), so a served consent question says "no estimate" instead of hours with a null rate. Both engines, PyTorch and Triton.
- **An incomplete installed model is named before anything runs**: when files the model's own records list are missing (an interrupted download or copy), `run`, `plan` and `serve` stop at once, list the missing files and give the command that installs the model again, instead of failing later on an internal detail.
- **A missing output size names its flag**: an image or video model whose container states no default size, run without one, is now told to pass `--height`, `--width` or `--num-frames`.
- **A streamed plan of a model with fused operations is no longer stopped by a `KeyError`**: with `layer_streaming` (for example TinyLlama on a small memory budget), pricing the constants each streamed piece keeps on the host read the model's unfused graph, which has none of the fused operations the pieces are named by (`custom.swiglu_fused::3`), and the plan stopped. Both engines now price the pieces on the graph they were cut on, which the plan keeps beside them, and a piece whose graph is missing is refused by name.
- **A plan made on a machine with no usable GPU sizes the target profile's card by what a run on it gets**: a plan (`neurobrix plan --hardware <profile>`, for instance) for a hardware profile whose cards state their runtime total and the runtime's own context (`runtime_total_mb`, `runtime_context_mb`) were budgeted against the card's whole memory on a machine where the GPU cannot be read, more than a run on that card gets (16384 MB against 16151 usable less 306 MB of context on a V100 16 GB); the plan now uses the figures the profile states. A profile that states neither is still planned against the card's memory, and the plan says it is unmeasured; a profile that states one without the other stops with the command that measures and writes both. Both engines, PyTorch and Triton.
- **A hardware profile the engine generated before each engine kept its own measured figures is read again outside a run**: `neurobrix autotune certify`, the census tools with `--hardware default-*` and the serving plan stopped on such a profile with `runtime_context_mb: 306 names no engine`, while `neurobrix run` converted it; they now read it, leaving out the old figures that name no engine, and the file stays as it is until the next run measures and rewrites them. A plan that needs the card's runtime context it no longer has stops with the command to run once: `neurobrix run --model <model> --prompt "Hello" --triton --hardware <that profile>` (`--compiled` on the PyTorch engine); that run also measures a card that states its runtime context without its runtime total. A hardware profile shipped with the package or a vendor file with such a figure is still refused as before.
- **`neurobrix plan` on a GPU hardware profile works on a machine that sees no GPU**: on a machine with the CUDA runtime installed but no card visible, planning for a named GPU profile (`--hardware`) on the PyTorch engine (`--compiled`, `--sequential`) stopped with "the process sees 0 device(s)"; it now plans on the profile's declared capacity and marks the figures as not measured, as it already did where no GPU runtime is installed.
- **A model's published planning data holds only what planning reads**: the plan inputs `neurobrix plan` and `/v1/plan` read before a download, and that the hub publishes, now carry only the shapes, data types, symbol bounds and operation records the planner reads, under the planner's own names, and none of a model's constant values: CogVideoX-2b's fall from 380 MB to 14 MB, TinyLlama-1.1B-Chat's from 2.8 MB to 2.3 MB. A video model whose decoder runs chunk by chunk (CogVideoX-2b) is now planned from them exactly as from its container. Their format is `neurobrix.plan-inputs/2`; the plan inputs published before still load.
- **`neurobrix plan` offers the switch to the PyTorch engine that `neurobrix run` offers**: when no plan of the Triton engine fits the card while the PyTorch engine can run the model on the CPU, `neurobrix plan` stopped with an error. On the default engine it now asks the slow-plan consent for that CPU plan, as `run` does, and given it (`--accept-slow`, now accepted by `plan`, or a yes at the prompt) plans again under `--compiled`. With `--json` and on `/v1/plan` nothing is asked: the record reports the offer under `engine_switch` (the engine, its flag, the plan's strategy and estimate) with `needs_consent` set. With `--triton` given, the refusal stands as before.
- **`neurobrix run --explain-plan` plans a language model without `--prompt`**: it stopped with "ZERO FALLBACK: family 'llm' requires --prompt or --turns". Without a prompt it now plans the model at its own context window, the `max_position_embeddings` of its config (or `--max-context` when it is smaller), as `neurobrix serve` plans a session, and its first line says which context it planned for; `--json` names it under `context`, and the model's topology is read as UTF-8 whatever the system's locale. With `--prompt` the plan is still made for that prompt.
- **`neurobrix stop` no longer says the server stopped while part of its process still runs**: the server's main thread can end seconds before the rest of its process, which is still releasing the memory of a large model (a model held in tens of GB of host memory, for instance); `neurobrix stop` took that first moment for the end of the server. It now waits until the server's whole process has exited, then says it stopped.
- **Shared CLI logging, package startup, and the isolated PyTorch/compiled modules no longer import `nbxtensor` or `triton`**: `neurobrix.cli.terminal`, package startup (`_nbxtensor_host.install` moved to Triton entry), `compiled_sequence`, `neurobrix.pytorch.device`, `neurobrix.pytorch.mapped_pages`, `neurobrix.pytorch.seeded_draw`, `kv_host_tier`, `kv_session`, `serving/{session,server,engine}`, and `core/flow/*` stay isolated from `nbxtensor` and `triton` on the PyTorch/compiled path.
- **Running models with the default compiled engine on Windows (including diffusion models such as Sana) no longer attempts to import `triton`**: graph shape promotion, symbol resolution, and shared dtype handling now live in shared engine code so the compiled engine and its planner never reach into the `triton` package.
- **The PyTorch engine's op-by-op mode runs models that ask for 64-bit floats on a GPU without them**: an op built to produce 64-bit floats is now narrowed in op-by-op mode by the same rule as the compiled mode, where it already ran; op-by-op mode stopped on it before.
- **Windows non-English locales and UTF-8 hardware profiles (#131)**: every text file open, `read_text`, and `write_text` in `neurobrix` now passes `encoding="utf-8"` explicitly (including `tokenizer_config.json` and generated hardware profiles), CLI `stdout`/`stderr` streams are reconfigured once to UTF-8 with `errors="replace"` at CLI entry, generated hardware profile timestamps now use ISO-8601 UTC (`...Z`) without localized time-zone names, and any existing non-UTF-8 generated `default-*.yml` profile logs one notice line and is cleanly re-measured.
- **A slow device's measured matrix-multiply rate is no longer recorded as zero**: the first launch rounded the measured rate to a tenth of a TFLOP/s, so a device slower than 0.05 TFLOP/s (a loaded CPU, a small integrated GPU) was written as 0 in its hardware profile, a rate the time estimate cannot use. The measured rate is now kept whole, on both engines.
- **Pre-download placement planning (`neurobrix plan` and `/v1/plan`) handles containers whose graph exceeds 1 GiB or is stored uncompressed above 64 MiB**: plan preview of a graph above 1 GiB (up to 2 GiB), or a remote stored graph above 64 MiB, now works by streaming component members in bounded chunks and releasing each buffer after decoding, while still refusing graphs above 2 GiB.
- **The routing alignment settings of mixture-of-experts models are shipped and listed in the census.**
- **A component whose weights stream to the GPU is planned within the memory it is given, at the size it is loaded in**: the share of its weights kept on the card was sized for a two-block streaming window even when that share could not hold the weights outside its blocks, which then cross the card one at a time beside a block, so the plan could exceed the card by its own figures; a model stored in float32 and run in float16 had its window counted at twice its loaded size. A re-plan after an out-of-memory that moves to a plan loading components one phase at a time reloads only what that phase holds, and a strategy already set aside in the run no longer stops the planner from trying one guidance branch per pass; a component made of a single block is counted once, two such components held together leave room for each other's streaming window, a mixture-of-experts component that can run with its experts cached on the GPU is no longer turned away for a window of whole blocks it does not stream while one that cannot is counted at that window (planned within the memory it is given, or refused by name, instead of running out of memory with nothing kept on the card), a component whose streaming window is wider than the memory left to it once the KV cache and the components held beside it are counted is no longer planned with nothing of it on the card: the planner moves to the next plan, or refuses by name when none is left, and a re-plan that runs one guidance branch per pass runs the interrupted step that way. A plan made before the download (`neurobrix plan`, `/v1/plan`) counts that window at the size it is loaded in as well, as the run does.
- **A run that accepted a slow plan is never refused while a slower plan can run it**: on a GPU another program held all but a few hundred MB of, the plan chosen for the free memory streamed a component's weights to the card but counted only its working memory, not the largest piece it moves at once (a 1.1 GB embedding table), and ran out of memory; and a run that ran out of memory stopped when the re-plan gave the same plan again. A plan now counts the largest piece it moves onto the card, and with `--accept-slow` a run that runs out of memory steps down to the next slower plan each time - streamed, CPU offload, then the CPU on the PyTorch engine - instead of stopping. Without it the run stops as before and says that `--accept-slow` lets it continue; a slower plan chosen mid-run asks the same slow-plan consent as a planned one. A slow-plan consent given with a request to a running server (`--accept-slow` on `run` or `chat`, or the HTTP consent header or field) now counts for that request's descent too, and for no other request, while a server started with `--accept-slow` consents for every request as before. A consent given to a server's pending slow plan covers that plan only while it stays loaded: a re-plan after an out-of-memory, a reload or an unload asks again, a consent sent while a re-plan replaces the plan covers that request alone and never the new plan, a server started with `--accept-slow` keeps its consent when it loads the model again after an Intel GPU refuses it, and every response the server's HTTP interface gives under a slow plan names it in the `X-NeuroBrix-Slow-Plan` header, streamed or not. When no plan of the Triton engine fits the memory free on the GPU (it computes on the GPU in every plan), a run on the default engine now asks the slow-plan consent for the CPU plan of the PyTorch engine, naming that engine (exit 75 without it, a structured answer from `serve`), and with it runs again under `--compiled`, saying so in one line, after giving the GPU back (the memory the Triton engine held on the GPU is released before the PyTorch engine starts, a run on the PyTorch engine never going through the tensor library to give anything back, so a GPU with little free memory no longer refuses the PyTorch engine its own start; the engine installs the tensor library that gives a GPU back this way); a run that asked for `--triton` is refused in one message, without a call stack, giving what the plan needs on the GPU against what is free and naming `--compiled`, instead of saying the model cannot run on this machine. A refusal never gives a negative usable figure: when what the run keeps aside exceeds what is free, it says what is free, what is kept aside and that nothing is usable. The same applies on a GPU nothing else uses, when a component does not fit it under the Triton engine even tiled (a video model at 720x1280 on a 16 GB GPU), as long as the PyTorch engine's CPU plan fits the host RAM. Every refusal for memory now opens with "No plan fits", gives what the plan needs against what is free (GPU or host RAM) and says what runs it, and never says the model cannot run on this machine; a run that runs out of GPU memory again after its re-plan says the same. The busy-GPU warning now names the plan that actually runs (`cpu_execution` when every component runs on the CPU), and is said once; the slow-plan warning gives its time estimate alone, and says the run may take a very long time only when it has no estimate. The PyTorch engine's CPU plan is also offered when the Triton engine runs out of GPU memory during a run and its re-plan finds no plan there, and is offered only when it fits the host RAM (a host RAM reading under the smallest step is too little, never "not measured"); a server request asked for the slow-plan consent mid-way whose GPU then fails to synchronise is answered with the server error naming both, not the consent alone.
- **A warm server that re-plans after a device out-of-memory frees the card first**: the components a warm server keeps loaded between requests stayed on the card through the release before the re-plan, so the new plan was made against memory they still held. They are now released for the re-plan, and the server's warm or cold decision for the new plan applies afterwards (a refused re-plan leaves it as it was).
- **A model whose weights stay in host memory runs on when the system refuses to page-lock them**: on the PyTorch engine, a plan that keeps a model's weights in host memory and copies them to the card as it runs stopped with a "cudaHostRegister ... failed" error when the system refused to page-lock them; the weights now stay in ordinary memory, with the same values, and the run goes on. A PyTorch build without CUDA no longer asks for page-locking at all.
- **An image model plans at every size it supports**: planning some image sizes stopped with "activation profiling failed for component 'vae'" when no single operation of the decoder outgrew the card but its large additions were priced in place (Z-Image-Turbo at 1536x1536 on a 32 GB card, both engines). The decoder is now priced whole at those sizes and the plan is made.
- **A tool call the server could not read is asked again instead of coming back as the answer**: under `tool_choice: "auto"`, a small model sometimes writes its call in a shape its own format does not use (a `function` key where the format names the call with `name`); the raw block came back as the answer's text and the turn made no call. The server now decodes that turn once more with the call shaped by the grammar engine, as `tool_choice: "required"` does, streamed or not. The slow-plan warning also no longer calls a plan that computes on the GPU with its weights in system RAM "CPU offload": it says "GPU compute with its weights streamed from system RAM".
- **Volta cards start without tuning under Triton 3.8.0 for more mixture-of-experts and gated delta shapes, on both card sizes**: the certified settings shipped for Volta of the mixture-of-experts alignment kernels (count, scan and scatter), of the gated delta rule scan and of six large fp32 matrix products on 32 GB cards were proven under Triton 3.9.0 only, so a `--triton` run with Triton 3.8.0, the version installed below Python 3.15, tuned them on first use. They are now proven under Triton 3.8.0 on a 16 GB and a 32 GB card, beside the Triton 3.9.0 proofs.
- **Python 3.15 installs exactly Triton 3.9.0**: on Linux with Python 3.15 the engine now asks for Triton 3.9.0 exactly, the version its certified kernel settings for that Python were measured on, instead of any newer Triton, which no certified setting names and which would tune its kernels at first use.
- **Volta cards start without tuning under Triton 3.9.0 for every shipped setting, not only the catalogue's**: the Volta settings kept for shapes outside today's model catalogue (a model of your own may meet them) held a Triton 3.8.0 proof only, so with Triton 3.9.0 (Python 3.15) those kernels tuned at first use; their stored settings are now re-proven under Triton 3.9.0 on both card sizes.
- **Volta cards start without tuning under Triton 3.9.0**: the certified kernel settings shipped for Volta (16 GB and 32 GB) are now proven under Triton 3.9.0 for every key the model catalogue asks, beside the Triton 3.8.0 proofs; with Triton 3.9.0 installed, a `--triton` run no longer tunes these kernels on first use. Five very large mixture-of-experts shapes, which first carried their Triton 3.8.0 setting unmeasured, are now measured under Triton 3.9.0 with the same setting.
- **A GPU partly used by another program is planned for the memory that is free, never refused**: when another program held most of a card, the plan made for the whole card did not fit and the re-plan on the free memory measured the weight reload rate it needed by loading one of the model's large components there; that measure ran out of memory and the run stopped with "no plan fits it either". The measure now loads a component that fits the memory free now (the next smaller one if the first still runs out of memory); when none fits, the streamed plan runs without a time estimate. You get the slower plan, with the usual slow-plan consent (`--accept-slow`), instead of a refusal. A plan on a card nothing else uses is unchanged. The refusal shown when even the slower plan does not fit now names the memory other programs hold on the card. With that consent the slower plan now also runs to the end: a served model whose plan loads its components one at a time (a text encoder, then the denoiser, then the decoder) releases each finished component from the card before the next one runs, as the plan was sized, instead of keeping them all and running out of memory; on the Triton engine the memory such a released component used while it ran also goes back to the card, where it stayed held by the process before. A model whose components run together (a text model and its head) is still served with its weights kept between requests. The warning now says how much memory the fast plan needs on the card against what is free there, and how much other programs hold as the card reports it, on both engines.
- **A served request re-planned on a busy GPU releases its components as the new plan expects**: when a request served warm ran out of memory and was re-planned to a plan that loads its components one at a time, the components rebuilt for it kept the old "keep everything loaded" setting until the request ended, so they could still pile up on the card. The new plan's choice is now applied before anything is rebuilt. The busy-machine warning also states the free memory the new plan was made with, not an earlier reading, and the reload-rate measure no longer reads a model that is still being installed (its half-written files could stop the planning).
- **`neurobrix stop` returns once the server has really exited**: it returned as soon as the server had removed its files, while its process still ran and still held its share of the GPU memory; it now waits until the process itself is gone, and names it if it is still alive at the end of the wait; a later process that happens to reuse the server's process number is never waited on nor stopped in its place. On Linux, the server that `neurobrix run` or `neurobrix chat` starts in the background ends where it stops: after a `neurobrix stop` it no longer runs on into the command that started it, so its log no longer ends with a stray "the serving daemon ... did not answer the request" error, and its exit code is 0 after a clean stop (non-zero if its log could not be flushed); the routing measurements an expert store keeps are still written when such a server ends.
- **On Windows, the CPU's instruction set is read from the processor itself**: it was guessed from the CPU's name, so an AMD Zen 4 Ryzen was reported without AVX-512 and a 12th to 14th generation Intel Core or a Core Ultra was reported with an AVX-512 it does not have. The profile now lists what Windows confirms (AVX, AVX2, AVX-512F; NEON on Arm) and nothing it does not state (FMA, F16C, AVX512_BF16 and AMX are not reported by Windows). A hardware profile saved by the earlier detector is read again once, on the next run.
- **oneDNN is no longer held below the CPU's instruction set when the system cannot report all of it**: a CPU whose AVX-512F the system confirms but whose AVX512_BF16, VNNI or AMX it has no way to report (an AMD Zen 4, an Intel Sapphire Rapids) was capped at plain AVX-512 for the CPU's matrix kernels. The cap is now left unset there and oneDNN reads the CPU's instruction set itself; a `DNNL_MAX_CPU_ISA` you set yourself is never overridden.
- **Layer streaming says its weights come from disk**: the plan line and the slow-run consent said "from system RAM", while the weights are read from the container on disk.
- **`config/system.yml` no longer lists settings nothing reads**: `io.use_pinned_memory`, `io.enable_prefetch`, `io.prefetch_queue_size` and `io.log_performance` changed nothing when edited.
- **A pin file missing a key is refused by name, and the engine's source holds no undefined name**: the espeak_ng equality grade failed with a `NameError` instead of naming the pin file and the key it lacks; the type annotations of the streamed-piece runtime and of the strategy steps, the audio output processor, the residual chain and the allocator settings now resolve (`typing.get_type_hints` no longer raises `NameError`), and a CI job fails any change that introduces an undefined name.
- **The maintainers' census tool derives Triton keys again**: it priced tensor widths with the PyTorch engine's rules, which no longer cover the Triton engine, and stopped on the first component; it now reads the Triton engine's own width rules.
- **RMS normalisation on the Triton engine rounds as the PyTorch engine does for a half-precision weight**: a weight the engine keeps in float32 for speed now rounds the normalised row to the precision the model declares for it, so a bf16 Llama-family model's first layers give the PyTorch engine's exact values. Requires the matching nbxtensor change.
- **Constrained decoding works on Windows on ARM**: `pip install neurobrix` now installs the grammar engine there too (nbxgrammar 0.1.2 publishes a native Windows ARM64 wheel), and asks nbxgrammar 0.1.2 or later everywhere.
- **`neurobrix autotune status` says what each memory class is served**: a Volta setting certified on a 16 GB card now serves a 32 GB card and the reverse (one chip, one clock), except for a key too large for the smaller card; the status counts what each class is served beside what each proved, and the catalogue reports follow.
- **`neurobrix autotune certify` gives a failed key's memory back before the next key**: the failure's call stack kept the key's operands alive, so the release after it could not return them and the keys after it ran short of device memory.
- **`neurobrix autotune certify` works on every GPU family**: on a profile no census table ships for (an RTX 40 card, for example) it stopped with "there is no census table"; it now certifies the keys your own `--triton` runs swept and kept on this machine, says how many and where, and marks those certificates as made from the local store. With nothing swept yet it says which run to do first.
- **`neurobrix info --json` says which container versions this engine loads**: `supported_container_versions` (`min`, `max`), read from the range the loader checks, so a front end can offer to update an outdated model or the engine before loading anything.
- **A MoE router that selects its experts on choice scores and cannot be fused is refused with the whole reason**: the refusal named only the dispatch the matcher could not bind; it now also says the router selects on choice scores, what marks them (the score function, the choice bias, the group geometry) and that only the choice-score matcher may fuse it, as GLM-4.7-Flash's 46 routers are.
- **`neurobrix autotune certify` always reads the Triton engine's hardware profile and memory figures**: the certification proves the Triton engine's kernels, but it took the hardware profile and the process memory it prices each key against from whichever engine the machine would run by default, so on Windows (where the default engine is the PyTorch one) it read the PyTorch engine's. It now always reads the Triton engine's own.
- **`neurobrix clean --store` removes the leftovers of a broken download, and `--cache` removes only the installed models it counts**: `--store` removed only the `.nbx` archives, leaving the partial download (`.nbx.part`) and an archive kept aside as unverified (`.nbx.unverified`); it now removes all three and says how many of each and their size. `--cache` removed every folder in the cache (another import's staging tree, the processors' folder) while stating the size of the models alone, and a symbolic link in the cache stopped it halfway; it now removes exactly the installed models it counts and names everything it keeps, with why. `clean` now refuses, deleting nothing, while an import is installing, downloading or checking an archive, or while `neurobrix serve` runs (for `--cache`), and looks again after you confirm: what started or changed while the prompt waited is seen, and only what is unchanged is removed. A model is renamed aside before it is deleted, so a delete that fails never leaves half a model under its name; what could not be removed is named, and the next `clean` finishes it.
- **`neurobrix clean` has `--dry-run` and `--json`**: `--dry-run` says what would be deleted, with sizes, and deletes nothing (nor creates anything); `--json` (with `-y` or `--dry-run`) prints one record of what was, or would be, removed, what was kept and why, and what failed - an error (a missing home, a file that cannot be removed) is a record too, with a non-zero exit.
- **`neurobrix setup` shows the commands it runs as they can be pasted**: an argument holding a space (a path under a folder with a space in its name, a version marker) was printed unquoted, so the printed line ran something else when pasted; the command lines `setup` prints and the errors it raises are now quoted for the shell of the machine: cmd and PowerShell quoting on Windows, POSIX quoting elsewhere.
- **A container of an older format is refused with the engine's real version and a command that works**: the refusal said "NeuroBrix 0.7.0 requires ..." whatever version was running, and told to run `neurobrix import <org>/<model>`. It now names the running version and, for a model installed from the hub, gives its exact commands (`neurobrix remove acme/Model && neurobrix import acme/Model`); when the hub name is not known it names the model to remove and says to import it again from the hub.
- **An import stopped after its download finished does not download again**: when `neurobrix import` was stopped while it checked or extracted a finished archive, the next run downloaded the whole container again from zero. It now checks the archive already in the store and, when its sha256 is the hub's, extracts it with no byte downloaded again; an older archive left there by a previous import (the hub keeps the file name across versions) is replaced by a fresh download.
- **`neurobrix import` shows its progress after the download reaches 100 %**: checking the archive's sha256 and extracting it took minutes on a large container with nothing on screen. It now says `Verifying <file> (sha256, <size>)...` and `Extracting <file>...`, each with a progress bar, and under `--json` reports `verify` and `extract` events with byte counts, like `download`.
- **A container download that loses its connection resumes by itself**: `neurobrix import` stopped at the first read timeout or dropped connection ("Connection lost during download ... re-run the same command to resume"), even when the server answered again moments later. It now resumes from the bytes already downloaded, up to 5 attempts with pauses of 2, 4, 8 and 16 s, printing one line per retry (`Connection lost at <size>; retrying (2/5) in 2 s...`, and a `retrying` event under `--json`); only after the last attempt does it report the failure, the bytes still kept for a later run to resume. A refusal from the server (4xx) is not retried.
- **A truncated weight file is refused by the PyTorch engine's float16 range check**: a tensor whose stored bytes lie past the end of its file (a cut download) is now named in a refusal, instead of being counted as checked and the model loaded in float16 on values never read, as nbxtensor does. Requires the matching nbxtensor change.
- **A PyTorch seeded draw refuses unusable logits before a greedy pick or the top-k / top-p filters**: under `--compiled` or `--sequential`, a NaN or +inf logit, or logits with no finite value, now stop the draw by name before the greedy branch and before the filters, which could otherwise mask a NaN and draw on, as the Triton engine's draw already does.
- **`neurobrix setup --branch pytorch` installs torch on Python 3.14 and 3.15 on every platform its wheels exist for**: on a CPU-only machine (Linux x86_64 and aarch64, Windows x64), an AMD GPU (ROCm 7.2), an Intel GPU (XPU), an Apple-silicon Mac (MPS) or an NVIDIA GPU served by the CUDA 13.2 build, setup on Python 3.14 or 3.15 installed a separate CPython 3.13 for the engine although torch 2.14.0 publishes wheels for both; it now installs torch on your own Python. On Apple silicon the MPS build is now installed from the PyTorch CPU index, the one that carries the macOS wheel for Python 3.15. Windows on ARM64 has torch 2.14.0 wheels for Python 3.11 to 3.13 only, so there setup still installs a CPython 3.13 for the engine on 3.14 or 3.15 (and on 3.10, which it previously tried to install on and failed).
- **A compacted request sent again as it was keeps its summary**: when a compaction kept only the request's own message, the same request re-sent was not recognised as already folded and was summarised a second time; it now gets the same summary, with no generation.
- **A streamed chat that compacts its history streams only the reply** (over HTTP and in `neurobrix chat`): the summary a conversation past its ceiling is folded into was decoded where the reply's tokens are delivered, so a streamed request could receive the summary's tokens as assistant text, and open its HTTP 200 before a refusal decided while compacting. The summary is now never streamed and never counted as the reply's first token; a refusal followed by an engine failure is answered as the engine failure (500).
- **A conversation past its context ceiling is compacted even when its oldest message fills most of the session**: the summary request that compaction makes was refused when the oldest message plus the summary's whole length did not fit, and the served chat answered HTTP 500. The summary is now written within the room that request leaves, and a request truly too large to summarise is answered HTTP 400 `context_length_exceeded`, never 500.
- **A served model keeps answering when its kernels are tuned at runtime**: on the Triton engine with a triton for which no certified kernel settings exist (every kernel is then tuned while requests run), a served conversation could stop with HTTP 500 "GPU malloc failed" after a few turns, and every later turn failed the same way. The memory each kernel tuning uses for a moment (its 256 MiB timing scratch and its candidates) was counted as part of the step recorded for fast replay, and so stayed held for as long as the process ran, about 256 MiB more for each recorded step. That tuning memory is no longer counted in the recorded step (nbxtensor), so it is released when the tuning ends.
- **A long served conversation no longer fails with an out-of-memory error on a plan that should fit**: on the Triton engine, a turn whose prompt continued a growing conversation could stop with HTTP 500 "GPU malloc failed" at an attention layer once the cached context passed the prompt size the plan was sized for. The plan now reserves what each prompt chunk's attention needs over every context length the session can reach, so a served model that starts keeps answering as its conversation grows.
- **A served model's memory plan counts what each prompt chunk really holds, on the PyTorch engine and for models that also attend to an encoder**: on the PyTorch engine (`--compiled`), a served conversation's prompt chunks read the cached context back as copies of its keys and values, which the plan did not reserve, so a long conversation could run out of memory on a plan that looked like it fit; the plan now reserves those copies at the cache's precision and at the longest context the session can reach, on every GPU. A served decoder that also attends to an encoder's output was planned as if that attention read the whole cached context, which could make a model that fits stream its weights or be refused; that attention is now planned at its own size.
- **`--triton` no longer crashes on a pre-release Python, and setting up the PyTorch engine no longer changes the Triton engine's triton**: on a pre-release interpreter (for example the `python3.11` that is 3.11.0rc1), `neurobrix setup` now says so by name and installs that minor's latest released Python with uv for the engine, as it does for an unsupported Python, instead of leaving `--triton` to crash at its first kernel compile. `pip install neurobrix` now installs the triton the validated torch requires (`triton~=3.8.0`, Linux x86_64 and aarch64, Python 3.10 to 3.14), so `neurobrix setup --branch pytorch` keeps it instead of replacing it, and `--triton` runs with the kernel settings shipped for it instead of tuning every kernel at its first run; on Python 3.15, where that triton has no wheel, it installs triton 3.9 or later (kernels tuned at their first run). `neurobrix setup --branch pytorch` on an unsupported or pre-release Python now sets up the PyTorch engine in the environment it provisions, instead of the platform's default engine.
- **`neurobrix setup` no longer says "refused" when it replaces an unsuitable Python**: on a pre-release or unsupported interpreter, setup printed "-> refused (...)" and then installed a released Python and succeeded. It now says "-> this Python is not used (...): setup installs the released CPython 3.11 with uv", and once done names the exact release it installed, for example "The engine now runs on CPython 3.11.18 in <environment>". A machine setup cannot fix (a driver too old, no build for the platform) still says refused.
- A slow plan with no time estimate now says "no estimate" instead of "(estimated: unknown)", and the HTTP 409 body and `neurobrix serve` report its `estimate_display` as `null` rather than the string `"unknown"`.
- **A model whose chat template has no tool-call format answers tool requests**: a request with `tools` to such a model (DeepSeek-Coder-V2-Lite-Instruct, whose template writes plain `User:` / `Assistant:` turns) was refused with HTTP 409. The tools are now written into the system message in a format the engine declares, and the reply is shaped by the grammar. With the default `tool_choice` (`auto`, also when `tools` are given without it) the model either calls a tool, returned as a regular `tool_calls` entry, or answers, returned as ordinary content (`finish_reason: "stop"`); with `"required"` (or a named function) it calls. A request tool named `reply` (the name the format reserves for an answer) answers 400 naming it. The next turns of the conversation work too: the assistant's earlier call is written back as the call it made, and each `role: "tool"` result as a message naming the function it answers; a result whose `tool_call_id` matches no earlier call answers 400 naming `messages[i].tool_call_id`. `GET /v1/models` lists `["auto", "none", "required"]` for such a model (`["none"]` where the grammar engine is not installed); `none` answers in prose.
- **A malformed `tools` entry is answered as the client's error**: a chat request whose `tools` list held something other than a function object (for example `"tools": ["shell"]`) got HTTP 500 with a Python error message. It now gets HTTP 400 `invalid_request_error` naming the entry, for example `tools[0] must be an object with type "function" and a function name`.
- **`neurobrix setup` on an Apple-silicon Mac counts only Apple GPU wheels that are actually published**: a Python whose wheels are named but not uploaded yet was planned for the install, which then stopped on a download error. Coverage is now read live from the release, through nbxtensor: such a Python gets the plan's refusal with the covered versions, and setup installs a covered Python for the engine as it does for any uncovered one. When those wheels are uploaded the Python is covered with no update. If the release cannot be read, the plan says so by name instead of guessing. The Apple GPU wheels cover CPython 3.10 to 3.15 on macOS 14 or later.
- **A conversation that reaches the end of its context goes on**: a served chat, `neurobrix chat`, `run --turns` and a request that carries its history over HTTP (NeuroBrix Studio) were refused once the conversation passed the session's ceiling. The conversation is now compacted before it: the model's own summary replaces the oldest turns, the system prompt and the latest turns are kept word for word, and the reply says so (`chat` prints one line, the `chat` reply's `summarized` is `true` with its `compaction`, an HTTP reply carries `compaction` with the summary and the compacted conversation's first messages ready to send, so a client keeping its own history adopts it as is; a client that re-sends the full history anyway gets the same summary again, not a new one per request). Only a system prompt and a message that alone do not fit are still refused. How many turns are kept and the summary's size are the model family's settings, which a model may override.
- **A GPU named twice in `CUDA_VISIBLE_DEVICES` is not counted twice**: `0,GPU-<uuid of card 0>` was read as two cards by setup and by the placement. The variable is now read as the CUDA runtime reads it (measured): the first entry sets the form (index or UUID) and the list ends where the form changes, and a card named twice leaves no GPU at all.
- **Remove duplicate `config/torch_wheels.yml` and manual PyTorch `pip` hints (`cli/commands/doctor.py`, `core/runtime/torch_allocator.py`, `README.md`, `docs/getting-started/installation.md`)**: deleted the redundant `torch_wheels.yml` table and replaced every remaining manual PyTorch wheel install or source-install remedy with `neurobrix setup --branch pytorch` (or `neurobrix setup` on Windows), enforced by `tests/unit/docs/test_no_pytorch_extra_in_public_text.py`.
- **Layer streaming on the Triton engine copies a weight to any GPU**: the synchronous path of the layer prefetcher copied a host tensor to the card only when its target was named `cuda`; it now copies for any target but the host, through the library's copy for the active backend.
- **`neurobrix --help` fits a screen again and names `setup` for what it does**: the help said the `-v` line twice and described `setup` as installing a PyTorch or Triton Metal build only; it now reads "Install the runtime build this machine needs", and the command list and the CLI reference include `setup`.
- **Daemon `AF_UNIX` socket path under long `HOME` (`serving/protocol.py`, `serving/server.py`)**: when `<home>/.neurobrix/daemon.sock` (or `NBX_SOCKET_PATH`) exceeds the platform `AF_UNIX` `sun_path` limit (104 bytes on macOS/BSD, 108 on Linux), a single deterministic resolver now places the socket in a private `0700` per-user/per-home runtime subdirectory (`XDG_RUNTIME_DIR` on Linux, `CS_DARWIN_USER_TEMP_DIR`/`TMPDIR` on macOS, falling back to `/tmp`) while keeping metadata files in the home directory, so the daemon never refuses to start and server/client always agree on the same socket path.
- **`GET /v1/models` says which `tool_choice` values each model is held to (`serving/openai_api/routes.py`, `core/state/constraint.py`)**: a new `tool_choice` field lists them, read from the engine: `required` appears when the model's chat template declares a tool-call format and the grammar engine is installed, so a forced call is shaped by the grammar. A client can then force calls where the server enforces them: a model that writes its call outside its template's format under `auto` (Qwen2.5-Coder-7B-Instruct writes it as a fenced JSON block, the same as the reference implementation) still makes the call.
- **One install command everywhere (`README.md`, `docs/`, `core/runtime/engines.py`, `cli/commands/doctor.py`, `pytorch/torch_version.py`, `core/runtime/torch_allocator.py`)**: replaced all `neurobrix` extra-install instructions and runtime messages with `pip install neurobrix` followed by `neurobrix setup` (or `neurobrix setup --branch pytorch` when requesting the PyTorch branch or fixing a mismatched `torch` version), keeping the `pytorch` extra in `pyproject.toml` solely as the internal `VALIDATED_TORCH` pin and adding a repo-wide guard test (`tests/unit/docs/test_no_pytorch_extra_in_public_text.py`).
- **A `max_tokens` past the context is generated to the context end, never refused (`core/runtime/prompt_length.py`, `serving/`)**: `neurobrix serve` answered HTTP 400 `context_length_exceeded` when a request's `max_tokens` was larger than what its prompt left of the context. The budget is now counted on the real rendered prompt against the served context: the answer is generated up to the end of the context, ends with `finish_reason: "length"` there, and carries the header `X-NeuroBrix-Note` naming the asked and the granted bound (JSON and stream). The same holds for a served chat turn and `run --turns`. Only a prompt that alone fills the context is still a named 400. `GET /v1/models` now gives each model's `context_length` (the positions a served session holds) for clients to display.
- **`neurobrix setup` gets a suitable Python itself**: when the running Python is not one the GPU component covers (the Apple GPU build, or the validated PyTorch build), setup no longer stops: it provisions the newest covered CPython with uv (installing uv with pip when it is missing), builds the engine environment on it, installs this engine version there with the machine's standard pip settings and sets it up, then says in one line where the engine now lives (`NBX-ENGINE-PATH <program>` for a calling program). Running setup again (after a step that failed, or after an engine update) reuses that environment, and recreates it when its Python is another; the covered versions named are those a build covers on this machine. `--plan-only` says it will; a refusal that another Python would not lift still stops.
- **Lazy store directory resolution & named invalid-path errors (`core/paths.py`, `cli/utils.py`, `cli/__init__.py`, `cli/commands/registry.py`, `cli/commands/info.py`)**: importing `neurobrix.cli.utils` and running store-independent commands (`--help`, `--version`, `setup`, `doctor`) no longer resolve or create `~/.neurobrix/store` on disk at import time. When a command needs a store/cache/home directory that is a broken symlink, points to a non-directory, or has an unwritable parent, the engine raises a typed `InvalidPath` (`PathNotConfigured`) error caught cleanly by the CLI (exit 1, no unhandled exception dump) naming the path, its symlink target, and the remedy.
- **Windows app-local Microsoft C++ runtime in `neurobrix setup` (`config/runtime_matrix.yml`, `core/runtime/win_vc_runtime.py`, `cli/commands/setup.py`, `cli/commands/doctor.py`)**: when a clean Windows installation lacks the Microsoft Visual C++ runtime (`WinError 126` loading `c10.dll`), `neurobrix setup` now downloads the pinned official Microsoft redistributable, verifies its SHA-256 digest and Microsoft Authenticode signature, extracts the runtime DLLs without executing the installer or requesting elevation (zero UAC, zero system install), verifies every extracted DLL's Microsoft Authenticode signature, copies them app-locally into `torch\lib`, and re-verifies PyTorch. `neurobrix doctor` lists the missing DLLs by name and points to `neurobrix setup -y`.
- **`neurobrix setup --plan-only` says when only the Python is the problem**: on an Apple-silicon Mac with a Python the Apple GPU wheels do not cover, the plan now carries the refusal and the covered Python versions (as the install itself says), instead of an empty reason; every refusal in the JSON plan now says whether it depends on the Python (`refusal_scope`: `python` or `machine`) and, for `python`, which versions are covered (`covered_python`), so a front end knows when another Python would do.
- **A machine without a GPU runs models**: on a CPU-only machine `neurobrix setup` reported the Triton engine ready and installed nothing, and `run` / `serve` defaulted to the Triton engine, which needs a GPU: the first model start stopped ("no hardware profile with a device"), and NeuroBrix Studio got no answer. With no GPU in sight (cards hidden by `CUDA_VISIBLE_DEVICES` included, read the same way by setup, by the default engine and by the placement: a card named by index or by its `GPU-`/`MIG-` UUID, an empty value hiding every GPU, and a value naming no card leaving none, as CUDA does), setup now installs the PyTorch CPU build and asking it for the Triton branch stops with a plain message; `run` and `serve` default to the PyTorch engine, and `serve --triton` there stops before loading anything with the same message `run --triton` gives (the Triton engine needs a GPU or triton-cpu). When the NVIDIA driver is installed but cannot say which GPUs the machine has, setup and the default engine now say so by name instead of falling back to the CPU.
- **A CPU-only machine serves a second conversation**: when a new request took the KV cache, the first conversation was parked in page-locked host memory, which only a GPU runtime provides; on a host with no GPU the request answered HTTP 500 "No GPU runtime found". The host tier's pages are now page-locked only beside a discrete card, and ordinary memory on unified memory or with no card.
- **Unified `chat_template_kwargs` discovery & validation (`core/module/tokenizer/chat_template.py`, `serving/openai_api/routes.py`)**: removed `"tojson"` from `_BUILTIN_TEMPLATE_VARS` (it is a Jinja filter, not a context global), cached `declared_kwargs()` with `@lru_cache(maxsize=64)`, unified POST `/v1/chat/completions` validation on the same AST-based `declared_kwargs()` + `BUILTIN_TEMPLATE_VARS` source of truth (rejecting words in string literals/comments and built-in globals), and returned `null` for `chat_template_kwargs` in `/v1/models` when the engine/executor is not loaded yet versus `[]` when loaded without a template.
- **Documentation & hardware matrix (`README.md`, `docs/getting-started/installation.md`)**: removed stale `0.6.16` / `on main` caveats and every platform caveat; a model larger than the GPU memory is described as it runs: a slower plan, stated, and asked before it runs.
- **The library and the grammar engine are floors, not exact pins (`pyproject.toml`)**: `nbxtensor>=0.1.16` and `nbxgrammar>=0.1.1` (platform markers kept), so pip installs their latest release; `torch==2.14.0` stays. `tools/library_pin.py` reads the floor and refuses an exact `==` pin by name.
- **A chat template that cannot be parsed is named**: a request naming `chat_template_kwargs` on it answers 500 saying the template cannot be analysed, instead of reporting the key as undeclared; `GET /v1/models` still lists the model.
- **One neutral message from `neurobrix setup` and `neurobrix doctor`** on a machine the local engine does not run on: "This application does not run on this machine." (no platform named).
- **A model run in pieces reads its attention layout right**: under a `layer_streaming` plan, a piece whose attention reads K across a seam took K as not transposed (a refusal at most lengths, and a wrong layout when the sequence length equals the head dimension); the piece now takes the layout the whole graph recorded at load, and refuses by name when there is none.

## [0.7.10] - 2026-12-02
### Fixed
- **64-bit Windows `ctypes` handle truncation (`{pytorch,triton}/prism/host_footprint.py`, `serving/client.py`, `nbx/atomic_install.py`)**: set explicit `argtypes` and `restype` (`wintypes.HANDLE`, `wintypes.DWORD`, `wintypes.BOOL`) on `GetCurrentProcess`, `GetProcessMemoryInfo`, `OpenProcess`, `CloseHandle`, and `GetLastError` so 64-bit process handles are never truncated to 32-bit `c_int` (`WinError 6: ERROR_INVALID_HANDLE`) on Windows x64.
- **`neurobrix setup` exit code propagation & Windows VC++ Redistributable guidance (`cli/__init__.py`, `cli/commands/setup.py`, `core/runtime/setup_resolver.py`)**: propagate non-zero return codes from `neurobrix setup` (never silently exit `0` when post-install verification fails), and print an actionable remediation link to the Microsoft Visual C++ Redistributable (x64) (`https://aka.ms/vs/17/release/vc_redist.x64.exe`) when PyTorch fails to load `c10.dll` (`WinError 126`).
- **`neurobrix doctor` clean handling of missing Windows runtime DLLs (`cli/commands/doctor.py`)**: catch `OSError` / `WinError 126` when importing `torch` instead of crashing with an unhandled exception, report the missing Microsoft Visual C++ Redistributable (x64) with its download link in both human and `--json` modes, and exit non-zero when no engine is runnable; documented the `vc_redist.x64.exe` prerequisite in `README.md` and `docs/getting-started/installation.md`.

## [0.7.9] - 2026-12-02
### Fixed
- Pinned `nbxtensor==0.1.16` (Windows WDDM device-level NVML context memory delta and Triton-free imports on the `--compiled` / PyTorch path).
- **Windows WDDM `ProfileFactMissing: runtime_context_mb` (`{pytorch,triton}/prism/autodetect.py`)**: `runtime_card_facts()` now delegates to `nbxtensor.backend.process_memory.measure_runtime_context()`, populating both `runtime_total_mb` and `runtime_context_mb` on Windows WDDM GPUs (such as GeForce RTX 4070) where NVML reports per-process `usedGpuMemory` as `N/A`, while preserving exact per-process NVML on Linux/TCC.
- **`neurobrix serve --compiled` without `triton` / `triton-windows` installed**: hardware profiling (`launch_profile` / `chunk_rule` / `DeviceAllocator`) and serving daemon / KV host tier (`KVTier` / `HostPages`) now run cleanly on `--compiled` without requiring `triton`.
- **Clean platform check (`neurobrix setup`, `neurobrix doctor`)**: on a machine the local engine does not run on, both commands now exit non-zero cleanly without a call stack, with one plain message; updated `README.md` and `docs/getting-started/installation.md` with `neurobrix setup` and macOS notes.

## [0.7.8] - 2026-12-02
### Fixed
- Pinned `nbxtensor==0.1.15` (explicit Windows `triton-windows>=3.5.0` error hints on floor and `PTXASError` import failures).
- **Windows default engine (`core/runtime/engines.py`)**: default to `--compiled` (PyTorch) on Windows (`win32`) to match Windows packaging while keeping `--triton` as the default on Linux and macOS; explicit engine flags always win.
- **Uncertified profiles never refused on `--triton` or `--compiled` conv3d (`{triton,pytorch}/prism/memory_budget.py`, `{triton,pytorch}/prism/op_workspace.py`)**: when an uncertified NVIDIA profile (`ada`, `turing`, `blackwell`, `blackwell_consumer`) omits `memory.deferred_drain_cliff_bytes` or `memory.compiled_conv3d_workspace_*`, Prism runs on the uncertified path (0 retained drain cliff with immediate drain - slower until measured - and 0 extra conv3d workspace when both conv3d keys are absent, logged once per profile; half-stated conv3d workspace profiles remain refused) instead of refusing the card.
- **`neurobrix doctor` CUDA compatibility clarity (`cli/commands/doctor.py`, `core/runtime/setup_resolver.py`)**: accurately distinguish PTX compatibility (`runs via sm_XX+PTX` for `+PTX`/`compute_XX` tokens) from same-major binary compatibility (`runs via sm_XX binary`), treat architecture-specific `a`-suffix tokens (`sm_90a`, `sm_100a`) as exact-arch only, and keep exact install remedies for truly unsupported architectures.
- **NVIDIA vendor profile docs (`config/vendors/nvidia/{ada,turing,blackwell,blackwell_consumer}.yml`)**: updated header notes to reflect that `autotune.buckets` is supplied by the merged `nbxtensor` library half and uncertified keys run.

## [0.7.7] - 2026-12-02
### Fixed
- **Prism `block_scatter` activation budget double-counting**: `PrismSolver._try_block_scatter` no longer adds `act_per_block` permanently into each packed device's `used_mb` on top of the per-device `act_reserve_mb` headroom check (both Triton and PyTorch twins). Multi-GPU models near total VRAM capacity (such as `GLM-4.7-Flash` on 4x V100) now stay resident in `block_scatter` instead of falling back to `zero3` streaming, while preserving each block-holding card's activation reserve when placing regular components afterwards.

## [0.7.6] - 2026-12-01
### Fixed
- Pinned `nbxtensor==0.1.14` (Ada/Turing/Blackwell `autotune.buckets`, NVML + AMD iGPU backend detection, single-source Triton >= 3.5.0 floor, and Red Line 16 wheel hygiene).
- **`neurobrix doctor` CUDA architecture runnability & Triton version floor**: `doctor` now uses single-source `cuda_arch_runnable` so Ada (`sm_89`) and Pascal (`sm_61`) GPUs pass cleanly on `cu126` builds, and enforces `Triton >= 3.5.0` (`triton-windows >= 3.5.0` on Windows) by name.
- **PyTorch first-launch GEMM probe decoupled from Triton**: `facts_probe.matmul_tflops_for_engine` now measures via `torch.mm` for `compiled`/`sequential` modes (keyed on `engine == "compiled"` from `host_footprint.engine_of`), keeping the PyTorch branch independent of Triton `autotune.buckets`.

## [0.7.5] - 2026-12-01
### Added
- Shipped the certified Volta element-wise tile proof table (`src/neurobrix/config/autotune/nvidia/volta/ew_tile_proof.json`, 676 proven variants) so fresh single-GPU 16 GB Volta runs (including `Qwen2.5-Coder-7B-Instruct`) serve without spawning on-the-spot proof workers.

## [0.7.4] - 2026-12-01
### Added
- `neurobrix setup` command and data-driven `config/runtime_matrix.yml` PyTorch/Triton compatibility resolver with zero-subprocess hardware detection, cached hardware probing, isolated subprocess verification (`python -I`), and single-source `VALIDATED_TORCH` (`2.14.0`) pinning across `cu126`, `cu130`, `cu132`, `rocm7.2`, `xpu`, `mps`, and `cpu` builds.
- OpenAI API `/v1/chat/completions` and `/v1/completions` support for caller `stop` sequences (streaming and non-streaming across PyTorch and Triton) and validated `chat_template_kwargs` (with reserved-key and payload-size guards).
- Release wheel hygiene verification (`tools/check_wheel_hygiene.py`) enforced in `.github/workflows/publish.yml`.


## [0.7.3] - 2026-12-01

### Changed

- **Prism serving plans across all hardware topologies:** single-GPU, layer-streaming, and CPU serving plans compute their bounded-card set directly from the plan across both PyTorch and Triton branches, with per-strategy serve plan tests covering single-GPU, layer-streaming, CPU, and multi-card topologies.

## [0.7.2] - 2026-11-30

### Fixed

- **Choice-score MoE fusion (`GLM-4.7-Flash`):** unpacked `tensor_tuple` arguments and merged `input_tensor_ids` in `moe_choice_fusion._in_tids()`, restoring fusion of all 46 choice-score routers that regressed in `0.7.0`.

### Changed

- **The PyTorch branch runs the torch it is validated with: torch 2.14.0 exactly.** `pip install "neurobrix[pytorch]"`
  asks for `torch==2.14.0` (a CUDA build such as 2.14.0+cu126 qualifies; install it from the PyTorch index first), and
  the PyTorch engine refuses an older or a newer torch by name before any weight loads. The Triton engine needs no torch.

## [0.6.17] - 2026-11-17

With nbxtensor 0.1.11: 0.6.17 is the engine that runs Devstral for text on the PyTorch branch. A vision-language container answers a text
request with no image, NeuroTax 5.1 names the linear-attention blocks, and the engine says when a newer release is
out without slowing any command.

### Added

- **A vision-language container answers a text request with no image.** The language model reads the chat-formatted
  prompt alone, as the vendor's own processor does; before, a text request was refused unless it asked for speech.
  The positions it is handed take the form its graph declares (one index per token, or the three planes of
  multimodal rotary positions), so a model whose language model takes one index per token is no longer handed three.
- **The engine says when a newer release is out.** Once a day a detached process asks the package index for the
  latest release and stores the answer; every command reads the stored answer and prints one line with the command
  that updates when it is behind, so a short command never waits for the index and never loses the answer.
  `neurobrix import` reads the same stored answer and opens no connection but the hub's.
- **NeuroTax 5.1 names a linear-attention block and its short convolution by the roles 5.0 already has.** The block
  that mixes the tokens in place of self-attention is `token_mixer`, its one-filter-per-channel convolution
  `depthwise_conv`; 5.1 adds the names of the block's decay, step bias and gates. No name an existing container
  carries changes.
- **A vision encoder whose weights spell its patch stem `patch_conv`, its pre-norm `ln_pre`, its position table
  `patch_positional_embedding` and its patch merger `patch_merger.merging_layer` gets standard names.** These five
  spellings name roles the vocabulary already had (patch embedding, pre-norm, position embedding, a patch merger's
  down-sampling and its linear); no name an existing container carries changes.
- **An NVIDIA T4, RTX 20xx, L4, L40S, RTX 40xx or B200 plans on its own hardware profile (GitHub issue 6).** On 0.6.16
  a T4 or RTX 20xx (compute capability 7.5), an L4, L40S or RTX 40xx (8.9, the issue's RTX 4070) and a B200 (10.0)
  were detected and then refused with "No hardware profile for nvidia/<architecture>". They now plan on the default
  engine where PyTorch is installed, on three new profiles (`turing`, `ada`, `blackwell`) that hold the values NVIDIA
  documents for each compute capability, each with its source. These profiles are documentation-sourced and
  UNMEASURED: no kernel has run on these cards, no autotune key is certified for them, their speed is unknown. The
  Triton engine (`--triton`) is refused on them: the error names `deferred_drain_cliff_bytes`, a tuning value these
  profiles do not state because it has never been measured on such a card. On them the default engine runs PyTorch's
  caching allocator with expandable segments, as on every other NVIDIA card.
  - An A10 or RTX 30xx (8.6) behaves exactly as on 0.6.16: detected with no `--hardware`, it is still refused with
    "No hardware profile for nvidia/ampere_consumer"; a hardware file given with `--hardware` is read as before.
  - The default engine on an NVIDIA or AMD GPU needs torch 2.12.0 or newer: it sets PyTorch's allocator through a call
    first released in torch 2.10.0 and releases PyTorch's pinned host cache after every GPU load through one first
    released in torch 2.12.0. An older torch is now refused before any weight loads, naming the calls it lacks, the
    version installed and the one needed (it ended in an AttributeError), for example on torch 2.11:
    `the compiled engine calls torch.accelerator.empty_host_cache, which the installed torch <installed version>
    lacks; neurobrix's pytorch extra asks for torch>=2.12.0: upgrade it, pip install --upgrade "torch>=2.12.0"`.
    `pip install "neurobrix[pytorch]"` asks for torch 2.12.0 or newer on Linux and Windows. On macOS it asks for
    torch 2.1.0 or newer, as 0.6.16 did: a Mac reaches neither call (its GPU runs through MPS), and PyPI's newest
    torch for a Mac on macOS 11 to 13 is older than 2.12.0.
  - On Windows, `CUDA_VISIBLE_DEVICES` is read when NeuroBrix detects the GPUs, as on Linux: `-1` hides every GPU.
  - The README says how to run on the CPU of a machine that has an NVIDIA GPU (Linux, macOS, cmd.exe, PowerShell).
  - Kepler, Maxwell, Pascal and the capabilities of major 11 and 12 are still refused by name.

### Changed

- **The engine reads NeuroTax 5.1 and loads a container of the same major version whose minor is at most its own.**
  A container of a newer minor is refused with the instruction to update neurobrix, a container of another major is
  refused naming both versions, and a container whose manifest carries no readable version is refused by name.
- **Image preprocessing refuses a missing value by name.** When a vision component's preprocessing lacks its patch
  size, temporal patch size, merge size, image mean, image standard deviation or its pixel budget, the request stops
  with an error that lists the missing values and says the container must carry them, instead of using another model
  family's default. A container that carries its values gives byte-identical output.
- **A text request to a vision-language container is planned without its vision or audio encoder.** The memory plan
  counts an encoder only for a request that carries its input (an image or a video, an audio file): a text request was
  refused for an image size it never states, and now takes the placement its language model alone needs. A request
  that generates an image is planned a little smaller for the same reason: the components it never loads count no
  working memory.
- **Since 0.6.16, two tokenizers give their vendor's ids for the separator characters U+001C..U+001F.** The
  tokenizers of chatterbox and Open-Sora now split a text holding one of these four characters as the vendor's
  tokenizer splits it, so a prompt that contains one gets different ids than it did up to 0.6.15. Every other
  tokenizer checked (19 of the catalogue) gives the same ids as before.

### Fixed

- **neurobrix asks for triton only where PyPI publishes a triton wheel, and a Triton mode without triton is refused by
  name (GitHub issue 6).** 0.6.16 asked for triton on every platform but macOS; PyPI publishes triton wheels for Linux
  x86_64 and aarch64 only, and the requirement now names those two. `--triton` and `--triton-sequential` where triton
  is not installed are refused before anything loads, on `neurobrix run` and `neurobrix serve` (`serve` let them
  through): on Windows `PyPI publishes no triton for win32 AMD64: the Triton engine does not run on this platform`,
  followed by the PyTorch engine's install; where neurobrix asks for triton, `pip install "triton"`, and the PyTorch
  engine's flag, or its install where torch is not installed either. neurobrix pins nbxtensor 0.1.11, which asks for
  triton on the same two platforms: nbxtensor 0.1.10 asked for it on every platform but macOS, so a native-Windows
  `pip install neurobrix` found no solution.
- **The PyTorch engine needs no triton in either mode.** `--sequential` made the Triton engine's hardware declaration
  and stopped with `No module named 'triton'` on a host without it; a plan that tiles a module with in-place adds or a
  pixel_shuffle chain imported the Triton kernels' modules under `--compiled` too. Both now reach triton only in the
  Triton modes.
- **A text-only request on a vision-language container no longer stops on the Triton branch.** A build that declares
  no audio placeholder token stopped on it, though the request carried no audio; the Triton branch now reads the
  placeholder of a modality only for a request that carries it, as the PyTorch branch does.
- **A machine whose cards are not all one model starts on every card.** Its first launch measures the memory-pool
  facts of each card model on a card of that model; before, the cards of the other model were left without them and
  every allocation on them was refused, on every run.
- **A 7B language model run on a 16 GB card with the PyTorch engine no longer runs out of memory on its first
  request.** Its decode cache, the positions the request asks for included, and a served session's window with it,
  take only the memory above the reserve the engine keeps for the allocator; a request whose cache does not fit there
  is planned another way before anything is loaded, or refused by a sentence naming the positions and the room.

- **Six Apple kernel settings re-measured with a corrected timer.** Results were correct; the choice of the fastest setting was not proven.

### Upgrade note

- **Containers built with this engine need engine 0.6.17.** The container builder writes into each container's
  manifest the NeuroTax version of the engine it builds with: 5.1 with this release. An engine of 0.6.16 or older
  reads exactly NeuroTax 5.0 and refuses such a container by name; install 0.6.17 to run it. Containers built for
  5.0 load in 0.6.17 unchanged.

### Known issues

- In a served conversation an answer continued from the cached context can differ from the same answer computed
  fresh; not fixed in this release.
- On the Triton branch on our NVIDIA test machine, turn 5 of one served test conversation was judged wrong; the cause
  is not determined; it is not new in this release: the published 0.6.16 gave the same wrong fifth turn in 3 of 6
  fresh launches on that machine.
- On Metal with cold caches the chunked gated delta rule can return a wrong value; present in nbxtensor 0.1.10 and
  0.1.11.
- One Granite fresh answer differs in wording from 0.6.16; both coherent; cause not determined.
- On a machine with several cards the very first launch of a model can take much longer than announced: the
  first-launch measurement announced about 86 s took 761 s on two cards and 981 s on four; later launches are not
  affected.
- Kepler GPUs (K40, K80) are not supported yet.
- The native Windows install has not yet been run by us. Reports are welcome.

## [0.6.16] - 2026-11-15

With nbxtensor 0.1.8: a language model served on one NVIDIA card replays its decode as CUDA graphs by default, the
video models that decode their frames in a stream run under the Triton engine again, and `neurobrix run
--profile-kernels` shows where the GPU time goes on Apple GPUs.

### Added

- **`neurobrix run --profile-kernels` shows where the GPU time goes on Apple GPUs.** The run prints its kernels
  ranked by GPU time (and the copies as one row); `--profile-kernels PATH` also writes the whole table as JSON. Each kernel is
  timed on its own, so the table ranks kernels and the run is slower while it is measured; the answer is the same.

### Changed

- **A language model served on one NVIDIA card replays its decode as CUDA graphs by default.** On a container
  certified for NVIDIA cards the answer is byte-identical, and no setting is needed to turn it on any more.

- **A served conversation on Apple Silicon plans its prompt in chunks priced on the chip's own tables.** The serving
  session reads its chunk record and certified times under the chip's vendor profile, and a Mac's single memory pool
  is planned as the one cache it is, as on other hardware.

### Fixed

- **The video models that decode their frames in a stream (Wan2.1, Mochi) run under the Triton engine on a GPU**,
  where they crashed when the first stored frame state was released.
- **A model whose `tokenizer.json` splits text with Unicode categories, possessive quantifiers or line anchors
  tokenizes as its vendor does.** Its patterns are read with the meaning the vendor's tokenizer gives them (`\p{L}`
  and `\p{Letter}`, `\P{..}`, possessive and atomic groups, `\s` as Unicode white space, `^` and `$` per line); a
  property the engine cannot read is refused by name, never split another way.
- **A chat template that marks the assistant's turns with `{% generation %}` renders as its vendor renders it**, where
  it stopped at that tag before.
- **A GPU that no hardware profile describes is refused by name at once.** When the device also reports no
  architecture, the engine now names the device it could not place, instead of failing later on a profile called
  "None".
- **A hub that does not answer is said by name.** `neurobrix import` and `neurobrix hub` print the hub's address, why
  it did not answer (no connection, an HTTP error, a reply that is not JSON) and what to do, then exit 1: no call stack,
  and no download tried from another source.

## [0.6.15] - 2026-11-13

With nbxtensor 0.1.7: Kokoro-82M speaks with its own voice on the Triton engine, `neurobrix upscale` runs on every host as
`neurobrix run` does, `neurobrix import` installs only the container the hub states, and large models run and serve within
the memory their plan priced.

### Changed

- **A model larger than its card runs on the Triton engine within its plan.** When a model's layers stream from host
  memory, the weights loaded on the card from the start (embeddings, norms) count against the layers the card keeps:
  Qwen2.5-Coder-14B runs on one 16 GB V100.
- **Long served prompts run on the PyTorch engine with the memory their plan priced.** The check that a model's attention
  mask is the causal pattern runs once per prefill chunk, reading the mask in bands no larger than the mask itself:
  Qwen3-30B-A3B-Thinking and Qwen3-Coder-30B-A3B serve every request with `--compiled` on one 32 GB V100.
- **Kokoro-82M speaks with its own voice on the Triton engine.** A model built in float32 and run in half precision keeps
  float32 wherever its own forward keeps it, unless the model's calibration record measured that op safe in half: the
  voice's harmonic source (a running phase of thousands of radians) is computed whole, and the Triton engine's voice
  matches the vendor's reference render and the PyTorch engine's.
- **`neurobrix import` installs only the container the hub states.** The downloaded `.nbx` is checked against the
  sha256 the hub publishes for it, whatever host served the bytes; another archive is refused by name with both
  values, kept beside the store as `<name>.nbx.unverified` and never extracted.
- **`neurobrix upscale` chooses its engine as `neurobrix run` does**, on every host: the same `--compiled`,
  `--sequential`, `--triton`, `--triton-sequential` flags, the PyTorch engine where it is installed and the Triton engine
  where it is not when no flag is given, said on the launch line. On a host without a GPU, `upscale` runs an upscaler on
  the PyTorch engine as `run --input-image` does. `--mode` stays accepted as the same choice.
- **A language model split across two cards scores every sequence of a batch.** When the last layer and the output head
  sit on different cards, each sequence's last position reaches the head through the tensor library's card-to-card
  transfer, laid out per sequence.

## [0.6.14] - 2026-11-13

With nbxtensor 0.1.6: served multimodal and vision-language models hold a whole conversation on the Triton engine, and the
voice reads numbers and names as written.

### Changed

- **The voice reads every number and name as written.** Kokoro-82M now writes out numbers, years, versions, decimals,
  ordinals, percentages, currencies, units and known names before it speaks them ("a graphics card from 2017" is read
  in full); a character it cannot say is refused by name.
- **Each served build answers the modes it was built for.** Janus-Pro-7B built for images serves image generation; a
  request for a mode the container was not built for is refused by name, over HTTP as on `neurobrix run --mode`.
- **A served multimodal model keeps one copy of its weights for its whole life.** Janus-Pro-7B serves image after image,
  and any request after them, from the language model loaded at start.
- **Served vision-language models hold a conversation on the Triton engine.** Ming-Lite-Omni-1.5 and the models on the
  same path keep their attention cache across requests, so every turn is answered over its full context.

## [0.6.13] - 2026-11-12

With nbxtensor 0.1.5: the Triton engine on Apple GPUs several times faster, and the engine's remaining tensor work moved
into its library.

### Changed

- **Triton models on Apple GPUs run several times faster.** nbxtensor runs each compiled kernel on its own Metal stream,
  in order, and waits for the GPU only where a result is read, instead of after every kernel. Measured on an M4 Pro,
  outputs byte-identical: TinyLlama 1.1B, 256 tokens, 46.2 s -> 8.1 s; granite-3.1-1b-a400m (mixture of experts), 128
  tokens, 22.5 s -> 4.7 s.
- **The engine is lighter: its tensor work is nbxtensor's.** The mixture-of-experts layer, the tiling engine's tile
  reads and blends, the allocator's deferred frees and release order, device and storage measurements, the samplers'
  arithmetic, the speech-to-text decoder's joint network (now on the device), the certification harness and the
  census's stand-in device all live in the library now; the engine calls it. 83 477 -> 80 938 code lines
  and 321 -> 172 places doing tensor work in the engine (measured, 0.6.11 -> 0.6.13), outputs unchanged.
- **A tensor handed from PyTorch to the Triton engine** (an input image, a conditioning, a tokenizer's ids) **arrives as
  the values it shows**, on every backend: a bfloat16 tensor on the CPU, a tensor on an Apple GPU in the image and video
  flows, and a non-contiguous one (an image in channels-last order), copied in the order it shows.

## [0.6.12] - 2026-11-12

With nbxtensor 0.1.4 unchanged: a large mixture-of-experts model served on one 32 GB card holds a whole conversation.

### Changed

- **A large mixture-of-experts model served on one 32 GB card answers every turn of a conversation.**
  deepseek-moe-16b-chat served with the Triton engine on one V100-32GB: the plan sizes the served context beside the
  engine's freeing queue, and a model that leaves no room for both keeps its experts in host memory behind a cache on
  the card, as on a 16 GB card.

## [0.6.11] - 2026-11-12

With nbxtensor 0.1.4 unchanged: the package carries every certified-settings table, and a missing one is named.

### Changed

- **The package carries every census table.** The wheel and the source archive hold the census tables, chunk records and
  refused-settings registers (the `.jsonl` files), so a served session on an installed engine finds the certified
  prefill chunk of its model. A release is built only when every file the engine tracks is in the built packages.
- **A missing census file is an error naming it**, never an empty table: a certified machine whose census files are
  absent is told to reinstall neurobrix; a machine or memory class that has no census is said so.

## [0.6.10] - 2026-11-12

The library takes back what is its own: nbxtensor 0.1.4 holds the engine's replay, its mixture-of-experts store and its
tensor helpers, and the engine calls it; plus long prompts tokenized in linear time and a server that reuses what this
machine already measured.

### Removed

- **The terminal coding agent (`neurobrix chat --agent`, `neurobrix run --mode agent`) leaves the engine**, with its
  flags (`--workdir`, `--max-turns`, `--bash-timeout`, `--allow-network`, `--approve-all`, `--yolo`,
  `--transcript-dir`). Coding agents will be their own project (NBX Code, on the roadmap), speaking to
  `neurobrix serve` through the OpenAI-compatible API, where forced tool calls stay honoured.

### Changed

- **`/v1/audio/speech` without a `voice`, for a model that ships several and declares no default, is a 400 naming
  `voice` and the voices**, before anything runs.
- **A new server process reuses the kernel settings this machine already measured**, for every kernel it loads: those
  loaded before the first computation and those a server loads at its first request (the paged attention of a
  conversation, the decode kernels of a mixture-of-experts model), so its first answers come without measuring again.
- **`neurobrix run` refuses by name a prompt longer than the model's context**, before anything loads, with the prompt's
  token count and the model's context, as `neurobrix serve` does.
- **A run whose card reports its error late exits with that error named**, rc 1 (`--compiled` on a Mac: a device-side
  index error reported at exit).
- **`neurobrix run --turns` states each turn's own timings**: every turn's `[Timings]` line gives that turn's time to
  first token, load time, rate and time per token.
- **A long prompt to a Llama-tokenizer model is tokenized in linear time, with the same tokens.** TinyLlama's
  12 265-token prompt: 25.7 s -> 0.03 s (4 078 tokens: 3.0 s -> 0.01 s), on every platform, in `run` and `serve`.
- **A model with thousands of added tokens reads a long prompt at full speed, with the same tokens.** orpheus (28 940
  added tokens), a 34 880-character prompt: 43.6 s -> 0.02 s, in `run` and `serve`.
- **`serve` keeps a bounded tokenizer cache.** A Llama-tokenizer model's prompt is one word for the tokenizer; the cache
  holds words under 256 bytes, at most 10 000, as the reference library's does. TinyLlama, 50 distinct 32 276-character
  prompts: 30.9 MiB held -> 0.0 MiB, the same tokens.
- **A driver error at start-up on a machine with several cards is said at once**: when the driver cannot answer which
  cards can read each other's memory, the run stops there, naming the call, the card and the driver's status.

## [0.6.9] - 2026-11-12

With nbxtensor 0.1.3 unchanged: a served mixture-of-experts model answers every turn of a conversation, and the server
reads GLM's and Mistral's tool calls, renders chat templates as their vendors do and answers each streamed request with
its own status.

### Added

- **Two more tool-call formats in the server: GLM's and Mistral's.** A model whose chat template writes
  `<tool_call>NAME<arg_key>…</arg_key><arg_value>…</arg_value></tool_call>` (GLM-4.7-Flash) or
  `[TOOL_CALLS]NAME[ARGS]{…}` (Devstral Small 2) now has its calls returned as `tool_calls`, streamed or not. Each
  format is read from the template's own markers, as before. A forced call (`tool_choice: "required"` or a named
  function) is written in the form the parser reads back. Mistral's `[ARGS]` is a special token in its tokenizer, and
  the decode keeps it. A call that does not read as one is kept in `content`, whole. Tested against each vendor's own
  template: a call it writes reads back the same. After a thinking model's reasoning, a forced call or a JSON answer
  now starts with what the model's own template writes there (nothing for GLM-4.7-Flash; the two new lines of Qwen3's
  templates, as before), read from the template. The models themselves join the catalogue when their
  containers are built.

### Changed

- **A streamed request that stops before its first token answers with its own status.** The OpenAI-compatible server
  opens the event stream with its first event; an error before it is a plain JSON error with its status (`500` for an
  engine error). An error after tokens have streamed is an event in the stream, as the protocol requires.
- **A served mixture-of-experts model answers every turn of a conversation.** When its experts stream from host memory
  (one card too small to hold them all, e.g. Qwen3-Coder-30B-A3B on one 32 GB card), the server sees every change the
  decode made to the card's experts before a turn is read. Measured on a five-turn conversation: the answers are
  byte-identical to the same server run without its fast decode path.
- **A chat template renders the prompt its model was trained on.** Templates render in the environment their vendor's
  reference uses: `tojson` as `json.dumps` (characters as written, `ensure_ascii=False` honoured, as GLM-4.7-Flash's
  template passes it), the keys in the order the request gave them, `{% break %}` and `{% continue %}` as tags. A
  request's tool schemas and past calls reach the model as sent. The renderer is sandboxed: a template is data inside a
  container, and it reaches no Python object. Measured on the catalogue's 17 chat templates over one conversation with
  tools: 8 render differently from 0.6.8 and all 17 render; with no tools, all 17 render byte-identically. The new
  environment with 0.6.8's filter put back gives 0.6.8's text exactly, in all 34 renders, so the filter is the only
  difference.

## [0.6.8] - 2026-11-11

With nbxtensor 0.1.3: a mixture-of-experts coding model served at full speed request after request and spread over two
cards, a dense model split over two cards, and a model streamed layer by layer on a small card.

### Changed

- **A served mixture-of-experts model keeps its full speed from request to request.** `neurobrix serve` on a model run
  through the expert store (experts larger than the card): a decode step replayed from its recorded plan puts the dense
  weights back on the card first, and a request's later tokens bind the weights once. Measured on Qwen3-Coder-30B-A3B,
  one 32 GB card, three successive requests to one server: 0.067, then 0.057 s a token (17.7 s -> 0.057 s a token from
  the second request on).

- **An answer ends with its last sentence.** Through the OpenAI-compatible server, a bare opening tool-call marker
  (`<tool_call>`) written after the last sentence of a turn is left out of the content; a block with a body that does
  not read as a call is returned whole, as before.

- **A mixture-of-experts model whose plan spreads it over two cards runs on the Triton engine.** When the plan holds the
  whole model on two cards and a layer's experts sit on both (Qwen3-Coder-30B-A3B on two 32 GB cards), each card reads
  its own experts at their place, through nbxtensor 0.1.3's pointer tables, and the shares are added per token. The
  decode cache is sized against the part of the first card a component may hold, beside what that card already holds, on
  both engines.

- **A dense model split over two cards runs on the Triton engine.** GLM-4.1V-9B-Thinking on two 16 GB cards hands its
  tensors from card to card, through nbxtensor 0.1.3's expandable pool.

- **A model streamed layer by layer on a small card answers right.** TinyLlama on a 1 600 MB card, Triton engine: a
  replayed run mirrors exactly what its recorded run moved - the positions and the attention calls - so every layer's
  keys and values land in their own place.

- **The engine's messages speak of building containers.** A refusal or an error that named how a container was made
  says "build" where it used another word - "its build-time value", "a container built for --mode image", "rebuild its
  container": 77 messages reworded. No behaviour changes; a script that matched the old text of a message must follow.

## [0.6.7] - 2026-11-11

With nbxtensor 0.1.2: on Apple, every pinned address resolves inside its own buffer, and the expert store places its
tables on the card it names.

### Changed
- **Apple: the copying expert store reads every expert from its own buffer.** nbxtensor 0.1.2's Metal driver answers an
  address read through a pinned table from a buffer that covers it, and refuses by name one that none covers (its
  [changelog](https://github.com/NeuroBrix/nbxtensor/blob/main/CHANGELOG.md) has the mechanism). That store copies
  experts into an arena; on Apple the engine builds a unified device's store, which binds its experts in place. With the
  published 0.6.6 through `neurobrix serve`, on the two plans the mixture-of-experts model that fits a 24 GB Mac takes
  (resident, and streamed layer by layer), all two million pinned addresses observed resolved inside their buffer; the
  expert-store plan's models (31 GB) are beyond that Mac. CUDA is not concerned.
- **The expert store keeps its residency on the card where the backend's kernels read device addresses taken from the
  host** (CUDA and HIP): the backend answers that question by name, and the strategy asks it.
- **The Triton expert store places its five device tables on the card it names**, at the upload
  (`NBXTensor.from_numpy(..., device=)`); a test reading the code's syntax tree holds every upload to that form, a
  device held in a variable included. No result changes.

## [0.6.6] - 2026-11-11

### Changed
- **A long prompt sent to `neurobrix serve` is read several times faster on the PyTorch engine.** The daemon takes the
  largest slice of the prompt its memory plan holds without giving up anything it keeps on the GPU (128 tokens a slice
  in 0.6.5). The working memory a slice needs - it grows with the slice and with everything already cached - is one
  reserve the plan states and the engine keeps to, and the plan chooses the slice with it. Measured on two V100-32GB
  with Qwen3-Coder-30B-A3B: a 19 931-token prompt answered in 42 s instead of 322 s, a 79 931-token one in 9 min instead
  of 39 min, same answers. Starting the daemon takes up to six more planning passes - about four minutes for that model.
- **A prompt longer than the GPU's cache is read faster**: the part of a long prompt beyond the card's cache passes back
  through the GPU block by block (same result), within the reserve above. On the 79 931-token turn measured on two
  V100-32GB this takes off the CPU about half of each chunk past the card's 65 664 positions.
- **Reading a long prompt takes less GPU memory on the PyTorch engine**: each slice of the prompt reads the cached keys
  and values as stored, without a copy per attention head.
- **Intel Gen12 graphics and Wildcat Lake device support** (hardware reports welcome): Tiger Lake, Rocket Lake, Alder Lake, Raptor Lake, DG1 and Wildcat Lake chips are described as
  devices when their Level Zero runtime is installed (the compile target's name does not change the compiled kernel:
  measured). Without the runtime they are named with what to install, and the model runs on the CPU. Gen9 to Gen11
  graphics are refused by name, under their own reason from the compute runtime.
- **An Intel GPU that refuses at run time is said by name, and the model runs without it** (hardware reports welcome): when the Level Zero driver says
  the chip cannot do what was asked (a kernel it does not build, an unsupported feature or version), `neurobrix run`
  prints the refused call and the driver's reason (with its build log), remembers that chip model (its PCI id) as
  refused under that driver and nbxtensor version, and starts the request again once, planned without it (on the CPU
  when it was the only device), saying so in its first line and in the plan; `neurobrix serve` loads the model again
  once the same way (a request that met the refusal is answered with it and can be sent again). With `neurobrix run`, a
  profile given with `--hardware` is never replaced: the refusal says what to do (`serve` started with one answers the
  request with the refusal). Any other error (a lost device, memory) stays the run's own, named. Another driver or
  nbxtensor version tries the chip again. `neurobrix doctor` shows the label and what was refused; the new "Intel GPU
  report" issue template collects what happened on your card.
- **The grammar engine's source lives in its own repository only**,
  [NeuroBrix/nbxgrammar](https://github.com/NeuroBrix/nbxgrammar): the copy under `rust/` is gone from this one, and a
  source checkout uses the `nbxgrammar` wheel `pip install` brings, as an installed neurobrix does. The version
  installed with neurobrix is nbxgrammar 0.1.1 (pinned exactly, on the same five platforms): the same masks and the
  same speed as 0.1.0, see its [changelog](https://github.com/NeuroBrix/nbxgrammar/blob/main/CHANGELOG.md).
- Follows nbxtensor 0.1.1. Internal, no change of result: the rules that decide what constrains a chat request's
  answer (a JSON schema, a forced tool call) are grouped in one place, every request answered exactly as before (400
  combinations compared); the Triton engine's long-prompt path and its table of host expert addresses name the GPU
  they place data on in the call that places it.
- **NeuroBrix holds memory only on the GPUs its plan uses.** On a machine with several GPUs, a run's contexts and memory
  sit on the plan's cards alone, on both engines (about 300 MB left free on every other GPU; 306 MB on a V100 with the
  PyTorch engine): synchronisations name the plan's devices; the runtime's growth is read on the profile's cards; what
  crosses GPUs - a model's intermediate states - passes through host memory (since PyTorch 2.10, a tensor copied from
  one GPU to another initialises every visible GPU); the memory planner reads the driver's own tool; the weight loader
  prepares its uploads on the GPU written; and, without `--hardware`, the look NeuroBrix takes at the machine's GPUs at
  every launch touches none of them (what the runtime sees and takes on each GPU is read once, in a separate short
  process, when the generated profile is written or completed). Measured on four V100: a model across GPUs 2 and 3 holds
  memory on 2 GPUs (4 in 0.6.5); a model on GPU 2 of a two-GPU profile on 1 (2); without `--hardware` and two GPUs
  visible, a model planned on one on 1 (2). Results unchanged; a long prompt on a model split across two GPUs reads
  about 8 % slower (45.6 s against 42.3 s for 19 931 tokens), decoding is unchanged.
- **`neurobrix serve` plans memory for the request it will get**, by the same rule as `neurobrix run`: one item per
  request, doubled only where the model's guidance is in force, in the dtype the container declares - a chat model for
  one prompt, an upscaler for one image.
- **The memory plan reserves the projection onto the vocabulary for the last token only**, as both engines compute it:
  1.2 MB less per prompt token for a 151 936-token vocabulary, so a long prompt given to `serve` or `run` keeps the
  model's weights on the GPU. (A scoring request, `--set global.score_mode=1`, computes every position and is planned
  so.)
- **A chat model's output layer is counted once in the memory plan** on the PyTorch engine, as the engine holds it: a
  sixth of 0.6.5's reservation for a 151 936-token vocabulary.
- **A model has one name everywhere, and every message says it.** After `neurobrix import`, `run --model` with another
  name that leads to the installed model - its folder name, or the name typed at `import` when the hub records the model
  under another one (`Efficient-Large-Model/Sana_1600M_1024px_MultiLing` is
  `Efficient-Large-Model/Sana_1600M_1024px_MultiLing_diffusers`) - answers with one message naming the name to use. The
  "installed models" list prints the names `--model` accepts, and `import` says when the hub's name is not the one
  typed. Every model name in the documentation's commands is the name `run` accepts (the benchmark's commands, the
  guides' serving and removal examples, the upscaler table, and `neurobrix remove --help`).
- **`--reference-audio` and `--reference-image` are refused by name**, before anything loads: cloning a voice from a
  recording and conditioning on a style image are not wired in this version, and the command says so.
- **The "First launch on this machine: measuring it once" line is said at the first launch only.** A weight reload rate
  is kept from three reloads in a row that agree within 5 %; a later launch that has none kept yet for the model's
  stored weights (a machine that was not quiet, or weights of a kind the machine has not reloaded yet) says what it
  does: it measures the weight reload rate for that model's stored weights.
- **An older automatically generated hardware profile is completed at the next launch**: the two measured figures added
  since it was written (the GPU memory the runtime sees, and what the runtime itself takes on the card) are measured and
  added to the generated profile. A profile you wrote yourself is never modified.

## [0.6.5] - 2026-11-10
### Added
- **A served session states its context ceiling and reaches past the card into host memory**: `serve` prints "served
  context: up to N positions a session (... on the card + ... in host memory ...)" at start; past the card's KV cache
  the oldest pages move to host memory and decoding goes on (exact); a request longer than the ceiling is refused before
  it runs with the OpenAI error `400 context_length_exceeded`, naming the ceiling.
- **Constrained decoding on the OpenAI API: `response_format: json_schema`, `tool_choice: required` or a named function,
  `parallel_tool_calls: false` with a forced call**: the model can only write what the schema or the template's
  tool-call format allows, at every token, on both engines. JSON Schema: objects (properties, required; no other
  properties are generated), arrays (items, minItems, maxItems), strings, numbers, integers, booleans, null, enum,
  const, anyOf whose alternatives start differently, $ref into $defs; any other constraining keyword is refused by name
  (400), never ignored, and annotations (title, description, default, examples, ...) are read as annotations. A
  reasoning model answers after its reasoning ends, never inside it. `parallel_tool_calls: false` without a forced call
  is refused by name. Tool calls follow the format the model's chat template defines (`<tool_call>` JSON, Qwen3-Coder's
  XML, granite's list). The grammar engine is NeuroBrix's own, the `nbxgrammar` package (Rust, std only), installed with
  neurobrix where a wheel of it exists (Linux x86_64 and aarch64, macOS arm64 and x86_64, Windows x86_64); elsewhere
  these requests answer 501, by name.
- **A served conversation that leaves the KV cache comes back from host memory**: when another conversation takes the
  daemon's cache, the whole pages the first one held are parked in host memory and copied back when it returns, so its
  next turn prefills only what is new; the answers are the same tier on or off. The host memory it may hold is bounded
  by what the profile leaves (installed RAM less the system's share less the plan's host side), grown one conversation
  at a time, page-locked on a discrete card and pageable on unified memory; `serving.kv_host_tier_mb` (system.yml) caps
  it, 0 turns it off. The OpenAI usage reports the reused positions as `prompt_tokens_details.cached_tokens`.
- **An `embedding` model family and `/v1/embeddings`**, ready for the first embedding model: the vectors are the
  model's last hidden states pooled as its container declares (mean over the kept tokens, the first token, or the last
  token; normalised or not; its dimension); `input` a string or a list of strings, `encoding_format` float or base64,
  `dimensions` only the model's own. No model of the catalogue is an embedding model yet: the route answers every other
  family with a named refusal, and no vector is ever derived from a chat model.

### Changed
- **Contributions are made under the NeuroBrix Contributor Assignment Agreement** (docs/legal/ of the neurobrix
  repository, an individual and an entity version): signed once by a comment on the first pull request, for every
  NeuroBrix project; the `NeuroBrix CLA` check on every pull request says who has yet to sign. CONTRIBUTING.md explains
  it.
- **The hub's official address is neurobrix.org**: `neurobrix hub` and `neurobrix import` reach `https://neurobrix.org`
  by default, and the CLI texts, README and project URLs name it; the documentation is at docs.neurobrix.org, and the
  contact addresses (security, conduct, contributors, models, partners, the authors' e-mail in the package metadata) are
  @neurobrix.org. `NEUROBRIX_REGISTRY` still overrides it; the 0.6.x versions already installed keep working, the API
  under neurobrix.es stays served.
- **A long served prompt is prefilled in chunks on the compiled engine**: chunks of the rows the plan prices (128 for
  Qwen3-Coder-30B-A3B), so a prompt of 80 000 tokens never asks a 6 GB causal mask in one pass; it reaches past the
  card's cache into host memory and is answered: 39 minutes on two V100-32GB (625 chunks, the host's share of the
  attention included).
- **A mixture-of-experts language model on two cards runs at the cards' speed, served or run**: on two V100-32GB the
  plan holds the routed experts on both cards - Qwen3-Coder-30B-A3B decodes at 0.33 s a token through `run` (6.7 s a
  token with every block streamed from host memory). A served session keeps the model loaded between requests (a
  64-token answer: about 170 s -> 55 s), and its context cache is sized after the room the experts need (served: about
  31 s for 64 tokens; a served context of 65 664 tokens on two V100-32GB, with the experts on the cards). A hardware
  profile that does not state a card's measured runtime total and context is refused by name.
- **`neurobrix run` against a daemon ends at the daemon's answer**: when the daemon serving the asked model answers an
  error, that answer is the run's (exit 1). The daemon shows the model by its one name (`serve`'s line, `chat`'s
  status), and a socket path longer than the operating system's AF_UNIX addresses hold is refused naming the path and
  `NEUROBRIX_HOME`.
- **A video's VAE streamed in time returns each chunk's freed memory to the device**, chunk after chunk, so a first
  compiled run on an Apple GPU keeps its first plan (mochi-1-preview: 331 s -> 239 s). No output changes.
- **`neurobrix import` finds a model already installed from the same container**, by the container's sha256 the hub
  serves: the name record keeps it at install, and an entry installed under its container's own name is found before
  any byte is fetched. `--container FILE.nbx` installs from a container the machine already holds (or records the name
  of the entry installed from it), verified against the hub's sha256 before anything else is answered (a file of
  other bytes is refused naming both sha256, even when the model is already installed); nothing is downloaded and
  `--no-keep` never deletes that file.
- **A laptop with an NVIDIA card names its integrated GPU**: the detection goes through every backend, so an integrated
  Intel or AMD GPU beside an NVIDIA card is in the profile with its platform and the reason it is not planned (Intel's
  own reason for its chip, else: a plan runs one vendor's backend), and the NVIDIA card is planned as before.
- **A hybrid CPU's performance and efficiency cores are told apart on Linux and Windows**, as on macOS: Linux reads the
  kernel's hybrid PMU lists (`/sys/devices/cpu_core/cpus`, `cpu_atom/cpus`) and counts physical cores, Windows reads
  each core's efficiency class; the profile carries `performance_cores` and `efficiency_cores`, and the host's compute
  threads are its performance cores.
- **A request served by `neurobrix serve` re-plans after a device out-of-memory, as `run` does**: the component
  concerned is re-planned once on the memory really free and run again, the finished components' outputs kept, and the
  daemon then serves under the new plan (said in its log).
- **`neurobrix doctor` names macOS 14's Accelerate without thread control**, as `python -m nbxtensor doctor` does: the
  CPU pool's threads may each use Accelerate's own threads there, and `VECLIB_MAXIMUM_THREADS=1` is the user's choice.
- **A model whose output format the engine cannot resolve is refused by name on the warm path too**: the daemon and
  `neurobrix run` against a running daemon resolve the family's output format as the cold path does, so an image or an
  audio answer comes back as one, and a daemon that states no family is refused with the command that restarts it.

## [0.6.4] - 2026-11-09

### Changed
- `python -m nbxtensor install-metal` installs the macOS 14 wheels and CPython 3.10-3.13 that 0.6.3 announced, and the
  Triton engine runs on macOS 14: its CPU pool works without Accelerate's macOS 15 thread API (nbxtensor 0.0.9). Proven
  with Accelerate's macOS 14 BLAS simulated on a newer macOS (TinyLlama, whisper and Sana outputs equal by sha) and with
  all 238 Metal kernels of those three models compiled for macOS 14's Metal language (Metal 3.1,
  -mmacosx-version-min=14.0); no macOS 14 machine has run this release yet.
- The first launch with the Triton engine times a reload that holds a zero-size constant (Sana 1024's text encoder on a
  fresh machine): that constant's bytes are read through its count.

## [0.6.3] - 2026-11-09

### Added
- **An OpenAI-compatible HTTP API on `neurobrix serve`** (`--http`, default `127.0.0.1:8765`, from
  `config/system.yml`): `/v1/models`, `/v1/chat/completions` (streamed as Server-Sent Events, with tool calls parsed
  on the server from the format the model's own chat template declares, and a thinking model's reasoning in
  `reasoning_content`), `/v1/completions`, `/v1/images/generations`, `/v1/audio/speech` and
  `/v1/audio/transcriptions`, each served when the loaded model's family has that flow. It is the same daemon as the
  Unix socket - one model, one queue, one inference thread for both - so an OpenAI client and `neurobrix chat` share
  the warm weights. A parameter the engine does not honour (`stop`, `logprobs`, `n` > 1, a forced `tool_choice`, ...)
  is refused by name in the OpenAI error object, never ignored; a request beyond `serving.http_max_queued` waiting
  ones gets 429; an address other than loopback needs `--api-key-file`; a port already taken is refused naming the
  process that holds it. `/v1/embeddings` answers that no installed family declares an embedding output.
  Constrained decoding (a forced `tool_choice`, `parallel_tool_calls: false`) and embeddings are served from 0.6.5.
- **`neurobrix run --turns FILE`**: a JSON list of user messages played as one chat session through the same session
  code the daemon runs, each answer printed with the tokens its turn matched and prefilled - a multi-turn
  conversation validated through the entry point.

### Changed
- **A model has one name, its hub name** (`<org>/<name>`): `neurobrix import` records it beside the installed model -
  also when the model is already installed, without downloading - and `--model` (`run`, `serve`, `upscale`), `remove`,
  `neurobrix list` and the HTTP API use it. For a model whose name is recorded, the short directory name is refused,
  naming the hub name; there is no second name. A model installed before 0.6.3 keeps its directory name until `neurobrix
  import <org>/<name>` is run once for it, and `list` and every use say so in one line. `list --json` is schema 2:
  `name` is the one name, `entry` the directory. `calibrate`, `drift` and `inspect` take the one name too, and the
  documentation's examples use it.
- **Attribution**: author, maintainer and copyright holder Hocine Benkelaya (contact@neurobrix.org); a NOTICE file
  ships beside the LICENSE (supported and funded by Neural Network Holding Ltd, commercial distribution by WizWorks OÜ).
- **The PyTorch engine's memory reserve on a device whose runtime growth is measured is that measure**: where the
  compiled engine's growth during a run is a fact (measured for the model, or declared by the device's vendor file), it
  is the one reserve the plan keeps - the fixed private reserve is not taken a second time, and a component may use the
  whole budget instead of a fixed 92 % of it. Devices without the fact are planned as before.
- **A command prints what its user needs, and nothing else.** stdout carries the result only - the generated text, the
  transcript, `SAVED: <path>`, the table - and stderr a few status lines: the engine in use, the run time, a line when a
  first launch measures the machine once, a warning, an error in one line with its remedy. A successful `run` prints its
  2 or 3 lines of result (45 to 50 lines in 0.6.2); `import`, `hub`, `list`, `doctor`, `serve`, `chat` and `stop` print
  without banners, separators or an echo of the request, and `--help` lists the user's commands only (`--help -v` adds
  the developer ones). The engine's developer lines - the plan, the loaders, the replay, the kernel directory, the
  `[Timings]` and `[Peak]` lines - are shown with `-v` / `--verbose`, an error's full Python stack with `-vv`, both with
  `NBX_LOG=debug`; `import neurobrix` and `import nbxtensor` stay silent and install no logging handler. A serving
  daemon's log keeps every line.
- **`--json` prints its record on one line**; the content is unchanged.
- **The CLI reference is generated from the command-line parser**: `docs/reference/cli.md` is written by
  `tools/cli_reference.py` from `neurobrix`'s own parser - every command, the developer ones marked, every flag with its
  default and help - and a test holds the page and the parser equal. The sampling order, what a command prints, the
  storage layout and the debug variables are in `docs/cli_usage.md`.
- **`python -m nbxtensor install-metal` reuses the pinned Metal wheels already installed** (131 MB) and says so in one
  line.
- **The engine requires nbxtensor 0.0.8**: the paged KV cache, its page bookkeeping, a chat session's cache record and
  the prefill chunk's whole-page attention now live in the tensor library; the engine keeps the decisions (when a
  request is a session's turn, which chunk Prism plans).
- **The kernel census keys a chat session's later turns**, so a session's second turn runs under `--certified-only`: a
  turn after the first attends over the cached conversation, and the census derives those attention settings for the
  session's chunk (or, before Prism has chosen one, for every chunk-size candidate) at every cached length in whole
  cache pages up to the session's reach, and records for each candidate the settings Prism prices it from. Until a chunk
  is chosen, a later turn longer or shorter than a candidate names its missing setting.
- **Prism chooses a chat session's prefill chunk**: a session's turns can prefill in chunks of a fixed size, so a turn
  served from its cache gives the same bytes as the same conversation prefilled together. Prism picks the size from
  the certified kernel times of each candidate (whole cache pages, up to the prefill a session's plan prices), the
  cheapest whose kernels are all certified; with none certified a turn prefills in one chunk, and `--explain-plan`
  says why (`prefill_chunk_reason`). A one-shot `run` still prefills in one pass. The pricing asks the code generator
  once per plan.
- **A chat turn prefills only its new tokens**: the KV cache now belongs to the chat session (`serve` + `chat`,
  `complete`), on both engines. Each turn matches the conversation's token IDs against what the cache already holds
  and prefills only the rest (TinyLlama, a 421-token second turn: 158 rows prefilled instead of 421). A continued
  prefill attends over the cached keys read back as whole cache pages, so with a planned prefill chunk
  (`KVCachePlan.prefill_chunk`) a turn served from the session gives the same bytes as the same turns prefilled
  together. A daemon holds one model and one conversation's cache; its host tier comes in 0.6.5.
- **A conversation past its ceiling is refused, never summarised**: the session's ceiling is the plan's (its
  `session_reach`, else its KV cache), not the container's `max_length` or 4096. A turn that would pass it is refused
  with the ceiling and the plan fact it comes from; older turns stay whole, a tokenizer without a chat template is
  refused, and `/context` shows the exact token count, the ceiling and the tokens the cache holds (`tokens`,
  `cached_tokens`, `last_turn`; `estimated_tokens` is removed). The `chat` reply's `summarized` field is always `false`.
- **granite-3.1's tool calls are read**: its template's format, a marker then a JSON list, is parsed whether the marker
  comes as its special token or as plain `<tool_call>`.
- **A daemon serving a model that reloads its weights per request holds one copy of them**: the previous request's copy
  is released before the next request loads its own, so a daemon serving Qwen3-Coder-30B (58 GB of weights) holds one
  copy of them in host memory.
- **A daemon that stops says so**: an abnormal end writes every thread's stack to the daemon's log, and `neurobrix stop`
  names a daemon that was killed outright (which leaves no line of its own), with where its log is.
- **`neurobrix autotune certify --reprove-generator` adds its proof beside the others**: a certified directory re-proven
  under a new code generator keeps every entry's earlier proofs, and each generator is served its own certification, the
  published build included. `tools/certified_rename_generator.py`, `tools/migrate_conv_fp16_key.py`,
  `tools/merge_certified_class.py` and `tools/reproof_coverage.py` read every proof of an entry.
- **A run whose component meets a device out-of-memory re-plans it and goes on**: in `python -m neurobrix run`, on both
  engines, the run records the memory growth it measured, releases the device's cache, asks Prism for a plan again with
  that measure in force and runs the component again, keeping the outputs of the components that already finished (a
  video model's latents before its VAE); one warning line names the component and which plan replaces which. A component
  is re-planned once; when the new plan is the same or Prism refuses, the run stops with that refusal named. A first run
  on a new machine (mochi-1-preview on an M4 Pro) completes at its first launch. In `neurobrix serve` such a request is
  answered with the named refusal and the daemon stays loaded (its re-plan comes in 0.6.5).
- **A laptop whose GPU no backend drives runs on its CPU**: the first launch reads the machine with what the operating
  system ships - the PCI bus on Linux, Win32_VideoController on Windows, no vendor tool - and names each GPU with its
  platform and whether it is integrated. An Intel GPU a backend can drive (Lunar Lake, Meteor Lake, Arrow Lake, Panther
  Lake, Arc, Data Center Max, through Level Zero) is described as the device states it; an integrated one as unified
  memory, planned as one pool with the host the way Apple chips are. Any other GPU (Tiger Lake, Alder Lake, Raptor Lake;
  any GPU whose driver is not installed) is refused by name with its reason, and the plan says so and runs on the CPU
  with every core of the profile (a Tiger Lake laptop with Iris Xe graphics runs this way); nbxtensor's Level Zero
  runtime counts only the GPUs it drives. On Windows the machine's memory is read through PowerShell when `wmic` is
  absent (Windows 11 24H2). On a Mac a GPU the engine does not drive is named from system_profiler and the engine runs
  on the CPU. A hybrid CPU's performance and efficiency cores are told
  apart on macOS (on Linux and Windows from 0.6.5), and on a laptop with an NVIDIA card the integrated GPU beside it is
  named from 0.6.5.
- **Every AMD GPU is planned with its real memory**, read from rocminfo's memory pools (stated in KB), from a 24 GB
  Radeon RX 7900 XTX to a 192 GB Instinct MI300X. An AMD APU (rocminfo "Memory Properties: APU": a Radeon 780M, a Strix
  Point or Strix Halo GPU) is described as unified memory, planned as one pool with the host like an integrated Intel
  GPU or an Apple chip; a GPU whose memory nothing states is refused by name.
- **`neurobrix serve` without `--hardware` serves on the GPU when it goes to the background on Linux**: the daemon
  resolves the machine's profile in its own process, after the fork.
- **`neurobrix import` of an installed model whose hub file carries a build stamp downloads nothing**: the check
  compares the installed model with the file's name without its stamp (28 GB saved for Wan2.2-I2V-A14B).
- **A mixture-of-experts model on an Apple GPU is planned with its expert misses priced**: a routed expert the store's
  cache misses is priced as the page-in it is, at the device's measured cold load rate, so Prism weighs the expert store
  against the other plans at its real cost (DeepSeek-Coder-V2-Lite).
- **A machine without a C compiler gets one line**: torch compiles some of its own kernels with Triton at their first
  use (torch 2.14.1 does it for `aten::bmm`), and Triton needs a C compiler to build them, which a slim container lacks.
  A run of the PyTorch engine there ends with one line naming the missing compiler, how to install one (`apt install
  gcc`), and `--triton`, whose engine needs none.
- **The first launch measures only what the requested model needs, and says so**: it times the weight reloads of the
  requested model's own stored types, and says in one line that this is a one-time measurement and how long it expects
  it to take, priced from what its first measure took on this machine. On a busy storage its reload probe reads
  serially, as the run does.
- **`import` of a model already installed downloads nothing**: the installed names are checked before any download, also
  when the hub record's name differs from the container's (`..._diffusers`; 9 GB saved for Sana).
- **`NEUROBRIX_HOME` (or `NEUROBRIX_CACHE`, `NEUROBRIX_STORE`) naming a directory that does not exist** is said in one
  line naming the directory and what to do, for every command, `--help` included (the full Python stack with `-vv`).
- **`doctor` with GPUs hidden by the environment** (`CUDA_VISIBLE_DEVICES=`) names the variable and how many GPUs the
  driver sees, says what each engine can run on (the CPU, or nothing), gives no torch advice, and exits non-zero only
  when neither engine can run (a torch that sees no CUDA beside a running Triton engine is advice, not a blocking
  problem).
- **`doctor` lists the GPUs the process can see**; the others on the host's PCI bus are counted as not visible here (one
  of four in a container given one).
- **A first run compiles without a Triton warning**: the masked-fill kernel gives `tl.where` a boolean condition (the
  compiled code is identical).
- **Cold serving / `run --turns`: a second request on a model released after the first computes as the first did**
  (Triton engine): a compile after the first keeps the precision contract the first compile resolved, so the model's
  calibration record holds and its activations keep their precision and speed; a model whose compile is kept binds again
  exactly the constants its first load held in fp32.
- **Cold serving / `run --turns`: a lazy plan's model is released through its plan at the end of each request**: a text
  model whose plan loads it on demand (a lazy or streamed plan) holds one load at a time, request after request, on a 16
  GB card as on a 32 GB one (deepseek-moe-16b-chat).
- **Cold serving / `run --turns`: the fp32 constants stay fp32 after a reload** (Triton engine). A component whose
  weights are released after a request and loaded again - every request after the first on a cold-serving plan (a lazy
  or streamed plan in `neurobrix serve`), each turn after the first of `run --turns`, any second request on one executor
  - binds the constants its plan holds in fp32 (normalisation weights) in fp32 again, under the plan's own precision
  contract, so every call reads them as they are and a replayed decode finds its slots (TinyLlama, the second turn of
  `run --turns`).
- **The kernel census writes no lock file into the package**: the table's write lock is taken on its directory and
  creates no file.
- **A prompt longer than the release gate's runs on certified kernel settings from its first run**: the plan states how
  far a session can reach on the device (`--explain-plan`: `session_reach`, within the model's declared window) and the
  census keys every prompt length from one token up to it. A saved plan keeps its KV cache's exact size and first
  request size when it is read back.
- **A language model's prompt is priced at its own length**: the prompt is counted by the flow's own rule (chat
  template, specials) and bound to the language model's sequence; the cache's prompt margin (128 tokens) is the bound
  only when a request states no prompt. A short prompt is priced below that margin, so a few plans of mixture-of-experts
  models grant their expert cache about a megabyte more.
- **Mixture-of-experts models on Apple GPUs stay within the expert cache Prism planned**: on unified memory the expert
  store reads a routed expert in place from the model's files, and the one-token decode path releases its pinned buffer
  over each expert it read before the store lets the pages go (DeepSeek-Coder-V2-Lite on an 18 GB Mac).
- **The macOS 14 Metal wheels (CPython 3.10-3.13) are published** at
  https://github.com/NeuroBrix/triton-ext/releases/tag/apple-v0.1.0%2Btriton3.8.0-macos14 and install by hand; in 0.6.3
  `python -m nbxtensor install-metal` installs the macOS 15 / CPython 3.12 build, and it selects the macOS 14 wheels
  from nbxtensor 0.0.9 (0.6.4).

## [0.6.2] - 2026-11-07

The Apple certified directory is complete under the published Triton build for Apple GPUs: 18 552 kernel settings are
certified, among them the settings 0.6.1 left to a first-run tuning, and the arena probe never tunes a kernel. The
kernels that compute a model on NVIDIA are 0.6.1's.

Eight Apple kernel settings are refused by size on an 18 GB Mac (the certifier's synthetic draw and its oracle do not
fit beside each other there): Real-ESRGAN x8's fp32 convolution at 8192 x 8192, Sana 4K's VAE convolutions, an RMS norm
of 16M x 128 rows, softmaxes of 25M x 1024 and 25M x 256 rows, and one bf16 convolution (48, 192, 480, 832). A model
that launches one of them tunes it once at its first run and keeps the setting; of the models the release trial runs,
Sana 4K is the one that does.

The Triton arena factor stays declared per hardware family (`vendors/family_facts.yml`): a measure on a user's machine
holds a fixed part and a part proportional to the activations, which one factor does not describe, so no measured
factor is written into a profile.

### Changed
- **The kernel certifier prices the size it draws**: on a unified-memory device (Apple) a key is drawn at the size its
  phase price fits, and the door before the draw prices that same size: the open element-wise class (its label, 68
  719 476 736 elements) is priced at the size it draws on an 18 GB Mac, not at its label.
- **The kernel certifier holds only what its oracle reads**: a row-windowed oracle (softmax, layer and RMS norms, group
  norm) reads three windows of rows; the draw is uploaded once and only its windows' rows stay on the host, which
  matters on a unified-memory Mac, where the draw and its device copy share one pool.
- **The Apple certified directory holds every setting the reference models launch on an 18 GB Mac but eight**: under the
  published Triton build for Apple GPUs, the 22 settings 0.6.1 tuned once at a first run and the second pass's are
  certified, 18 552 in all, with two of chatterbox's attention settings in the bf16 its run launches them in.
- **The arena probe never tunes a kernel**: run as a tool, it reads only certified kernel settings; a request that would
  need a setting the directory does not serve is the measure's bound, never a tuning at run time.

## [0.6.1] - 2026-11-07

A first run on a new machine ends with its result or a one-line message naming the cause, the package names none of the
project's machines, and the documentation says where NeuroBrix runs and how to start. The kernels that compute a model
are 0.6.0's: its final gate is carried, and five reference models through the entry point give the same outputs; what
changed is how a new machine starts (its first-run measures, its arena factor, its home), what the packages carry, and
Windows.

The Apple certified directory is proven again under the published Triton build for Apple GPUs (18 352 kernel settings);
a few Apple kernel settings for some models are certified in 0.6.2; until then they are tuned once at first run and
kept.

### Changed
- **The README and the documentation say where it runs and how to start**: Linux, Windows and macOS; on a Mac,
  NeuroBrix's Triton build for Apple GPUs (NeuroBrix/triton-ext); every `neurobrix import` example carries
  `--accept-license`, which the import asks of a model with a license.
- **The arena probe takes the device's refusal as its bound**: it measures the Triton arena's hold on the cache's
  smallest model by doubling its request while a prediction says the next fits; the largest request that fitted is kept,
  and the probe's own error is said by name.
- **A new machine's first run uses a declared Triton arena factor**: the factor is declared by the device's vendor file,
  else by its family (Apple 1.477, measured on an M4 Pro; NVIDIA 1.35, measured on Volta; AMD and Intel the NVIDIA value
  until measured), so a first run never probes it and Prism reserves the activation memory the machine needs from the
  start (on a fresh Mac the factor is about 1.5); a value an earlier first launch wrote into a profile is not read. The
  probe scales only what the priced request scales (a tool, until it is bounded to certified shapes).
- **A run starts on Windows**: the plan's resident term is read from the process's working set (GetProcessMemoryInfo),
  and a first-launch read-rate measure Windows cannot make (no way to read past its page cache) is declared unmeasured,
  so the run reads serially, said on its launch line. Written and tested with Windows simulated: the project has no
  Windows machine yet.
- **Text in UTF-8 on every platform**: a generated text written to a file, the vendor tokenizer files read at load, the
  agent's file edits and transcript, and the console output use UTF-8 where the platform's default code page is another
  (Windows' cp1252); a diagnostic dump's file name drops every character a file name refuses on some system; a stale
  install lock is asked of the kernel on Windows (signal 0 is Ctrl+C there).
- **The engine depends on nbxtensor 0.0.5**: a certified setting the library does not serve says why (another code
  generator, or another memory class).
- **A configured home is followed everywhere**: with `NEUROBRIX_HOME` set, the replay cache, the license acceptances,
  the hardware profiles, the calibration records, the render checkpoints and the serving daemon's files all follow the
  configured home.
- **`neurobrix doctor` on a Mac without PyTorch** says `pip install torch`, PyTorch's own macOS wheel.
- **The package names none of the project's machines**: the snapshots root is `~/hf_snapshots` (`NEUROBRIX_HF_SNAPSHOTS`
  overrides it); the census input records name the files they read relative to the engine's home (`home:`); the
  certified directory's proofs carry no host name (85 723 removed, and the certifier writes none).
- **A first run on a busy storage reads serially**: at its first launch the engine measures how many parallel reads the
  machine's model cache serves best; where no stable read rate is found (a storage another reader is using - a clean
  container whose cache is a network mount), the run reads serially, its launch line says so ("io workers: 1 for this
  run - ...; measured again at the next run"), and the profile keeps no count, so the next run measures again.

## [0.6.0] - 2026-11-07

The release that moves NeuroBrix's Triton engine onto nbxtensor (0.0.4). Its final gate ran the 49 catalogue models
through the entry point in both engines on both V100 card classes, every output judged by eye and every time in the gate
register; that gate is this release's benchmark, per model.

- **The Triton engine imports nbxtensor, not PyTorch**: `--triton` runs on nbxtensor, Triton and NumPy; PyTorch is an
  optional dependency, and the engine, the library and five reference models run in an environment where torch is not
  installed.
- **Every kernel setting is certified per launch key and per card class**: the keys a model forms are derived from its
  graph without running it, certified once against a float64 oracle, and served certified-only; a missing key is an
  error naming its census row.
- **The V100's tensor cores (m8n8k4) carry the matrix products where certified faster**: GEMMs, the mixture-of-experts
  prefill projections, fp32 1 x 1 convolutions and transposed 1-D convolutions.
- **Apple Metal and more GPU vendors on the Triton engine**: nbxtensor's Metal driver runs the engine on Apple GPUs with
  its own certified directory and a vendor file of measured facts, installed by `python -m nbxtensor install-metal`;
  nbxtensor's HIP and Level Zero drivers (written, not yet run on a card) come with vendor files for AMD CDNA4, RDNA3 and
  RDNA4 and Intel Data Center GPU Max, Arc A and B and Lunar Lake, and `neurobrix doctor` names, for every GPU on the PCI
  bus, the runtime library and Triton backend it lacks and the vendor's install commands.
- **The light install is the Triton engine alone**: `pip install neurobrix` is 1.48 GiB installed,
  `pip install "neurobrix[pytorch]"` adds the PyTorch engine (6.82 GiB); a run with no mode flag takes the engine that is
  installed and says which on its launch line.
- **Prism plans from the machine's facts**: the hardware profile and vendor files carry what it prices (measured
  reserves, reload rates, workspaces), a busy machine is re-planned on the memory really free with a clear warning, a
  model is refused from one place only when no plan fits, and a PyTorch-engine load is priced as the loader performs it.
  The TilingEngine cuts only where the graph proves the cut exact and refuses what it cannot place.
- **Mixture-of-experts models use every card**: a card that only holds experts takes every whole expert block that
  fits (Qwen3-30B-A3B on four 16 GB V100: 40 of 48 expert layers on the cards, 186 ms a token), the decode can replay its
  card-held layers (opt-in), and the expert store records each model's routing reuse beside the calibration records.
- **Certify your GPU and share it**: the README's four steps and the `certificate` pull request template.

## [0.5.4] - 2026-09-18

NVIDIA (CUDA) and CPU; Apple Silicon follows in 0.5.5.

- **Machine-readable output for clients such as NeuroBrix Studio.** `--json` on every read command (`info`, `list`, `hub`,
  `inspect`, `coverage`, `doctor`, `autotune status`, `autotune check`, `run --explain-plan`) writes one JSON record on
  stdout; `neurobrix import --json` reports its phases and byte counts as they happen.
- **A serving daemon a client can identify and follow.** Every response carries the protocol version and the engine, the
  daemon's `status` and `neurobrix info --json` share one identity record, and each token event carries its decoded text.
  A daemon instance named by `NBX_SOCKET_PATH` runs beside others, on Windows too.
- **`neurobrix run --explain-plan`** prints the placement decision (the strategy, the ones it beat or refused, each
  component's device and memory split, the KV-cache budget) and exits without loading anything.
- **Certified kernel settings served by memory class and generator.** `neurobrix autotune certify` records the card and the
  clock a proof was made on, with `--only-missing`, `--reprove-generator` and `--reprove-unclocked`; `autotune check
  --restamp` and `autotune status` read the directory by backend.
- **Tools to compare the two engines.** `neurobrix drift` locates where they part and classifies the origin; the planned
  ops, initial noise, final latent and decoded frames of a request can be written out; `NEUROBRIX_REGISTRY` names the
  registry a machine talks to; `neurobrix import` resumes an interrupted download.
- **Models.** Next-token-diffusion speech models (VibeVoice) run their language model as a KV-cached decoder; the Triton
  engine runs without loading torch, and image models on V100 keep the vendor's float32 islands, measured by
  `neurobrix calibrate`, now also on the Triton engine (`--triton`). The first Apple Metal device and allocator land.

## [0.5.3] - 2026-09-03

A clean `pip install neurobrix` runs a first model on the machines it targets, from install to first generation.

- **A first run on a new machine.** `neurobrix doctor` checks that the engine can use the GPU it finds, `CUDA_VISIBLE_DEVICES`
  chooses the GPUs, AMD Instinct MI200 and MI300 cards run, and a GPU the engine does not support is named.
- **Long recordings are transcribed in full** by the audio language models and the speech-to-text models, with RNN-T / TDT
  decoding following the vendor's greedy algorithm.
- **Upscalers run through the serving daemon**, with the same input preparation as `neurobrix upscale`; Flex.1-alpha
  generates images; Chatterbox and DeepSeek-MoE generate on the Triton engine.
- **Faster decoding on the Triton engine.** Mixture-of-experts generation, quantized single-token projections, Volta
  decode attention and `top_k` sampling run on purpose-built kernels; freed GPU blocks are cached for reuse; long prompts
  run on machines that mix card sizes.
- **`neurobrix hub`** shows a model's distribution state in its STATUS column; Parakeet-TDT-1.1B, Open-Sora-v2,
  SANA-Video-2B-720p and Orpheus-3B are public with their validated containers; a serving engine releases GPU memory on unload.

## [0.5.2] - 2026-08-20

- **Encoded weights on the Triton engine.** Builds whose weights are stored packed (int4) run on dense language models and
  on mixture-of-experts models through fused dequantize kernels: the 30B-A3B coding model runs on a single 32 GB V100
  with 17 GB of weights instead of 57 GB. A build whose encoding the engine does not support is refused by name before
  any weight is read.
- **Frozen-plan replay of autoregressive decode** (opt-in, `NBX_TRITON_REPLAY=1`): the per-token graph is recorded once
  and replayed as direct kernel launches, with a CUDA-graph launch option; warm serving keeps its KV-cache buffers.
- **Graph optimisation at load time**: operations no output reads and exact identities are removed; common-subexpression
  elimination, horizontal matmul fusion and constant folding are available as opt-in passes.
- **The serving daemon** streams tokens, takes an image input, answers vision-language and multimodal requests in text,
  and a daemon channel per instance (`NBX_SOCKET_PATH`) lets several daemons share a machine.
- **Teacher-forced scoring** with `--set global.score_mode=1`, turning a request into the score of a given continuation.

## [0.5.1] - 2026-08-10

- **Gated models install from scripts, CI and Docker.** `neurobrix import --accept-license` (or `NBX_ACCEPT_LICENSE=1`)
  accepts a model's license without a terminal; without one, the CLI states both options and the license URL, and relays
  the registry's message.

## [0.5.0] - 2026-08-03

- **Multimodal builds speak and draw, on all four execution modes.** `--mode audio` generates speech (WAV at the model's
  declared sample rate, with a default seed carried by the package), `--mode image` generates images through a
  flow-matching stack that lives inside the package, and a conditional-flow-matching voice synthesis chain
  (codec-token stage, flow encoder, flow-matching decoder, vocoder) runs from packaged components. Builds without the
  contract refuse by name.
- **Both engines share one seeded random stream**, so a pinned run is reproducible per engine, including the vocoder's noise
  on the compiled path; Ming-Lite-Omni decodes greedily and answers alike on text, image and audio inputs on every mode.
- **Warm serving keeps its weights loaded between requests**, large-vocabulary models serve on the Triton engine with a
  streaming softmax, and short-schedule video renders the same bytes run to run on V100.
- **Diagnostics for comparing engines**: `NBX_SPEECH_DUMP`, `NBX_DRAW_DIAG` and `NBX_DECODE_TOPK` log the speech legs,
  the sampling candidates and the top next-token logits step by step.

## [0.4.1] - 2026-07-27

Packaging release: shipped files name the build toolchain generically, and the optional per-component flag registry is
located through an environment variable or a pointer file for development setups.
A configured location that is missing is refused by name; deployed installs without a registry keep the documented
defaults. No execution path changes.

## [0.4.0] - 2026-07-27

Image, audio and video understanding for large multimodal models, a terminal coding agent, and image generation from
multimodal containers.

### Added

- **Multimodal understanding.** Qwen3-VL-MoE-class (30B-scale) vision-language models sharded across GPUs
  automatically; Qwen3-Omni-lineage models answer questions about an image (`--input-image`), an audio clip
  (`--input-audio`) and a video clip (`--input-video`, `--fps`) from one container, with text, image, audio and video
  understanding on a single build; MiniCPM-o-lineage models run text, image and audio understanding. GLM-4.1V-9B-Thinking
  is the first vision-language model: an image and a question (`--input-image` + `--prompt`) answer in text. The
  placeholder-mask convention is read from the container's graph.
- **Mixture-of-experts models.** Models with several routers per layer (Ming lineage, one gate per modality) run on the
  fused expert path on both engines; multi-head-latent attention (DeepSeek-V2 class) and sorting-based windowed vision
  transformers run on the Triton engine.
- **A terminal coding agent.** `neurobrix chat --agent` (interactive) and `neurobrix run --mode agent --prompt "<task>"`
  (one-shot) let a tool-capable chat model read and write files and run shell commands inside a sandboxed working
  directory. Tool-call syntax is read from the model's chat template (XML and JSON dialects). Works cold and warm, on both
  engines, with a markdown and JSONL transcript per session. Flags: `--workdir`, `--max-turns`, `--bash-timeout`,
  `--allow-network`, `--approve-all`, `--yolo`, `--transcript-dir`.
- **Image generation from multimodal containers on all four execution modes**, first Janus-Pro-7B, with `--cfg 1.0`
  guidance-free requests and `--seed` governing Triton-engine sampling.

### Changed

- **Mixture-of-experts models run faster** in the sequential mode and across several GPUs on the Triton engine, and
  under any family's container; large models keep a GPU plan when one exists.
- **Serving.** Repeated requests on the serving daemon are faster, and the Triton engine serves pre-tokenized requests
  and repeated requests of a session; generation stops at the template's stop tokens in every mode; warm agent runs
  name a mismatched `--model`.
- **Memory.** The Triton engine reclaims finished intermediates sooner near a card's limit; Sana 4K image generation
  completes on the Triton engine; batched matrix products issue one launch per batch.
- **Explicit errors.** A tiled merge that cannot complete, a non-finite diffusion state, a malformed flag registry,
  missing text-to-speech diffusion parameters and unresolved guidance inputs are each named and stop the run.

## [0.3.0] - 2026-07-07

The video release: the video generation family runs end-to-end, text-to-video and image-to-video, in all four execution
modes.

### Added

- **Ten video models**: Wan2.1-T2V-1.3B, CogVideoX-2b, SANA-Video-2B-720p, CogVideoX-5b-I2V, Mochi-1-preview,
  Wan-I2V-14B, Wan2.2-I2V-A14B (dual denoiser, 28B), Wan2.1-VACE-1.3B, Open-Sora-v2 and Allegro, plus Allegro-TI2V at
  720×1280, 88 frames, with classifier-free guidance where the reference pipeline uses it.
- **Conditioning, read from each container's data**: image-to-video through `--input-image`, VACE control video,
  FLUX-style packed-latent video denoisers, and a boundary switch between two denoiser experts.
- **Video commands**: `--num-frames` and `--fps`.
- **5D spatio-temporal tiling** of the video VAE decode and encode over (T, H, W), on both engines.
- **Triton kernels**: `max_pool3d_with_indices`, conv3d temporal chunk-streaming under memory pressure,
  `replication_pad{1,2,3}d`, complex dtypes for rotary embeddings, and flash attention with a broadcast key-padding bias.
- **Multi-GPU**: component placement of 14B+ video models across GPUs, pipeline placement that balances layers and
  reserves headroom, and placement strategies without torch on the Triton engine.
- **Schedulers**: Euler-family float-timestep parity with the reference pipelines, a runtime-pure
  `UniPCMultistepScheduler`, the CogVideoX DDIM variant and flow-matching `invert_sigmas` with a video timestep scale.
- **Seeded runs** thread one run-scoped generator through the initial noise and every scheduler draw, on both engines.

## [0.2.1] - 2026-06-09

The first publicly usable release of the universal runtime: the four-mode execution matrix, PyTorch (`--sequential`,
`--compiled`) and Triton (`--triton-sequential`, `--triton`), runs orpheus-snac, hat-l-x4, Flex.1-alpha and
deepseek-moe-16b, each validated in a clean environment without the vendor libraries and consistent across modes. The
audio, LLM, image and upscaler families run end-to-end. Qwen3-30B-A3B is served in compiled mode.

### Added

- **Audio.** VibeVoice-1.5B text-to-speech through a next-token-diffusion flow; Kokoro-82M speaks prompts of any length;
  OpenAudio (Fish-Speech dual-AR) speech; Chatterbox conditioning runs the model's own speaker and Perceiver encoder;
  the Orpheus SNAC vocoder and Kokoro's pronunciation lexicon are built into the `.nbx`, and the speech-to-text and
  text-to-speech tokenizers, mel front-ends and RNNT flow run without vendor libraries; audio-conditioned language
  models (Voxtral) run on the Triton engine.
- **Image and upscaling.** PixArt and Sana run in `--triton`; SwinIR classical super-resolution (x2, x4) runs through
  `neurobrix upscale` on all four modes.
- **Placement.** Hybrid CPU and GPU plans execute, components that overflow the GPU route to the CPU, and Prism places
  work on hosts without GPUs through a `cpu_execution` strategy.
- **Triton engine.** The Triton path is torch-free end to end, with its own scheduler subtree (Euler, Euler-Ancestral,
  DDIM, Flow-Euler), `NBXTensor` complex types, a non-power-of-two FFT, `stft`/`istft`, `im2col`, transposed
  convolutions, LSTM, dilated convolutions and a growing set of ATen ops.
- **Models.** Models with unmerged PEFT/LoRA adapters run with the runtime LoRA-agnostic.

## [0.2.0] - 2026-05-18

Sana 4K-pixel image generation, diffusion models on the Triton engine, and data-driven output families.

### Added

- **Sana 4K-pixel generation.** A 4096×4096 image is produced on a single 32 GB V100 in the sequential and Triton modes:
  band-streamed fused upsample and convolution, an in-place residual-add fusion in the op-level tiling engine, and a
  depthwise convolution specialization (453× faster on the Sana 4K-pixel VAE depthwise blocks).
- **Diffusion models on the Triton engine.** PixArt-Sigma-XL-2-1024-MS, PixArt-XL-2-1024-MS and Sana 1024 generate
  1024×1024 images; Janus-Pro-7B runs on the Triton engine.
- **Output families.** The runtime ships family configurations for the nine-family taxonomy (vlm, multimodal, tts, stt,
  audio_llm, upscaler, plus llm, image and video) and dispatches each model's output by its family, so a model produces
  the modality it was built for.
- **Memory.** The Triton engine bounds its peak memory over long op sequences and honours per-op interceptors as the
  compiled mode does; the per-component registry flags take effect at run time.

## [0.1.6] - 2026-04-20

The zero3 release: models larger than the card run with block-wise pipelining on both engines.

### Added

- **Zero3 block-wise pipelining** on the PyTorch and Triton engines: a sliding window of two blocks' weights on the
  card, so prefill and decode keep a bounded memory regardless of model size. Qwen3-30B-A3B-Thinking-2507 runs end-to-end
  with `--triton --hardware v100-16g`.
- **Prism.** An environment variable selects a placement strategy by name; two-V100-16GB hardware profiles, including
  reduced-memory profiles, serve matrix testing; a hardware-gated fp16 overflow protection reads the profile's native
  bf16 support.
- **NBXTensor.** A CPU form with pinned host memory, device memory accounting, asynchronous streams and events,
  `to_cuda_async`, and CPU promotion of expert weights in the fused mixture-of-experts path.
- **Kernels.** Matrix products promote fp16 weights to fp32 inside the kernel on pre-Ampere hardware, and every
  multi-GPU Triton launch selects its device.
- **Regression harness.** Automated flow-aware CLI dispatch for speech-to-text and text-to-speech models.

## [0.1.5] - 2026-04-15

Faster Triton decoding and a regression harness.

### Added

- **Regression harness** (`tests/regression/`): an automated model-by-mode matrix with golden output comparison, run with
  `--runslow` for the heavy models.
- **Three graph-level fusions for Triton decode**: causal-mask elimination (the kernel carries the causal rule),
  SwiGLU fusion into one kernel, and RoPE fusion into one kernel. TinyLlama on a V100 in fp16 steps in 94 ms instead of
  460 ms (4.9× faster), with 376 element-wise ops instead of 684.
- **Weight transpose elimination** on the Triton engine, with the structure of the compiled mode.

## [0.1.4] - 2026-04-14

Release hygiene: the benchmark script reads its Hugging Face token from the shell environment or a gitignored `.env`
file, and publishing to PyPI is a manual job that an operator starts after reviewing the build artefacts. The 0.1.3
source archive was withdrawn from PyPI and its credential rotated; `pip install neurobrix` resolves to 0.1.4.

## [0.1.3] - 2026-04-14

The Triton engine serves language models faster.

### Added

- **DeepSeek-MoE-16B on `--triton`**, joining TinyLlama-1.1B and Qwen3-30B-A3B as language models of the Triton engine.
- **Decode speedups on a V100 in fp16**: TinyLlama-1.1B steps in 160 ms instead of 443 ms (2.8× faster); a decode matrix
  product takes 0.20 ms instead of 2.02 ms; a grouped-query attention call takes 0.94 ms instead of 1.58 ms.
- **Decode-aware kernels**: matrix products accumulate in fp32 while one token is decoded, short-query attention uses a
  compact block size, and grouped-query attention reads the keys and values in place.
- **A profiling harness**, opt-in and off by default, and a reference benchmark against the Hugging Face and Accelerate
  `device_map=auto` baseline.
- **Timestep embeddings of any scalar index dtype** on the Triton engine, for PixArt-Sigma-class diffusion transformers.

## [0.1.2] - 2026-04-03

The Triton engine and Apple Silicon.

### Added

- **`--triton` and `--triton-sequential` modes**: autoregressive language-model generation on 136 pure `@triton.jit`
  kernel files from FlagGems, attorch, Liger-Kernel and Flash-Attention, with a KV cache for grouped-query attention,
  `NBXTensor` as the zero-PyTorch tensor descriptor, a CPU Triton backend on hosts without a GPU, and a cold start of
  about 5 seconds instead of 8+ minutes.
- **Apple Silicon**: M1 through M5 Ultra auto-detection with unified memory, a 20-variant chip database, bf16 on M2 and
  later with macOS 14 or later, and device-agnostic helpers for sync, cache, seed, memory and sampling.
- **`neurobrix doctor`** with OS-specific PATH instructions, and a GitLab CI/CD pipeline publishing to PyPI.
- **Licenses**: the hub is the single source of truth, and the CLI reads `gated`, `licenseName` and `licenseUrl` from
  the hub API.
- **Dependencies**: `pydantic`, `packaging`, `torchaudio`, `snac`, `phonemizer`, `imageio-ffmpeg`, `transformers`,
  `mistral-common` and `tiktoken`, so every family works out of the box.

## [0.1.0] - 2026-03-26

The first stable release: a universal deep learning inference engine.

### Added

- **The `.nbx` container format** (TensorDAG, topology, manifest) and 34 models across four families (LLM, image,
  audio, video), including all 11 audio models: Whisper, Whisper V3 Turbo, Parakeet, Orpheus, Canary-Qwen, Kokoro-82M,
  VibeVoice-1.5B, Voxtral, OpenAudio-S1, Granite Speech and Chatterbox, and SANA-Video 720p.
- **Prism** hardware solver with multi-GPU allocation across 11 strategies (single_gpu through zero3), a hot/cold
  budget split for serve and run, and 12+ GPU hardware profiles (RTX 20/30/40 series, A10, A100, H100, L40S, T4, V100).
- **Execution**: `CompiledSequence`, `DtypeEngine` with automatic mixed precision, mixture-of-experts fused dispatch, a
  data-driven KV cache, symbolic spatial dimensions, a universal `TilingEngine`, and zero3 layer-wise pipelining with
  dual CUDA streams.
- **Commands**: `run`, `serve`, `chat`, `stop`, `hub`, `import`, `list`, `remove`, `clean`, `inspect`, `validate`,
  `info` and `doctor`; multi-turn conversation with automatic summarization; license acceptance in `neurobrix import`;
  hardware auto-detection with `--hardware` optional.
- **Platforms**: Windows, macOS and Linux, with AF_UNIX or localhost TCP between client and daemon.
- **Security**: `weights_only=True` for `torch.load`, path validation on registry import, and a safe arithmetic parser
  for shapes.

[Unreleased]: https://github.com/NeuroBrix/neurobrix/compare/v0.6.11...main
[0.6.11]: https://github.com/NeuroBrix/neurobrix/compare/v0.6.10...v0.6.11
[0.6.10]: https://github.com/NeuroBrix/neurobrix/compare/v0.6.9...v0.6.10
[0.6.9]: https://github.com/NeuroBrix/neurobrix/compare/v0.6.8...v0.6.9
[0.6.8]: https://github.com/NeuroBrix/neurobrix/compare/v0.6.7...v0.6.8
[0.6.7]: https://github.com/NeuroBrix/neurobrix/compare/v0.6.6...v0.6.7
[0.6.6]: https://github.com/NeuroBrix/neurobrix/compare/v0.6.5...v0.6.6
[0.6.5]: https://github.com/NeuroBrix/neurobrix/compare/v0.6.4...v0.6.5
[0.6.4]: https://github.com/NeuroBrix/neurobrix/compare/v0.6.3...v0.6.4
[0.6.3]: https://github.com/NeuroBrix/neurobrix/compare/v0.6.2...v0.6.3
[0.6.2]: https://github.com/NeuroBrix/neurobrix/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/NeuroBrix/neurobrix/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/NeuroBrix/neurobrix/compare/v0.5.4...v0.6.0
[0.5.4]: https://github.com/NeuroBrix/neurobrix/compare/v0.5.3...v0.5.4
[0.5.3]: https://github.com/NeuroBrix/neurobrix/compare/v0.5.2...v0.5.3
[0.5.2]: https://github.com/NeuroBrix/neurobrix/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/NeuroBrix/neurobrix/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/NeuroBrix/neurobrix/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/NeuroBrix/neurobrix/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/NeuroBrix/neurobrix/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/NeuroBrix/neurobrix/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/NeuroBrix/neurobrix/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/NeuroBrix/neurobrix/compare/v0.1.6...v0.2.0
[0.1.6]: https://gitlab.com/neurobrix/Neurobrix/-/compare/v0.1.5...v0.1.6
[0.1.5]: https://gitlab.com/neurobrix/Neurobrix/-/compare/v0.1.4...v0.1.5
[0.1.4]: https://gitlab.com/neurobrix/Neurobrix/-/compare/v0.1.3...v0.1.4
[0.1.3]: https://gitlab.com/neurobrix/Neurobrix/-/compare/v0.1.2...v0.1.3
[0.1.2]: https://gitlab.com/neurobrix/Neurobrix/-/compare/v0.1.0...v0.1.2
[0.1.0]: https://gitlab.com/neurobrix/Neurobrix/-/releases/v0.1.0
