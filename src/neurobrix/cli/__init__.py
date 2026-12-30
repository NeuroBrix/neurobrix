"""
NeuroBrix CLI - Package entry point.

Commands: run, info, inspect, validate, import, list, remove, clean, hub
"""

# The host's thread counts are NOT set here: the hardware profile is their one source
# (pytorch/prism/cpu_config.apply_thread_config, called once the profile is read, before execution).
# 2026-10-26: this block set OMP_NUM_THREADS / MKL_NUM_THREADS from the machine's core count at import.
import os
import sys
import argparse
import importlib
from pathlib import Path

from neurobrix import __version__
from neurobrix.cli.engine_choice import add_engine_flags
from neurobrix import branch_door

# The top-level help's closing lines.
EPILOG = """
Examples:
  neurobrix hub                                        # the models on the registry
  neurobrix import TinyLlama/TinyLlama-1.1B-Chat-v1.0  # download one
  neurobrix run --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --prompt "What is the capital of France?"

Daily update check on stderr (NEUROBRIX_NO_UPDATE_CHECK=1: off). More: https://neurobrix.org"""


def _add_run_command_arguments(p):
    """`run`'s own: every request argument, and the kernel-time profile (a run's, not calibrate's or drift's)."""
    _add_run_arguments(p)
    p.add_argument('--profile-kernels', nargs='?', const='', default=None, metavar='JSON', dest='profile_kernels',
                   help='Time every GPU kernel of the request on its own (Triton modes only; Metal) and print them ranked by GPU time '
                        '(with JSON: the whole table written there); each kernel runs alone, so the table ranks '
                        'kernels and is not the run\'s speed')
    p.add_argument('--proof-card', type=int, default=None, metavar='N', dest='proof_card',
                   help='A spare card the run is given for the element-wise proofs of its first launch (a visible '
                        'ordinal, numbered as the plan numbers its cards; Triton modes): declared to the library with '
                        'the plan\'s own cards, the proof\'s worker runs on the freest of them. Without it, only the '
                        'plan\'s cards')


def _add_size_arguments(p):
    """The output size a request asks, and whether the vendor's resolution binning applies to it."""
    _add_ssd_stream_argument(p)
    _add_kv_cache_flags(p)
    _add_accel_flags(p)
    p.add_argument('--height', type=int, default=None, help='Output height in pixels')
    p.add_argument('--width', type=int, default=None, help='Output width in pixels')
    p.add_argument('--no-resolution-binning', action='store_true', dest='no_resolution_binning',
                   help='Generate at the size asked. A model whose vendor bins its sizes (the container records '
                        'it) otherwise generates at its nearest trained size and resizes back, said on the launch '
                        'line')


def _add_run_engine_and_context_flags(p):
    """Add engine mode, ephemeral override, and token/context bound flags to `run`."""
    add_engine_flags(p)
    p.add_argument('--ephemeral', action='store_true', default=False, dest='ephemeral',
                   help='Run one-shot in-process without starting or using a serving daemon (frees VRAM on exit).')
    p.add_argument('--max-tokens', type=int, default=None, dest='max_tokens',
                   help='Maximum number of tokens to generate (LLM only)')
    p.add_argument('--rope-factor', type=float, default=None, dest='rope_factor',
                   help='YaRN RoPE scaling factor >= 1.0 for long-context models (overrides automatic step)')
    p.add_argument('--max-context', type=int, default=None, dest='max_context',
                   help='Cap the serving KV cache context window in tokens (e.g. 4096)')
    from neurobrix.cli.slow_consent import add_accept_slow_argument
    add_accept_slow_argument(p)


def _add_serve_tuning_flags(serve_parser):
    """Add idle-unload and context-cap flags to `serve`."""
    serve_parser.add_argument('--keep-alive', type=float, default=None, dest='keep_alive',
                              help='Idle VRAM auto-unload TTL in seconds (0 = unload after each request, '
                                   '-1 = stay resident until --timeout/stop)')
    serve_parser.add_argument('--rope-factor', type=float, default=None, dest='rope_factor',
                              help='YaRN RoPE scaling factor >= 1.0 for long-context models (overrides automatic step)')
    serve_parser.add_argument('--max-context', type=int, default=None, dest='max_context',
                              help='Cap the serving KV cache context window in tokens (e.g. 4096; clamped to model max_position_embeddings)')
    serve_parser.add_argument('--max-concurrent', type=int, default=1, dest='max_concurrent',
                              help='Requests whose decode steps interleave on the one model (default 1: one at a time). '
                                   'Above 1, greedy text requests that keep no session run side by side; every other '
                                   'request still runs alone, in its place in the queue')
    from neurobrix.cli.slow_consent import add_accept_slow_argument
    add_accept_slow_argument(serve_parser)
    _add_ssd_stream_argument(serve_parser)
    _add_kv_cache_flags(serve_parser)
    _add_accel_flags(serve_parser)


def _add_chat_serving_flags(chat_parser):
    """Add auto-start / auto-swap daemon flags to `chat`."""
    chat_parser.add_argument('--rope-factor', type=float, default=None, dest='rope_factor',
                             help='YaRN RoPE scaling factor >= 1.0 for long-context models (overrides automatic step)')
    chat_parser.add_argument('--model', default=None,
                             help='Model name to chat with (auto-starts or swaps the serving daemon if needed; '
                                  'omitted = connect to the running daemon)')
    chat_parser.add_argument('--hardware', default=None,
                             help='Hardware profile ID when auto-starting or swapping the serving daemon')
    add_engine_flags(chat_parser)
    chat_parser.add_argument('--max-tokens', type=int, default=None, dest='max_tokens',
                             help='Max tokens per response (default: from model config)')
    chat_parser.add_argument('--max-context', type=int, default=None, dest='max_context',
                             help='Cap the serving KV cache context window when auto-starting or swapping the daemon (e.g. 4096)')
    from neurobrix.cli.slow_consent import add_accept_slow_argument
    add_accept_slow_argument(chat_parser)
    _add_ssd_stream_argument(chat_parser)
    _add_kv_cache_flags(chat_parser)
    _add_accel_flags(chat_parser)


def _add_ssd_stream_argument(p):
    p.add_argument('--ssd-stream-budget-mb', type=int, default=0, dest='ssd_stream_budget_mb',
                   help='Chunk buffer budget in MB for disk-backed tensor streaming (0 = off)')


def _add_kv_cache_flags(p):
    p.add_argument("--kv-quant", default="none", dest="kv_quant",
                   help="KV cache quantization mode: none, int8, fp8, or int4_asymmetric (default: none)")
    p.add_argument("--hicache-l2-mb", type=int, default=0, dest="hicache_l2_mb",
                   help="Cap in MB on the host RAM KV prefix cache (0 = default break-even gate: uses the profile budget only where restoring beats recomputing; > 0 forces on with that cap; serving.kv_host_tier_mb: 0 turns it off)")
    p.add_argument("--hicache-l3-dir", default=None, dest="hicache_l3_dir",
                   help="Directory for L3 disk KV prefix cache (optional)")
    p.add_argument("--chunked-prefill-tokens", type=int, default=0, dest="chunked_prefill_tokens",
                   help="Chunk size in tokens for chunked prefill (0 = off)")
    p.add_argument("--no-compact", action="store_true", dest="no_compact",
                   help="Refuse a conversation that reaches the context limit, with a clear error, instead of "
                        "replacing its oldest messages with a summary")


def _add_accel_flags(p):
    p.add_argument("--speculative", default="none", dest="speculative",
                   help="Lossless speculative decoding mode: none or ngram (default: none)")
    p.add_argument("--quantize-weights", default="none", dest="quantize_weights",
                   help="Runtime 2D linear weight quantization: none, int8, int4, int4_hadamard (default: none)")
    p.add_argument("--drop-original-weights", action="store_true", default=False,
                   dest="drop_original_weights",
                   help="Drop extracted unquantized weight shards after NBXQ1 cache write (requires --quantize-weights)")


class _OneOrSeveral(argparse.Action):
    """An option a request may give several times: its value, or the list of them in the order they were given."""

    def __call__(self, parser, namespace, values, option_string=None):
        held = getattr(namespace, self.dest, None)
        setattr(namespace, self.dest, values if held is None else [*(held if isinstance(held, list) else [held]), values])


def _add_run_input_args(p):
    p.add_argument('--input', default=None, dest='input', help='Input file path routed by family declaration')
    p.add_argument('--audio', default=None, action=_OneOrSeveral,
                   help='The sound to read: the speech to write down, the sound to answer about (given again for each), or, for a '
                        'voice that can say it again, the one to say in the voice of --reference-audio, in place of --prompt')


def _add_audio_speech_flags(p):
    p.add_argument('--reference-audio', default=None, dest='reference_audio', action=_OneOrSeveral,
                   help='Reference audio WAV path of a voice to imitate (a model with no component for it ignores it); '
                        'given again for each speaker of a text that has several, or for each recording of a voice that is told '
                        'their words')
    p.add_argument('--reference-text', default=None, dest='reference_text', action=_OneOrSeveral,
                   help='The words the --reference-audio recording says, for a model that reads the two together; given again '
                        'for each recording, in the same order')
    p.add_argument('--speaker', '--voice', default=None, dest='speaker', action=_OneOrSeveral,
                   help='Voice or speaker preset id (tts, speech), or, for a voice that reads phonemes, several between commas, their '
                        'mean, each a name or the .safetensors or .pt file of a voice; given again for each speaker of a text that has several, '
                        'written "Speaker 1: ...", one turn a line; none, for a model whose text names its voice, to write it without one')
    p.add_argument('--no-voice', action='store_true', default=None, dest='no_voice',
                   help='Give no voice to a model that takes one for each speaker: it finds them alone')
    p.add_argument('--language', default=None, dest='language',
                   help='Language code or name of the speech heard, or of the text spoken; auto to detect it (stt, audio_llm, tts)')
    p.add_argument('--tts-model', default=None, dest='tts_model', metavar='NAME',
                   help='The speech model that speaks, by its name, for a voice that holds several of many languages (tts)')
    p.add_argument('--text-reading', default=None, dest='text_reading', metavar='NAME',
                   help='How the text is read, by the name its container gives it, for a voice whose creator wrote several '
                        'programs: capitals_kept, with --tts-model v3, for Chatterbox (tts)')
    p.add_argument('--exaggeration', type=float, default=None, dest='exaggeration', metavar='STRENGTH',
                   help='How strongly the voice acts its text, 0.5 as it is recorded, above more (a voice that takes it)')
    p.add_argument('--speed', default=None, dest='speed', metavar='SPEED',
                   help='How fast the voice speaks, 1 as its creator recorded it, above faster; or a table by the number of '
                        'phonemes said at once, "0:1.0,80:1.2" (a voice that reads phonemes)')
    p.add_argument('--split-pattern', default=None, dest='split_pattern', metavar='REGEX',
                   help='Where the text is cut, in the place of the model\'s own expression; "" cuts it nowhere (a voice that '
                        'reads phonemes)')
    p.add_argument('--tagger', default=None, dest='tagger', choices=['default', 'transformer'],
                   help='The network that names the nature of each English word, which decides how some are said (a voice '
                        'that reads phonemes)')
    p.add_argument('--phonemes', action='store_true', default=None, dest='phonemes',
                   help='The --prompt is given in phonemes, said as they are (a voice that reads phonemes)')
    p.add_argument('--phonemes-only', action='store_true', default=None, dest='phonemes_only',
                   help='Print the phonemes of the text, a line for each part said at once, and make no sound; with --output, '
                        'a JSON file (a voice that reads phonemes)')
    p.add_argument('--stream', action='store_true', default=None, dest='as_made',
                   help='Write the sound to its file as it is made, for a voice whose creator gives it piece by piece (tts)')
    p.add_argument('--task', default=None, dest='task', metavar='TASK',
                   help='What the model is asked to do with a sound or a voice: transcribe or translate (stt), or one of the '
                        'ways its creator words a request around a voice (a wrong name gives the list)')
    _add_stt_transcription_flags(p)


def _add_stt_transcription_flags(p):
    p.add_argument('--word-timestamps', nargs='?', const=True, default=None, dest='word_timestamps', metavar='FILE',
                   help='When each word is said: in the transcription (stt), or in a JSON file beside the sound, or at FILE, '
                        'with the text and the phonemes of what is said (a voice that reads phonemes)')
    p.add_argument('--output-format', default=None, dest='output_format',
                   choices=['txt', 'srt', 'vtt', 'tsv', 'json', 'all'],
                   help='Transcription output format: txt, srt, vtt, tsv, json, all (stt)')
    p.add_argument('--temperature-increment-on-fallback', type=str, default=None,
                   dest='temperature_increment_on_fallback',
                   help='Temperature step for fallback retries, or None to disable retries (stt: Whisper)')
    p.add_argument('--max-line-width', type=int, default=None, dest='max_line_width',
                   help='Maximum characters per subtitle line in srt/vtt (stt)')
    p.add_argument('--max-line-count', type=int, default=None, dest='max_line_count',
                   help='Maximum lines per subtitle block in srt/vtt (stt)')
    p.add_argument('--max-words-per-line', type=int, default=None, dest='max_words_per_line',
                   help='Maximum words per subtitle line in srt/vtt (stt)')
    p.add_argument('--highlight-words', action='store_true', default=None, dest='highlight_words',
                   help='Underline each spoken word in srt/vtt subtitles (stt)')
    p.add_argument('--beam-size', type=int, default=None, dest='beam_size',
                   help='Beam search width (stt: Whisper at T=0, Parakeet TDT beam/maes)')
    p.add_argument('--best-of', type=int, default=None, dest='best_of',
                   help='Number of sampled candidates when temperature > 0 (stt: Whisper)')
    p.add_argument('--patience', type=float, default=None, dest='patience',
                   help='Beam search patience factor (stt: Whisper, requires --beam-size)')
    p.add_argument('--length-penalty', type=float, default=None, dest='length_penalty',
                   help='Google NMT length penalty alpha in [0, 1] (stt: Whisper)')
    prev_group = p.add_mutually_exclusive_group()
    prev_group.add_argument('--condition-on-previous-text', action='store_true', default=None,
                            dest='condition_on_previous_text',
                            help='Feed previous window text as prompt for the next window (stt: Whisper)')
    prev_group.add_argument('--no-condition-on-previous-text', action='store_false',
                            dest='condition_on_previous_text',
                            help='Disable conditioning on previous window text (stt: Whisper)')
    p.add_argument('--compression-ratio-threshold', type=str, default=None, dest='compression_ratio_threshold',
                   help='Retry threshold on gzip compression ratio, or None to disable (stt: Whisper)')
    p.add_argument('--logprob-threshold', type=str, default=None, dest='logprob_threshold',
                   help='Retry threshold on average log probability, or None to disable (stt: Whisper)')
    p.add_argument('--no-speech-threshold', type=str, default=None, dest='no_speech_threshold',
                   help='Silence skip threshold on no-speech probability, or None to disable (stt: Whisper)')
    p.add_argument('--clip-timestamps', type=str, default=None, dest='clip_timestamps',
                   help='Comma-separated start,end,... timestamps in seconds to transcribe (stt: Whisper)')
    p.add_argument('--hallucination-silence-threshold', type=float, default=None,
                   dest='hallucination_silence_threshold',
                   help='Skip silence longer than N seconds around anomalous words (requires --word-timestamps)')
    p.add_argument('--suppress-tokens', type=str, default=None, dest='suppress_tokens',
                   help='Comma-separated token IDs to suppress; -1 keeps container default non-speech set (stt: Whisper)')
    p.add_argument('--carry-initial-prompt', action='store_true', default=None, dest='carry_initial_prompt',
                   help='Prepend --prompt to every transcription window (stt: Whisper)')
    p.add_argument('--prepend-punctuations', type=str, default=None, dest='prepend_punctuations',
                   help='Punctuation characters merged with the following word (stt: Whisper word timestamps)')
    p.add_argument('--append-punctuations', type=str, default=None, dest='append_punctuations',
                   help='Punctuation characters merged with the preceding word (stt: Whisper word timestamps)')
    _add_transducer_flags(p)


def _add_transducer_flags(p):
    p.add_argument('--decoding-strategy', type=str, default=None, dest='decoding_strategy',
                   help='Transducer decoding strategy: greedy, beam, maes (stt: Parakeet TDT)')
    sn_group = p.add_mutually_exclusive_group()
    sn_group.add_argument('--score-norm', action='store_true', default=None, dest='score_norm',
                          help='Normalize beam hypothesis scores by length (stt: Parakeet TDT)')
    sn_group.add_argument('--no-score-norm', action='store_false', dest='score_norm',
                          help='Disable beam hypothesis length normalization (stt: Parakeet TDT)')
    p.add_argument('--softmax-temperature', type=float, default=None, dest='softmax_temperature',
                   help='Joint network softmax temperature for TDT beam/MAES (stt: Parakeet TDT)')
    p.add_argument('--maes-num-steps', type=int, default=None, dest='maes_num_steps',
                   help='Number of MAES expansion steps per frame (stt: Parakeet TDT)')
    p.add_argument('--maes-prefix-alpha', type=int, default=None, dest='maes_prefix_alpha',
                   help='Maximum prefix length difference for MAES prefix search (stt: Parakeet TDT)')
    p.add_argument('--maes-expansion-gamma', type=float, default=None, dest='maes_expansion_gamma',
                   help='Log-prob pruning margin gamma for MAES expansions (stt: Parakeet TDT)')
    p.add_argument('--maes-expansion-beta', type=int, default=None, dest='maes_expansion_beta',
                   help='Extra expansion candidates beta for MAES (stt: Parakeet TDT)')
    p.add_argument('--segment-gap-threshold', type=int, default=None, dest='segment_gap_threshold',
                   help='Frame gap threshold to split transducer segments (stt: Parakeet TDT)')
    p.add_argument('--ngram-lm-model', type=str, default=None, dest='ngram_lm_model',
                   help='Path to KenLM n-gram language model for MAES shallow fusion (stt: Parakeet TDT)')
    p.add_argument('--ngram-lm-alpha', type=float, default=None, dest='ngram_lm_alpha',
                   help='Weight alpha for KenLM n-gram shallow fusion (stt: Parakeet TDT, default 0.3)')


def _add_diffusion_and_thinking_args(p):
    p.add_argument('--steps', type=int, default=None, help='Number of inference steps')
    p.add_argument('--cfg', type=float, default=None, help='Guidance scale')
    p.add_argument('--cfg-2', type=float, default=None, dest='cfg_2',
                   help='Low-noise expert guidance scale for dual-expert video models (when --cfg is given alone, it applies to both experts)')
    p.add_argument('--control-scale', type=float, default=None, dest='control_scale',
                   help='VACE control injection scale (default from container runtime/defaults.json; 0.0 disables control)')
    p.add_argument('--image-cfg', type=float, default=None, dest='image_cfg',
                   help='How strongly the reference image pulls the output (image editing or image-guided video)')
    p.add_argument('--reference-guidance', type=str, default=None, dest='reference_guidance',
                   help='Reference guidance formula when editing an image (e.g. image_then_text, image_only, text_after_image)')
    p.add_argument('--translate-prompt', action='store_true', default=None, dest='translate_prompt',
                   help='Translate a non-English image prompt using the model before generating (when declared)')
    p.add_argument('--negative-prompt', default=None, dest='negative_prompt',
                   help='Negative prompt for CFG diffusion generation (image/video/multimodal)')
    p.add_argument('--strength', type=float, default=None, dest='strength',
                   help='Denoising strength in (0.0, 1.0], and 0 for a model that starts from a picture, for img2img/v2v latent conditioning (default: what the model states; required when it states none)')
    think_group = p.add_mutually_exclusive_group()
    think_group.add_argument('--thinking', action='store_true', default=None, dest='thinking',
                             help='Enable reasoning/thinking mode when the container chat template declares enable_thinking')
    think_group.add_argument('--no-thinking', action='store_false', dest='thinking',
                             help='Disable reasoning/thinking mode when the container chat template declares enable_thinking')


def _a_rate(text):
    """A number of frames per second: whole where it is written so."""
    return int(text) if text.strip().lstrip("+-").isdigit() else float(text)


def _add_detail_flags(p):
    """How finely the images and videos a question is about are read (vlm, multimodal)."""
    from neurobrix.core.module.vision.visual_detail import DETAIL, flag_of
    for name, option in DETAIL.items():
        if option.kind is bool:
            p.add_argument(flag_of(name), action='store_true', default=None, dest=name, help=f"{option.help} (vlm, multimodal)")
        elif name != "fps":
            p.add_argument(flag_of(name), type=option.kind, default=None, dest=name,
                           help=f"{option.help} (vlm, multimodal; default: what the model states)")


def _add_picture_flags(p):
    p.add_argument('--input-image', default=None, dest='input_image', action=_OneOrSeveral,
                   help='Input image path (vlm, img2img, inpainting, upscaler, multimodal); given again for each image a '
                        'question is asked about (vlm, multimodal)')
    p.add_argument('--last-image', default=None, dest='last_image',
                   help='Image the video ends on, alone or with --input-image (a video model told its last image)')
    p.add_argument('--input-video', default=None, dest='input_video', action=_OneOrSeveral,
                   help='Input video path for understanding (vlm/multimodal); given again for each video asked about')
    p.add_argument('--messages', default=None, metavar='FILE',
                   help='A JSON file of the whole conversation to answer, in place of --prompt and its media: a list of '
                        '{"role", "content"}, a content being a text or a list of {"type": "text", "text"} and {"type": '
                        '"image", "video" or "audio", "path"} in the order the model reads them (vlm, multimodal, audio_llm)')
    p.add_argument('--mask-image', default=None, dest='mask_image',
                   help='Mask image or video path (image inpainting, or VACE video editing with --video; a single image is extended across all frames of the clip)')
    _add_image_gen_args(p)
    p.add_argument('--reference-image', default=None, dest='reference_image', action=_OneOrSeveral,
                   help='Reference image path (repeatable or comma-separated for video models declaring reference_images)')


def _add_image_gen_args(p):
    p.add_argument('-n', '--num-images', type=int, default=None, dest='num_images',
                   help='Number of images or videos to generate from one seed batch noise')
    p.add_argument('--pag-scale', type=float, default=None, dest='pag_scale',
                   help='Perturbed-Attention Guidance scale (container-declared)')
    p.add_argument('--guidance-mode', default=None, dest='guidance_mode',
                   help='Guidance mode when container declares choices (e.g. embedded, classifier_free)')
    p.add_argument('--decoder', default=None, dest='decoder',
                   help='Decoder name when container declares multiple decoders')
    p.add_argument('--scheduler', default=None, dest='scheduler',
                   help='Scheduler name when container declares multiple schedulers')
    p.add_argument('--guidance-type', default=None, dest='guidance_type',
                   help='Video guidance type (classifier_free, adaptive_projected, skipped_attention)')
    p.add_argument('--apg-mode', default=None, dest='apg_mode',
                   help='Adaptive projected guidance norm axes (hw, thw, t)')
    p.add_argument('--stg-scale', type=float, default=None, dest='stg_scale',
                   help='Spatio-temporal skipped-attention guidance scale')
    p.add_argument('--stg-layers', default=None, dest='stg_layers',
                   help='Comma-separated transformer layer indices for skipped-attention guidance')
    p.add_argument('--step-spacing', default=None, dest='step_spacing',
                   help='Step spacing schedule (scheduler, linear_quadratic)')
    p.add_argument('--motion-score', default=None, dest='motion_score',
                   help='Motion score for video models declaring motion_score (integer, or high/low when zero is declared)')
    p.add_argument('--lora-path', default=None, dest='lora_path', action=_OneOrSeveral,
                   help='User LoRA safetensors path (repeatable; use component=path on dual-denoiser models)')
    p.add_argument('--lora-scale', type=float, default=None, dest='lora_scale',
                   help='User LoRA merge scale (required unless container declares a default)')
    p.add_argument('--flow-shift', type=float, default=None, dest='flow_shift',
                   help='Flow shift override for flow-sigma schedulers')
    p.add_argument('--style', default=None, dest='style',
                   help='Prompt style preset name declared by the container')
    p.add_argument('--cfg-normalization', type=float, default=None, dest='cfg_normalization',
                   help='CFG L2 norm clamp multiplier relative to conditional prediction')
    p.add_argument('--cfg-truncation', type=float, default=None, dest='cfg_truncation',
                   help='Normalized timestep above which CFG is skipped')
    p.add_argument('--guidance-interval', default=None, dest='guidance_interval',
                   help='Strict sigma bounds lo,hi where CFG is active (e.g. 0.1,0.9)')


def _add_text_turn_arguments(p):
    """Sampling and chat-template flags shared by `run` and `chat`."""
    p.add_argument('--presence-penalty', type=float, default=None, dest='presence_penalty',
                   help='Presence penalty in [-2.0, 2.0] (0.0 = none; penalizes already-generated tokens)')
    p.add_argument('--documents', default=None, metavar='FILE',
                   help='JSON file holding a list of document objects for RAG templates that read documents')
    p.add_argument('--citations', action='store_true', default=None,
                   help='Ask a document-capable template for inline citations (requires --documents)')
    p.add_argument('--hallucinations', action='store_true', default=None,
                   help='Ask a document-capable template for a hallucination list (requires --documents)')
    ct_group = p.add_mutually_exclusive_group()
    ct_group.add_argument('--clear-thinking', action='store_true', default=None, dest='clear_thinking',
                          help='Clear past-turn thinking blocks where the chat template declares clear_thinking')
    ct_group.add_argument('--no-clear-thinking', action='store_false', dest='clear_thinking',
                          help='Preserve past-turn thinking blocks where the chat template declares clear_thinking')
    p.add_argument('--reasoning-effort', default=None, metavar='LEVEL', dest='reasoning_effort',
                   help='How long the model reasons, one of the levels its chat template names (such as low, medium, xhigh)')
    p.add_argument('--template-arg', action='append', default=None, metavar='KEY=VALUE', dest='template_args',
                   help='Chat template variable KEY=VALUE (JSON value or string; repeatable; ignored with a note if unread)')


def _add_chat_sampling_and_turn_arguments(p):
    """Sampling and turn flags of `chat` (temperature, repetition_penalty, thinking, plus shared text-turn flags)."""
    p.add_argument('--temperature', type=float, default=None, help='Sampling temperature')
    p.add_argument('--repetition-penalty', type=float, default=None, dest='repetition_penalty',
                   help='Repetition penalty (1.0 = none)')
    think_g = p.add_mutually_exclusive_group()
    think_g.add_argument('--thinking', action='store_true', default=None, dest='thinking',
                         help='Enable model thinking where the chat template declares enable_thinking')
    think_g.add_argument('--no-thinking', action='store_false', dest='thinking',
                         help='Disable model thinking where the chat template declares enable_thinking')
    _add_text_turn_arguments(p)


def _add_sampling_flags(p):
    """How a token is drawn; a flag left out keeps the container's value."""
    p.add_argument('--temperature', type=float, default=None, help='Sampling temperature (0 = greedy)')
    p.add_argument('--repetition-penalty', type=float, default=None, dest='repetition_penalty',
                            help='Repetition penalty (1.0 = none, 1.1-1.5 recommended)')
    # top-k / top-p were already honoured by both engines through the
    # flow's global.top_k / global.top_p overrides; only the flags were
    # missing, so asking for them meant knowing to write
    # `--set global.top_k=0`. A setting the engine reads and the CLI
    # cannot name is an interface that hides its own capability.
    p.add_argument('--top-k', type=int, default=None, dest='top_k',
                            help='Keep only the k highest-probability tokens '
                                 '(0 = disabled)')
    p.add_argument('--top-p', type=float, default=None, dest='top_p',
                            help='Nucleus sampling: keep the smallest set of '
                                 'tokens whose probability sums to p '
                                 '(1.0 = disabled)')
    p.add_argument('--min-p', type=float, default=None, dest='min_p',
                            help='Drop the tokens less probable than this part of the likeliest one, from 0 to 1 '
                                 '(0 = disabled; a model that takes it)')


def _add_run_arguments(p):
    """The request arguments shared by `run` and `calibrate` (one list, one help)."""
    p.add_argument('--model', default=None, help='Model name (auto-detected from running daemon if omitted)')
    p.add_argument('--hardware', default=None, help='Hardware profile ID (e.g., "v100-32g"). Auto-detected if omitted.')
    p.add_argument('--explain-plan', action='store_true', dest='explain_plan',
                   help='Print the placement plan - the strategy, why it won and what it beat, every component with its device and memory - then exit without loading anything')
    p.add_argument('--json', action='store_true', help='with --explain-plan: the plan as one JSON record on stdout')
    p.add_argument('--prompt', default=None, help='Text prompt for generation')
    _add_run_input_args(p)
    _add_size_arguments(p)
    p.add_argument('--output', help='Output file path (default: output.png)')
    p.add_argument('--seed', type=int, help='Random seed for reproducibility')
    _add_sampling_flags(p)
    p.add_argument('--set', action='append', metavar='KEY=VALUE',
                            help='Set arbitrary runtime variable (e.g., --set global.cfg=7.5)')
    # Execution modes (mutually exclusive), the one rule of every command that runs a model (cli/engine_choice.py).
    _add_run_engine_and_context_flags(p)
    p.add_argument('--certified-only', action='store_true', dest='certified_only',
                            help='Confirmation run: every autotuned kernel is served from the '
                                 'certified directory, or the run fails naming the missing key '
                                 'and its census row - never a runtime sweep, never the local '
                                 'replay cache (NBX_AUTOTUNE_CERTIFIED_ONLY=1).')
    # --max-tokens and --max-context are added by _add_run_engine_and_context_flags(p)
    p.add_argument('--turns', default=None, metavar='FILE',
                            help='A JSON list of user messages played as ONE chat session, turn after turn, through '
                                 'the session code the daemon runs: the KV cache is kept between turns and each turn '
                                 'prefills only its new tokens; each answer is printed (LLM only)')

    _add_picture_flags(p)
    _add_audio_speech_flags(p)
    p.add_argument('--video', default=None, dest='video',
                            help='Input video path (video v2v)')
    p.add_argument('--video-at', default=None, dest='video_at', choices=['start', 'end'],
                            help='Where the video given stands in the one made: it starts on its first frames or ends on '
                                 'its last ones (a video model told a video; default: what the model states)')
    p.add_argument('--video-frames', type=int, default=None, dest='video_frames',
                            help='How many frames of the video given the model is told (default: what the model states)')
    p.add_argument('--num-frames', type=int, default=None, dest='num_frames',
                            help='Number of frames to generate (video)')
    p.add_argument('--fps', type=_a_rate, default=None,
                            help='Output frame rate (video); the frames read of each second of a video asked about (vlm, multimodal)')
    _add_detail_flags(p)
    p.add_argument('--system', default=None,
                            help='System text the model reads before the prompt, where its chat template has a place for one (llm, vlm, multimodal, audio_llm)')
    _add_text_turn_arguments(p)
    p.add_argument('--mode', default=None,
                            choices=['auto', 'text', 'chat', 'image', 'audio', 'video',
                                     't2i', 'img2img', 'inpainting', 't2v', 'i2v', 'v2v'],
                            help='Execution mode. Required for multimodal (text|image). '
                                 'Auto-deduced for other families from inputs provided.')

    chat_group = p.add_mutually_exclusive_group()
    chat_group.add_argument('--chat', action='store_true', default=None, dest='chat_mode',
                            help='Force chat template formatting')
    chat_group.add_argument('--no-chat', action='store_false', dest='chat_mode',
                            help='Force raw text completion')
    _add_diffusion_and_thinking_args(p)
    p.add_argument('--duplex', action='store_true', default=None, dest='duplex',
                   help='Run a simultaneous full-duplex streaming conversation (models declaring flow.duplex)')
    p.add_argument('--duplex-window', default=None, dest='duplex_window',
                   choices=['off', 'basic', 'context'],
                   help='Duplex sliding-window mode when running with --duplex (off, basic, context)')


def _add_calibrate_arguments(calibrate_parser) -> None:
    """`calibrate`'s own, over every argument of a request."""
    calibrate_parser.add_argument('--time-arms', type=int, default=0, metavar='N',
                                  help='after the census, run the request N times under each arm (conservative, '
                                       'calibrated), keep the least execution time of each and byte-compare the '
                                       'outputs; a calibrated arm that is identical and not faster marks the record '
                                       '"prefer conservative" for this hardware profile')
    calibrate_parser.add_argument('--only-missing', action='store_true', dest='only_missing',
                                  help='Write only the records of the components that have no usable one: a record '
                                       'measured on a larger request stays as it is')
    _add_run_arguments(calibrate_parser)


#: Developer commands: listed by `neurobrix --help -v`, hidden from the user's `--help` (they still run).
DEV_COMMANDS = ("calibrate", "autotune", "drift", "coverage")


def _add_verbose(p, top: bool = False) -> None:
    """`-v` before or after the command (under one, SUPPRESS: it never overwrites the one given before)."""
    p.add_argument('-v', '--verbose', action='count', default=0 if top else argparse.SUPPRESS,
                   help='-v: the engine\'s developer lines; -vv: and the traceback of an error (NBX_LOG=debug: both)')


def _add_keep_flags(import_parser) -> None:
    """`import --keep | --no-keep`: this import's choice over the `keep_archive` setting (core/settings.py)."""
    keep = import_parser.add_mutually_exclusive_group()
    keep.add_argument('--keep', action='store_true', dest='keep',
                      help='Keep the downloaded .nbx in the store after the install (default: the keep_archive '
                           'setting, false: removed once the model is installed)')
    keep.add_argument('--no-keep', action='store_true', dest='no_keep',
                      help='Remove the downloaded .nbx after the install even when keep_archive is true')


def _add_config_parser(subparsers) -> None:
    """`neurobrix config get|set <key> [<value>]`: the engine settings a person chooses (core/settings.py)."""
    from neurobrix.core.settings import KNOWN as _SETTINGS
    config_parser = subparsers.add_parser(
        'config',
        help='Read or change an engine setting',
        description='Read or change an engine setting, kept in ~/.neurobrix/config/paths.json beside the configured paths.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Settings:\n"
               + "".join(f"  {k}  ({s['type'].__name__}, default {str(s['default']).lower()}): {s['description']}\n"
                         for k, s in _SETTINGS.items())
               + "\nExamples:\n  neurobrix config get keep_archive\n  neurobrix config set keep_archive true\n"
    )
    config_parser.add_argument('action', choices=['get', 'set'], help='get: print the value; set: write it')
    config_parser.add_argument('key', help='the setting (listed below)')
    config_parser.add_argument('value', nargs='?', default=None, help='the new value (set only)')
    config_parser.add_argument('--json', action='store_true',
                               help='one JSON record on stdout: {"key", "value", "default"}, or {"error"} (exit 1)')


#: the help of `autotune certify`'s two re-prove flags, kept beside the parser that reads them
_REPROVE_GENERATOR_HELP = ('skip only the shapes certified for this card\'s class UNDER THE RUNNING code generator '
                           '(the Triton version and the backend hash); a proof made under another one is re-proven by this '
                           'pass - until then the RUNTIME DOES NOT SERVE IT (a configuration is a property of the compiler '
                           'that produced it: the shape sweeps at runtime and lands in the local replay cache; '
                           'NBX_AUTOTUNE_ANY_GENERATOR=1 serves it anyway, at the caller\'s risk)')
_REPROVE_ONLY_HELP = ('with --reprove-generator and a draft --out: never sweep. A key whose stored configuration '
                      'fails under the running code generator, or that holds none for this card\'s class, is listed '
                      'in the draft\'s reprove_epoch_ledger.tsv with its reason')
_GENERATOR_PYTHON_HELP = ('the interpreter of an environment that runs another triton the engine pins (one per '
                          'pinned generator other than the running one; each is asked which it runs): every key '
                          'this pass files is re-proven under it after the pass, on the same card, into the same '
                          'directory. Without one per pinned generator the pass is refused before any key is measured')
_ONE_GENERATOR_HELP = ('prove under the running generator only, deliberately: the keys filed are not served under '
                       'the other triton the engine pins until a pass under it re-proves them')
_OFF_PROTOCOL_CLOCK_HELP = ('certify even though a card is off this machine\'s protocol clock (the run says so, '
                            'and its timings are not comparable with on-protocol ones)')
_REPROVE_EPOCH_HELP = ('re-prove, into the draft tree --out (required, apart from this one), every key whose '
                       'certification for this card\'s class in CERTIFIED_TREE carries another bits epoch than '
                       'the library\'s: the stored configuration alone, by the oracle and one timing; a key '
                       'that does not re-prove is not swept but listed in the draft\'s reprove_epoch_ledger.tsv '
                       '(tools/certified_epoch_stamp.py replaces a shipped file from the draft)')


def _add_plan_subparser(subparsers):
    """Register `neurobrix plan <target>` (pre-download & weight-free Prism plan)."""
    p = subparsers.add_parser(
        'plan',
        help='Compute a Prism execution plan without downloading or loading weights',
        description='Plan memory placement and strategy from a local .nbx, installed model, '
                    'plan-inputs JSON, or Hub model slug.',
    )
    p.add_argument('target', nargs='?', default=None,
                   help='Local .nbx path, installed model, plan-inputs JSON, or Hub org/name slug')
    p.add_argument('--plan-inputs', default=None, dest='plan_inputs', metavar='PATH_OR_URL',
                   help='Path or URL to a compact plan-inputs JSON payload')
    p.add_argument('--registry', default=None, help='Registry base URL (default: https://neurobrix.org)')
    p.add_argument('--hub', action='store_true', default=False,
                   help='Fetch plan-inputs from the Hub even if the model is installed locally')
    p.add_argument('--hardware', default=None, help='Target hardware profile ID (default: auto-detect)')
    add_engine_flags(p)
    from neurobrix.cli.slow_consent import add_accept_slow_argument
    add_accept_slow_argument(p)   # the engine switch's consent, as `run` asks it
    _add_ssd_stream_argument(p)
    p.add_argument('--height', type=int, default=None, help='Planned output height in pixels')
    p.add_argument('--width', type=int, default=None, help='Planned output width in pixels')
    p.add_argument('--steps', type=int, default=None, help='Planned denoising/inference steps')
    p.add_argument('--num-frames', type=int, default=None, dest='num_frames', help='Planned video frame count')
    p.add_argument('--fps', type=_a_rate, default=None, help='Planned video fps')
    _add_detail_flags(p)
    p.add_argument('--max-tokens', type=int, default=None, dest='max_tokens', help='Planned max decode tokens')
    p.add_argument('--rope-factor', type=float, default=None, dest='rope_factor',
                   help='YaRN RoPE scaling factor >= 1.0 for long-context models (overrides automatic step)')
    p.add_argument('--max-context', type=int, default=None, dest='max_context', help='Planned max KV context')
    p.add_argument('--batch-size', type=int, default=None, dest='batch_size', help='Planned batch size')
    p.add_argument('--mode', default=None, help='Planned execution mode for multimodal models')
    p.add_argument('--prompt', default=None, help='Optional prompt for prompt-token sizing')
    p.add_argument('--input', default=None, dest='input', help='Optional input file path routed by container capability')
    p.add_argument('--input-image', default=None, dest='input_image', action=_OneOrSeveral, help='Optional input image path')
    p.add_argument('--last-image', default=None, dest='last_image', help='Optional path of the image a video ends on')
    p.add_argument('--video', default=None, help='Optional path of the video a video starts from')
    p.add_argument('--video-at', default=None, dest='video_at', choices=['start', 'end'],
                   help='Where the video given stands in the one planned')
    p.add_argument('--video-frames', type=int, default=None, dest='video_frames',
                   help='How many frames of the video given the model is told')
    p.add_argument('--audio', default=None, action=_OneOrSeveral, help='Optional input audio path')
    p.add_argument('--input-video', default=None, dest='input_video', action=_OneOrSeveral, help='Optional input video path')
    p.add_argument('--messages', default=None, metavar='FILE', help='Optional JSON file of a whole conversation, as `run` reads it')
    p.add_argument('--no-resolution-binning', action='store_true', dest='no_resolution_binning',
                   help='Disable vendor resolution binning when sizing')
    p.add_argument('--duplex', action='store_true', default=False,
                   help='Plan for a simultaneous full-duplex streaming session')
    p.add_argument('--duplex-window', default=None, dest='duplex_window',
                   choices=['off', 'basic', 'context'],
                   help='Duplex sliding-window mode when planning with --duplex')
    p.add_argument('--json', action='store_true',
                   help='Emit one neurobrix.plan/1 JSON record on stdout; diagnostics on stderr')

def _add_extra_subparsers(subparsers):
    _add_setup_subparser(subparsers)
    _add_plan_subparser(subparsers)
    _add_upscale_subparser(subparsers)


def _add_setup_subparser(subparsers):
    """Register `neurobrix setup` (hardware-aware PyTorch / Triton Metal runtime installer)."""
    p = subparsers.add_parser(
        'setup',
        help='Install the runtime build this machine needs',
        description='Resolve the right PyTorch or Triton Metal build from config/runtime_matrix.yml, '
                    'show the one-line plan, ask [y/N], install it, and verify it.'
    )
    p.add_argument('--branch', default='auto', choices=['auto', 'triton', 'pytorch'],
                   help='Target compute branch (default: auto - Triton on Linux/macOS, PyTorch on Windows)')
    p.add_argument('-y', '--yes', action='store_true', help='Install without interactive [y/N] confirmation')
    p.add_argument('--plan-only', action='store_true', dest='plan_only', help='Print plan and exit without installing')
    p.add_argument('--json', action='store_true', help='Emit the resolved plan as JSON on stdout')
    p.add_argument('--force-detect', action='store_true', dest='force_detect', help='Re-probe hardware and refresh cache')
    p.add_argument('--dictionary', default=None, metavar='NAME',
                   help='Install only this dictionary, the one a refused request names (e.g. unidic-3.1.0, Japanese)')


def _add_remove_subparser(subparsers):
    remove_parser = subparsers.add_parser(
        'remove',
        help='Remove a model (cache, store, or both)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description='Remove a model from the cache; --store or --all: its .nbx archive too, when one was kept.',
        epilog="""
Examples:
  neurobrix remove Efficient-Large-Model/Sana_1600M_1024px_MultiLing_diffusers             # Cache only (default)
  neurobrix remove Efficient-Large-Model/Sana_1600M_1024px_MultiLing_diffusers --store     # Its kept .nbx archive only
  neurobrix remove Efficient-Large-Model/Sana_1600M_1024px_MultiLing_diffusers --all       # The model and its kept archive
        """
    )
    remove_parser.add_argument('model_name', help='Model name to remove (e.g., Efficient-Large-Model/Sana_1600M_1024px_MultiLing_diffusers)')
    remove_parser.add_argument('--store', action='store_true',
                               help='Remove only its kept .nbx archive from the store (the model stays installed)')
    remove_parser.add_argument('--all', action='store_true',
                               help='Remove the model and its kept .nbx archive')
    remove_parser.add_argument('--purge-quant-cache', action='store_true', dest='purge_quant_cache',
                               help='Remove cached runtime-quantized NBXQ1 weights for this model (refused if original shards were dropped)')
    remove_parser.add_argument('--json', action='store_true', help='One JSON record of what was removed on stdout; human lines on stderr')


def _add_clean_subparser(subparsers):
    # ========================================
    # CLEAN command
    # ========================================
    clean_parser = subparsers.add_parser(
        'clean',
        help='Wipe all downloaded models (store and/or cache)',
        description='Completely remove all models from ~/.neurobrix/store/ and/or ~/.neurobrix/cache/'
    )
    clean_parser.add_argument('--store', action='store_true',
                              help='Delete the store: .nbx archives, partial downloads (.nbx.part) and unverified archives (.nbx.unverified); '
                                   'refused while an import downloads or checks one')
    clean_parser.add_argument('--cache', action='store_true',
                              help='Delete every installed model from cache/; install artefacts and '
                                   'symbolic links are left and named; refused while neurobrix serve runs')
    clean_parser.add_argument('--all', action='store_true', help='Delete both store and cache')
    clean_parser.add_argument('-y', '--yes', action='store_true', help='Skip confirmation prompt')
    clean_parser.add_argument('--dry-run', action='store_true', help='Say what would be deleted, with sizes; delete nothing')
    clean_parser.add_argument('--json', action='store_true',
                              help='one JSON record on stdout, human lines on stderr (schema in neurobrix/cli/json_out.py); needs -y or --dry-run')


def _add_upscale_subparser(subparsers):
    # ========================================
    # UPSCALE command - image super-resolution
    # ========================================
    upscale_parser = subparsers.add_parser(
        'upscale',
        help='Upscale an image using a super-resolution model',
        description='Image super-resolution. Loads an input image, '
                    'runs it through an upscaler model, writes the '
                    'high-resolution result.'
    )
    upscale_parser.add_argument('--model', required=True,
                                help='Upscaler model name (e.g. '
                                     'swin2SR-realworld-sr-x4-64-bsrgan-psnr)')
    # `--input-image` is what `neurobrix run` calls the same file for the same
    # family; accepting both here removes a trap that depended only on which
    # subcommand the user reached first (hub walkthrough, 2026-09-03).
    upscale_parser.add_argument('--input', '--input-image', required=True,
                                dest='input',
                                help='Input image path (PNG/JPEG). '
                                     '`--input-image` is accepted as an alias.')
    upscale_parser.add_argument('--output', required=True,
                                help='Output image path (PNG)')
    add_engine_flags(upscale_parser)      # the engine chosen as `run` chooses it (cli/engine_choice.py)
    upscale_parser.add_argument('--mode', default=None, choices=['compiled', 'sequential', 'triton', 'triton-sequential'],
                                help='The same choice as the engine flags (--mode triton = --triton)')
    upscale_parser.add_argument('--hardware', default=None,
                                help='Hardware profile ID '
                                     '(auto-detected if omitted)')
    upscale_parser.add_argument('--outscale', type=float, default=None,
                                help='Final output scale factor via OpenCV LANCZOS4')
    upscale_parser.add_argument('--alpha-upsampler', default=None, dest='alpha_upsampler',
                                choices=['realesrgan', 'bicubic'],
                                help='Upsampler for alpha channel on transparent inputs')
    upscale_parser.add_argument('--ext', default=None, choices=['auto', 'png', 'jpg'],
                                help='Output image format (auto preserves source; jpg+alpha switches to png)')
    upscale_parser.add_argument('--tile', type=int, default=None,
                                help='Tile size in pixels (0 disables tiling)')
    upscale_parser.add_argument('--tile-pad', type=int, default=None, dest='tile_pad',
                                help='Tile border padding in pixels')
    upscale_parser.add_argument('--tile-overlap', type=int, default=None, dest='tile_overlap',
                                help='Tile overlap in pixels for overlap-averaging upscalers')
    upscale_parser.add_argument('--pre-pad', type=int, default=None, dest='pre_pad',
                                help='Pre-padding border size in pixels')
    upscale_parser.add_argument('--patches-size', type=int, default=None, dest='patches_size',
                                help='Patch size override for patch-based upscalers')
    upscale_parser.add_argument('--padding', type=int, default=None,
                                help='Patch padding override for patch-based upscalers')
    upscale_parser.add_argument('--pad-size', type=int, default=None, dest='pad_size',
                                help='Edge pad size override for patch-based upscalers')
    upscale_parser.add_argument('--fps', type=float, default=None,
                                help='Output frame rate override when upscaling a video')


def _add_autotune_subparser(subparsers):
    """The `autotune` command and its three actions: certify, check, status."""
    autotune_parser = subparsers.add_parser(
        'autotune',
        help='The certified autotune directory: certify a profile, check the directory, show the status')
    autotune_sub = autotune_parser.add_subparsers(dest='action')
    certify_p = autotune_sub.add_parser('certify', help='run every candidate config on every shape the zoo met, against the fp64 oracle; write the files with their proofs')
    certify_p.add_argument('--profile', required=True, help='the vendor profile this machine carries (its file stem, e.g. volta)')
    certify_p.add_argument('--vendor', default=None, help='the vendor directory (default: the one in force)')
    certify_p.add_argument('--census', default=None, help='REFUSED if given: the certifier reads the committed census '
                                                        'table of the profile and the card\'s memory class, nothing else')
    certify_p.add_argument('--out', default=None, help='write here instead of the engine directory (a contributor draft)')
    certify_p.add_argument('--kernels', default=None, help='only these kernels (short or qualified names, comma-separated)')
    certify_p.add_argument('--models', default=None, help='only the census rows of these containers (comma-separated '
                                                        'catalogue names): a re-certification takes the keys it needs first')
    certify_p.add_argument('--skip-proven-since', default=None, help='skip a key a card of the profile proved at or after '
                                                                   'this ISO time (UTC, like the proofs): resume a stopped sweep')
    certify_p.add_argument('--skip-keys', default=None, help='a file of "<kernel qualname> <key repr>" lines: keys a resumed sweep has done')
    certify_p.add_argument('--keys', default=None, help='a file of "<kernel qualname>::<key repr>" lines (a coverage check\'s or a launch record\'s): certify exactly these keys, not the census table')
    certify_p.add_argument('--limit', type=int, default=None, help='stop after this many shapes')
    certify_p.add_argument('--only-missing', action='store_true', help='skip shapes the directory already certifies; '
                           'with --out, the shipped tables are read too (same profile, bits epoch and generator)')
    certify_p.add_argument('--recertify-shipped', action='store_true',
                           help='with --only-missing --out: certify again the shapes the shipped tables already cover')
    certify_p.add_argument('--working-set-mb', type=int, default=None,
                           help='the working-set budget of this run in MiB: every key is priced by its phases before any '
                                'draw and refused by name over it; pass the figure the run\'s guard kills at '
                                '(default: no price door, the operand bound alone)')
    certify_p.add_argument('--allow-uncheckpointed', action='store_true',
                           help='certify with no checkpointer holding the repository - the proofs '
                                'then exist only where they are written, which three mains cuts have '
                                'already cost; say it deliberately or start tools/certified_checkpoint.py')
    certify_p.add_argument('--reprove-unclocked', action='store_true',
                           help='skip only the shapes certified for this card\'s class AT A RECORDED CLOCK; a proof that '
                                'does not say its clock is re-proven at the protocol clock')
    certify_p.add_argument('--reprove-generator', action='store_true', help=_REPROVE_GENERATOR_HELP)
    certify_p.add_argument('--reprove-only', action='store_true', help=_REPROVE_ONLY_HELP)
    certify_p.add_argument('--reprove-epoch-from', default=None, metavar='CERTIFIED_TREE', help=_REPROVE_EPOCH_HELP)
    certify_p.add_argument('--generator-python', action='append', default=None, metavar='PYTHON', help=_GENERATOR_PYTHON_HELP)
    certify_p.add_argument('--one-generator', action='store_true', help=_ONE_GENERATOR_HELP)
    certify_p.add_argument('--allow-off-protocol-clock', action='store_true', help=_OFF_PROTOCOL_CLOCK_HELP)
    check_p = autotune_sub.add_parser('check', help='the directory gate, file by file')
    check_p.add_argument('--dir', default=None)
    check_p.add_argument('--restamp', action='store_true',
                         help='repair a file whose format claim its entries do not satisfy (entries untouched)')
    check_p.add_argument('--json', action='store_true', help='one JSON record on stdout, human lines on stderr (schema in neurobrix/cli/json_out.py)')
    status_p = autotune_sub.add_parser('status', help='the profile in force and what the directory holds for it')
    status_p.add_argument('--json', action='store_true', help='one JSON record on stdout, human lines on stderr (schema in neurobrix/cli/json_out.py)')


def _add_inspect_command(subparsers) -> None:
    inspect_parser = subparsers.add_parser(
        'inspect',
        help='Inspect a .nbx file or an installed model',
        description='Show contents and metadata of a .nbx container. Accepts '
                    'either a path to a .nbx file or the name of an installed '
                    'model.'
    )
    inspect_parser.add_argument('nbx_path', metavar='PATH_OR_MODEL',
                                help='Path to a .nbx file, or an installed model name')
    inspect_parser.add_argument('--topology', action='store_true', help='Show topology details')
    inspect_parser.add_argument('--weights', action='store_true', help='Show weight statistics')
    inspect_parser.add_argument('--licenses', action='store_true', help='Show in full the licenses of the works of other authors the model holds')
    inspect_parser.add_argument('--json', action='store_true', help='one JSON record on stdout, human lines on stderr (schema in neurobrix/cli/json_out.py)')


def create_parser(show_dev: bool = False):
    """Create the main argument parser with subcommands. `show_dev`: the developer commands are listed in the help."""
    from neurobrix.cli.utils import REGISTRY_URL, IMPORT_EXAMPLES     # not at import: it resolves the paths

    parser = argparse.ArgumentParser(
        prog='neurobrix', description='NeuroBrix - Universal Deep Learning Inference Engine',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=EPILOG,
    )

    parser.add_argument(
        '--version',
        action='version',
        version=f'NeuroBrix v{__version__}'
    )
    _add_verbose(parser, top=True)

    subparsers = parser.add_subparsers(
        dest='command',
        help='Available commands',
        required=True
    )

    # ========================================
    # RUN command
    # ========================================
    run_parser = subparsers.add_parser(
        'run',
        help='Run inference using NBX Engine',
        description='Run inference using Prism ExecutionPlan + NBX Engine. Family is read from manifest.'
    )
    _add_run_command_arguments(run_parser)

    # ========================================
    # CALIBRATE command - the precision calibration record (DtypeEngine fp32 islands)
    # ========================================
    calibrate_parser = subparsers.add_parser(
        'calibrate',
        help='Measure the precision calibration record of a model (DtypeEngine fp32 islands)',
        description='Run one request on the conservative reference path with the per-op '
                    'magnitude census installed and write the calibration record every '
                    'later run derives its fp32 islands from. Same request arguments as `run`; '
                    'a family without media inputs takes its stimulus from config/families/<family>.yml.'
    )
    _add_calibrate_arguments(calibrate_parser)

    _add_autotune_subparser(subparsers)

    drift_parser = subparsers.add_parser(
        'drift',
        help='Name the first op where the Triton engine drifts from the ATen oracle on one request',
        description='Run the same request on the ATen oracle (sequential by default) and on the Triton '
                    'engine, each writing its per-op record, and name the first op in the oracle\'s '
                    'order whose values depart beyond the bound - the site to open. Same request '
                    'arguments as `run`.'
    )
    drift_parser.add_argument('--out', default=None, help='report directory (default ~/.neurobrix/.cache/drift/<model>)')
    drift_parser.add_argument('--bound', type=float, default=0.02,
                              help='relative deviation of a per-op window that names a site (default 0.02)')
    drift_parser.add_argument('--top', type=int, default=12, help='how many of the largest deviations to list')
    drift_parser.add_argument('--oracle', default='sequential', choices=['sequential', 'compiled'],
                              help='the ATen arm (default: sequential, op by op)')
    _add_run_arguments(drift_parser)


    # ========================================
    # COVERAGE command
    # ========================================
    coverage_parser = subparsers.add_parser(
        'coverage',
        help='Which installed containers actually reach a symbol',
        description='Census the installed containers for an ATen op or a metadata field. '
                    'A test that exercises nothing is green, and this answers, before a '
                    'cell is written, whether a model run can reach the code it claims to '
                    'validate. It reads graphs, so it answers questions about the graph - '
                    'never about a runtime decision such as which attention branch was '
                    'taken, which is chosen while running and is not a node in any graph.'
    )
    coverage_parser.add_argument('symbol', nargs='?', default=None,
                                 metavar='OP',
                                 help='an ATen op, with or without the `aten::` prefix')
    coverage_parser.add_argument('--rarest', type=int, default=0, metavar='N',
                                 help='list the N ops the fewest containers carry')
    coverage_parser.add_argument('--unreached', action='store_true',
                                 help='ops the engine classifies that NO container carries')
    coverage_parser.add_argument('--field', default=None, metavar='KEY',
                                 help='a container metadata key, and the values declared for it')
    coverage_parser.add_argument('--json', action='store_true', help='one JSON record on stdout, human lines on stderr (schema in neurobrix/cli/json_out.py)')

    # ========================================
    # INFO command
    # ========================================
    info_parser = subparsers.add_parser(
        'info',
        help='Display system information',
        description='Show NeuroBrix system status, available models, and hardware'
    )
    info_parser.add_argument('--models', action='store_true', help='List available models')
    info_parser.add_argument('--hardware', action='store_true', help='Show hardware profiles')
    info_parser.add_argument('--system', action='store_true', help='Show system configuration')
    info_parser.add_argument('--json', action='store_true', help='one JSON record on stdout, human lines on stderr (schema in neurobrix/cli/json_out.py)')

    _add_inspect_command(subparsers)

    # ========================================
    # IMPORT command
    # ========================================
    import_parser = subparsers.add_parser(
        'import',
        help='Download model from NeuroBrix registry',
        description='Download a .nbx model from neurobrix.org and extract to local cache',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n"
               + "".join(f"  neurobrix import {ref}\n" for ref in IMPORT_EXAMPLES)
               + "\nRun `neurobrix hub` to list every model the registry serves.\n"
    )
    import_parser.add_argument('model_ref',
                               help=f'Model reference: org/name (e.g., {IMPORT_EXAMPLES[0]})')
    import_parser.add_argument('--registry', default=None, help=f'Registry URL (default: {REGISTRY_URL})')
    import_parser.add_argument('--force', action='store_true', help='Re-download even if already cached')
    _add_keep_flags(import_parser)
    import_parser.add_argument('--container', default=None, metavar='FILE.nbx',
                               help='Install from (or record the name of an entry installed from) a container this '
                                    'machine already holds, verified against the sha256 the hub serves; nothing is '
                                    'downloaded')
    import_parser.add_argument('--accept-license', action='store_true', dest='accept_license',
                               help='Ignored with an informational note (model licence acceptance is no longer required).')
    import_parser.add_argument('--json', action='store_true',
                               help='One NDJSON event per phase on stdout (info, download with byte '
                                    'counts, downloaded, extracting, installed, done | error); human lines on stderr')


    # ========================================
    # LIST command
    # ========================================
    list_parser = subparsers.add_parser(
        'list',
        help='List installed models',
        description='Show installed models (cache) and downloaded archives (store)'
    )
    list_parser.add_argument('--store', action='store_true',
                             help='Show the .nbx archives kept in the store (import --keep, or keep_archive)')
    list_parser.add_argument('--json', action='store_true', help='one JSON record on stdout, human lines on stderr (schema in neurobrix/cli/json_out.py)')

    # ========================================
    # REMOVE command
    # ========================================
    _add_remove_subparser(subparsers)

    _add_clean_subparser(subparsers)

    _add_config_parser(subparsers)

    # ========================================
    # HUB command - Browse registry
    # ========================================
    hub_parser = subparsers.add_parser(
        'hub',
        help='Browse models on the NeuroBrix registry',
        description='List all models available for download on neurobrix.org',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  neurobrix hub                        # List all models
  neurobrix hub --category IMAGE       # Filter by category
  neurobrix hub --search sana          # Search by name/tag
  neurobrix hub --category LLM -s chat # LLM models matching "chat"
        """
    )
    # NO `choices=` HERE, DELIBERATELY. The category vocabulary belongs to the
    # registry, and a copy of it compiled into the CLI drifts: the previous
    # list still offered the retired AUDIO and SPEECH and had no value at all
    # for TTS, STT or AUDIO_LLM, which made 11 of 45 published models
    # unreachable by category (hub walkthrough, 2026-09-03). The value is
    # validated against the registry's own vocabulary at request time, and an
    # invalid one is answered with the list the registry publishes.
    hub_parser.add_argument('--category', '-c', default=None,
                            help='Filter by category. Any category the registry '
                                 'serves is accepted; an invalid value prints the '
                                 'valid ones.')
    hub_parser.add_argument('--search', '-s', default=None, help='Search models by name, tag, or description')
    hub_parser.add_argument('--registry', default=None, help=f'Registry URL (default: {REGISTRY_URL})')
    hub_parser.add_argument('--json', action='store_true', help='one JSON record on stdout, human lines on stderr (schema in neurobrix/cli/json_out.py)')

    # ========================================
    # SERVE command
    # ========================================
    serve_parser = subparsers.add_parser(
        'serve',
        help='Start persistent model serving daemon',
        description='Load model weights into VRAM and serve requests via Unix socket.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  neurobrix serve --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --hardware v100-32g
  neurobrix serve --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --hardware v100-32g --timeout 3600
        """
    )
    serve_parser.add_argument('--model', required=True, help='Model name')
    serve_parser.add_argument('--hardware', default=None, help='Hardware profile ID. Auto-detected if omitted.')
    serve_parser.add_argument('--timeout', type=int, default=None,
                              help='Idle timeout in seconds (overrides configured idle_timeout_s for this launch)')
    _add_serve_tuning_flags(serve_parser)
    serve_parser.add_argument('--foreground', action='store_true',
                              help='Run in foreground (block terminal, for debugging)')
    serve_parser.add_argument('--ready-fd', type=int, default=None,
                              help='POSIX: an inherited pipe fd; the ready record (one JSON line) is '
                                   'written there once the daemon accepts, then the fd is closed')
    serve_parser.add_argument('--http', action='store_true',
                              help='Also serve the OpenAI-compatible HTTP API (/v1/...) on this daemon '
                                   '(default address: serving.http_host:http_port in config/system.yml)')
    serve_parser.add_argument('--http-host', default=None,
                              help='Address of the HTTP API (with --http); a non-loopback one needs --api-key-file')
    serve_parser.add_argument('--http-port', type=int, default=None, help='Port of the HTTP API (with --http)')
    serve_parser.add_argument('--api-key-file', default=None,
                              help='A file holding the API key the HTTP API requires (Authorization: Bearer)')
    serve_parser.add_argument('--ready-file', default=None,
                              help='A file the ready record (one JSON line) is written to, whole, once '
                                   'the daemon accepts (the Windows launcher reads it there)')
    # Execution modes (mutually exclusive). When no flag is passed the
    # default is --triton, whether torch is installed or not (orders row 251).
    # Mirror of run_parser.
    serve_parser.add_argument('--compiled', action='store_true',
                              help='PyTorch fused graph + cuDNN/cuBLAS (the PyTorch branch; the default engine is --triton)')
    serve_parser.add_argument('--sequential', action='store_true',
                              help='PyTorch eager op-by-op (no fusion, debug)')
    serve_parser.add_argument('--triton', action='store_true',
                              help='Triton-pure compiled mode (NeuroBrix Triton kernels; the default)')
    serve_parser.add_argument('--triton-sequential', action='store_true', dest='triton_sequential',
                              help='Triton-pure eager op-by-op (debug Triton)')

    # ========================================
    # CHAT command
    # ========================================
    chat_parser = subparsers.add_parser(
        'chat',
        help='Interactive chat with running daemon',
        description='Connect to a running serving daemon for multi-turn LLM chat.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  neurobrix chat
  neurobrix chat --temperature 0.7
  neurobrix chat --repetition-penalty 1.2

Slash commands (inside chat):
  /new      Start new conversation
  /context  Show token usage
  /status   Show engine status
  /quit     Exit chat
        """
    )
    _add_chat_serving_flags(chat_parser)
    _add_chat_sampling_and_turn_arguments(chat_parser)

    # ========================================
    # STOP command
    # ========================================
    subparsers.add_parser(
        'stop',
        help='Stop the serving daemon and free VRAM',
        description='Gracefully stop the running daemon, unload weights, and free GPU memory.',
    )

    # ========================================
    # DOCTOR command
    # ========================================
    doctor_p = subparsers.add_parser(
        'doctor',
        help='Diagnose installation problems (PATH, PyTorch/CUDA, GPU visibility)',
        description=(
            'Check that neurobrix is installed, on PATH, and able to see your '
            'GPU. Reports the exact command to fix a PyTorch build that does '
            'not match your driver or GPU generation. Exits non-zero when it '
            'finds something that will block a real run.'
        ),
    )
    doctor_p.add_argument('--json', action='store_true', help='one JSON record on stdout, human lines on stderr (schema in neurobrix/cli/json_out.py)')

    # ========================================
    # VALIDATE command
    # ========================================
    validate_parser = subparsers.add_parser(
        'validate',
        help='Validate NBX file integrity',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description='''
Validate .nbx archive structure and integrity.

Validation levels:
  structure  - Check files exist in ZIP
  schema     - Parse JSON and validate required fields
  coherence  - Cross-reference weights_index with shards (default)
  deep       - Read safetensors headers, verify checksums
''',
    )
    validate_parser.add_argument('nbx_files', nargs='+', type=Path, help='Path(s) to .nbx file(s)')
    validate_parser.add_argument('--level', '-l', default='coherence',
                                 choices=['structure', 'schema', 'coherence', 'deep'],
                                 help='Validation depth (default: coherence)')
    validate_parser.add_argument('--strict', action='store_true', help='Exit on first failure')
    validate_parser.add_argument('--json', action='store_true', help='Output results as JSON')
    validate_parser.add_argument('--verbose', '-v', action='store_true', help='Show detailed info')

    _add_extra_subparsers(subparsers)
    for name, sub in subparsers.choices.items():
        if not any('-v' in a.option_strings for a in sub._actions):    # `validate` keeps its own -v
            _add_verbose(sub)
    if not show_dev:
        subparsers._choices_actions = [a for a in subparsers._choices_actions if a.dest not in DEV_COMMANDS]
        subparsers.metavar = "{" + ",".join(n for n in subparsers.choices if n not in DEV_COMMANDS) + "}"
    return parser


def _utf8_streams(*streams) -> None:
    """stdout and stderr in UTF-8 wherever the platform's default is another code page (Windows' cp1252 when piped or
    redirected): a generated character outside it ended the run in UnicodeEncodeError."""
    for stream in streams:
        enc = (getattr(stream, "encoding", "") or "").lower().replace("_", "-")
        if enc not in ("utf-8", "utf8") and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


#: the loggers the engine's command line owns (neurobrix/cli/terminal.py configures them)
LOGGERS = ("neurobrix", "nbxtensor")


#: the commands whose door is called and whose return is not read: command -> (module of cli/commands, function)
CALLED = {
    'import': ('registry', 'cmd_import'),
    'list': ('registry', 'cmd_list'),
    'remove': ('registry', 'cmd_remove'),
    'clean': ('registry', 'cmd_clean'),
    'config': ('config', 'cmd_config'),
    'hub': ('registry', 'cmd_hub'),
    'info': ('info', 'cmd_info'),
    'inspect': ('info', 'cmd_inspect'),
    'serve': ('serve', 'cmd_serve'),
    'chat': ('chat', 'cmd_chat'),
    'stop': ('serve', 'cmd_stop'),
    'validate': ('validate', 'cmd_validate'),
    'setup': ('setup', 'cmd_setup'),
    'plan': ('plan', 'cmd_plan'),
    'upscale': ('upscale', 'cmd_upscale'),
}


def _run_called(command: str, args) -> None:
    _module, _function = CALLED[command]
    _rc = getattr(importlib.import_module(f"neurobrix.cli.commands.{_module}"), _function)(args)
    if isinstance(_rc, int) and not isinstance(_rc, bool) and _rc != 0:
        sys.exit(_rc)


def _build_parser(show_dev: bool):
    from neurobrix.core.paths import neurobrix_home
    neurobrix_home(create=False)
    return create_parser(show_dev=show_dev)


def main():
    """Main entry point."""
    _utf8_streams(sys.stdout, sys.stderr)
    from neurobrix.cli import terminal
    from neurobrix.core.paths import PathNotConfigured

    def _configure(verbose: int, as_json: bool) -> None:
        # ONE terminal handler: developer lines under -v, tracebacks under -vv; --json keeps stderr for what is wrong
        try:
            terminal.configure(*terminal.resolve(verbose, quiet_default=as_json), roots=LOGGERS)
        except terminal.LogLevelRefused as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(2)

    _configure(terminal.verbosity(sys.argv[1:]), "--json" in sys.argv[1:])   # building the parser reads the paths
    try:
        parser = _build_parser(terminal.verbosity(sys.argv[1:]) > 0)
    except PathNotConfigured as e:
        _fail_path(e)
    args = parser.parse_args()
    _configure(getattr(args, "verbose", 0) or 0, bool(getattr(args, "json", False)))
    if os.environ.get("NBX_CENSUS") == "1":
        # The certification census (kernels/census.py): this process becomes a shadow -
        # no device memory, no launch, no value, no weight file - and records every key
        # the dispatch would hand the launcher. Only requested here: the Triton branch's
        # start-up installs it when the branch is chosen, before any of its own services.
        from neurobrix.kernels import census as _census
        _census.request(hardware=getattr(args, "hardware", None))
    # the update notice from the cache and the local metadata only; the index is asked by a detached child
    importlib.import_module("neurobrix.cli.update_check").warn(args)

    from neurobrix.core.runtime.engines import PyTorchBranchNotInstalledError, TritonBranchNotInstalledError
    try:
        if args.command == 'autotune':
            from neurobrix.cli.commands.autotune import cmd_autotune
            return cmd_autotune(args)
        if args.command == 'drift':
            from neurobrix.cli.commands.drift import cmd_drift
            return cmd_drift(args)
        if args.command == 'calibrate':
            from neurobrix.cli.commands.calibrate import cmd_calibrate
            _rc = cmd_calibrate(args)
            if _rc:
                sys.exit(int(_rc))
        elif args.command == 'run':
            from neurobrix.cli.commands.run import run_command as cmd_run
            # cmd_run returns a non-zero status on refusal paths (mode-flag
            # conflict, gate errors) - a loud refusal that exits 0 turns
            # every harness cell into a silent false-green (the tseq
            # `--triton --sequential` no-op class, 2026-09-02).
            _rc = cmd_run(args)     # under --explain-plan --json the record is its only stdout line (the rest logs)
            if _rc:
                sys.exit(int(_rc))
        elif args.command in CALLED:
            _run_called(args.command, args)
        elif args.command == 'coverage':
            from neurobrix.cli.commands.coverage import cmd_coverage
            return cmd_coverage(args)

        elif args.command == 'doctor':
            from neurobrix.cli.commands.doctor import cmd_doctor
            sys.exit(cmd_doctor(args))
        else:
            parser.print_help()
            sys.exit(1)

    except KeyboardInterrupt:
        print("\nInterrupted by user", file=sys.stderr)
        sys.exit(130)
    except PathNotConfigured as e:
        _fail_path(e)
    except FileNotFoundError as e:
        fail(e, trace=False)
    except ValueError as e:
        fail(e, trace=False)
    except (PyTorchBranchNotInstalledError, TritonBranchNotInstalledError) as e:
        # An engine asked for where its branch (torch, triton) is not installed: the named message, never a traceback dump
        fail(e, trace=False)
    except ModuleNotFoundError as e:
        if (e.name or "").split(".")[0] != "torch":
            fail(e, unexpected=True)
        # a PyTorch-engine path that imports torch before any mode check: the same message, never a traceback dump
        from neurobrix.core.runtime.engines import torch_missing_message
        fail(torch_missing_message(f'neurobrix {args.command}'), trace=False)
    except Exception as e:
        fail(e, unexpected=True)


def _fail_path(e) -> None:
    """A configured location that does not exist (`core.paths.PathNotConfigured`): one line and its remedy."""
    from neurobrix.core.paths import InvalidPath
    msg = str(e) if isinstance(e, InvalidPath) else f"{e} Create or mount that directory, or change the setting that names it."
    fail(msg, trace=False, exc=e)


def fail(e, trace: bool = True, unexpected: bool = False, exc=None, what: str = "", drain=None) -> None:
    """An error said once on stderr, `Error: <cause>` (its remedy in the cause's text, or a missing compiler named:
    nbxtensor's install_help); the traceback under -vv. Exit 1. `drain`: the engine's device drained first, so a device
    error reported late (Metal) is said here, once, not raised by torch's allocator at exit (SIGABRT)."""
    try:
        drain and drain()
    except Exception as late:
        e = RuntimeError(f"{e} - the device then reported: {late}")
    from neurobrix.core.slow_consent import engine_switch_question
    if not isinstance(e, str) and engine_switch_question(e, "model") is not None:
        e, trace, unexpected = str(e), False, False      # a named refusal (the CPU plan is another engine's), said once
    import logging
    from neurobrix.cli import terminal
    log = logging.getLogger("neurobrix.cli")
    named = None
    if not isinstance(e, str) and branch_door.chosen() == "triton":
        named = branch_door.module("cli_support", mode="triton").compiler_missing(e)
    log.error(f"Error: {named or what + (type(e).__name__ + ': ' if unexpected and not isinstance(e, str) else '') + str(e)}")
    if terminal.tracebacks() and (exc or not isinstance(e, str)):
        log.debug("Traceback:", exc_info=exc or e)
    elif trace and not named and not isinstance(e, str):
        log.error("(neurobrix -vv ... prints the traceback)")
    sys.exit(1)
