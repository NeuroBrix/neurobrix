"""CPU contract, state-machine, creator-parity, and mutant-killing tests for
`core/config/duplex_contract.py` and `core/flow/duplex_session.py` (Card #4093).

Runs in both `nbx_t214` (full creator comparison on CPU) and `nbx_notorch`
(zero-Torch verification + all pure-Python/NumPy contract & state-machine tests).
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.config.duplex_contract import (
    DuplexContract,
    has_duplex_contract,
    read_duplex_contract,
    resolve_full_duplex_options,
    resolve_half_duplex_options,
)
from neurobrix.core.flow.duplex_session import (
    BasicEvictionPlan,
    ContextRebuildPlan,
    FullDuplexSession,
    HalfDuplexSession,
    HalfDuplexSessionManager,
    StreamingMelExtractor,
    Token2WavStreamState,
    run_voice_chunk,
    sample_voice_code,
    score_half_duplex_logits,
    top_k_top_p_filter_1d,
)
from neurobrix.core.runtime.capabilities import describe_container_capabilities
from neurobrix.core.runtime.request_options import Model, RefusedInput, settle

REPO_ROOT = Path(__file__).resolve().parents[3]
CREATOR_DIR = Path("/home/mlops/.cache/huggingface/modules/transformers_modules/MiniCPM-o-4_5")


def _creator_dir_available() -> bool:
    try:
        return CREATOR_DIR.is_dir()
    except OSError:
        return False
REAL_CONTAINER_NBX = Path("/mnt/ai_datasets/c4010_v02/multimodal/MiniCPM-o-4_5/model.nbx")


_AUDIO_FACTS = {"sample_rate": 16000, "n_fft": 400, "hop_length": 160, "n_mels": 80}


def _sample_topology() -> Dict[str, Any]:
    """Exact Amendment 57 topology.json payload (synthetic copy for portable tests)."""
    return {
        "components": {"llm": {}, "apm": {}, "apm_stream": {}},
        "flow": {
            "type": "vlm",
            "speech": {
                "vocoder": {
                    "sample_rate": 24000,
                    "mel_bins": 80,
                    "pre_lookahead_len": 3,
                }
            },
            "duplex": {
                "components": {
                    "audio_encoder": "apm_stream",
                    "flow_encoder": "flow_encoder_stream",
                    "flow_decoder": "flow_dit_stream",
                    "vocoder": "hift_stream",
                },
                "tokens": {
                    "unit_start": 151683,
                    "unit_end": 151684,
                    "listen": 151705,
                    "speak": 151706,
                    "tts_bos": 151703,
                    "chunk_eos": 151718,
                    "chunk_tts_eos": 151721,
                    "turn_eos": 151717,
                    "tts_pad": 151722,
                },
                "forbidden_token_ids": [7, 8, 94, 151718, 151722],
                "system_prompt": {
                    "before": "<|im_start|>system\n",
                    "text": "Streaming Omni Conversation.",
                    "before_voice": "\n<|audio_start|>",
                    "after_voice": "<|audio_end|>",
                    "after": "<|im_end|>",
                },
                "hearing": {
                    "unit_ms": 1000,
                    "first_unit_ms": 1035,
                    "extra_frames": 2,
                    "log_floor": -10.0,
                    "log_floor_below_seconds": 5,
                    "dynamic_range": 8.0,
                    "slide_at_seconds": 30,
                    "slide_seconds": 10,
                    "max_positions": 1500,
                },
                "drawing": {
                    "mode": "sampling",
                    "temperature": 0.7,
                    "top_k": 100,
                    "top_p": 0.8,
                    "repetition_penalty": 1.05,
                    "repetition_window": 512,
                    "listen_scale": 1.0,
                    "listen_top_k": None,
                    "scaled_token_id": 151645,
                    "force_listen_count": 0,
                    "max_tokens_per_unit": 20,
                    "end_of_unit": "explicit",
                },
                "voice": {
                    "temperature": 0.8,
                    "repetition_penalty": 1.05,
                    "repetition_window": 16,
                    "max_new_tokens": 26,
                    "min_new_tokens": 26,
                    "chunk_tokens": 25,
                    "flush_min_tokens": 8,
                    "silence_prefix": [4218, 4218, 4218],
                    "pcm16": True,
                    "min_seconds": 1.0,
                },
                "vocoder_cache": {
                    "mel_frames": 8,
                    "samples_per_frame": 480,
                    "attention_tail_frames": 100,
                    "crossfade": "hamming",
                    "noise_frames": 30000,
                },
                "n_timesteps": 10,
                "window": {
                    "mode": "off",
                    "high_tokens": 8000,
                    "low_tokens": 6000,
                    "max_units": 24,
                    "previous_max_tokens": 500,
                    "previous_marker": "\n\nprevious: ",
                },
                "half_duplex": {
                    "text_chunk_tokens": 10,
                    "audio_chunk_tokens": 25,
                    "extra_frames": 0,
                    "max_tokens": 256,
                    "length_penalty": 1.0,
                    "repetition_penalty": 1.02,
                    "repetition_window": 128,
                    "window": {
                        "high_tokens": 8000,
                        "low_tokens": 6000,
                    },
                    "forbidden_token_ids": [2, 3, 5, 7, 8],
                },
            },
        },
    }


# ---------------------------------------------------------------------------
# 1. Zero-Torch and zero-nbxtensor purity (Red Lines 1 & 3)
# ---------------------------------------------------------------------------

def test_core_duplex_modules_import_without_torch_or_nbxtensor():
    """Both core modules must import cleanly with sys.modules['torch']=None and
    sys.modules['nbxtensor']=None, and contain zero AST imports of either."""
    for rel in (
        "src/neurobrix/core/config/duplex_contract.py",
        "src/neurobrix/core/flow/duplex_session.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in ("torch", "nbxtensor"), f"Forbidden import {alias.name} in {rel}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in ("torch", "nbxtensor"), f"Forbidden from-import {node.module} in {rel}"

    code = (
        "import sys; sys.modules['torch'] = None; sys.modules['nbxtensor'] = None; "
        "import neurobrix.core.config.duplex_contract as dc; "
        "import neurobrix.core.flow.duplex_session as ds; "
        "assert hasattr(dc, 'read_duplex_contract') and hasattr(ds, 'FullDuplexSession')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed: {proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Strict contract reader, real topology.json, capabilities & request_options
# ---------------------------------------------------------------------------

def test_read_real_minicpmo_topology_if_present():
    if not REAL_CONTAINER_NBX.is_file():
        pytest.skip("Real container .nbx not mounted on this host")
    with zipfile.ZipFile(REAL_CONTAINER_NBX) as zf:
        topo = json.loads(zf.read("topology.json"))
        pre = json.loads(zf.read("modules/processor/preprocessor_config.json"))
    assert has_duplex_contract(topo) is True
    c = read_duplex_contract(topo)
    assert c.output_sample_rate == 24000
    assert c.mel_bins == 80
    audio_cfg = pre["audio"]
    ext_real = StreamingMelExtractor(
        c,
        sample_rate=audio_cfg["sample_rate"],
        n_fft=audio_cfg["n_fft"],
        hop_length=audio_cfg["hop_length"],
        n_mels=audio_cfg["n_mels"],
    )
    assert ext_real.sample_rate == audio_cfg["sample_rate"]
    assert c.components.audio_encoder == "apm_stream"
    assert c.tokens.listen == 151705
    assert c.drawing.scaled_token_id == 151645
    assert c.drawing.top_k == 100
    assert c.window.previous_max_tokens == 500
    assert c.window.previous_marker == "\n\nprevious: "
    assert len(c.forbidden_token_ids) == 6967
    assert len(c.half_duplex.forbidden_token_ids) == 6975


def _all_leaf_paths(obj: Dict[str, Any], prefix: Tuple[str, ...] = ()) -> List[Tuple[str, ...]]:
    paths: List[Tuple[str, ...]] = []
    for k, v in obj.items():
        p = prefix + (k,)
        paths.append(p)
        if isinstance(v, dict):
            paths.extend(_all_leaf_paths(v, p))
    return paths


def test_every_required_key_removed_raises_named_contract_refusal():
    base = _sample_topology()
    contract = read_duplex_contract(base)
    assert isinstance(contract, DuplexContract)
    assert contract.output_sample_rate == 24000

    duplex_paths = _all_leaf_paths(base["flow"]["duplex"], ("flow", "duplex"))
    all_paths = duplex_paths + [("flow", "speech", "vocoder", "sample_rate"), ("flow", "speech", "vocoder", "mel_bins")]
    for path in all_paths:
        mutated = copy.deepcopy(base)
        parent = mutated
        for step in path[:-1]:
            parent = parent[step]
        missing_key = path[-1]
        del parent[missing_key]
        with pytest.raises(ContractRefusal) as exc_info:
            read_duplex_contract(mutated)
        assert missing_key in str(exc_info.value), f"Refusal did not name {missing_key!r}: {exc_info.value}"

    bad_mode = copy.deepcopy(base)
    bad_mode["flow"]["duplex"]["drawing"]["mode"] = "beam"
    with pytest.raises(ContractRefusal):
        read_duplex_contract(bad_mode)

    bad_win = copy.deepcopy(base)
    bad_win["flow"]["duplex"]["window"]["mode"] = "sliding"
    with pytest.raises(ContractRefusal):
        read_duplex_contract(bad_win)

    bad_bool_as_int = copy.deepcopy(base)
    bad_bool_as_int["flow"]["duplex"]["n_timesteps"] = True
    with pytest.raises(ContractRefusal):
        read_duplex_contract(bad_bool_as_int)


def test_capabilities_and_request_options_duplex(tmp_path: Path):
    topo_yes = _sample_topology()
    topo_no = copy.deepcopy(topo_yes)
    del topo_no["flow"]["duplex"]
    manifest = {"family": "multimodal", "model_name": "synthetic-omni"}

    caps_yes = describe_container_capabilities(tmp_path, manifest=manifest, topology=topo_yes, defaults={})
    caps_no = describe_container_capabilities(tmp_path, manifest=manifest, topology=topo_no, defaults={})
    assert caps_yes["duplex"] is True
    assert caps_no["duplex"] is False

    m_yes = Model("synthetic-omni", "multimodal", tmp_path, topo_yes, {})
    m_no = Model("synthetic-omni-no-duplex", "multimodal", tmp_path, topo_no, {})

    settled_ok = settle(m_yes, {"duplex": True, "duplex_window": "context"}, mode_required=False)
    assert "duplex" not in settled_ok.unread
    assert "duplex_window" not in settled_ok.unread

    with pytest.raises(RefusedInput) as exc_no:
        settle(m_no, {"duplex": True}, mode_required=False)
    assert exc_no.value.flag == "--duplex"

    with pytest.raises(RefusedInput) as exc_bad_win:
        settle(m_yes, {"duplex": True, "duplex_window": "invalid"}, mode_required=False)
    assert exc_bad_win.value.flag == "--duplex-window"


def test_request_overrides_full_and_half_duplex():
    contract = read_duplex_contract(_sample_topology())

    fd = resolve_full_duplex_options(
        contract,
        {
            "system_prompt": "Custom prompt.",
            "heard_voice_audio": "/tmp/heard.wav",
            "vocoder_voice_audio": "/tmp/vocoder.wav",
            "generate_audio": False,
            "ls_mode": "implicit",
            "force_listen_count": 2,
            "decode_mode": "greedy",
            "temperature": 0.5,
            "top_k": 40,
            "top_p": 0.9,
            "listen_prob_scale": 1.3,
            "listen_top_k": 3,
            "text_repetition_penalty": 1.12,
            "text_repetition_window": 256,
            "max_new_speak_tokens_per_chunk": 15,
            "tts_temperature": 0.6,
            "tts_repetition_penalty": 1.1,
            "n_timesteps": 8,
            "window": {"mode": "context", "high_tokens": 4000, "low_tokens": 2000, "max_units": 12, "previous_max_tokens": 300},
            "unit_ms": 1000,
            "first_unit_ms": 1035,
            "extra_frames": 2,
            "max_slice_nums": [1, 4],
            "stack_frames": 2,
            "unit_text": "hello",
        },
    )
    assert fd.system_prompt_text == "Custom prompt."
    assert fd.heard_voice_audio == "/tmp/heard.wav"
    assert fd.vocoder_voice_audio == "/tmp/vocoder.wav"
    assert fd.generate_audio is False
    assert fd.end_of_unit == "implicit"
    assert fd.force_listen_count == 2
    assert fd.decode_mode == "greedy"
    assert fd.listen_scale == pytest.approx(1.3)
    assert fd.listen_top_k == 3
    assert fd.window_mode == "context"
    assert fd.window_max_units == 12
    assert fd.window_previous_max_tokens == 300
    assert fd.max_slice_nums == (1, 4)
    assert fd.stack_frames == 2
    assert fd.unit_text == "hello"

    with pytest.raises(ValueError, match="scaled_token_id"):
        resolve_full_duplex_options(contract, {"scaled_token_id": 151705})

    hd = resolve_half_duplex_options(
        contract,
        {
            "audio_chunk_tokens": 30,
            "max_tokens": 128,
            "length_penalty": 1.1,
            "repetition_penalty": 1.05,
            "window": {"high_tokens": 5000, "low_tokens": 3000},
            "is_last_chunk": True,
            "generate_audio": False,
            "do_sample": False,
            "enable_thinking": True,
            "use_tts_template": False,
            "omni_mode": True,
            "teacher_forcing": "Say this",
            "enable_speculative_snapshot": True,
            "restore_speculative_snapshot": True,
            "reset_token2wav_cache": True,
        },
    )
    assert hd.audio_chunk_tokens == 30
    assert hd.max_tokens == 128
    assert hd.length_penalty == pytest.approx(1.1)
    assert hd.window_enabled is True
    assert hd.is_last_chunk is True
    assert hd.generate_audio is False
    assert hd.teacher_forcing == "Say this"

    with pytest.raises(ValueError, match="extra_frames"):
        resolve_half_duplex_options(contract, {"extra_frames": 2})


# ---------------------------------------------------------------------------
# 3. StreamingMelExtractor & APM cache reset (>= 1500 vs > 1500 mutant)
# ---------------------------------------------------------------------------

def test_streaming_mel_extractor_1st_unit_5s_threshold_30s_slide_and_apm_reset():
    contract = read_duplex_contract(_sample_topology())
    ext = StreamingMelExtractor(contract, **_AUDIO_FACTS)
    rng = np.random.default_rng(42)

    w0 = rng.normal(0.0, 0.1, size=16000).astype(np.float32)
    plan0 = ext.push_duplex_audio(w0)
    assert plan0 is not None
    assert plan0.mel.shape == (1, 80, 102)
    assert plan0.prefix_extra_frames == 0
    assert plan0.suffix_extra_frames == 2
    assert plan0.max_seq_len_before_crop == 51
    assert plan0.frame_index.tolist() == [list(range(0, 50))]
    assert plan0.position_ids.tolist() == [list(range(0, 50))]
    assert plan0.reset_apm_cache is False
    assert len(ext.audio_buffer) == 80

    w1 = rng.normal(0.0, 0.1, size=16000).astype(np.float32)
    plan1 = ext.push_duplex_audio(w1)
    assert plan1 is not None
    assert plan1.mel.shape == (1, 80, 104)
    assert plan1.max_seq_len_before_crop == 52
    assert plan1.frame_index.tolist() == [list(range(1, 51))]
    assert plan1.position_ids.tolist() == [list(range(50, 100))]

    for _ in range(29):
        plan = ext.push_duplex_audio(rng.normal(0.0, 0.1, size=16000).astype(np.float32))
        assert plan is not None
    assert ext.left_samples_dropped >= 160000
    assert ext.base_T >= 1000

    # Mutant kill: >= 1500 vs > 1500 BEFORE head/tail crop
    ext.reset()
    ext.apm_cache_len = 1448
    dummy_mel = np.zeros((1, 80, 104), dtype=np.float32)
    p_exact = ext.plan_apm_step(dummy_mel, prefix_extra_frames=2, suffix_extra_frames=2)
    assert p_exact.reset_apm_cache is True, "Must reset when cache_len + max_seq_len == 1500 (>=, not >)"
    assert p_exact.position_ids[0, 0] == 0

    ext.reset()
    ext.apm_cache_len = 1447
    p_below = ext.plan_apm_step(dummy_mel, prefix_extra_frames=2, suffix_extra_frames=2)
    assert p_below.reset_apm_cache is False
    assert p_below.position_ids[0, 0] == 1447


def test_streaming_mel_matches_creator_on_cpu():
    """Direct CPU parity against creator `StreamingMelProcessorExact` + `MiniCPMAAudioProcessor`
    in a clean subprocess so xdist worker sys.modules state cannot pollute transformers/torchvision."""
    pytest.importorskip("torch")
    if not _creator_dir_available():
        pytest.skip("Creator MiniCPM-o-4_5 module cache not present on this host")

    script = f"""
import importlib.util, json, sys
import torch
if hasattr(torch.backends, 'mps') and not hasattr(torch.backends.mps.is_available, '__wrapped__'):
    torch.backends.mps.is_available.__wrapped__ = torch.backends.mps.is_available
sys.modules['torchvision'] = None
import numpy as np
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT / "src")!r})
from neurobrix.core.config.duplex_contract import read_duplex_contract
from neurobrix.core.flow.duplex_session import StreamingMelExtractor

spec = importlib.util.spec_from_file_location("creator_proc_minicpmo", Path({str(CREATOR_DIR)!r}) / "processing_minicpmo.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

fe = mod.MiniCPMAAudioProcessor(
    feature_size=80, sampling_rate=16000, hop_length=160, n_fft=400, chunk_length=30, padding_value=0.0
)
creator_stream = mod.StreamingMelProcessorExact(
    feature_extractor=fe, chunk_ms=1000, first_chunk_ms=1035, sample_rate=16000,
    n_fft=400, hop_length=160, n_mels=80, cnn_redundancy_ms=20,
    enable_sliding_window=True, slide_trigger_seconds=30.0, slide_stride_seconds=10.0,
)
topo = json.loads({json.dumps(_sample_topology())!r})
ours = StreamingMelExtractor(read_duplex_contract(topo), sample_rate=16000, n_fft=400, hop_length=160, n_mels=80)

rng = np.random.default_rng(123)
carry = np.zeros(0, dtype=np.float32)
for idx in range(31):
    wav = rng.normal(0.0, 0.05, size=16000).astype(np.float32)
    if idx == 0:
        padded = np.concatenate([np.zeros(560, dtype=np.float32), wav])
        c_mel, c_info = creator_stream.process(padded[:16480], is_last_chunk=False)
        carry = padded[16480:]
        o_plan = ours.push_duplex_audio(wav)
    else:
        take = 16000 - len(carry)
        c_wav = np.concatenate([carry, wav[:take]])
        carry = wav[take:]
        c_mel, c_info = creator_stream.process(c_wav, is_last_chunk=False)
        o_plan = ours.push_duplex_audio(wav)
    assert o_plan is not None
    assert o_plan.mel.shape == tuple(c_mel.shape), f"Shape mismatch at chunk {{idx}}"
    max_diff = float(np.max(np.abs(o_plan.mel - c_mel.cpu().numpy())))
    assert max_diff < 1e-4, f"Mel mismatch at chunk {{idx}}: max_diff={{max_diff}}"
    assert o_plan.info["base_T"] == c_info["base_T"]
    assert o_plan.info["left_samples_dropped"] == c_info["left_samples_dropped"]
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Creator mel parity subprocess failed:\n{proc.stderr}" 


# ---------------------------------------------------------------------------
# 4. Full-duplex state machine, StreamDecoder.decode, windows, mutants
# ---------------------------------------------------------------------------

def test_full_duplex_decode_negative_logit_division_and_scaled_token_id_mutants():
    contract = read_duplex_contract(_sample_topology())
    t = contract.tokens
    scaled_id = contract.drawing.scaled_token_id

    # Mutant kill 1: full-duplex divides NEGATIVE logits by repetition_penalty
    sess = FullDuplexSession(contract, {"decode_mode": "greedy", "text_repetition_penalty": 2.0}, **_AUDIO_FACTS)
    vocab = 152000
    sess.generated_tokens.append(100)
    logits = np.full(vocab, -10.0, dtype=np.float32)
    logits[100] = -4.0
    logits[101] = -3.0
    tok = sess.decode_next_token(logits)
    assert tok == 100, "Full-duplex must DIVIDE negative logits by repetition_penalty (not multiply)"

    # Mutant kill 2: listen_scale & listen_top_k act on scaled_token_id (151645), NOT listen (151705)
    sess2 = FullDuplexSession(contract, {"decode_mode": "greedy", "listen_prob_scale": 5.0, "listen_top_k": 2}, **_AUDIO_FACTS)
    logits2 = np.full(vocab, -10.0, dtype=np.float32)
    logits2[50] = 4.0
    logits2[scaled_id] = 1.0
    logits2[t.listen] = 1.0
    tok2 = sess2.decode_next_token(logits2)
    assert tok2 == scaled_id, "listen_scale / listen_top_k must act on scaled_token_id (151645)"

    # Pass 1 raw chunk_eos returns immediately even though chunk_eos is in forbidden_token_ids
    logits3 = np.full(vocab, -10.0, dtype=np.float32)
    logits3[t.chunk_eos] = 20.0
    tok3 = sess2.decode_next_token(logits3)
    assert tok3 == t.chunk_eos


def test_full_duplex_unit_rules_interrupts_force_listen_ceiling_turn_eos_and_prefill_order():
    contract = read_duplex_contract(_sample_topology())
    t = contract.tokens
    vocab = 152000

    sess = FullDuplexSession(contract, {"decode_mode": "greedy"}, **_AUDIO_FACTS)
    ops = sess.build_unit_prefill_plan(
        image_slice_counts=[2],
        has_audio=True,
        text_token_ids=[42, 43],
        image_start_token_id=10,
        image_end_token_id=11,
        slice_start_token_id=12,
        slice_end_token_id=13,
    )
    assert [op.kind for op in ops] == ["token", "token", "image", "token", "token", "slice", "token", "audio", "text"]
    assert ops[0].payload == t.unit_start
    assert ops[7].return_logits is True
    assert ops[8].return_logits is False

    empty_res = sess.step_generate(None, lambda tid, rl: (None, None))
    assert empty_res.is_listen is True
    assert empty_res.end_of_turn is False
    assert empty_res.audio_waveform is not None and empty_res.audio_waveform.shape == (24000,)

    sess.current_turn_ended = False
    sess.tts_text_start_pos = 123
    sess.token2wav.token2wav_buffer = [1, 2, 3, 4, 5]
    sess.pending_logits = np.zeros(vocab, dtype=np.float32)
    sess.set_break_event()
    brk = sess.step_generate(np.zeros(vocab, dtype=np.float32), lambda tid, rl: (None, None))
    assert brk.is_listen is True and brk.end_of_turn is True
    assert brk.audio_waveform is not None and brk.audio_waveform.shape == (24000,)
    # Contract 2.6.1 l.709 & creator M:3166-3180: break returns silence ONLY without resetting state
    assert sess.current_turn_ended is False
    assert sess.tts_text_start_pos == 123
    assert sess.token2wav.token2wav_buffer == [1, 2, 3, 4, 5]
    assert sess.pending_logits is not None
    sess.clear_break_event()
    # Mutant kill (resume noop & unit_end not fed): after clear_break_event, normal decoding resumes and feeds unit_end
    fed_calls = []
    def _step_track(tid, rl):
        fed_calls.append((tid, rl))
        nxt = np.full(vocab, -10.0, dtype=np.float32)
        nxt[t.chunk_eos] = 10.0
        return (nxt if rl else None), np.zeros((1, 1, 4))
    resumed_logits = np.full(vocab, -10.0, dtype=np.float32)
    resumed_logits[t.speak] = 10.0
    resumed = sess.step_generate(resumed_logits, _step_track)
    assert resumed.is_listen is False
    assert (t.unit_end, False) in fed_calls

    # Mutant kill: force_listen takes priority BEFORE mid-turn rule
    sess_fl = FullDuplexSession(contract, {"decode_mode": "greedy", "force_listen_count": 1}, **_AUDIO_FACTS)
    sess_fl.current_turn_ended = False
    fl_res = sess_fl.step_generate(
        np.zeros(vocab, dtype=np.float32),
        lambda tid, rl: (np.zeros(vocab, dtype=np.float32), np.zeros((1, 1, 4))),
    )
    assert fl_res.is_listen is True, "force_listen must NOT be replaced by tts_bos even mid-turn"
    assert fl_res.fed_token_ids == (t.listen, t.unit_end)

    # Mid-turn rule + ceiling
    sess_mt = FullDuplexSession(contract, {"decode_mode": "greedy", "max_tokens_per_unit": 4}, **_AUDIO_FACTS)
    sess_mt.current_turn_ended = False
    step_logits_seq = []
    for target in (t.listen, 200, 201, 202):
        arr = np.full(vocab, -10.0, dtype=np.float32)
        arr[target] = 10.0
        step_logits_seq.append(arr)
    idx_box = [0]

    def fake_step(tid: int, rl: bool):
        idx_box[0] += 1
        nxt = step_logits_seq[min(idx_box[0], len(step_logits_seq) - 1)]
        return nxt, np.full((1, 1, 4), float(tid))

    mt_res = sess_mt.step_generate(step_logits_seq[0], fake_step)
    assert mt_res.is_listen is False
    assert mt_res.token_ids == (200, 201)
    assert [v[0] for v in mt_res.voice_items] == [200, 201]
    assert mt_res.fed_token_ids == (t.tts_bos, 200, 201, t.chunk_eos, t.unit_end)
    assert mt_res.force_flush is True and mt_res.tts_min_new_tokens == 0

    sess_mt.advance_tts_state(condition_len=3, generated_codes_count=25, end_of_turn=False)
    idx_box[0] = 0
    mt_res2 = sess_mt.step_generate(step_logits_seq[0], fake_step)
    assert mt_res2.force_flush is False and mt_res2.tts_min_new_tokens == 26

    # turn_eos does NOT stop the unit; followed by listen returns silence & empty text
    sess_te = FullDuplexSession(contract, {"decode_mode": "greedy", "max_tokens_per_unit": 10}, **_AUDIO_FACTS)
    seq_te = []
    for target in (t.speak, 300, t.turn_eos, t.listen):
        arr = np.full(vocab, -10.0, dtype=np.float32)
        arr[target] = 10.0
        seq_te.append(arr)
    k_box = [0]

    def step_te(tid: int, rl: bool):
        k_box[0] += 1
        return seq_te[min(k_box[0], len(seq_te) - 1)], np.zeros((1, 1, 4))

    te_res = sess_te.step_generate(seq_te[0], step_te)
    assert te_res.is_listen is True
    assert te_res.token_ids == ()
    assert te_res.audio_waveform is not None and te_res.audio_waveform.shape == (24000,)
    assert sess_te.current_turn_ended is True


def test_full_duplex_three_window_modes():
    contract = read_duplex_contract(_sample_topology())

    s_off = FullDuplexSession(contract, {"window": {"mode": "off", "high_tokens": 50, "low_tokens": 20}}, **_AUDIO_FACTS)
    s_off.window.register_system_prompt(10)
    for _ in range(10):
        s_off.window.register_unit(10, generated_tokens=[100])
        assert s_off.window.enforce() is None

    s_basic = FullDuplexSession(contract, {"window": {"mode": "basic", "high_tokens": 50, "low_tokens": 30}}, **_AUDIO_FACTS)
    s_basic.window.register_system_prompt(15)
    for i in range(4):
        s_basic.window.register_unit(10, generated_tokens=[100 + i])
        act = s_basic.window.enforce()
        if i < 3:
            assert act is None
        else:
            assert isinstance(act, BasicEvictionPlan)
            assert act.start == 15
            assert act.count == 30
            assert act.dropped_unit_ids == (0, 1, 2)
            assert act.cache_len_after == 25

    marker_ids = [9001, 9002]
    s_ctx = FullDuplexSession(
        contract,
        {"window": {"mode": "context", "max_units": 2, "previous_max_tokens": 3}},
        previous_marker_token_ids=marker_ids,
        **_AUDIO_FACTS,
    )
    s_ctx.window.register_system_prompt(20, prefix_length=19, suffix_token_ids=[9999])
    s_ctx.window.register_unit(10, generated_tokens=[11, 12], is_listen=False)
    s_ctx.window.register_unit(10, generated_tokens=[13, 14], is_listen=False)
    assert s_ctx.window.enforce() is None
    s_ctx.window.register_unit(10, generated_tokens=[15], is_listen=False)
    plan1 = s_ctx.window.enforce()
    assert isinstance(plan1, ContextRebuildPlan)
    assert plan1.prefix_length == 19
    assert plan1.previous_token_ids == (9001, 9002, 11, 12)
    assert plan1.suffix_token_ids == (9999,)
    assert plan1.dropped_unit_ids == (0,)

    s_ctx.window.register_unit(10, generated_tokens=[16], is_listen=False)
    plan2 = s_ctx.window.enforce()
    assert isinstance(plan2, ContextRebuildPlan)
    assert plan2.previous_token_ids == (9001, 9002, 12, 13, 14)


# ---------------------------------------------------------------------------
# 5. Voice code sampling & Token2WavStreamState (caches, Hamming, PCM16, mutants)
# ---------------------------------------------------------------------------

def test_voice_sampler_and_token2wav_caches_crossfade_and_pcm16_mutants():
    contract = read_duplex_contract(_sample_topology())

    eos_id = 6561
    logits_fixed = np.full(6562, -10.0, dtype=np.float32)
    logits_fixed[42] = 10.0
    codes = run_voice_chunk(
        lambda t, prev: logits_fixed,
        max_new_tokens=26,
        min_new_tokens=26,
        eos_token_id=eos_id,
        temperature=0.8,
        repetition_penalty=1.05,
        repetition_window=16,
        rng=lambda p: int(np.argmax(p)),
    )
    assert len(codes) == 25

    logits_eos = np.full(6562, -10.0, dtype=np.float32)
    logits_eos[eos_id] = 10.0
    codes_empty = run_voice_chunk(
        lambda t, prev: logits_eos,
        max_new_tokens=26,
        min_new_tokens=0,
        eos_token_id=eos_id,
        temperature=0.8,
        repetition_penalty=1.05,
        repetition_window=16,
        rng=lambda p: int(np.argmax(p)),
    )
    assert codes_empty == []

    t2w = Token2WavStreamState(contract, rng=np.random.default_rng(7))
    assert t2w.token2wav_buffer == [4218, 4218, 4218]
    assert t2w.speech_window.shape == (7680,)
    assert t2w.flow_noise.shape == (1, 80, 30000)

    assert t2w.pop_token_chunks([1, 2, 3, 4, 5], force_flush=False) == []
    flushed = t2w.pop_token_chunks([], force_flush=True)
    assert len(flushed) == 1 and len(flushed[0].tokens) == 8 and flushed[0].last_chunk is False
    assert len(t2w.token2wav_buffer) == 3

    last_chunks = t2w.pop_token_chunks([9, 10], is_last_chunk=True)
    assert len(last_chunks) == 1 and last_chunks[0].last_chunk is True
    assert len(last_chunks[0].tokens) == 8
    assert last_chunks[0].token_mask == (1, 1, 1, 1, 1, 0, 0, 0)

    r = 12
    conf_cache = np.arange(10 * 1 * 8 * (r + 105) * 4, dtype=np.float32).reshape(10, 1, 8, r + 105, 4)
    est_cache = np.arange(16 * 2 * 2 * 8 * (r + 105), dtype=np.float32).reshape(16, 2, 2, 8, r + 105)
    conf_cut, est_cut = t2w.truncate_flow_caches(conf_cache, est_cache, ref_frames=r)
    assert conf_cut.shape == (10, 1, 8, r + 100, 4)
    assert est_cut.shape == (16, 2, 2, 8, r + 100)
    assert np.array_equal(conf_cut[:, :, :, :r, :], conf_cache[:, :, :, :r, :])
    assert np.array_equal(conf_cut[:, :, :, r:, :], conf_cache[:, :, :, -100:, :])
    assert np.array_equal(est_cut[:, :, :, :, :r], est_cache[:, :, :, :, :r])
    assert np.array_equal(est_cut[:, :, :, :, r:], est_cache[:, :, :, :, -100:])

    n1 = t2w.slice_flow_noise(r + 100, 50)
    n2 = t2w.slice_flow_noise(r + 100, 50)
    assert n1.shape == (1, 80, 50) and np.array_equal(n1, n2)

    c1 = np.ones((1, 10000), dtype=np.float32) * 0.5
    mel1 = np.zeros((1, 80, 20), dtype=np.float32)
    src1 = np.zeros((1, 1, 10000), dtype=np.float32)
    out1 = t2w.apply_vocoder_crossfade(c1, mel1, src1, is_last_chunk=False)
    assert out1.shape == (1, 10000)
    assert np.all(out1[0, :3840] == 0.0)
    assert np.all(out1[0, 3840:] == 0.5)

    c2 = np.ones((1, 10000), dtype=np.float32) * 1.0
    out2 = t2w.apply_vocoder_crossfade(c2, mel1, src1, is_last_chunk=True)
    assert out2.shape == (1, 10000)
    expected_fade = (1.0 * t2w.speech_window[:3840] + 0.5 * t2w.speech_window[3840:]).astype(np.float32)
    assert np.allclose(out2[0, :3840], expected_fade, atol=1e-6)

    raw_wave = np.array([0.5, -0.5, 1.5], dtype=np.float32)
    fd_wav = t2w.finalize_unit_waveform([raw_wave], is_last_chunk=False)
    assert fd_wav is not None and fd_wav.shape == (24000,)
    assert np.all(fd_wav[:-3] == 0.0)
    assert fd_wav[-1] == pytest.approx(32767.0 / 32768.0)

    t2w_hd = Token2WavStreamState(contract, pcm16=False, min_seconds=0.0)
    hd_wav = t2w_hd.finalize_unit_waveform([raw_wave], is_last_chunk=False)
    assert hd_wav is not None and np.array_equal(hd_wav, raw_wave)


# ---------------------------------------------------------------------------
# 6. Half-duplex streaming: signed penalty, length_penalty, 11+10k, window,
#    reset_session, teacher_forcing, speculative_snapshot
# ---------------------------------------------------------------------------

def test_half_duplex_rules_and_creator_parity():
    contract = read_duplex_contract(_sample_topology())
    mgr = HalfDuplexSessionManager(contract, **_AUDIO_FACTS)
    sess = mgr.get_or_create("s1", {"length_penalty": 1.2, "repetition_penalty": 2.0, "max_tokens": 256})

    sched = sess.chunk_schedule()
    assert len(sched) == 26 and sched[0] == 11 and all(x == 10 for x in sched[1:])
    assert sum(sched) == 261

    # Mutant kill: half-duplex MULTIPLIES negative logits (unlike full-duplex which divides)
    vocab = 500
    logits_neg = np.full(vocab, -20.0, dtype=np.float32)
    logits_neg[100] = -4.0
    logits_neg[101] = -5.0
    tok_neg, sc_neg = score_half_duplex_logits(
        logits_neg,
        forbidden_token_ids=[2, 3],
        prev_token_ids=[100],
        current_chunk_token_ids=[],
        terminator_ids=[499],
        repetition_penalty=2.0,
        repetition_window=128,
        length_penalty=1.0,
        temperature=1.0,
        do_sample=False,
        top_k=None,
        top_p=None,
    )
    assert sc_neg[100] == pytest.approx(-8.0)
    assert tok_neg == 101

    logits_lp = np.full(vocab, -10.0, dtype=np.float32)
    logits_lp[499] = 6.0
    logits_lp[498] = -2.0
    _, sc_lp = score_half_duplex_logits(
        logits_lp,
        forbidden_token_ids=[],
        prev_token_ids=[],
        current_chunk_token_ids=[],
        terminator_ids=[499, 498],
        repetition_penalty=1.0,
        repetition_window=128,
        length_penalty=2.0,
        temperature=1.0,
        do_sample=False,
        top_k=None,
        top_p=None,
    )
    assert sc_lp[499] == pytest.approx(3.0)
    assert sc_lp[498] == pytest.approx(-4.0)

    short_wav = np.ones(4000, dtype=np.float32) * 0.1
    hd_plan = sess.mel_extractor.push_half_duplex_audio(short_wav, is_last_chunk=True)
    assert hd_plan.prefix_extra_frames == 0 and hd_plan.suffix_extra_frames == 0
    assert hd_plan.mel.shape == (1, 80, 100)
    assert hd_plan.frame_index.tolist() == [list(range(0, 50))]

    sess_w = mgr.get_or_create("s_win", {"window": {"high_tokens": 50, "low_tokens": 30}})
    sess_w.register_chunk(15, "system", round_id=0)
    sess_w.register_chunk(10, "user", round_id=0)
    sess_w.finalize_round()
    sess_w.register_chunk(20, "user", round_id=1)
    sess_w.finalize_round()
    sess_w.register_chunk(15, "user", round_id=2)
    sess_w.finalize_round()
    ev = sess_w.enforce_window()
    assert ev is not None
    assert ev.start == 15
    assert ev.dropped_round_ids == (1, 2)
    assert ev.count == 35
    assert ev.cache_len_after == 25

    tf_chunks = sess.teacher_forcing_chunks(list(range(23)))
    assert [len(c) for c in tf_chunks] == [10, 10, 3]

    sess.generated_token_ids = [1, 2, 3]
    sess.save_speculative_snapshot()
    sess.generated_token_ids.extend([4, 5, 6])
    assert sess.restore_speculative_snapshot() is True
    assert sess.generated_token_ids == [1, 2, 3]

    sess.token2wav.token2wav_buffer.append(999)
    mgr.reset_session("s1", reset_token2wav_cache=False)
    assert 999 in sess.token2wav.token2wav_buffer
    mgr.reset_session("s1", reset_token2wav_cache=True)
    assert sess.token2wav.token2wav_buffer == [4218, 4218, 4218]


def test_creator_stream_decoder_and_chunk_generate_parity_on_cpu():
    """Direct CPU parity against creator `StreamDecoder.decode` and
    `top_k_top_p_filtering` when Torch & creator files exist."""
    torch = pytest.importorskip("torch")
    if not _creator_dir_available():
        pytest.skip("Creator MiniCPM-o-4_5 module cache not present on this host")

    spec = importlib.util.spec_from_file_location("creator_utils_minicpmo", CREATOR_DIR / "utils.py")
    assert spec and spec.loader
    umod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(umod)

    rng = np.random.default_rng(99)
    logits_np = rng.normal(0.0, 2.0, size=(1, 200)).astype(np.float32)
    c_filt = umod.top_k_top_p_filtering(torch.from_numpy(logits_np.copy()), top_k=50, top_p=0.8).numpy()[0]
    o_filt = top_k_top_p_filter_1d(logits_np[0], top_k=50, top_p=0.8)
    assert np.array_equal(np.isinf(c_filt), np.isinf(o_filt))
    finite = np.isfinite(c_filt)
    assert np.allclose(c_filt[finite], o_filt[finite], atol=1e-6)

    class _FakeTok:
        eos_token_id = 151645
        unk_token_id = 0
        all_special_ids = []
        all_special_tokens = []
        _map = {
            "<|chunk_eos|>": 151718,
            "<|chunk_tts_eos|>": 151721,
            "<|turn_eos|>": 151717,
            "<|speak|>": 151706,
        }

        def convert_tokens_to_ids(self, tok):
            return self._map.get(tok, 0)

        def decode(self, ids, **kwargs):
            return "tok"

    c_dec = umod.StreamDecoder(llm=None, tokenizer=_FakeTok(), forbidden_token_ids=[7, 8, 94, 151722])
    c_dec.generated_tokens = [100]

    contract = read_duplex_contract(_sample_topology())
    o_sess = FullDuplexSession(
        contract,
        {"decode_mode": "greedy", "text_repetition_penalty": 2.0, "listen_prob_scale": 1.0},
        **_AUDIO_FACTS,
    )
    o_sess.generated_tokens = [100]

    vec = np.full((1, 152000), -10.0, dtype=np.float32)
    vec[0, 100] = -4.0
    vec[0, 101] = -3.0
    c_tok = int(c_dec.decode(torch.from_numpy(vec.copy()), mode="greedy", text_repetition_penalty=2.0).item())
    o_tok = o_sess.decode_next_token(vec[0])
    assert c_tok == o_tok == 100


def test_streaming_mel_extractor_has_no_audio_defaults_rl23():
    contract = read_duplex_contract(_sample_topology())
    with pytest.raises(TypeError):
        StreamingMelExtractor(contract)  # type: ignore[call-arg]
    for bad_key in ("sample_rate", "n_fft", "hop_length", "n_mels"):
        partial = {k: v for k, v in _AUDIO_FACTS.items() if k != bad_key}
        with pytest.raises(TypeError):
            StreamingMelExtractor(contract, **partial)  # type: ignore[call-arg]
        for bad_val in (0, -1, True):
            mutated = {**_AUDIO_FACTS, bad_key: bad_val}
            with pytest.raises(ContractRefusal, match=bad_key):
                StreamingMelExtractor(contract, **mutated)  # type: ignore[arg-type]


def test_qa_blockers_and_mutants_half_duplex_speculative_first_chunk_vision_and_overrides(caplog):
    contract = read_duplex_contract(_sample_topology())
    rng_wav = np.random.default_rng(0)
    chunks = [rng_wav.standard_normal(16000).astype(np.float32) * 0.1 for _ in range(6)]

    # Blocker 1 & mutant (restore keeps cache_len): full speculative snapshot restores mel state,
    # cache_len, audio_cache_state, tts_last_turn_tokens, new_user_msg, pending_round, and RNG state
    sess_ref = HalfDuplexSessionManager(contract, **_AUDIO_FACTS).get_or_create("ref")
    sess_snap = HalfDuplexSession(
        "snap",
        contract,
        rng=np.random.default_rng(42),
        **_AUDIO_FACTS,
    )
    for w in chunks[:3]:
        sess_ref.mel_extractor.push_half_duplex_audio(w)
        sess_snap.mel_extractor.push_half_duplex_audio(w)
    sess_snap.register_chunk(100, 'system')
    sess_snap.finalize_round()
    sess_snap.register_chunk(50, 'user')
    sess_snap.audio_cache_state = {"k": np.array([1.0, 2.0], dtype=np.float32)}
    sess_snap.tts_last_turn_tokens = [10, 20, 30]
    sess_snap.new_user_msg = False
    sess_snap.pending_round = {"round": 1, "len": 50}
    sess_snap.save_speculative_snapshot()
    expected_draw = float(sess_snap._rng.random())

    # Corrupt everything as speculative generation would
    sess_snap.mel_extractor.reset()
    sess_snap.cache_len = 999
    sess_snap.generated_token_ids.extend([1, 2, 3])
    sess_snap.audio_cache_state = None
    sess_snap.tts_last_turn_tokens = []
    sess_snap.new_user_msg = True
    sess_snap.pending_round = None
    assert sess_snap.restore_speculative_snapshot() is True
    assert sess_snap.restore_speculative_snapshot() is False  # single-use
    assert sess_snap.cache_len == 150
    assert sess_snap.generated_token_ids == []
    assert sess_snap.tts_last_turn_tokens == [10, 20, 30]
    assert sess_snap.new_user_msg is False
    assert sess_snap.pending_round == {"round": 1, "len": 50}
    assert np.allclose(sess_snap.audio_cache_state["k"], [1.0, 2.0])
    assert float(sess_snap._rng.random()) == expected_draw

    pa = sess_ref.mel_extractor.push_half_duplex_audio(chunks[3])
    pb = sess_snap.mel_extractor.push_half_duplex_audio(chunks[3])
    assert pa.mel.shape == (1, 80, 100)
    assert pb.mel.shape == (1, 80, 100)
    assert np.array_equal(pa.position_ids, pb.position_ids)
    assert np.allclose(pa.mel, pb.mel)

    # Blocker 2: half-duplex first chunk is left-padded to raw_first_samples (16560) -> 100 frames on chunk 0
    m_hd = HalfDuplexSessionManager(contract, **_AUDIO_FACTS).get_or_create("hd_first").mel_extractor
    shapes = [m_hd.push_half_duplex_audio(chunks[i]).mel.shape for i in range(3)]
    assert shapes == [(1, 80, 100), (1, 80, 100), (1, 80, 100)]

    # Blocker 3: vision-only unit advances audio_chunk_idx; subsequent audio waits for get_chunk_size()
    # without double-inserting into mel_buffer
    fd = FullDuplexSession(contract, {}, **_AUDIO_FACTS)
    assert fd.mel_extractor.audio_chunk_idx == 0
    fd.build_unit_prefill_plan(image_slice_counts=[1], has_audio=False, text_token_ids=())
    assert fd.mel_extractor.audio_chunk_idx == 1
    p0 = fd.mel_extractor.push_duplex_audio(chunks[0])
    assert p0 is None
    assert len(fd.mel_extractor.audio_buffer) == 16000
    assert len(fd.mel_extractor.mel_buffer) == 0
    p1 = fd.mel_extractor.push_duplex_audio(chunks[1])
    assert p1 is not None and p1.mel.shape[2] == 102
    assert len(fd.mel_extractor.mel_buffer) == fd.mel_extractor.first_chunk_samples
    p2 = fd.mel_extractor.push_duplex_audio(chunks[2])
    assert p2 is not None and p2.mel.shape[2] == 104

    # Blocker 5 & dues: no hardcoded top_k/top_p defaults in score_half_duplex_logits,
    # forbidden tokens masked, top_p=0.0 filters to top-1, unknown overrides refused, end_of_unit closed set
    with pytest.raises(TypeError):
        score_half_duplex_logits(  # type: ignore[call-arg]
            np.zeros(10, dtype=np.float32),
            forbidden_token_ids=[],
            prev_token_ids=[],
            current_chunk_token_ids=[],
            terminator_ids=[],
            repetition_penalty=1.0,
            repetition_window=16,
            length_penalty=1.0,
            temperature=1.0,
            do_sample=True,
        )
    # Mutant kill (hd forbid off): highest-logit forbidden token must be masked to -inf
    forb_logits = np.array([1.0, 50.0, 2.0, 0.5], dtype=np.float32)
    tok_f, sc_f = score_half_duplex_logits(
        forb_logits,
        forbidden_token_ids=[1],
        prev_token_ids=[],
        current_chunk_token_ids=[],
        terminator_ids=[],
        repetition_penalty=1.0,
        repetition_window=16,
        length_penalty=1.0,
        temperature=1.0,
        do_sample=False,
        top_k=None,
        top_p=None,
    )
    assert tok_f == 2 and np.isneginf(sc_f[1])

    # top_p=0.0 filters to top-1 token deterministically even when sampling
    tp0_logits = np.array([1.0, 5.0, 4.9, 4.8], dtype=np.float32)
    for seed in range(5):
        tok_tp0, _ = score_half_duplex_logits(
            tp0_logits,
            forbidden_token_ids=[],
            prev_token_ids=[],
            current_chunk_token_ids=[],
            terminator_ids=[],
            repetition_penalty=1.0,
            repetition_window=16,
            length_penalty=1.0,
            temperature=1.0,
            do_sample=True,
            top_k=None,
            top_p=0.0,
            rng=np.random.default_rng(seed),
        )
        assert tok_tp0 == 1

    # Half-duplex temperature/top_k/top_p overrides accepted; unknown keys ignored with INFO log (Consigne 3)
    hd_opts = resolve_half_duplex_options(contract, {"temperature": 0.5, "top_k": 40, "top_p": 0.9})
    assert hd_opts.temperature == 0.5 and hd_opts.top_k == 40 and hd_opts.top_p == 0.9
    import logging
    with caplog.at_level(logging.INFO, logger="neurobrix.core.config.duplex_contract"):
        caplog.clear()
        resolve_half_duplex_options(contract, {"zzz": 3})
        assert any("zzz" in rec.message for rec in caplog.records)
        caplog.clear()
        resolve_full_duplex_options(contract, {"zzz": 3})
        assert any("zzz" in rec.message for rec in caplog.records)
    with pytest.raises(ValueError, match="end_of_unit"):
        resolve_full_duplex_options(contract, {"end_of_unit": "bogus"})

    # Blocker 6: existing session merges overrides and keeps token2wav.chunk_tokens in sync
    mgr = HalfDuplexSessionManager(contract, **_AUDIO_FACTS)
    s0 = mgr.get_or_create("s")
    assert s0.token2wav.chunk_tokens == 25
    s1 = mgr.get_or_create("s", {"audio_chunk_tokens": 10})
    assert s1 is s0
    assert s1.options.audio_chunk_tokens == 10
    assert s1.token2wav.chunk_tokens == 10
    s2 = mgr.get_or_create("s", {"max_tokens": 50})
    assert s2.options.max_tokens == 50
    assert s2.options.audio_chunk_tokens == 10
    assert s2.token2wav.chunk_tokens == 10

    # Mutant kill (voice temp dropped): sample_voice_code respects temperature
    v_logits = np.array([0.0, 2.0, 0.0, 0.0, 0.0], dtype=np.float32)
    cold = [
        sample_voice_code(
            v_logits, [], step_idx=0, min_new_tokens=0, eos_token_id=4,
            temperature=0.01, repetition_penalty=1.0, repetition_window=16,
            rng=np.random.default_rng(i),
        )
        for i in range(20)
    ]
    hot = [
        sample_voice_code(
            v_logits, [], step_idx=0, min_new_tokens=0, eos_token_id=4,
            temperature=50.0, repetition_penalty=1.0, repetition_window=16,
            rng=np.random.default_rng(i),
        )
        for i in range(20)
    ]
    assert all(c == 1 for c in cold)
    assert len(set(hot)) > 1


def test_qa_3783_three_points_and_20th_mutant():
    contract = read_duplex_contract(_sample_topology())
    rng_wav = np.random.default_rng(7)
    w0 = rng_wav.standard_normal(16000).astype(np.float32) * 0.1

    # Point 1: all 7 non-empty (image, audio, text) combinations -> exact return_logits op & audio_chunk_idx
    cases = [
        # (image_slice_counts, has_audio, text_token_ids, expected_logit_kind, expected_idx)
        ((2,), False, (), "token", 1),          # image only -> VISION: last image op returns logits, idx += 1
        ((2,), False, (5, 6), "token", 1),      # image + text (no audio) -> VISION: last image op returns logits, idx += 1
        ((2,), True, (), "audio", 0),           # image + audio -> OMNI: audio returns logits, idx unchanged here
        ((2,), True, (5, 6), "audio", 0),       # image + audio + text -> OMNI: audio returns logits
        ((), True, (), "audio", 0),             # audio only -> AUDIO: audio returns logits
        ((), True, (5, 6), "audio", 0),         # audio + text -> AUDIO: audio returns logits
        ((), False, (5, 6), "text", 0),         # text only -> TEXT: text returns logits
    ]
    for img, au, tx, exp_kind, exp_idx in cases:
        s = FullDuplexSession(contract, {}, **_AUDIO_FACTS)
        ops = s.build_unit_prefill_plan(image_slice_counts=img, has_audio=au, text_token_ids=tx)
        logit_ops = [op for op in ops if op.return_logits]
        assert len(logit_ops) == 1, (img, au, tx, logit_ops)
        assert logit_ops[0].kind == exp_kind, (img, au, tx, logit_ops)
        assert s.mel_extractor.audio_chunk_idx == exp_idx, (img, au, tx, s.mel_extractor.audio_chunk_idx)

    # Point 2: top_p=0.0 in full duplex disables nucleus filter (all tokens kept, U:1161),
    # while top_p=0.0 in half duplex filters to top-1 (U:228-250)
    logits50 = np.random.default_rng(1).standard_normal(50).astype(np.float32)
    fd_tp0 = FullDuplexSession(
        contract,
        {"decode_mode": "sampling", "top_p": 0.0, "top_k": 0, "repetition_penalty": 1.0},
        **_AUDIO_FACTS,
    )
    draws = {fd_tp0.decode_next_token(logits50, rng=np.random.default_rng(i)) for i in range(100)}
    assert len(draws) > 10, f"Full-duplex top_p=0.0 must not collapse to 1 token, got {len(draws)}"

    # Point 3: one-shot per-call options do NOT persist to subsequent calls in HalfDuplexSessionManager
    mgr = HalfDuplexSessionManager(contract, **_AUDIO_FACTS)
    s_a = mgr.get_or_create(
        "one_shot",
        {
            "audio_chunk_tokens": 10,
            "teacher_forcing": "bonjour",
            "is_last_chunk": True,
            "enable_speculative_snapshot": True,
            "restore_speculative_snapshot": True,
            "reset_token2wav_cache": True,
        },
    )
    assert s_a.options.teacher_forcing == "bonjour"
    assert s_a.options.is_last_chunk is True
    assert s_a.options.enable_speculative_snapshot is True
    assert s_a.options.restore_speculative_snapshot is True
    assert s_a.options.reset_token2wav_cache is True

    s_b = mgr.get_or_create("one_shot", {"max_tokens": 50})
    assert s_b.options.audio_chunk_tokens == 10
    assert s_b.options.max_tokens == 50
    assert s_b.options.teacher_forcing is None
    assert s_b.options.is_last_chunk is False
    assert s_b.options.enable_speculative_snapshot is False
    assert s_b.options.restore_speculative_snapshot is False
    assert s_b.options.reset_token2wav_cache is False

    # Also cleared when subsequent call passes no overrides
    mgr.get_or_create("one_shot", {"teacher_forcing": "salut"})
    s_c = mgr.get_or_create("one_shot")
    assert s_c.options.teacher_forcing is None
    assert s_c.options.audio_chunk_tokens == 10

    # 20th mutant kill (N left pad on right): half-duplex first chunk pads on the LEFT, not the RIGHT
    m_auto = HalfDuplexSessionManager(contract, **_AUDIO_FACTS).get_or_create("pad_auto").mel_extractor
    m_left = HalfDuplexSessionManager(contract, **_AUDIO_FACTS).get_or_create("pad_left").mel_extractor
    m_right = HalfDuplexSessionManager(contract, **_AUDIO_FACTS).get_or_create("pad_right").mel_extractor
    pad_len = m_auto.raw_first_samples - len(w0)
    assert pad_len > 0
    mel_auto = m_auto.push_half_duplex_audio(w0).mel
    mel_left = m_left.push_half_duplex_audio(np.concatenate([np.zeros(pad_len, dtype=np.float32), w0])).mel
    mel_right = m_right.push_half_duplex_audio(np.concatenate([w0, np.zeros(pad_len, dtype=np.float32)])).mel
    assert np.allclose(mel_auto, mel_left)
    assert not np.allclose(mel_auto, mel_right)


def test_qa_4093_dues_top_p_full_duplex_snapshot_flags_manager_rng_and_generation_defaults():
    contract = read_duplex_contract(_sample_topology())

    # Due (a): full-duplex top_p=0.8 filters out tail tokens (kills mutant forcing top_p=None)
    logits_tail = np.full(50, -2.0, dtype=np.float32)
    logits_tail[0] = 3.0
    logits_tail[1] = 3.0
    fd_tp08 = FullDuplexSession(
        contract,
        {"decode_mode": "sampling", "top_p": 0.8, "top_k": 0, "temperature": 1.0, "repetition_penalty": 1.0},
        **_AUDIO_FACTS,
    )
    draws_08 = {fd_tp08.decode_next_token(logits_tail, rng=np.random.default_rng(i)) for i in range(200)}
    assert draws_08 <= {0, 1}, f"Full-duplex top_p=0.8 must restrict draws to nucleus {{0, 1}}, got {draws_08}"

    # Due (b1): llm_generated and llm_generate_completed saved & restored in HalfDuplexSnapshot
    gen_defaults = {"temperature": 0.7, "top_k": 100, "top_p": 0.8}
    mgr = HalfDuplexSessionManager(contract, generation=gen_defaults, **_AUDIO_FACTS)
    sess = mgr.get_or_create("snap_flags", rng=np.random.default_rng(123))
    assert sess.llm_generated is False
    assert sess.llm_generate_completed is False
    sess.llm_generated = True
    sess.llm_generate_completed = False
    snap = sess.save_speculative_snapshot()
    assert snap.llm_generated is True
    assert snap.llm_generate_completed is False
    expected_draw = float(sess._rng.random())

    sess.llm_generated = False
    sess.llm_generate_completed = True
    _ = sess._rng.random()
    assert sess.restore_speculative_snapshot() is True
    assert sess.llm_generated is True
    assert sess.llm_generate_completed is False
    assert float(sess._rng.random()) == expected_draw

    # Due (b2): HalfDuplexSessionManager.get_or_create provides a default rng even when omitted
    sess_auto_rng = mgr.get_or_create("auto_rng")
    assert sess_auto_rng._rng is not None
    sess_auto_rng.save_speculative_snapshot()
    auto_draw = float(sess_auto_rng._rng.random())
    _ = sess_auto_rng._rng.random()
    assert sess_auto_rng.restore_speculative_snapshot() is True
    assert float(sess_auto_rng._rng.random()) == auto_draw

    # Due (b3): half-duplex reads temperature/top_k/top_p from generation defaults and allows overrides
    assert sess.options.temperature == 0.7
    assert sess.options.top_k == 100
    assert sess.options.top_p == 0.8
    sess_ov = mgr.get_or_create("snap_flags", {"temperature": 0.4})
    assert sess_ov.options.temperature == 0.4
    assert sess_ov.options.top_k == 100
    assert sess_ov.options.top_p == 0.8

    # Without generation defaults, values stay None (RL 23: zero invented defaults)
    hd_none = resolve_half_duplex_options(contract)
    assert hd_none.temperature is None and hd_none.top_k is None and hd_none.top_p is None
