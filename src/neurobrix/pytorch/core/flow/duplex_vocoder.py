"""PyTorch streaming vocoder helper (`flow_encoder_stream` -> `flow_dit_stream` -> `hift_stream`)
for live full-duplex and half-duplex conversations (Contract 2.6.1 / Amendment 57).

Handles reference voice encoding, Euler/cosine CFM integration with CFG, and
streaming HiFT overlap-add synthesis via `Token2WavStreamState`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from neurobrix.core.config.container_contract import (
    ContractRefusal,
    read_count,
    read_fact,
    read_member,
)
from neurobrix.core.config.duplex_contract import DuplexContract
from neurobrix.core.flow.duplex_session import Token2WavStreamState
from neurobrix.core.flow.speech_cfm import cfm_time_grid
from neurobrix.core.flow.speech_ref_dsp import (
    ReferenceVoice,
    bound_inputs,
    reference_encoder,
    token_mel_inputs,
)
from neurobrix.core.module.audio import mel_dsp
from neurobrix.core.module.audio.sound_loading import resampled, through_pcm16
from neurobrix.core.runtime.resolution.denoiser_step import creator_timestep_dtype, timestep_in


def graph_json(cache_path: Path, component: str) -> Dict[str, Any]:
    return read_member(f"{cache_path}/components/{component}/graph.json")


def input_shape(graph: Mapping[str, Any], input_name: str, where: str) -> List[Any]:
    tensors = graph.get("tensors", {})
    entry = tensors.get(f"input::{input_name}")
    if not isinstance(entry, Mapping) or not isinstance(entry.get("shape"), list):
        raise ContractRefusal(
            f"ZERO FALLBACK (red line 23): {where} graph is missing input::{input_name} shape."
        )
    return list(entry["shape"])


def input_dtype_name(graph: Mapping[str, Any], input_name: str) -> Optional[str]:
    entry = (graph.get("tensors") or {}).get(f"input::{input_name}")
    if isinstance(entry, Mapping):
        dt = entry.get("dtype")
        if isinstance(dt, str):
            return dt
    return None


def torch_dtype_from_name(name: Optional[str], fallback: torch.dtype) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "int64": torch.int64,
        "int32": torch.int32,
        "bool": torch.bool,
    }
    return mapping.get(name or "", fallback)


def load_audio_from_path_or_pcm(
    *,
    path: Optional[str],
    pcm: Optional[np.ndarray],
    sr: Optional[int],
    target_sr: int,
    cache_path: Path,
) -> Optional[np.ndarray]:
    """Load mono float32 waveform at `target_sr` from either a file path or an in-memory PCM array."""
    if pcm is not None:
        wave = np.asarray(pcm, dtype=np.float32)
        wave = wave.mean(axis=-1).astype(np.float32) if wave.ndim > 1 else wave.reshape(-1)
        if sr is not None and int(sr) != int(target_sr):
            from neurobrix.core.module.audio.vlm_sound import loading_of
            loading, _ = loading_of(cache_path)
            if loading.resampler is not None:
                wave = resampled(wave, int(sr), int(target_sr), loading.resampler, "duplex_pcm")
            else:
                ratio = float(target_sr) / float(sr)
                new_len = max(1, int(round(len(wave) * ratio)))
                x_old = np.linspace(0.0, 1.0, num=len(wave), endpoint=False, dtype=np.float64)
                x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False, dtype=np.float64)
                wave = np.interp(x_new, x_old, wave.astype(np.float64)).astype(np.float32)
        return np.ascontiguousarray(wave, dtype=np.float32)
    if path:
        from neurobrix.core.module.audio.sound_loading import read_sound
        from neurobrix.core.module.audio.vlm_sound import loading_of
        loading, _ = loading_of(cache_path)
        return np.ascontiguousarray(read_sound(str(path), loading, int(target_sr), 0), dtype=np.float32)
    return None


class DuplexVocoder:
    """PyTorch streaming vocoder (`flow_encoder_stream` -> `flow_dit_stream` -> `hift_stream`)."""

    def __init__(
        self,
        *,
        ctx: Any,
        cache_path: Path,
        contract: DuplexContract,
        speech_contract: Mapping[str, Any],
        vocoder_contract: Mapping[str, Any],
        input_sample_rate: int,
        device: Any,
        run_comp: Callable[..., Any],
    ) -> None:
        self.ctx = ctx
        self.cache_path = cache_path
        self.contract = contract
        self.speech_contract = speech_contract
        self.vocoder_contract = vocoder_contract
        self.input_sample_rate = input_sample_rate
        self.device = device
        self._run_comp = run_comp

        c = contract.components
        self.flow_enc_comp = c.flow_encoder
        self.flow_dit_comp = c.flow_decoder
        self.hift_comp = c.vocoder

        fe_graph = graph_json(cache_path, self.flow_enc_comp)
        fe_cnn = input_shape(fe_graph, "cnn_cache", self.flow_enc_comp)
        fe_att = input_shape(fe_graph, "att_cache", self.flow_enc_comp)
        self._fe_cnn_shape = (int(fe_cnn[0]), int(fe_cnn[1]), int(fe_cnn[2]))
        self._fe_att_dims = (int(fe_att[0]), int(fe_att[1]), int(fe_att[2]), int(fe_att[4]))

        dit_graph = graph_json(cache_path, self.flow_dit_comp)
        dit_cnn = input_shape(dit_graph, "cnn_cache", self.flow_dit_comp)
        dit_att = input_shape(dit_graph, "att_cache", self.flow_dit_comp)
        self._dit_cnn_dims = (int(dit_cnn[0]), int(dit_cnn[2]), int(dit_cnn[3]))
        self._dit_att_dims = (int(dit_att[0]), int(dit_att[2]), int(dit_att[4]))

        self.spk_emb: Optional[torch.Tensor] = None
        self.ref_frames: int = 0

    def _to_inputs(self, pairs) -> Dict[str, torch.Tensor]:
        return {
            name: torch.from_numpy(arr).to(device=self.device, dtype=torch_dtype_from_name(dt, torch.float32))
            for name, arr, dt in pairs
        }

    def _encode_ref_from_path(self, path: str) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
        voice = ReferenceVoice(path, self.ctx.pkg.topology, self.cache_path)
        spk_comp = reference_encoder(self.speech_contract, "speaker_encoder", self.ctx.executors)
        tok_comp = reference_encoder(self.speech_contract, "speech_tokenizer", self.ctx.executors)
        spk_in = self._to_inputs(bound_inputs(spk_comp, self.ctx.executors[spk_comp], voice.fingerprint_features()))
        xvec = self._run_comp(spk_comp, **spk_in)
        if isinstance(xvec, tuple):
            xvec = xvec[0]
        runs: List[np.ndarray] = []
        for mel in voice.token_mels():
            tok_in = self._to_inputs(token_mel_inputs(tok_comp, self.ctx.executors[tok_comp], mel))
            codes = self._run_comp(tok_comp, **tok_in)
            if isinstance(codes, tuple):
                codes = codes[0]
            runs.append(codes.detach().cpu().numpy())
        pmel, ptoks = voice.fitted_mel(voice.joined_tokens(runs))
        return xvec.float(), np.asarray(ptoks, dtype=np.int64), np.asarray(pmel, dtype=np.float32)[None, :, :]

    def _pcm_prompt_mel(self, wave_spk: np.ndarray, spk_sr: int, n_tokens: int) -> np.ndarray:
        ref_sr = read_count(self.vocoder_contract, "ref_sample_rate", "flow.speech.vocoder")
        wave_ref = load_audio_from_path_or_pcm(
            path=None, pcm=wave_spk, sr=spk_sr, target_sr=ref_sr, cache_path=self.cache_path
        )
        mel_facts = {
            "ref_sample_rate": ref_sr,
            "ref_n_fft": read_count(self.vocoder_contract, "ref_n_fft", "flow.speech.vocoder"),
            "ref_hop_length": read_count(self.vocoder_contract, "ref_hop_length", "flow.speech.vocoder"),
            "ref_win_length": read_count(self.vocoder_contract, "ref_win_length", "flow.speech.vocoder"),
            "mel_bins": read_count(self.vocoder_contract, "mel_bins", "flow.speech.vocoder"),
            "ref_fmin": float(read_fact(self.vocoder_contract, "ref_fmin", where="flow.speech.vocoder", kind=float)),
            "ref_fmax": float(read_fact(self.vocoder_contract, "ref_fmax", where="flow.speech.vocoder", kind=float)),
        }
        pmel = mel_dsp.sound_engine_mel(wave_ref, mel_facts).T
        asked = read_count(self.vocoder_contract, "up_rate", "flow.speech.vocoder") * n_tokens
        if len(pmel) != asked:
            pmel = np.concatenate([pmel[:asked], np.repeat(pmel[-1:], max(0, asked - len(pmel)), axis=0)])
        return np.ascontiguousarray(pmel, dtype=np.float32)[None, :, :]

    def _encode_ref_from_pcm(
        self, pcm: np.ndarray, sr: Optional[int]
    ) -> Optional[Tuple[torch.Tensor, np.ndarray, np.ndarray]]:
        spk_dsp = read_fact(self.speech_contract, "speaker_encoder_dsp", where="flow.speech", kind=dict)
        tok_dsp = read_fact(self.speech_contract, "speech_tokenizer_dsp", where="flow.speech", kind=dict)
        spk_sr = read_count(spk_dsp, "sample_rate", "flow.speech.speaker_encoder_dsp")
        tok_sr = read_count(tok_dsp, "sample_rate", "flow.speech.speech_tokenizer_dsp")
        wave_spk = load_audio_from_path_or_pcm(
            path=None, pcm=pcm, sr=sr or self.input_sample_rate, target_sr=spk_sr, cache_path=self.cache_path
        )
        if wave_spk is None:
            return None
        if read_fact(self.speech_contract, "reference_pcm16", where="flow.speech", kind=bool):
            wave_spk = through_pcm16(wave_spk)
        fbank = mel_dsp.speaker_fbank(wave_spk, spk_dsp)[None]
        spk_comp = reference_encoder(self.speech_contract, "speaker_encoder", self.ctx.executors)
        xvec = self._run_comp(spk_comp, **self._to_inputs(bound_inputs(spk_comp, self.ctx.executors[spk_comp], fbank)))
        if isinstance(xvec, tuple):
            xvec = xvec[0]
        wave_tok = load_audio_from_path_or_pcm(
            path=None, pcm=wave_spk, sr=spk_sr, target_sr=tok_sr, cache_path=self.cache_path
        )
        mel_tok = mel_dsp.whisper_log_mel(
            wave_tok, tok_sr, int(tok_dsp["n_fft"]), int(tok_dsp["hop_length"]), int(tok_dsp["n_mels"])
        )[None]
        tok_comp = reference_encoder(self.speech_contract, "speech_tokenizer", self.ctx.executors)
        codes = self._run_comp(
            tok_comp, **self._to_inputs(token_mel_inputs(tok_comp, self.ctx.executors[tok_comp], mel_tok))
        )
        if isinstance(codes, tuple):
            codes = codes[0]
        ptoks = np.asarray(codes.detach().cpu().numpy(), dtype=np.int64).reshape(1, -1)
        return xvec.float(), ptoks, self._pcm_prompt_mel(wave_spk, spk_sr, ptoks.shape[1])

    def _encode_ref_from_constants(self) -> Optional[Tuple[torch.Tensor, np.ndarray, np.ndarray]]:
        asset = self.cache_path / "runtime" / "speech_constants.safetensors"
        if not asset.exists():
            return None
        from neurobrix.pytorch.core.io.direct_safetensors import read_safetensors
        consts = read_safetensors(asset)
        prefixes = sorted({k.split(".")[0] for k in consts if k.endswith(".xvector")})
        if not prefixes:
            return None
        kb = prefixes[0]
        xvec = consts[f"{kb}.xvector"].to(device=self.device, dtype=torch.float32)
        ptoks = consts[f"{kb}.prompt_tokens"].detach().cpu().numpy().astype(np.int64)
        pmel = consts[f"{kb}.prompt_mel"].detach().cpu().numpy().astype(np.float32)
        if pmel.ndim == 2:
            pmel = pmel[None, :, :]
        return xvec, ptoks, pmel

    def encode_reference(
        self,
        *,
        path: Optional[str],
        pcm: Optional[np.ndarray],
        sr: Optional[int],
    ) -> Optional[Tuple[torch.Tensor, np.ndarray, np.ndarray]]:
        """Return (xvec [1, 192] f32, prompt_tokens [1, Tp] i64, prompt_mel [1, Tm, 80] f32)."""
        if path is not None:
            return self._encode_ref_from_path(str(path))
        if pcm is not None:
            return self._encode_ref_from_pcm(pcm, sr)
        return self._encode_ref_from_constants()

    def _dit_step_caches(
        self, step: int, est_cnn_in: Optional[np.ndarray], est_att_in: Optional[np.ndarray]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        depth, cnn_c, cnn_k = self._dit_cnn_dims
        att_depth, att_h, att_d = self._dit_att_dims
        if est_cnn_in is not None:
            c_cnn = torch.from_numpy(np.ascontiguousarray(est_cnn_in[step])).to(device=self.device, dtype=torch.float32)
        else:
            c_cnn = torch.zeros((depth, 2, cnn_c, cnn_k), dtype=torch.float32, device=self.device)
        if est_att_in is not None:
            c_att = torch.from_numpy(np.ascontiguousarray(est_att_in[step])).to(device=self.device, dtype=torch.float32)
        else:
            c_att = torch.zeros((att_depth, 2, att_h, 0, att_d), dtype=torch.float32, device=self.device)
        return c_cnn, c_att

    def run_flow_dit_euler(
        self,
        *,
        mu: torch.Tensor,
        spks: torch.Tensor,
        cond: torch.Tensor,
        n_timesteps: int,
        token2wav: Token2WavStreamState,
        est_cnn_in: Optional[np.ndarray],
        est_att_in: Optional[np.ndarray],
    ) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
        """Run `n_timesteps` Euler/cosine steps of `flow_dit_stream` with CFG batch B=2."""
        cfg_rate = float(read_fact(self.vocoder_contract, "inference_cfg_rate", where="flow.speech.vocoder", kind=float))
        ts = cfm_time_grid(self.vocoder_contract, n_timesteps)
        t_dtype = creator_timestep_dtype(self.cache_path, self.flow_dit_comp)

        mu_t = mu.transpose(1, 2).contiguous().float()
        cond_t = cond.transpose(1, 2).contiguous().float()
        spks_f = spks.float()
        offset = int(est_att_in.shape[4]) if est_att_in is not None else 0
        x = torch.from_numpy(np.ascontiguousarray(token2wav.slice_flow_noise(offset, int(mu_t.shape[2])))).to(
            device=self.device, dtype=torch.float32
        )
        mu_in = torch.cat([mu_t, torch.zeros_like(mu_t)], dim=0)
        spks_in = torch.cat([spks_f, torch.zeros_like(spks_f)], dim=0)
        cond_in = torch.cat([cond_t, torch.zeros_like(cond_t)], dim=0)

        new_cnn_list: List[np.ndarray] = []
        new_att_list: List[np.ndarray] = []
        t_cur, dt = float(ts[0]), float(ts[1] - ts[0])
        for step in range(n_timesteps):
            c_cnn, c_att = self._dit_step_caches(step, est_cnn_in, est_att_in)
            t_in = torch.full((2,), timestep_in(t_dtype, t_cur), dtype=torch.float32, device=self.device)
            dit_out = self._run_comp(
                self.flow_dit_comp,
                x=torch.cat([x, x], dim=0), mu=mu_in, cond=cond_in, spks=spks_in,
                t=t_in, cnn_cache=c_cnn, att_cache=c_att,
            )
            if not isinstance(dit_out, tuple) or len(dit_out) < 3:
                raise RuntimeError(
                    f"ZERO FALLBACK: '{self.flow_dit_comp}' must return (v, new_cnn_cache, new_att_cache)."
                )
            v_both = dit_out[0].float()
            x = x + dt * ((1.0 + cfg_rate) * v_both[:1] - cfg_rate * v_both[1:])
            t_cur = t_cur + dt
            if step + 1 < n_timesteps:
                dt = float(ts[step + 2] - t_cur)
            new_cnn_list.append(dit_out[1].detach().float().cpu().numpy())
            new_att_list.append(dit_out[2].detach().float().cpu().numpy())
        return x, np.stack(new_cnn_list, axis=0), np.stack(new_att_list, axis=0)

    def setup_cache(
        self,
        token2wav: Token2WavStreamState,
        *,
        path: Optional[str],
        pcm: Optional[np.ndarray],
        sr: Optional[int],
        n_timesteps: int,
    ) -> bool:
        ref = self.encode_reference(path=path, pcm=pcm, sr=sr)
        if ref is None:
            return False
        xvec, ptoks, pmel = ref
        self.spk_emb = xvec
        self.ref_frames = int(pmel.shape[1])

        pad_toks = np.asarray([list(self.contract.voice.silence_prefix)], dtype=np.int64)
        tok_in = np.concatenate([ptoks, pad_toks], axis=1)
        tok_mask = np.ones_like(tok_in, dtype=np.int64)
        fe_cnn0 = torch.zeros(self._fe_cnn_shape, dtype=torch.float32, device=self.device)
        l_fe, b_fe, h_fe, d_fe = self._fe_att_dims
        fe_att0 = torch.zeros((l_fe, b_fe, h_fe, 0, d_fe), dtype=torch.float32, device=self.device)

        fe_out = self._run_comp(
            self.flow_enc_comp,
            token=torch.from_numpy(tok_in).to(device=self.device, dtype=torch.int64),
            token_mask=torch.from_numpy(tok_mask).to(device=self.device, dtype=torch.int64),
            embedding=xvec,
            cnn_cache=fe_cnn0,
            att_cache=fe_att0,
        )
        if not isinstance(fe_out, tuple) or len(fe_out) < 4:
            raise RuntimeError(
                f"ZERO FALLBACK: '{self.flow_enc_comp}' must return (mu, spks, new_cnn_cache, new_att_cache)."
            )
        mu, spks, conf_cnn, conf_att = fe_out[0], fe_out[1], fe_out[2], fe_out[3]
        pmel_t = torch.from_numpy(np.ascontiguousarray(pmel)).to(device=self.device, dtype=torch.float32)
        _, est_cnn, est_att = self.run_flow_dit_euler(
            mu=mu, spks=spks, cond=pmel_t, n_timesteps=n_timesteps,
            token2wav=token2wav, est_cnn_in=None, est_att_in=None,
        )
        flow_cache_base = {
            "conformer_cnn_cache": conf_cnn.detach().float().cpu().numpy(),
            "conformer_att_cache": conf_att.detach().float().cpu().numpy(),
            "estimator_cnn_cache": est_cnn,
            "estimator_att_cache": est_att,
        }
        token2wav.set_base_caches(flow_cache_base, hift_cache_base=None)
        return True

    def _run_token_chunk(self, token2wav: Token2WavStreamState, req: Any, n_timesteps: int) -> np.ndarray:
        live = token2wav.flow_cache_live
        fe_out = self._run_comp(
            self.flow_enc_comp,
            token=torch.tensor([list(req.tokens)], dtype=torch.int64, device=self.device),
            token_mask=torch.tensor([list(req.token_mask)], dtype=torch.int64, device=self.device),
            embedding=self.spk_emb,
            cnn_cache=torch.from_numpy(np.ascontiguousarray(live["conformer_cnn_cache"])).to(
                device=self.device, dtype=torch.float32
            ),
            att_cache=torch.from_numpy(np.ascontiguousarray(live["conformer_att_cache"])).to(
                device=self.device, dtype=torch.float32
            ),
        )
        mu, spks, new_conf_cnn, new_conf_att = fe_out[0], fe_out[1], fe_out[2], fe_out[3]
        chunk_mel, new_est_cnn, new_est_att = self.run_flow_dit_euler(
            mu=mu, spks=spks, cond=torch.zeros_like(mu), n_timesteps=n_timesteps,
            token2wav=token2wav, est_cnn_in=live["estimator_cnn_cache"], est_att_in=live["estimator_att_cache"],
        )
        conf_att_np, est_att_np = token2wav.truncate_flow_caches(
            new_conf_att.detach().float().cpu().numpy(), new_est_att, self.ref_frames
        )
        token2wav.flow_cache_live = {
            "conformer_cnn_cache": new_conf_cnn.detach().float().cpu().numpy(),
            "conformer_att_cache": conf_att_np,
            "estimator_cnn_cache": new_est_cnn,
            "estimator_att_cache": est_att_np,
        }
        hift_mel_prev = torch.from_numpy(np.ascontiguousarray(token2wav.hift_cache_live["mel"])).to(
            device=self.device, dtype=torch.float32
        )
        hift_src_prev = torch.from_numpy(np.ascontiguousarray(token2wav.hift_cache_live["source"])).to(
            device=self.device, dtype=torch.float32
        )
        mel_in = torch.cat([hift_mel_prev, chunk_mel.float()], dim=2)
        hift_out = self._run_comp(self.hift_comp, speech_feat=mel_in, cache_source=hift_src_prev)
        if not isinstance(hift_out, tuple) or len(hift_out) < 2:
            raise RuntimeError(f"ZERO FALLBACK: '{self.hift_comp}' must return (audio, source).")
        return token2wav.apply_vocoder_crossfade(
            hift_out[0].detach().float().cpu().numpy(),
            mel_in.detach().float().cpu().numpy(),
            hift_out[1].detach().float().cpu().numpy(),
            is_last_chunk=req.last_chunk,
        )

    def run_tokens(
        self,
        token2wav: Token2WavStreamState,
        new_codes: Sequence[int],
        *,
        is_last_chunk: bool,
        force_flush: bool,
        n_timesteps: int,
    ) -> Optional[np.ndarray]:
        if token2wav.flow_cache_live is None or self.spk_emb is None:
            return None
        chunks = token2wav.pop_token_chunks(
            new_codes,
            is_last_chunk=is_last_chunk,
            force_flush=force_flush,
            chunk_terminator_ids=self.contract.tokens.chunk_terminator_ids,
        )
        if not chunks:
            return None
        wave_parts = [self._run_token_chunk(token2wav, req, n_timesteps) for req in chunks]
        return token2wav.finalize_unit_waveform(wave_parts, is_last_chunk=is_last_chunk)
