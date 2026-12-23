"""The derived census binds a run's extents and dtypes through the functions the run itself
calls - never through copies. These are the rules measured against the census walk
(2026-09-29): Wan's denoiser reads its text at the FINALIZED length (512, not the encoder's
226), and the attention wrapper aligns disagreeing operands to the narrowest before it launches
(the compiled engine's alignment, 2026-10-08).

Injections, each seen RED: `finalized_text_length` returning `encoded` -> the Wan and Sana
cases fail; `sdpa_operand_dtypes` returning its inputs unchanged -> the mixed case fails."""
import pytest

from neurobrix.core.components.handlers.text_encoder_handler import finalized_text_length
from tests.unit.tokenizer_facts import prompt_facts
from nbxtensor.ops import launch_keys as LK
from nbxtensor import DType

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

F16, F32 = DType.float16, DType.float32


def _empty_contract():
    """No fp16 contract, as the engine's own object says it (the derivation reads `contract.safe` since 2026-10-26)."""
    from neurobrix.triton.prism.runtime_widths import conservative_contract
    return conservative_contract("the rules cells: no contract")


@pytest.fixture
def volta_profile(monkeypatch):
    """The profile in force is volta.yml, whatever card (or none) the test host carries: the
    alignment is the profile's (`precision.attention_operands`), read by the function the run calls."""
    import os
    from nbxtensor import tuning
    path = os.path.join(str(__import__("neurobrix.core.config.loader", fromlist=["CONFIG_ROOT"]).CONFIG_ROOT), "vendors", "nvidia", "volta.yml")
    from neurobrix.core.config.loader import vendor_file
    prof = vendor_file(path)                  # the device whole: engine file + library half
    with tuning.bind_hardware_file(prof):
        yield prof


def test_the_text_axis_is_finalized_as_the_handler_finalizes_it():
    wan = prompt_facts(max_sequence_length=512, text_embedding_padding_policy="trim_then_zero_pad")
    sana = prompt_facts(max_sequence_length=300, complex_human_instruction=["..."],
                        prefix_inclusive_sequence_length=507)
    assert finalized_text_length(wan, 226) == 512          # padded up to the design length
    assert finalized_text_length(wan, 600) == 600          # never cut by the pad policy
    assert finalized_text_length(sana, 507) == 300         # the CHI prefix sliced away
    assert finalized_text_length(sana, 120) == 120
    assert finalized_text_length(prompt_facts(max_sequence_length=77), 120) == 120   # pad_to_max: as encoded


@pytest.mark.branch_side("pytorch")
def test_the_handler_produces_the_length_the_rule_names():
    """`finalize_embeddings` refuses to hand on a length the rule does not name - the door
    that keeps the census's binding and the run's tensor one number.

    The handler concatenates through the chosen branch's twin (eca6086cd: `_cat` reaches
    `nbxtensor.cat` on the Triton side, `torch.cat` on the PyTorch side), so torch tensors are
    handed to it on the PyTorch side; the file's default side is Triton."""
    torch = pytest.importorskip("torch")
    from neurobrix.core.components.handlers.text_encoder_handler import TextEncoderComponentHandler
    out = TextEncoderComponentHandler.finalize_embeddings(hidden_state=torch.ones(1, 226, 8),
                                attention_mask=torch.ones(1, 226, dtype=torch.long),
                                prompt=prompt_facts(max_sequence_length=512,
                                                    text_embedding_padding_policy="trim_then_zero_pad"))
    assert out["hidden_state"].shape[1] == 512 and out["attention_mask"].shape[1] == 512


def test_disagreeing_attention_operands_are_aligned_to_the_narrowest(volta_profile):
    BF16 = DType.bfloat16
    assert LK.sdpa_operand_dtypes(F16, F16, F32) == (F16, F16, F16, None)   # Allegro: fp32 V
    assert LK.sdpa_operand_dtypes(F32, F16, F16) == (F16, F16, F16, None)   # Sana: fp32 Q
    assert LK.sdpa_operand_dtypes(BF16, F16, F32) == (BF16, BF16, BF16, None)  # a tie: q's first
    assert LK.sdpa_operand_dtypes(F32, F32, F32) == (F32, F32, F32, None)
    assert LK.sdpa_operand_dtypes(F16, F16, F16) == (F16, F16, F16, None)
    # a KV-cache rounding judges Q at the cache's dtype, and survives agreement
    assert LK.sdpa_operand_dtypes(F32, F16, F16, F16) == (F32, F16, F16, F16)


def test_a_conv_row_over_the_band_budget_is_refused_not_recursed():
    """`conv2d_band_rows` is the one band cut of `_conv2d_band_streamed` and of the derived
    census: a single output row over the budget cannot be banded, and the per-band recursion
    called itself on the same row until Python's stack ran out (the derivation on orpheus's codec
    and on Sana-4K's contradicting annotation, the Mac and this rack, 2026-09-29). Now a named
    refusal. Injection: the refusal removed -> the 1-row case returns 1 and the launch
    recursion ends in RecursionError, RED."""
    GiB = 1 << 30
    assert LK.conv2d_band_rows(1, 256, 64, 1 << 16, 4, 4 * GiB) < 64      # rows split
    with pytest.raises(LK.ConvRowOverBand, match="one row is"):
        LK.conv2d_band_rows(1, 256, 1, 1 << 25, 2, 4 * GiB)
    with pytest.raises(LK.ConvRowOverBand):
        LK.conv2d_launches(1, 256, 1, 1 << 25, 256, 1, 7, 1, 1, 0, 3, 1, 1, 1,
                           F16, F16, F16, 4 * GiB)


@pytest.mark.parametrize("IH,kh,sh,dh,ph,tf", [(37, 3, 1, 1, 1, 4), (64, 3, 2, 1, 1, 3), (50, 5, 1, 2, 4, 5),
                                               (29, 1, 1, 1, 0, 2)])
def test_the_tiled_conv_band_cut_rebuilds_the_whole_conv(IH, kh, sh, dh, ph, tf):
    """`launch_keys.tiled_conv2d_bands` is the band cut `tiled_conv2d` iterates (and
    the derived census keys the tiled conv with): a convolution rebuilt band by band from it -
    each band read with its halo, padded only at the image edges, run at padding 0, its halo
    rows skipped - equals the whole convolution exactly. Injection: pad_h added again on the edge
    bands (the 2026-05-14 defect) -> the rebuilt rows shift, RED; the halo unrounded -> the
    stride-2 case, RED (the defect this test found)."""
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 3, IH, 11, generator=g, dtype=torch.float64)
    w = torch.randn(4, 3, kh, 3, generator=g, dtype=torch.float64)
    full = F.conv2d(x, w, stride=(sh, 1), padding=(ph, 1), dilation=(dh, 1))
    out = torch.empty_like(full)
    for o0, o1, s0, s1, pt, pb, skip in LK.tiled_conv2d_bands(IH, full.shape[2], kh, sh, dh, ph, tf):
        band = F.pad(x[:, :, s0:s1, :], (1, 1, pt, pb))
        cb = F.conv2d(band, w, stride=(sh, 1), padding=0, dilation=(dh, 1))
        n = min(o1 - o0, cb.shape[2] - skip)
        out[:, :, o0:o0 + n] = cb[:, :, skip:skip + n]
    # float64, 1e-12: a band's sums may be ordered differently from the whole conv's by the CPU
    # library (last-bit differences on the Mac, 2026-09-29) - a shifted row is O(1) off
    torch.testing.assert_close(out, full, rtol=0, atol=1e-12)


@pytest.mark.parametrize("sh,kh", [(1, 3), (2, 3), (2, 5), (3, 3)])
def test_the_torch_tiled_conv_equals_the_whole_conv_at_any_stride(sh, kh):
    """The compiled engine's twin (`_tiled_conv2d_spatial_torch`), whose arithmetic mirrors the
    band cut: equal to F.conv2d at stride 1, 2 and 3. Before 2026-09-29 every stride-2 internal
    band was shifted by half an output row (the halo skipped as output rows). Injection: the
    halo left unrounded -> the stride-2 cases differ, RED."""
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.kernels.ops.fused_upsample_conv_torch import _tiled_conv2d_spatial_torch
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1, 3, 41, 9, generator=g, dtype=torch.float64)
    w = torch.randn(4, 3, kh, 3, generator=g, dtype=torch.float64)
    full = torch.nn.functional.conv2d(x, w, stride=(sh, 1), padding=(kh // 2, 1))
    got = _tiled_conv2d_spatial_torch(x, w, None, sh, 1, kh // 2, 1, 1, 1, 1, 4)
    torch.testing.assert_close(got, full, rtol=0, atol=1e-12)   # float64; a shifted row is O(1) off


@pytest.mark.parametrize("sh,kh", [(1, 3), (2, 3), (1, 5)])
def test_the_torch_fused_upsample_conv_equals_upsample_then_conv(sh, kh):
    """The compiled engine's fused upsample->conv (`_fused_upsample_conv2d_torch`) streams bands of
    the upsampled extent: equal to upsample-then-conv at stride 1 and 2 (the halo rounded to whole
    strides, 2026-09-29). Injection: the halo left unrounded -> the stride-2 case, RED."""
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.kernels.ops.fused_upsample_conv_torch import FusionUpsampleProxy
    from neurobrix.pytorch.kernels.ops.fused_upsample_conv_torch import _fused_upsample_conv2d_torch
    g = torch.Generator().manual_seed(2)
    x = torch.randn(1, 3, 13, 7, generator=g, dtype=torch.float64)
    w = torch.randn(4, 3, kh, 3, generator=g, dtype=torch.float64)
    up = torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")
    full = torch.nn.functional.conv2d(up, w, stride=(sh, 1), padding=(kh // 2, 1))
    proxy = FusionUpsampleProxy(x, 2.0, 2.0, list(up.shape))
    got = _fused_upsample_conv2d_torch(proxy, w, None, (sh, 1), (kh // 2, 1), (1, 1), False, (0, 0), 1, 4)
    torch.testing.assert_close(got, full, rtol=0, atol=1e-12)   # float64; a shifted row is O(1) off


def test_an_embedded_constant_is_bound_by_the_loaders_rule():
    """`constant_load_dtype` is the Triton loader's rule (graph_executor_triton._load_constant_triton) and
    the width pass's: a bf16 constant decodes to the half compute dtype (canary's positional table,
    fp16 in the walk), an fp32 one stays fp32 (swin2SR's coordinates table). Injection: every
    constant cast to the compute dtype -> the fp32 case, RED."""
    from nbxtensor.dtype.operands import constant_load_dtype
    assert constant_load_dtype("bfloat16", "float16", False) == "float16"
    assert constant_load_dtype("bfloat16", "bfloat16", False) == "bfloat16"
    assert constant_load_dtype("bfloat16", "float32", False) == "float32"
    assert constant_load_dtype("float32", "float16", False) == "float32"
    assert constant_load_dtype("float64", "float16", False) == "float32"
    assert constant_load_dtype("int64", "float16", False) == "int64"


def test_the_audio_towers_frames_are_pooled_to_the_projectors_width():
    """`pooled_frames_shape`: Voxtral's audio tower [1, 1500, 1280] reaches a projector reading 5120
    features as [1, 375, 5120] (the flow's reshape, the walk's 375 audio tokens); equal widths or a
    width that does not divide are left alone."""
    from neurobrix.core.flow.audio_utils import pooled_frames_shape
    assert pooled_frames_shape([1, 1500, 1280], 5120) == [1, 375, 5120]
    assert pooled_frames_shape([1, 1502, 1280], 5120) == [1, 375, 5120]
    assert pooled_frames_shape([1, 141, 4096], 4096) is None
    assert pooled_frames_shape([1, 10, 1000], 1500) is None
    assert pooled_frames_shape([10, 1280], 5120) is None, "one vector a sound holds no frame to group"


def test_the_extent_bisection_evaluates_both_ends_of_a_short_range():
    """`census.bisect_extent` met no extent at all on a range of one or two values (the loop's
    first test skipped an adjacent pair before evaluating it): a shadow walked with max_tokens <= 2
    recorded nothing, and the derivation's one-shot forward stages derived nothing. Injection: the
    two endpoint calls removed -> [] here, RED."""
    from neurobrix.kernels import census
    for lo, hi, want in ((1, 1, [1]), (1, 2, [1, 2]), (3, 9, None)):
        seen = []
        census.bisect_extent(lo, hi, lambda n: seen.append(n) or frozenset({n // 4}))
        if want is not None:
            assert sorted(set(seen)) == want
        else:
            assert {lo, hi} <= set(seen)


def test_a_spatial_downscaler_reads_pixels_whatever_its_time_map():
    """`is_downscale_graph`: a rank-5 graph whose output is spatially smaller than its input reads
    PIXELS - its docstring's rule. It required a temporal class, so CogVideoX-5b-I2V's image encoder
    (time a concrete 1) and Allegro-TI2V's / Wan2.1-I2V's (a time map neither class recognises)
    were bound latent-side: priced 8 x 8 too small per frame and derived at the latent grid while
    the walk encoded 160 x 352 pixels. Injection: the temporal-class requirement restored -> RED."""
    from neurobrix.triton.prism.profiler import is_downscale_graph

    def dag(t_in, t_out):
        return {"tensors": {"input::x": {"shape": [1, 3, t_in, 112, 176]},
                            "o": {"shape": [1, 16, t_out, 14, 22]}},
                "input_tensor_ids": ["input::x"], "output_tensor_ids": ["o"]}
    assert is_downscale_graph(dag(1, 1))          # an image encoder, time concrete
    assert is_downscale_graph(dag(20, 5))
    up = {"tensors": {"input::x": {"shape": [1, 16, 1, 14, 22]}, "o": {"shape": [1, 3, 1, 112, 176]}},
          "input_tensor_ids": ["input::x"], "output_tensor_ids": ["o"]}
    assert not is_downscale_graph(up)             # a decoder upsamples


def test_the_denoisers_packed_inputs_are_the_flows_own_shapes():
    """The FLUX packing and conditioning the Triton flow builds - the derived census binds the
    denoiser with the same functions: Open-Sora's [1, 16, 13, 4, 8] latent packs to 104 tokens of 64
    (the walk's 208 = 2 x 104 rows under CFG), its ids and cond follow; Flex's [1, 16, 48, 64] packs to
    768 tokens. Injection: a pack that forgets the /2 of either side -> RED."""
    from neurobrix.core.runtime.resolution.flux_video_spec import packed_4d_shape, packed_5d_shape
    from neurobrix.triton import flux_video_conditioning as FV
    assert packed_5d_shape([1, 16, 13, 4, 8]) == [1, 104, 64]
    assert packed_4d_shape([1, 16, 48, 64]) == [1, 768, 64]
    cs = FV.conditioning_shapes(1, 104, 64, 16, 13, 4, 8, 512)
    assert (cs["img_ids"], cs["txt_ids"], cs["cond"], cs["p"]) == ([1, 104, 3], [1, 512, 3], [1, 104, 68], 2)


def test_a_diffusion_prompt_is_tokenized_to_the_encoders_declared_length():
    """`diffusion_max_length`: the tokenizer's declared length, never the build's stimulus - Open-Sora's T5 runs
    at 512 where its graph was built at 31; behind an instruction, the prefix-inclusive length (Sana 507)."""
    from neurobrix.core.module.text.processor import diffusion_max_length
    assert diffusion_max_length(prompt_facts(max_sequence_length=512)) == 512
    assert diffusion_max_length(prompt_facts(max_sequence_length=300, complex_human_instruction=["..."],
                                             prefix_inclusive_sequence_length=507)) == 507


def test_a_guidance_embedding_denoiser_runs_no_cfg_batch():
    """`guidance_embedding_component` (the plan's flow-binding rule): a loop denoiser that takes `guidance`
    embeds the scale - no batch-2 pass (Flex's walk: 512 text rows, not 1024)."""
    from neurobrix.core.cfg_steps import guidance_embedding_component
    topo = {"flow": {"loop": {"components": ["transformer"]}},
            "components": {"transformer": {"interface": {"inputs": ["hidden_states", "guidance"]}}}}
    assert guidance_embedding_component(topo) == "transformer"
    topo["components"]["transformer"]["interface"]["inputs"] = ["hidden_states"]
    assert guidance_embedding_component(topo) is None


def test_the_plan_is_sized_at_the_resolution_bin_the_run_uses(tmp_path):
    """`run.request_input_config` bins the request as the executor does (`bin_request`): Sana-1024
    at 320 x 512 runs - and is now planned - at its 768 x 1280 bin. Injection: the binning removed
    from request_input_config -> 320 x 512, RED."""
    import json
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import request_input_config
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps({"dtype": "float16"}))
    (tmp_path / "topology.json").write_text(json.dumps({"components": {}, "flow": {"resolution_binning": {
        "source": "test", "default": True, "classify": "nearest_ratio",
        "restore": "cover_resize_center_crop",
        "interpolate": {"mode": "bilinear", "align_corners": False},
        "bins": {"0.6": [768, 1280], "1.0": [1024, 1024]}}}}))
    args = create_parser().parse_args(["run", "--model", "x", "--prompt", "p", "--height", "320",
                                       "--width", "512"])
    ic = request_input_config(args, {"family": "image", "dtype": "float16"}, "image", tmp_path)
    assert (ic.height, ic.width) == (768, 1280)


class _WordTokenizer:
    """One id per whitespace word; a BOS id first when specials are asked for."""
    def encode(self, text, add_special_tokens=False, padding=False):
        return ([0] if add_special_tokens else []) + [len(w) for w in text.split()]


def test_the_speech_prompt_is_the_flows_own_context():
    """`speaker_prompt_ids` is the context the next-token-diffusion flow prefills, and the census
    keys the LM's prefill from its length (VibeVoice: 48 tokens for the derived prompt, the walk's
    48). Injection: the closing speech-start id dropped -> the last id and the length RED."""
    import ast
    import inspect
    from neurobrix.triton.flow import next_token_diffusion as NTD
    defaults = {"speech_start_id": 999, "speech_end_id": 998, "speech_diffusion_id": 997,
                "tts_system_prompt": " system words\n", "tts_text_header": " Text input:\n",
                "tts_speaker_line": " Speaker {speaker}: {text}\n", "tts_speech_header": " Speech output:\n"}
    ids = NTD.speaker_prompt_ids(_WordTokenizer(), "a b c", defaults)
    base = NTD.speaker_prompt_ids(_WordTokenizer(), "", defaults)
    assert ids[0] == 0 and ids[-1] == 999
    assert len(ids) - len(base) == 3
    # the flow builds its prompt by this function, not by a copy of it
    src = inspect.getsource(NTD.TritonNextTokenDiffusionEngine.execute)
    import textwrap
    calls = {n.func.id for n in ast.walk(ast.parse(textwrap.dedent(src)))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "speaker_prompt_ids" in calls


@pytest.mark.parametrize("scale,guided", [(1.3, True), (1.0, False)])
def test_a_guided_speech_decode_is_measured_with_its_negative_context(tmp_path, monkeypatch, scale, guided):
    """The negative context of a guided next-token diffusion is prefilled with one token and decoded from two; without
    guidance the decode starts after the prompt."""
    import json
    import sys
    from pathlib import Path
    from tests.unit.decoder_facts import decoding
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
    import derived_census as D
    topology = decoding("next_token_diffusion", "lm", head="lm_head")
    folders = {"lm": {}, "model.prediction_head": {"cfg_formula": "uncond_plus_scale_diff"}}
    for name, config in folders.items():
        folder = tmp_path / "M" / "components" / name
        folder.mkdir(parents=True)
        (folder / "profile.json").write_text(json.dumps({"config": config}))
    (tmp_path / "M" / "components" / "lm" / "graph.json").write_text(json.dumps(
        {"tensors": {"input::inputs_embeds": {"shape": [1, 4, 32]}}}))
    monkeypatch.setattr(D, "CACHE", tmp_path)
    monkeypatch.setattr(D, "container_tokenizer", lambda model: _WordTokenizer())
    monkeypatch.setattr(D, "_text_head_sites", lambda model, topo: [])
    defaults = {"speech_start_id": 999, "speech_end_id": 998, "speech_diffusion_id": 997, "tts_system_prompt": " s\n",
                "tts_text_header": " T:\n", "tts_speaker_line": " Speaker {speaker}: {text}\n",
                "tts_speech_header": " Speech:\n", "guidance_scale": scale, "max_tokens": 6,
                "lm_config": {"num_layers": 2, "num_heads": 4, "hidden_size": 32, "max_position_embeddings": 64}}
    plan = {"components": [{"name": "lm", "dtype": "float16"}],
            "kv_cache": {"num_layers": 2, "num_kv_heads": 4, "k_head_dim": 8, "v_head_dim": 8, "max_cache_len": 64,
                         "dtype": "float16"}}
    from neurobrix.triton.flow.next_token_diffusion import speaker_prompt_ids
    asked = len(speaker_prompt_ids(_WordTokenizer(), "a b", defaults))
    sites = {name: (low, high) for name, low, high, _ in D.extent_sites("M", topology, defaults, plan, "a b")}
    assert sites == {"lm prompt prefill": (asked, asked), "lm decode KV length": (2 if guided else asked + 1, asked + 6),
                     **({"lm negative prefill": (1, 1)} if guided else {})}
    # a creator that fixes no number decodes to twice the prompt, as the flow does
    defaults.update(max_tokens=None, max_length_times=2, lm_config={**defaults["lm_config"], "max_position_embeddings": 4096})
    unbounded = {name: high for name, _, high, _ in D.extent_sites("M", topology, defaults, plan, "a b")}
    assert unbounded["lm decode KV length"] == 3 * asked


def test_the_decode_cache_is_the_sessions_own_choice():
    """`session_kv_params`: the plan's cache, and nothing else - a decoding flow's plan always
    carries one (`core.runtime.lm_facts`); the LM facts from `session_lm_config` (runtime/defaults.json
    `lm_config`, contract 2.7.2). The derived census keys the decode from the same.
    Injection: the plan branch ignored -> RED; a plan without a cache accepted -> RED."""
    import pytest
    from types import SimpleNamespace
    from neurobrix.triton.flow.autoregressive import session_kv_params, session_lm_config
    lmc = session_lm_config({"lm_config": {"num_layers": 28, "num_heads": 12, "hidden_size": 1536}}, "lm")
    assert (lmc["num_layers"], lmc["num_heads"]) == (28, 12)
    plan = SimpleNamespace(num_layers=28, num_kv_heads=2, k_head_dim=128, v_head_dim=128,
                           max_cache_len=4096, dtype="bfloat16")
    p = session_kv_params(plan, 0, 2048)
    assert (p["num_kv_heads"], p["dtype"], p["max_cache_len"]) == (2, DType.bfloat16, 4096)
    with pytest.raises(RuntimeError, match="no KV cache"):
        session_kv_params(None, 0, 2048)
    with pytest.raises(RuntimeError, match="has no 'lm_config'"):
        session_lm_config({}, "lm")


def test_a_prefill_through_the_kv_interceptor_sees_no_mask():
    """The interceptor's prefill drops the graph's mask for `is_causal`; a one-token prefill (the
    CFG negative context) then takes the vector kernel, whatever a frozen mask says (VibeVoice's
    causal mask is annotated [23, 23]), keyed since it is autotuned. Injection: the prefill rule
    removed -> the math route's launches, RED."""
    import collections
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
    import derived_census as D
    shapes = {"q": [1, 12, 1, 128], "k": [1, 12, 1, 128], "v": [1, 12, 1, 128], "m": [23, 23]}
    o = {"attributes": {"args": [{"type": "tensor", "tensor_id": t} for t in "qkvm"]}}
    args = ("aten::scaled_dot_product_attention", "u", o, list("qkvm"), shapes.__getitem__,
            lambda _t: F16, LK, _empty_contract(), "float16", False, 1 << 40, 16, 64, 0,
            collections.Counter())
    graph = [l[0] for l in D._op_launches(*args, None, None)]           # the graph's mask: the math route
    assert "softmax.forward" in graph, graph
    through = [l[0] for l in D._op_launches(*args, None, {"prefill": True})]
    assert through == ["decode_attn_vec.split",            # the vector kernel
                       "flash_decode.reduce"], through        # and its reduce


def test_an_image_ar_generation_is_keyed_by_the_strategys_own_rules():
    """The image strategy's facts the census keys Janus from (25/25 walked keys): its fixed token
    count (image / patch)^2, the guidance cascade (CLI weight over package; the head's guidance_mode
    and formula decide the batch-2 LM, amendment 14), the declared decoder. Injections: the count as
    image // patch, the cascade bypassed - each RED."""
    import ast
    import inspect
    import textwrap
    from neurobrix.triton.flow import autoregressive as AR
    d = {"image_size": 384, "patch_size": 16, "guidance_scale": 5.0}
    assert AR.image_token_count(d) == 576
    for fn, name in ((AR.TritonAutoregressiveHandler._create_session, "lm_component"),
                     (AR.TritonAutoregressiveHandler._create_strategy, "guidance_cascade"),
                     (AR.TritonAutoregressiveHandler._tokenize, "guidance_cascade"),
                     (AR.TritonImageStrategy.create_generator, "image_token_count")):
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        assert name in {n.func.id for n in ast.walk(tree)
                        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}, fn.__name__


def test_a_value_bound_symbol_is_read_from_the_feeds_value():
    """A vision tower binds symbols from its grid's VALUES (`input::grid_thw::val_1`); the census
    feeds the request's own grid array and the runtime's binder reads it. Injection: the feed
    without its value -> the binder's read refused, RED."""
    import numpy as np
    from neurobrix.triton.symbols import SymbolResolver
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
    import derived_census as D
    ctx = {"symbols": {"s0": {"name": "val_grid_thw_1", "source": "input::grid_thw::val_1"},
                       "s1": {"name": "val_grid_thw_2_fd2", "source": "input::grid_thw::val_2_fd2"}}}
    res = SymbolResolver(ctx)
    feed = {"input::grid_thw": D._Shape(np.array([[1, 28, 32]]))}
    res.bind_from_inputs(feed)
    assert dict(res.bindings) == {"s0": 28, "s1": 16}
