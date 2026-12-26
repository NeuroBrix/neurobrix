"""Guard 3 (cle_absente_muette): strict contract reads, semantic baseline, and zero swallowed ContractRefusal.

Covers the recurring family (3 lessons: #3842, #3898, #3899):
- Intraprocedural `.get(...)` on container dicts (`component_config`, `read_member`, `load_manifest`, `read_manifest`,
  and `pkg.defaults` / `*.pkg.defaults` / `*._pkg.defaults`), including aliases, annotated assignments, nested
  subscripts, and direct subscripts on calls, is rejected outside `container_contract.py`.
- Canonical optional key form (`if key in config:` then `read_fact(...)`) is accepted.
- Any `except` handler catching `ContractRefusal` without unconditionally re-raising it is rejected.
- Semantic baseline (`file::qualname::key` + count) is immune to shifted line numbers from added comments,
  and catches a new `.get` even on a line that already has a baseline entry.
"""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import lesson_guards  # noqa: E402


def test_no_new_dot_get_on_container_reader_dicts():
    base = lesson_guards.load_baseline()
    now = lesson_guards.check_container_gets()
    new_offenders, stale = lesson_guards.compare_against_baseline(now, base.get("container_gets", {}))
    assert new_offenders == [], "New .get() on container dicts outside read_fact:\n" + "\n".join(new_offenders)
    assert stale == [], "Fixed container .get() still in baseline (run tools/lesson_guards.py --update):\n" + "\n".join(stale)


def test_optional_key_if_in_config_then_read_fact_is_accepted(tmp_path):
    """Canonical optional contract key form (`core/cfg_steps.py:134`): `if key in config:` then `read_fact`."""
    pkg = tmp_path / "src" / "neurobrix"
    pkg.mkdir(parents=True)
    good = pkg / "optional_reader.py"
    good.write_text(
        "from neurobrix.core.config.container_contract import component_config, read_fact\n"
        "def guides_at(cache_path, component, scale):\n"
        "    config, where = component_config(cache_path, component)\n"
        "    if 'cfg_active_above' in config:\n"
        "        return float(scale) > read_fact(config, 'cfg_active_above', where=where, kind=float)\n"
        "    return False\n",
        encoding="utf-8",
    )
    assert lesson_guards.check_container_gets(pkg_root=pkg, repo_root=tmp_path) == {}


def test_mutation_all_intraprocedural_forms_and_pkg_defaults_are_caught(tmp_path):
    """Covers all 6 intraprocedural forms including alias, subscript, annotated assign, call[0], and pkg.defaults.get."""
    pkg = tmp_path / "src" / "neurobrix"
    pkg.mkdir(parents=True)
    bad = pkg / "reader.py"
    bad.write_text(
        "from neurobrix.core.config.container_contract import component_config, read_member\n"
        "def forms(cache_path, pkg):\n"
        "    cfg, _ = component_config(cache_path, 'denoiser')\n"
        "    a = cfg.get('latent_packing')\n"
        "    alias = cfg\n"
        "    b = alias.get('from_alias')\n"
        "    c = cfg['vae'].get('nested_key')\n"
        "    d = component_config(cache_path, 'vae')[0].get('direct_sub')\n"
        "    ann: dict = read_member(cache_path / 'x.json')\n"
        "    e = ann.get('annotated_key')\n"
        "    f = pkg.defaults.get('max_tokens')\n"
        "    return (a, b, c, d, e, f)\n",
        encoding="utf-8",
    )
    findings = lesson_guards.check_container_gets(pkg_root=pkg, repo_root=tmp_path)
    expected_keys = {
        "src/neurobrix/reader.py::forms::'latent_packing'",
        "src/neurobrix/reader.py::forms::'from_alias'",
        "src/neurobrix/reader.py::forms::'nested_key'",
        "src/neurobrix/reader.py::forms::'direct_sub'",
        "src/neurobrix/reader.py::forms::'annotated_key'",
        "src/neurobrix/reader.py::forms::'max_tokens'",
    }
    assert set(findings.keys()) == expected_keys


def test_semantic_baseline_survives_comment_shift_and_catches_different_key_on_same_line(tmp_path):
    pkg = tmp_path / "src" / "neurobrix"
    pkg.mkdir(parents=True)
    mod = pkg / "shift.py"
    mod.write_text(
        "def f(pkg):\n"
        "    return pkg.defaults.get('old_key')\n",
        encoding="utf-8",
    )
    now1 = lesson_guards.check_container_gets(pkg_root=pkg, repo_root=tmp_path)
    base = {k: {"count": len(v), "brick": "test", "reason": "r"} for k, v in now1.items()}

    # Adding comments at the top shifts line numbers -> 0 new offenders, 0 stale
    mod.write_text(
        "# comment 1\n# comment 2\n"
        "def f(pkg):\n"
        "    return pkg.defaults.get('old_key')\n",
        encoding="utf-8",
    )
    now2 = lesson_guards.check_container_gets(pkg_root=pkg, repo_root=tmp_path)
    assert lesson_guards.compare_against_baseline(now2, base) == ([], [])

    # Adding a DIFFERENT .get on the same line -> caught!
    mod.write_text(
        "# comment 1\n# comment 2\n"
        "def f(pkg):\n"
        "    return pkg.defaults.get('old_key') or pkg.defaults.get('new_key')\n",
        encoding="utf-8",
    )
    now3 = lesson_guards.check_container_gets(pkg_root=pkg, repo_root=tmp_path)
    new_off, stale = lesson_guards.compare_against_baseline(now3, base)
    assert len(new_off) == 1 and "'new_key'" in new_off[0] and stale == []


def test_no_new_swallowed_contract_refusal():
    base = lesson_guards.load_baseline()
    now = lesson_guards.check_swallowed_contract_refusal()
    new_offenders, stale = lesson_guards.compare_against_baseline(now, base.get("swallowed_contract_refusal", {}))
    assert new_offenders == [], "New except swallowing ContractRefusal:\n" + "\n".join(new_offenders)
    assert stale == [], "Fixed swallowed ContractRefusal still in baseline (run tools/lesson_guards.py --update):\n" + "\n".join(stale)


def test_mutation_swallowed_contract_refusal_is_caught(tmp_path):
    """Swallowing ContractRefusal (alone or in a tuple) is rejected; explicit re-raise is accepted."""
    pkg = tmp_path / "src" / "neurobrix"
    pkg.mkdir(parents=True)
    sample = pkg / "refusal_sample.py"
    sample.write_text(
        "from neurobrix.core.config.container_contract import ContractRefusal\n"
        "def ok(fn):\n"
        "    try:\n"
        "        return fn()\n"
        "    except ContractRefusal:\n"
        "        raise\n"
        "    except RuntimeError:\n"
        "        return None\n"
        "def bad_tuple(fn):\n"
        "    for _ in range(1):\n"
        "        try:\n"
        "            return fn()\n"
        "        except (ContractRefusal, KeyError):\n"
        "            continue\n"
        "def bad_direct(fn):\n"
        "    try:\n"
        "        return fn()\n"
        "    except ContractRefusal:\n"
        "        return None\n",
        encoding="utf-8",
    )
    findings = lesson_guards.check_swallowed_contract_refusal(pkg_root=pkg, repo_root=tmp_path)
    assert set(findings.keys()) == {
        "src/neurobrix/refusal_sample.py::bad_tuple::(ContractRefusal, KeyError)",
        "src/neurobrix/refusal_sample.py::bad_direct::ContractRefusal",
    }


def test_lesson_guards_baseline_is_empty():
    """Card #3939 goal: zero entries remain in all three ratchet sections."""
    base = lesson_guards.load_baseline()
    assert base == {
        "container_gets": {},
        "internal_imports": {},
        "swallowed_contract_refusal": {},
    }


def test_mutation_broad_except_around_container_reader_is_caught(tmp_path):
    """ORCH 29390: broad except RuntimeError / Exception / bare except around a container reader is flagged."""
    pkg = tmp_path / "src" / "neurobrix"
    pkg.mkdir(parents=True)
    sample = pkg / "broad_swallow.py"
    sample.write_text(
        "from neurobrix.core.config.container_contract import ContractRefusal, component_config, read_fact\n"
        "def bad_runtime(p, c):\n"
        "    try:\n"
        "        return component_config(p, c)\n"
        "    except RuntimeError:\n"
        "        return None\n"
        "def bad_exc(p, c):\n"
        "    try:\n"
        "        return component_config(p, c)\n"
        "    except Exception:\n"
        "        return None\n"
        "def bad_bare(d):\n"
        "    try:\n"
        "        return read_fact(d, 'k', where='x', kind=int)\n"
        "    except:\n"
        "        return None\n"
        "def ok_reraise_first(p, c):\n"
        "    try:\n"
        "        return component_config(p, c)\n"
        "    except ContractRefusal:\n"
        "        raise\n"
        "    except Exception:\n"
        "        return None\n",
        encoding="utf-8",
    )
    findings = lesson_guards.check_swallowed_contract_refusal(pkg_root=pkg, repo_root=tmp_path)
    assert set(findings.keys()) == {
        "src/neurobrix/broad_swallow.py::bad_runtime::RuntimeError",
        "src/neurobrix/broad_swallow.py::bad_exc::Exception",
        "src/neurobrix/broad_swallow.py::bad_bare::<bare>",
    }


def test_save_baseline_preserves_key_order(tmp_path):
    """ORCH 29390: --update / save_baseline must preserve existing key order rather than re-sorting."""
    target = tmp_path / "baseline.json"
    ordered = {
        "swallowed_contract_refusal": {"z_key": {"count": 1}, "a_key": {"count": 1}},
        "container_gets": {"m_key": {"count": 2}, "b_key": {"count": 1}},
        "internal_imports": {},
    }
    lesson_guards.save_baseline(ordered, path=target)
    raw = target.read_text(encoding="utf-8")
    assert raw.index("swallowed_contract_refusal") < raw.index("container_gets") < raw.index("internal_imports")
    assert raw.index("z_key") < raw.index("a_key")
    assert raw.index("m_key") < raw.index("b_key")


def test_contract_refusal_on_core_and_cli_and_serving_readers(tmp_path):
    """Named ContractRefusal on missing mandatory key or wrong type across core, CLI, and serving."""
    import json
    from types import SimpleNamespace
    import pytest
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.core.flow.placed_prompt import sole_input
    from neurobrix.core.runtime.precision_contract import registry_model_name
    from neurobrix.core.flow.step_cache import StepCache
    from neurobrix.core.runtime.output_dispatch import say_frames_delivered
    from neurobrix.core.runtime.long_context import clamp_turn_max_tokens
    from neurobrix.core.runtime.request_options import _has_masked_start
    from neurobrix.core.module.vision.upscale_pipeline import container_upscale_scale
    from neurobrix.serving.engine import InferenceEngine

    # 1. sole_input: missing tensors & wrong type
    comp_dir = tmp_path / "c1" / "components" / "vision"
    comp_dir.mkdir(parents=True)
    (comp_dir / "graph.json").write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ContractRefusal, match="tensors"):
        sole_input(tmp_path / "c1", "vision")
    (comp_dir / "graph.json").write_text(json.dumps({"tensors": "bad"}), encoding="utf-8")
    with pytest.raises(ContractRefusal, match="tensors"):
        sole_input(tmp_path / "c1", "vision")

    # 2. registry_model_name: real manifest missing model_name or wrong type refuses
    m_dir = tmp_path / "m1"
    m_dir.mkdir()
    assert registry_model_name(str(m_dir)) == "m1"
    (m_dir / "manifest.json").write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ContractRefusal, match="model_name"):
        registry_model_name(str(m_dir))
    (m_dir / "manifest.json").write_text(json.dumps({"model_name": 123}), encoding="utf-8")
    with pytest.raises(ContractRefusal, match="model_name"):
        registry_model_name(str(m_dir))
    (m_dir / "manifest.json").write_text(json.dumps({"model_name": "   "}), encoding="utf-8")
    with pytest.raises(ContractRefusal, match="model_name"):
        registry_model_name(str(m_dir))
    (m_dir / "manifest.json").write_text(json.dumps({"model_name": "RealModel"}), encoding="utf-8")
    assert registry_model_name(str(m_dir)) == "RealModel"

    # 3. StepCache.setup: wrong type refuses & does not mutate pkg.defaults["step_cache"]
    bad_ctx = SimpleNamespace(
        pkg=SimpleNamespace(defaults={"step_cache": "not_a_dict"}),
        variable_resolver=SimpleNamespace(resolved={}),
    )
    with pytest.raises(ContractRefusal, match="step_cache"):
        StepCache.setup(bad_ctx, 10)
    orig_sc = {"threshold": 0.1, "max_consecutive_skips": 2}
    good_ctx = SimpleNamespace(
        pkg=SimpleNamespace(defaults={"step_cache": orig_sc}),
        variable_resolver=SimpleNamespace(resolved={"global.step_cache_threshold": 0.25}),
    )
    sc = StepCache.setup(good_ctx, 10)
    assert sc is not None and sc.threshold == 0.25 and orig_sc["threshold"] == 0.1

    # 4. say_frames_delivered: wrong type on defaults.num_frames refuses
    with pytest.raises(ContractRefusal, match="num_frames"):
        say_frames_delivered(SimpleNamespace(defaults={"num_frames": "8"}), SimpleNamespace(variable_resolver=None), 5)

    # 5. clamp_turn_max_tokens: wrong type refuses
    with pytest.raises(ContractRefusal, match="max_tokens"):
        clamp_turn_max_tokens({"max_tokens": "64"}, 10, None, 128)

    # 6. InferenceEngine.batchable: wrong type on defaults.temperature refuses
    eng = InferenceEngine.__new__(InferenceEngine)
    eng._is_loaded = True
    eng._warm_serving = True
    eng._family = "llm"
    eng._speculative = "none"
    eng._quantize_weights = "none"
    eng._pkg = SimpleNamespace(defaults={"temperature": "zero"})
    with pytest.raises(ContractRefusal, match="temperature"):
        eng.batchable("complete", {})

    # 7. _has_masked_start: wrong type refuses; missing profile.json returns False
    ms_dir = tmp_path / "ms1"
    (ms_dir / "components" / "denoiser").mkdir(parents=True)
    m_missing = SimpleNamespace(name="M", family="image_generation", defaults={}, flow={"loop": {"components": ["denoiser"]}}, topology={}, cache_path=str(ms_dir))
    assert _has_masked_start(m_missing) is False
    (ms_dir / "components" / "denoiser" / "profile.json").write_text(json.dumps({"config": {"masked_start": "bad"}}), encoding="utf-8")
    with pytest.raises(ContractRefusal, match="masked_start"):
        _has_masked_start(m_missing)
    (ms_dir / "components" / "denoiser" / "profile.json").write_text(json.dumps({"config": {"masked_start": None}}), encoding="utf-8")
    with pytest.raises(ContractRefusal, match="masked_start"):
        _has_masked_start(m_missing)

    # 8. container_upscale_scale: broken profile.json refuses rather than swallowing Exception
    up_dir = tmp_path / "up1"
    (up_dir / "components" / "sr").mkdir(parents=True)
    (up_dir / "components" / "sr" / "profile.json").write_text(json.dumps({"config": "not_a_dict"}), encoding="utf-8")
    with pytest.raises(ContractRefusal, match="config"):
        container_upscale_scale(up_dir, {"components": {"sr": {}}})


def test_contract_refusal_on_both_branches_audio_vlm_and_ar(tmp_path):
    """Named ContractRefusal on wrong type / missing mandatory key in both PyTorch and Triton branches."""
    from types import SimpleNamespace
    import pytest
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.pytorch.core.flow.audio_utils import preprocess_text_input as pt_preprocess
    from neurobrix.triton.core.flow.audio_utils import preprocess_text_input as tr_preprocess
    from neurobrix.triton.flow.vlm import TritonVLMEngine
    try:
        from neurobrix.pytorch.core.flow.vlm import VLMEngine
    except ModuleNotFoundError:
        VLMEngine = None

    # 1. audio_utils.preprocess_text_input (both branches)
    for fn in (pt_preprocess, tr_preprocess):
        ctx = SimpleNamespace(
            pkg=SimpleNamespace(defaults={"tts_prompt_template": 123}),
            variable_resolver=SimpleNamespace(resolved={"global.prompt": "hello"}),
            modules={},
            primary_device="cpu",
        )
        with pytest.raises(ContractRefusal, match="tts_prompt_template"):
            fn(ctx)

    # 2. VLMEngine._configure_moe & TritonVLMEngine._configure_moe (both branches)
    for cls in ([c for c in (VLMEngine, TritonVLMEngine) if c is not None]):
        inst = cls.__new__(cls)
        seen = []
        fake_exec = SimpleNamespace(set_moe_config=lambda **kw: seen.append(kw))
        with pytest.raises(ContractRefusal, match="lm_config"):
            inst._configure_moe({"lm_config": "bad"}, fake_exec)
        with pytest.raises(ContractRefusal, match="num_experts"):
            inst._configure_moe({"lm_config": {"num_experts": "8"}}, fake_exec)
        with pytest.raises(ContractRefusal, match="norm_topk_prob"):
            inst._configure_moe({"lm_config": {"num_experts": 8}}, fake_exec)
        with pytest.raises(ContractRefusal, match="norm_topk_prob"):
            inst._configure_moe({"lm_config": {"num_experts": 8, "norm_topk_prob": "yes"}}, fake_exec)
        cfg = inst._configure_moe({"lm_config": {"num_experts": 8, "norm_topk_prob": True}}, fake_exec)
        assert cfg["num_experts"] == 8 and seen == [{"norm_topk_prob": True}]


def test_contract_refusal_on_ar_strategy_cold_yarn_and_iterative_steps(tmp_path):
    """Cover remaining modified sites: _apply_cold_yarn, iterative_steps, and AR _create_strategy in both branches."""
    import json
    from types import SimpleNamespace
    from unittest.mock import patch
    import numpy as np
    import pytest
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.cli.commands.run import _apply_cold_yarn
    from neurobrix.core.flow.iterative_steps import IterativeSteps
    from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler
    try:
        from neurobrix.pytorch.core.flow.autoregressive import AutoregressiveHandler
    except ModuleNotFoundError:
        AutoregressiveHandler = None

    # 1. _apply_cold_yarn: wrong type for defaults.max_tokens refuses
    pkg_yarn = SimpleNamespace(defaults={"max_tokens": "bad"})
    with patch("neurobrix.core.runtime.long_context.parse_long_context", return_value=object()), \
         patch("neurobrix.core.runtime.long_context.resolve_yarn_turn", return_value=(None, 2048)):
        with pytest.raises(ContractRefusal, match="max_tokens"):
            _apply_cold_yarn(SimpleNamespace(), pkg_yarn, 512, SimpleNamespace(max_tokens=None, rope_factor=None, max_context=None), {})

    # 1b. core/flow/speech.py::mm_token_ids (shared by both branches)
    from neurobrix.core.flow.speech import mm_token_ids
    with pytest.raises(ContractRefusal, match="lm_config"):
        mm_token_ids({"lm_config": "bad"})
    with pytest.raises(ContractRefusal, match="audio_token_id"):
        mm_token_ids({"lm_config": {"audio_token_id": "bad"}})
    assert mm_token_ids({"lm_config": {"audio_token_id": 10, "image_token_id": None}}) == {10}
    assert mm_token_ids({"lm_config": {"audio_token_id": 10, "image_token_id": 20, "video_token_id": 30}}) == {10, 20, 30}

    # 2. IterativeSteps._init_masked_start & _run_consistency_if_selected
    cdir = tmp_path / "iter1"
    (cdir / "components" / "denoiser").mkdir(parents=True)
    (cdir / "components" / "denoiser" / "profile.json").write_text(
        json.dumps({"config": {"masked_start": "bad"}}), encoding="utf-8",
    )
    steps = IterativeSteps.__new__(IterativeSteps)
    steps.ctx = SimpleNamespace(
        pkg=SimpleNamespace(cache_path=str(cdir), topology={"flow": {"loop": {"components": ["denoiser"]}}, "components": {"denoiser": {}, "consistency_decoder": {}}}, defaults={"decoders": {"default": "consistency_decoder", "choices": ["vae", "consistency_decoder"]}}),
        variable_resolver=SimpleNamespace(resolved={"global.input_image": "x.png", "global.decoder": "consistency_decoder"}),
    )
    with pytest.raises(ContractRefusal, match="masked_start"):
        steps._init_masked_start()

    (cdir / "components" / "consistency_decoder").mkdir(parents=True)
    (cdir / "components" / "consistency_decoder" / "profile.json").write_text(
        json.dumps({"config": {}}), encoding="utf-8",
    )
    with pytest.raises(ContractRefusal, match="consistency_decode"):
        steps._run_consistency_if_selected(["consistency_decoder"], "state")

    # 3. AutoregressiveHandler._create_strategy & TritonAutoregressiveHandler._create_strategy (both branches)
    for cls, mod_path in (
        pair for pair in (
            (AutoregressiveHandler, "neurobrix.pytorch.core.flow.autoregressive"),
            (TritonAutoregressiveHandler, "neurobrix.triton.flow.autoregressive"),
        ) if pair[0] is not None
    ):
        for bad_defaults, missing_key in (
            ({"codebook_size": 16384}, "lm_vocab_size"),
            ({"lm_vocab_size": "102400", "codebook_size": 16384}, "lm_vocab_size"),
            ({"lm_vocab_size": 102400}, "codebook_size"),
            ({"lm_vocab_size": 102400, "codebook_size": True}, "codebook_size"),
        ):
            h = cls.__new__(cls)
            h.ctx = SimpleNamespace(
                pkg=SimpleNamespace(
                    cache_path=str(tmp_path),
                    defaults=bad_defaults,
                    topology={
                        "flow": {
                            "type": "autoregressive_generation",
                            "generation": {
                                "type": "autoregressive_image",
                                "head_component": "gen_head",
                                "embed_component": "gen_embed",
                                "aligner_component": "gen_aligner",
                                "decoder_component": "gen_dec",
                            },
                        },
                    },
                ),
                executors={"gen_head": object(), "gen_embed": object(), "gen_aligner": object(), "gen_dec": object()},
                variable_resolver=SimpleNamespace(resolved={}),
                primary_device="cpu",
            )
            h._ensure_weights_loaded = lambda name: None
            with patch(f"{mod_path}.guidance_cascade", return_value=(1.0, False)):
                with pytest.raises(ContractRefusal, match=missing_key):
                    h._create_strategy({"type": "autoregressive_image", "head_component": "gen_head", "embed_component": "gen_embed", "aligner_component": "gen_aligner", "decoder_component": "gen_dec"}, object())


def test_masked_start_refuses_missing_or_null_mask_threshold_reference_and_canvas_color(tmp_path):
    """QA #3939 blocker: masked_start requires mask, mask.threshold, and in reference mode reference and reference.canvas_color."""
    import json
    from types import SimpleNamespace
    import numpy as np
    import pytest
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.core.flow.iterative_steps import IterativeSteps
    from neurobrix.core.module.vision.masked_start_modes import prepare_inpaint_mask, prepare_reference_canvas

    cdir = tmp_path / "ms_strict"
    (cdir / "components" / "denoiser").mkdir(parents=True)

    def _run_init(ms_cfg, mode="reference"):
        (cdir / "components" / "denoiser" / "profile.json").write_text(
            json.dumps({"config": {"masked_start": ms_cfg}}), encoding="utf-8",
        )
        steps = IterativeSteps.__new__(IterativeSteps)
        resolved = {"global.requested_height": 64, "global.requested_width": 64}
        if mode == "reference":
            resolved["global.reference_image"] = str(tmp_path / "ref.png")
        else:
            resolved["global.input_image"] = str(tmp_path / "in.png")
            resolved["global.mask_image"] = str(tmp_path / "m.png")
        steps.ctx = SimpleNamespace(
            pkg=SimpleNamespace(
                cache_path=str(cdir),
                topology={"flow": {"loop": {"components": ["denoiser"]}}},
                defaults={},
            ),
            variable_resolver=SimpleNamespace(resolved=resolved),
            binned_request=None,
        )
        steps._masked_start_bucket_fn = lambda: (lambda h, w: (h, w))
        steps._init_masked_start()

    for bad_cfg, key in (
        ({}, "mask"),
        ({"mask": None}, "mask"),
        ({"mask": {}}, "threshold"),
        ({"mask": {"threshold": None}}, "threshold"),
        ({"mask": {"threshold": 0.5}}, "reference"),
        ({"mask": {"threshold": 0.5}, "reference": None}, "reference"),
        ({"mask": {"threshold": 0.5}, "reference": {}}, "canvas_color"),
        ({"mask": {"threshold": 0.5}, "reference": {"canvas_color": None}}, "canvas_color"),
    ):
        with pytest.raises(ContractRefusal, match=key):
            _run_init(bad_cfg, mode="reference")

    # Signatures of masked_start_modes helpers carry no silent fallback defaults
    with pytest.raises(TypeError):
        prepare_inpaint_mask(np.zeros((8, 8), dtype=np.uint8), bucket_hw=(8, 8), latent_hw=(1, 1))
    with pytest.raises(TypeError):
        prepare_reference_canvas(np.zeros((8, 8, 3), dtype=np.uint8), requested_hw=(8, 8), bucket_fn=lambda h, w: (h, w))


def test_mutation_read_fact_with_constant_fallback_is_caught(tmp_path):
    """QA #3939 lesson: read_fact(...) if ... else <non-None constant> must be flagged by check_container_gets."""
    pkg = tmp_path / "src" / "neurobrix"
    pkg.mkdir(parents=True)
    sample = pkg / "const_fallback.py"
    sample.write_text(
        "from neurobrix.core.config.container_contract import read_fact\n"
        "def bad_else_const(d):\n"
        "    return float(read_fact(d, 'threshold', where='w', kind=float)) if 'threshold' in d else 0.5\n"
        "def bad_then_const(d):\n"
        "    return 255 if 'canvas_color' not in d else read_fact(d, 'canvas_color', where='w', kind=int)\n"
        "def ok_none(d):\n"
        "    return read_fact(d, 'opt', where='w', kind=int) if 'opt' in d else None\n"
        "def ok_empty_dict(d):\n"
        "    return read_fact(d, 'sub', where='w', kind=dict) if 'sub' in d else {}\n",
        encoding="utf-8",
    )
    findings = lesson_guards.check_container_gets(pkg_root=pkg, repo_root=tmp_path)
    assert set(findings.keys()) == {
        "src/neurobrix/const_fallback.py::bad_else_const::'threshold'",
        "src/neurobrix/const_fallback.py::bad_then_const::'canvas_color'",
    }


def test_flux_masked_start_forwarding_hw_refusal_and_non_nullable_optional_keys(tmp_path):
    """QA #3939 flux dues: forward threshold/canvas_color, refuse missing height/width, refuse None on non-nullable keys."""
    import json
    from types import SimpleNamespace
    from unittest.mock import patch
    import numpy as np
    import pytest
    from PIL import Image
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.core.flow.iterative_steps import IterativeSteps
    from neurobrix.core.flow.speech import mm_token_ids
    from neurobrix.core.flow.step_cache import StepCache
    from neurobrix.pytorch.core.flow.audio_utils import preprocess_text_input as pt_preprocess
    from neurobrix.triton.core.flow.audio_utils import preprocess_text_input as tr_preprocess
    from neurobrix.triton.flow.vlm import TritonVLMEngine
    try:
        from neurobrix.pytorch.core.flow.vlm import VLMEngine
    except ModuleNotFoundError:
        VLMEngine = None

    ref_path = tmp_path / "ref.png"
    in_path = tmp_path / "in.png"
    mask_path = tmp_path / "m.png"
    Image.new("RGB", (16, 16), (10, 20, 30)).save(ref_path)
    Image.new("RGB", (16, 16), (40, 50, 60)).save(in_path)
    Image.new("L", (16, 16), 128).save(mask_path)

    cdir = tmp_path / "ms_fwd"
    (cdir / "components" / "denoiser").mkdir(parents=True)

    def _make_steps(ms_cfg, resolved, defaults=None):
        (cdir / "components" / "denoiser" / "profile.json").write_text(
            json.dumps({"config": {"masked_start": ms_cfg}}), encoding="utf-8",
        )
        steps = IterativeSteps.__new__(IterativeSteps)
        steps.ctx = SimpleNamespace(
            pkg=SimpleNamespace(
                cache_path=str(cdir),
                topology={"flow": {"loop": {"components": ["denoiser"]}}},
                defaults={} if defaults is None else defaults,
            ),
            variable_resolver=SimpleNamespace(resolved=resolved),
            binned_request=None,
        )
        steps._masked_start_bucket_fn = lambda: (lambda h, w: (h, w))
        steps._stage_masked_start_encoder_image = lambda _img, _bhw: None
        steps._rebind_reference_size = lambda _vr, _bhw: None
        return steps

    # 1. threshold=0.3 and canvas_color=7 reach prepare_inpaint_mask and prepare_reference_canvas (reference mode)
    seen_ref = {}
    seen_mask = {}

    def _fake_ref_canvas(ref_im, *, requested_hw, bucket_fn, canvas_color):
        seen_ref["canvas_color"] = canvas_color
        return ref_im, Image.new("L", (16, 16), 128), requested_hw

    def _fake_inpaint_mask(mask_pil, *, bucket_hw, latent_hw, threshold):
        seen_mask["threshold"] = threshold
        return np.zeros((1, 1, latent_hw[0], latent_hw[1]), dtype=np.float32)

    ms_cfg = {"mask": {"threshold": 0.3}, "reference": {"canvas_color": 7}}
    steps_ref = _make_steps(
        ms_cfg,
        {"global.requested_height": 64, "global.requested_width": 64, "global.reference_image": str(ref_path)},
    )
    with patch("neurobrix.core.module.vision.masked_start_modes.prepare_reference_canvas", side_effect=_fake_ref_canvas),          patch("neurobrix.core.module.vision.masked_start_modes.prepare_inpaint_mask", side_effect=_fake_inpaint_mask):
        steps_ref._init_masked_start()
    assert seen_ref == {"canvas_color": 7}
    assert seen_mask == {"threshold": 0.3}

    # 2. threshold=0.3 reaches prepare_inpaint_mask in inpaint mode
    seen_mask.clear()
    steps_inp = _make_steps(
        {"mask": {"threshold": 0.3}},
        {
            "global.requested_height": 64,
            "global.requested_width": 64,
            "global.input_image": str(in_path),
            "global.mask_image": str(mask_path),
        },
    )
    with patch("neurobrix.core.module.vision.masked_start_modes.prepare_inpaint_mask", side_effect=_fake_inpaint_mask):
        steps_inp._init_masked_start()
    assert seen_mask == {"threshold": 0.3}

    # 3. Missing height / width without requested_hw, binned_request or global.height/width refuses (no silent 1024)
    for bad_defaults, missing_key in (
        ({}, "height"),
        ({"height": None, "width": 64}, "height"),
        ({"height": 64}, "width"),
        ({"height": 64, "width": None}, "width"),
    ):
        steps_hw = _make_steps(ms_cfg, {"global.reference_image": str(ref_path)}, defaults=bad_defaults)
        with pytest.raises(ContractRefusal, match=missing_key):
            steps_hw._init_masked_start()

    # 4. Non-nullable optional keys refuse None explicitly
    # 4a. masked_start: None
    steps_ms_none = _make_steps(
        None,
        {"global.requested_height": 64, "global.requested_width": 64, "global.reference_image": str(ref_path)},
    )
    with pytest.raises(ContractRefusal, match="masked_start"):
        steps_ms_none._init_masked_start()

    # 4b. guidance_embedding_switch / cfg_active_above / self_attention_skip: None
    for key in ("guidance_embedding_switch", "cfg_active_above", "self_attention_skip"):
        (cdir / "components" / "denoiser" / "profile.json").write_text(
            json.dumps({"config": {key: None}}), encoding="utf-8",
        )
        steps_g = IterativeSteps.__new__(IterativeSteps)
        steps_g.ctx = SimpleNamespace(
            pkg=SimpleNamespace(cache_path=str(cdir), topology={}, defaults={}),
            variable_resolver=SimpleNamespace(resolved={}),
        )
        steps_g._step_sigma_and_sched = lambda _vr, _d: (None, "euler", 0, 0.5)
        with pytest.raises(ContractRefusal, match=key):
            steps_g._prepare_step_guidance("denoiser", np.zeros((1, 4, 8, 8)), True, 7.5)

    # 4c. step_cache: None
    ctx_sc = SimpleNamespace(
        pkg=SimpleNamespace(defaults={"step_cache": None}),
        variable_resolver=SimpleNamespace(resolved={}),
    )
    with pytest.raises(ContractRefusal, match="step_cache"):
        StepCache.setup(ctx_sc, 10)

    # 4d. tts_prompt_template: None (both branches)
    for fn in (pt_preprocess, tr_preprocess):
        ctx_tts = SimpleNamespace(
            pkg=SimpleNamespace(defaults={"tts_prompt_template": None}),
            variable_resolver=SimpleNamespace(resolved={"global.prompt": "hello"}),
            modules={},
            primary_device="cpu",
        )
        with pytest.raises(ContractRefusal, match="tts_prompt_template"):
            fn(ctx_tts)

    # 4e. lm_config: None (speech + both VLM branches)
    with pytest.raises(ContractRefusal, match="lm_config"):
        mm_token_ids({"lm_config": None})
    for cls in ([c for c in (VLMEngine, TritonVLMEngine) if c is not None]):
        inst = cls.__new__(cls)
        with pytest.raises(ContractRefusal, match="lm_config"):
            inst._configure_moe({"lm_config": None}, SimpleNamespace(set_moe_config=lambda **_kw: None))


def test_init_masked_start_uses_requested_height_over_default(tmp_path):
    """INFO Carbon (QA 4026 due): _init_masked_start must honor a requested height different from defaults."""
    import json
    from types import SimpleNamespace
    from PIL import Image
    from neurobrix.core.flow.iterative_steps import IterativeSteps

    comp_dir = tmp_path / "components" / "denoiser"
    comp_dir.mkdir(parents=True)
    (comp_dir / "profile.json").write_text(
        json.dumps({"config": {"masked_start": {"mask": {"threshold": 0.5}}}}),
        encoding="utf-8",
    )
    mask_path = tmp_path / "mask.png"
    img_path = tmp_path / "img.png"
    Image.new("L", (64, 96), 255).save(mask_path)
    Image.new("RGB", (64, 96), (10, 20, 30)).save(img_path)

    class _Dummy(IterativeSteps):
        def _masked_start_bucket_fn(self):
            return lambda h, w: (h, w)

        def _stage_masked_start_encoder_image(self, img, bhw):
            pass

    d = _Dummy()
    d.ctx = SimpleNamespace(
        pkg=SimpleNamespace(
            cache_path=str(tmp_path),
            topology={"flow": {"loop": {"components": ["denoiser"]}}},
            defaults={"height": 512, "width": 512},
        ),
        variable_resolver=SimpleNamespace(
            resolved={
                "global.input_image": str(img_path),
                "global.mask_image": str(mask_path),
                "global.height": 768,
                "global.width": 512,
            }
        ),
        binned_request=None,
    )
    d._init_masked_start()
    assert d._masked_start_req_hw == (768, 512)
    assert d._masked_start_mask.shape[-2:] == (768 // 8, 512 // 8)
