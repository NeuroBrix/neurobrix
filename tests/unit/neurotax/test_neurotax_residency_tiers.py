"""`weight_residency_tier` says from a canonical key alone where a weight belongs in the residency cascade.

What this test does if the code is wrong: a weight changes tier, loses its block or its expert, a component of one phase
is kept or a component of the loop is released, a key outside the vocabulary is classified instead of refused, or a word
the function reads is not a word of the registry.
Run: python -m pytest tests/unit/neurotax/test_neurotax_residency_tiers.py
"""
import dataclasses
import importlib.util
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"
TWINS = [b for b in ("pytorch", "triton") if (SRC / b / "neurotax" / "__init__.py").is_file()]


@pytest.fixture(params=TWINS)
def nt(request):
    """One twin, loaded from its own file: a branch is tested where the other one is not installed."""
    name = f"_neurotax_of_{request.param}"
    spec = importlib.util.spec_from_file_location(name, SRC / request.param / "neurotax" / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[name]


# key, tier, block_idx, expert_idx, role flag
PLACED = [
    # routed experts, one by one or stacked in one slab
    ("model.block.7.ffn.expert.12.down.weight", 3, 7, 12, None),
    ("block.0.ffn.expert.0.ffn_gate.weight", 3, 0, 0, None),
    ("block.4.ffn.expert.ffn_gate_up.weight", 3, 4, None, None),
    ("block.4.expert.down.weight", 3, 4, None, None),
    ("block.4.ffn.expert.3.norm.weight", 3, 4, 3, None),
    ("block.4.ffn.expert", 3, 4, None, None),
    # shared experts
    ("block.5.ffn.shared_expert.up.weight", 1, 5, None, "is_shared_expert"),
    # routers
    ("block.5.ffn.router.weight", 0, 5, None, "is_router"),
    ("block.5.ffn.router.e_score_correction_bias", 0, 5, None, "is_router"),
    ("block.5.ffn.e_score_correction_bias", 0, 5, None, "is_router"),
    ("block.5.router.expert_scale", 0, 5, None, "is_router"),
    ("block.5.ffn.shared_router.weight", 0, 5, None, "is_router"),
    ("block.5.ffn.audio_router.weight", 0, 5, None, "is_router"),
    ("block.5.ffn.image_router.weight", 0, 5, None, "is_router"),
    # norms, in a block and outside
    ("model.block.3.input_norm.weight", 0, 3, None, "is_norm"),
    ("block.3.attn.norm_q.weight", 0, 3, None, "is_norm"),
    ("block.3.pre_ffn_norm_2.weight", 0, 3, None, "is_norm"),
    ("block.3.ln_1.weight", 0, 3, None, "is_norm"),
    ("model.final_norm.weight", 0, None, None, "is_norm"),
    ("ln_final.weight", 0, None, None, "is_norm"),
    # modulation and conditioning
    ("block.2.adaln_mod.1.weight", 0, 2, None, None),
    ("block.2.scale_shift", 0, 2, None, None),
    ("single_block.2.mod.proj.weight", 0, 2, None, None),
    ("down.1.resnet.0.time_proj.weight", 0, 1, None, None),
    ("time_text_embed.time.proj_1.weight", 0, None, None, None),
    # embeddings, heads and stems outside the blocks, their own small feed-forward included
    ("model.token_embed.weight", 0, None, None, None),
    ("patch_embed.proj.weight", 0, None, None, None),
    ("model.codec_embed.3.weight", 0, None, None, None),
    ("head.weight", 0, None, None, None),
    ("t_embed.ffn.2.weight", 0, None, None, None),
    ("cond_embed.image_embed.ffn.net.0.proj.weight", 0, None, None, None),
    ("mm_proj.up.weight", 0, None, None, None),
    ("0.bias", 0, None, None, None),
    # active at every step: attention, recurrent state, convolution of a block
    ("model.block.9.attn.query.weight", 1, 9, None, None),
    ("block.9.cross_attn.out.0.weight", 1, 9, None, None),
    ("block.9.attn.down.weight", 1, 9, None, None),
    ("block.9.attn.kv_up.weight", 1, 9, None, None),
    ("block.9.token_mixer.decay_log", 1, 9, None, None),
    ("block.9.conv.pointwise_conv1.weight", 1, 9, None, None),
    ("cond_encoder.resampler.attn.key.weight", 1, None, None, None),
    ("prediction.rnn.lstm.weight_ih_l0", 1, None, None, None),
    ("text_encoder.lstm.4.proj.weight", 1, None, None, None),
    ("token_embed.bias_hh_l0_reverse", 1, None, None, None),
    # dense feed-forward of a block
    ("model.block.11.ffn.up.weight", 2, 11, None, None),
    ("block.11.ffn_context.net.0.proj.weight", 2, 11, None, None),
    ("encoder.block.11.ffn1.proj1.weight", 2, 11, None, None),
    ("single_block.11.proj_mlp.weight", 2, 11, None, None),
    ("block.11.up.weight", 2, 11, None, None),
    ("block.11.down.bias", 2, 11, None, None),
    # the outermost number is the order of use, whatever is nested in it
    ("encoder.stage.2.block.5.attn.attn.key.weight", 1, 2, None, None),
    ("decoder.model.3.block.1.conv.weight", 1, 3, None, None),
    ("decoder.up.2.1.conv1.weight", 1, 2, None, None),
    ("block.6.swin_block2.ffn.up.weight", 2, 6, None, None),
    ("latent_refiner.1.attn.out.0.weight", 1, 1, None, None),
    # a block whose index is glued, or that has none
    ("trunk.block2.dense_layer7.proj1.weight", 1, 2, None, None),
    ("decoder.mid.block1.conv1.weight", 1, None, None, None),
    ("enc_resnet.conv1.weight", 1, None, None, None),
    # a head that holds a block without a number stays a head; with a number, it is a block
    ("head.block1.conv1.weight", 0, None, None, None),
    ("head.block1.3.skip_conv.0.weight", 1, 3, None, None),
    ("vision_embed.block1.conv1.weight", 0, None, None, None),
]


@pytest.mark.parametrize("key,tier,block,expert,role", PLACED, ids=[p[0] for p in PLACED])
def test_a_key_is_placed_with_its_block_its_expert_and_its_role(nt, key, tier, block, expert, role):
    flags = {f: f == role for f in ("is_router", "is_shared_expert", "is_norm")}
    assert nt.weight_residency_tier(key) == nt.WeightResidencyInfo(
        tier=tier, block_idx=block, expert_idx=expert, demote_after_phase=False, **flags)


def test_every_norm_of_the_registry_is_light(nt):
    norms = {t for t in nt.SynonymRegistry.canonical_tokens() if "norm" in t} | {"ln_1", "ln_2", "ln_final", "bn_act",
                                                                                 "out_bn_act"}
    assert len(norms) > 40
    for token in norms:
        info = nt.weight_residency_tier(f"block.1.{token}.weight")
        assert (info.tier, info.is_norm, info.block_idx) == (0, True, 1), token


@pytest.mark.parametrize("words,tier,template", [
    ("adaln adaln_mod mod ctx_mod scale_shift time time_embed time_proj t_embed time_text_embed guidance", 0,
     "block.1.{}.weight"),
    ("ffn ffn_context ffn_gate ffn_gate_up ffn_out ffn_scale ffw_layer_1 proj_mlp act_mlp query_ffn query_ffn_out "
     "value_ffn", 2, "block.1.{}.weight"),
    ("lstm gru rnn weight_ih_l0 weight_hh_l0 bias_ih_l0 bias_hh_l1", 1, "{}"),
    ("mid resnet dec_resnet enc_resnet source_resnet enc_layer up_enc_layer dense_layer layer_group res_group res_unit "
     "stage block single_block resblock context_refiner", 1, "{}.proj.weight"),
])
def test_every_word_the_function_reads_decides(nt, words, tier, template):
    for word in words.split():
        assert nt.weight_residency_tier(template.format(word)).tier == tier, word


def test_a_stack_word_holds_a_block_only_before_a_number(nt):
    for word in "model encoder decoder trunk up down up_sample down_sample source_down energy pitch".split():
        assert nt.weight_residency_tier(f"{word}.4.proj.weight").block_idx == 4, word
        assert nt.weight_residency_tier(f"{word}.proj.weight").tier == 0, word
    for word in ("quant", "joint", "conv", "mm_proj"):
        assert nt.weight_residency_tier(f"{word}.4.proj.weight").block_idx is None, word


def test_every_word_the_function_reads_is_a_word_of_the_registry(nt):
    words = (nt._ROUTER_WORDS | nt._NORM_WORDS | nt._MODULATION_WORDS | nt._FFN_WORDS | nt._BLOCK_WORDS
             | nt._STACK_WORDS | nt._SINGLE_PHASE_ROLES | {"expert", "shared_expert"}
             | {w + "0" if w.endswith("_l") else w for w in nt._RECURRENT_WORDS})
    assert nt.first_non_canonical(sorted(words)) is None


@pytest.mark.parametrize("role,released", [
    *((r, True) for r in ("vision", "vision_embed", "audio_tower", "audio_embed", "perception", "multi_modal_projector",
                          "image_encoder", "text_encoder", "voice_encoder", "cond_encoder", "bert", "vae", "vocoder")),
    ("text_encoder_2", True), ("vision_tower", True), ("model.vision_tower", True),
    # the network of the loop, a word that names no component, no word at all
    *((r, False) for r in ("transformer", "denoiser", "language_model", "encoder", "decoder", "model.decoder",
                           "not_a_component", "", None)),
])
def test_a_component_of_one_phase_is_released_after_it(nt, role, released):
    key = "block.0.attn.query.weight"
    assert nt.weight_residency_tier(key, component_role=role).demote_after_phase is released
    assert nt.weight_residency_tier(key, component_role=role, single_phase=True).demote_after_phase is True


def test_the_phase_does_not_move_the_tier(nt):
    key = "block.0.ffn.up.weight"
    kept = nt.weight_residency_tier(key)
    released = nt.weight_residency_tier(key, component_role="vision", single_phase=True)
    assert dataclasses.replace(released, demote_after_phase=False) == kept


@pytest.mark.parametrize("key", ["", None, "model.layers.0.self_attn.q_proj.weight", "block.0.ffn.experts.1.up.weight",
                                 "block.0.not_a_word.weight", "block..weight"])
def test_a_key_outside_the_vocabulary_is_refused_by_name(nt, key):
    with pytest.raises(ValueError, match="NEUROTAX KEYS") as refused:
        nt.weight_residency_tier(key)
    assert repr(key) in str(refused.value)


def test_the_answer_cannot_be_changed(nt):
    with pytest.raises(dataclasses.FrozenInstanceError):
        nt.weight_residency_tier("head.weight").tier = 3


#: Components as a forward pass reads them, first to last.
READ = {
    "decoder only": "model.token_embed model.block.0.input_norm model.block.0.attn.query model.block.0.ffn.up "
                    "model.block.1.router model.block.1.shared_expert.up "
                    "model.block.1.ffn.up model.block.1.expert.0.up model.block.2.attn.query model.block.10.attn.query "
                    "model.norm head",
    "autoencoder": "encoder.conv_in encoder.down.0.conv1 encoder.down.1.conv1 encoder.mid.block1.conv1 "
                   "encoder.norm_out encoder.conv_out quant_conv decoder.conv_in decoder.mid.block1.conv1 "
                   "decoder.up.0.conv1 decoder.up.1.conv1 decoder.norm_out decoder.conv_out",
    "mirrored blocks": "encoder.conv_block.0.conv1 encoder.mid.0.conv1 decoder.mid.0.conv1 decoder.conv_block.0.conv1",
    "two transformers": "patch_embed.proj context_refiner.0.attn.query context_refiner.1.attn.query block.0.attn.query "
                        "block.1.attn.query single_block.0.attn.query single_block.1.attn.query norm_out.proj proj_out",
    "encoder and decoder": "token_embed encoder.conv1 encoder.block.0.attn.query encoder.block.1.attn.query "
                           "encoder.final_norm decoder.pos_embed decoder.block.0.attn.query decoder.final_norm head",
}


@pytest.mark.parametrize("name", READ)
def test_the_keys_come_in_the_order_of_first_read(nt, name):
    keys = [k + ".weight" for k in READ[name].split()]
    assert nt.order_keys_for_first_read(keys) == keys
    assert nt.order_keys_for_first_read(keys[::-1]) == keys
    assert nt.order_keys_for_first_read(sorted(keys)) == keys


@pytest.mark.parametrize("before,after", [
    ("context_refiner latent_refiner ref_refiner control_block in_block head.block", "down"),
    ("down down_sample source_down enc_resnet", "mid"),
    ("mid bottleneck_block", "block"),
    ("block resblock stage", "up"),
    ("up up_sample up_enc_layer dec_resnet", "single_block"),
])
def test_every_stack_has_its_place(nt, before, after):
    for word in before.split():
        keys = [f"{word}.7.conv1.weight", f"{after}.0.conv1.weight"]
        assert nt.order_keys_for_first_read(keys[::-1]) == keys, word


def test_what_follows_the_blocks_is_read_last(nt):
    for word in ("norm final_norm ln_final norm_out post_norm fast_norm out_bn_act trunk_conv pre_up_conv mm_proj enc_proj "
                 "conv_out temporal_conv_out proj_out out fast_out head_proj pred_proj pool_attn all_final_layer up_sample "
                 "hr_conv joint logit_scale head speech_head").split():
        for lead in ("", "model.", "transformer.", "backbone.", "bridge.model.", "text.", "vision.", "trunk."):
            keys = ["block.3.attn.query.weight", f"{lead}{word}.weight"]
            assert nt.order_keys_for_first_read(keys[::-1]) == keys, lead + word
    for stack in ("single_block.0", "out_block.0"):
        keys = ["up.9.conv1.weight", f"{stack}.conv1.weight", "norm.weight", "head.weight"]
        assert nt.order_keys_for_first_read(keys[::-1]) == keys, stack
    # a head, a norm or an output inside another module is not the end of the component
    for stem in ("time_embed.pool_head.out", "patch_embed.norm", "cond_encoder.resampler.attn.norm"):
        keys = [f"{stem}.weight", "block.0.attn.query.weight"]
        assert nt.order_keys_for_first_read(keys[::-1]) == keys, stem


@pytest.mark.parametrize("keys", [
    ("encoder.down.7.conv1.weight", "encoder.block.0.conv1.weight"),  # an encoder goes down before its own blocks
    ("encoder.block.3.conv1.weight", "block.0.attn.query.weight"),  # blocks of no part follow the encoder
    ("mid.attn.query.weight", "mid.0.attn.query.weight"),  # a stack's own weights lead its numbered blocks
])
def test_what_leads(nt, keys):
    assert nt.order_keys_for_first_read(keys[::-1]) == list(keys)


def test_ties_and_repeats_keep_the_order_given(nt):
    keys = ["block.0.attn.value.weight", "block.0.attn.key.weight", "block.0.attn.value.weight"]
    assert nt.order_keys_for_first_read(iter(keys)) == keys
    assert nt.order_keys_for_first_read([]) == []
    # a stage and the step that closes it share a number: the order given tells them apart
    keys = [f"{w}.{i}.conv.weight" for i in (0, 1) for w in ("down_block", "stage")]
    assert nt.order_keys_for_first_read(sorted(keys)) == keys
    # the decoder and the vocoder of a component both follow its blocks
    keys = ["pitch_conv.weight", "token_embed.weight", "block.0.attn.query.weight", "vocoder.conv_in.weight",
            "decoder.conv_in.weight"]
    assert nt.order_keys_for_first_read(keys) == keys


def test_a_key_outside_the_vocabulary_has_no_place(nt):
    with pytest.raises(ValueError, match="model.layers.0"):
        nt.order_keys_for_first_read(["head.weight", "model.layers.0.self_attn.q_proj.weight"])


def test_every_word_of_the_order_is_a_word_of_the_registry(nt):
    words = (nt._WRAPPER_WORDS | nt._LEAD_STACK_WORDS | nt._DOWN_STACK_WORDS | nt._MID_STACK_WORDS | nt._UP_STACK_WORDS
             | nt._LAST_STACK_WORDS | nt._TAIL_WORDS | set(nt._PART_WORDS))
    assert nt.first_non_canonical(sorted(words)) is None
