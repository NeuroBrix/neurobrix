"""A vision-language run's KV cache is priced for the positions its image takes in the language model's context, and a
run's own request past the package's max_tokens + margin is never cut to it.

What this test does if the code is wrong: a 9B VLM asked 256 tokens of a picture whose grid is 1 x 28 x 42 patches
(merge 2: 294 image positions) prefilled 424 positions and was planned 640 (its package's 512 + the 128 margin): the run
was refused at its 217th token, 641 positions past the plan's 640. The price cell fails when the package's bound still
cuts a request that needs more; the CLI cell fails when the image's positions are left out of the run's decode bound;
the flow cell fails when the merged patch count is not the flows' own.
"""
from types import SimpleNamespace

import numpy as np

from neurobrix.cli.commands import run
from neurobrix.core.state.price import kv_cache_size, kv_token_bytes

KV = {"kind": "kv", "layers": 40, "kv_heads": 2, "k_dim": 128, "v_dim": 128, "window": 65536}
TOKEN = kv_token_bytes(KV, "bfloat16", 1, lambda _d: 2)
PACKAGE_MAX, MARGIN = 512, 128                       # runtime/defaults.json max_tokens; no prompt_margin declared
GRID = [[1, 28, 42]]                                 # 1176 patches fed to the vision tower
PROMPT = ("Describe this picture in detail: the people, what they wear, what they hold, the words written, "
          "and the setting.")
CONTEXT, ASKED = 424, 256                            # the language model's prefill; --max-tokens
VLM = {"vision_component": "model.visual", "spatial_merge_size": 2}


def _flow(fed):
    return SimpleNamespace(flow={"vlm": VLM}, vision_inputs=lambda comp: fed if comp == "model.visual" else None)


def test_the_image_takes_its_merged_patches():
    from neurobrix.core.runtime.prompt_length import image_positions
    assert image_positions(GRID, 2) == 294
    assert image_positions([(1, 28, 42), (1, 4, 6)], 2) == 294 + 6, "each image's grid row counts"


def test_an_image_whose_rows_are_closed_takes_one_more_position_per_row():
    """Devstral writes a token after each row of an image's vectors: 14 rows of 21 merged patches are 14 x 22 positions."""
    fed = {"pixel_values": (1, 3, 392, 588), "grid_thw": np.array(GRID)}
    vlm = {**VLM, "preprocessing": {"type": "longest_edge_patch_grid", "patch_size": 14}}
    flow = SimpleNamespace(flow={"vlm": vlm}, vision_inputs=lambda comp: fed)
    assert run.request_image_positions(flow) == 294 + 14


def test_the_cli_counts_the_image_s_positions_into_the_run_s_bound():
    flow = _flow({"hidden_states": (1176, 1176), "grid_thw": np.array(GRID)})
    assert run.request_image_positions(flow) == 294
    args = SimpleNamespace(max_tokens=ASKED, prompt=PROMPT, input_image="two_people_welcome.png")
    bound = run.request_decode_bound(args, {"type": "autoregressive_text"}, flow)
    assert bound == ASKED + 294 + len(PROMPT.encode("utf-8"))
    # the text the template wraps around the image's placeholder sits in the prompt's bytes and the margin
    assert bound + MARGIN >= CONTEXT + ASKED


def test_a_tower_fed_no_grid_leaves_the_image_to_the_package():
    staged = {"all_pixel_values": np.zeros(1), "patch_attention_mask": np.zeros(1), "tgt_sizes": np.zeros(1)}
    assert run.request_image_positions(_flow(staged)) is None
    assert run.request_image_positions(SimpleNamespace(flow={}, vision_inputs=lambda c: None)) is None
    args = SimpleNamespace(max_tokens=ASKED, prompt=PROMPT, input_image="x.png")
    assert run.request_decode_bound(args, {"type": "autoregressive_text"}, None) is None


def test_the_plan_holds_the_vlm_run_the_package_bound_cut_to_640():
    flow = _flow({"hidden_states": (1176, 1176), "grid_thw": np.array(GRID)})
    args = SimpleNamespace(max_tokens=ASKED, prompt=PROMPT, input_image="two_people_welcome.png")
    bound = run.request_decode_bound(args, {"type": "autoregressive_text"}, flow)
    size = kv_cache_size(KV, TOKEN, PACKAGE_MAX, MARGIN, False, 32 * 2 ** 30, floor_max_tokens=bound)
    assert size["max_cache_len"] >= CONTEXT + ASKED, f"{size['max_cache_len']} positions for {CONTEXT} + {ASKED}"


def test_a_request_past_the_package_bound_is_not_cut_to_it():
    need = CONTEXT + ASKED                                                # 680 > 512 + 128
    size = kv_cache_size(KV, TOKEN, PACKAGE_MAX, MARGIN, False, 32 * 2 ** 30, floor_max_tokens=need - MARGIN)
    assert size["max_cache_len"] == need
    small = kv_cache_size(KV, TOKEN, PACKAGE_MAX, MARGIN, False, 32 * 2 ** 30, floor_max_tokens=32)
    assert small["max_cache_len"] == PACKAGE_MAX + MARGIN, "a smaller request keeps the package's bound"
    windowed = kv_cache_size(dict(KV, window=600), TOKEN, PACKAGE_MAX, MARGIN, False, 32 * 2 ** 30,
                             floor_max_tokens=need - MARGIN)
    assert windowed["max_cache_len"] == 600, "never beyond the window"
