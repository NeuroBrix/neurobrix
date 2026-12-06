"""The spatial promotion pass must not turn a CHANNEL literal into a spatial expression because the two numbers
coincide at the built size.

Sana_1600M_4Kpx_BF16 is built square: the VAE's latent is 128 x 128, and its upsampling blocks carry literal
channel counts that are multiples of 128. c76a4620 ("the misattributed symbol also hides inside the arithmetic")
made the pass rewrite aten.view::94's channel entry 1024 as mul(8, height): 8 x 128 = 1024 at the build, 8 x 96 =
768 at a 3072 x 4096 request. The compiled engine then died in the VAE's op-tiled residual chain, "The size of
tensor a (1536) must match the size of tensor b (2048) at non-singleton dimension 2" (aten.add::76) — measured on
Metal 2026-09-27 and bisected to that commit; the rack found the same cell red on main after the merge.

Checked on the real container, which is the only place the coincidence exists: skipped where it is not cached.
Red on c76a4620 (the channel entry of view::94 becomes an expression over a spatial symbol), green on its revert.
"""
import copy
import json

from tests.conftest import installed_container

MODEL = "Sana_1600M_4Kpx_BF16"


def test_the_vae_channel_counts_stay_literal():
    VAE = installed_container(MODEL) / "components" / "vae" / "graph.json"
    from neurobrix.core.runtime.graph.promotion import _spatial_promotion_pass
    dag = json.loads(VAE.read_text())
    ops = copy.deepcopy(dag["ops"])
    symbols = (dag.get("symbolic_context") or {}).get("symbols") or {}
    before = copy.deepcopy(ops["aten.view::94"]["attributes"]["args"][1])
    _spatial_promotion_pass(dag, dag["tensors"], ops, symbols, set(), set())
    after = ops["aten.view::94"]["attributes"]["args"][1]
    val_b = before.get("value", before) if isinstance(before, dict) else before
    val_a = after.get("value", after) if isinstance(after, dict) else after
    assert val_b[1] == 1024, f"the fixture moved: view::94 target was {val_b}"
    assert val_a[1] == 1024, (
        f"view::94's channel entry 1024 became {json.dumps(val_a[1])}: a channel count rewritten as a spatial "
        f"expression because 8 x 128 = 1024 at the square build; it is 768 at a 3072 x 4096 request")
