"""Shipped Volta ew_tile_proof.json must be present, valid JSON, and include the served element-wise variants."""
import hashlib
import json
from pathlib import Path

PROOF_PATH = Path(__file__).resolve().parents[3] / "src" / "neurobrix" / "config" / "autotune" / "nvidia" / "volta" / "ew_tile_proof.json"


def _short_id(vid: str) -> str:
    raw = json.dumps({"v": vid}, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def test_volta_shipped_ew_tile_proof_contains_catalogue_variants():
    assert PROOF_PATH.is_file(), f"Missing shipped Volta proof table: {PROOF_PATH}"
    doc = json.loads(PROOF_PATH.read_text(encoding="utf-8"))
    stamps = doc.get("stamps") or {}
    assert stamps, "ew_tile_proof.json has no stamp blocks"
    total_variants = 0
    has_sub_strided_3a = False
    for blk in stamps.values():
        vs = blk.get("variants") or {}
        total_variants += len(vs)
        for vid in vs:
            if _short_id(vid) == "76da2253bf3c471d":
                has_sub_strided_3a = True
    assert total_variants >= 600, f"Expected full Volta catalogue proof (>=600), got {total_variants}"
    assert has_sub_strided_3a, "Missing binary_strided.sub_strided_nd variant 76da2253bf3c471d"
