"""Shipped Volta ew_tile_proof.json must be present, valid JSON, and include the served element-wise variants."""
import hashlib
import json
import re
from pathlib import Path

PROOF_PATH = Path(__file__).resolve().parents[3] / "src" / "neurobrix" / "config" / "autotune" / "nvidia" / "volta" / "ew_tile_proof.json"
_KERNEL_NAME_RE = re.compile(r"^[a-z0-9_]+(\.[a-z0-9_]+)?$")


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
    legacy_keys = []
    malformed_keys = []
    for blk in stamps.values():
        vs = blk.get("variants") or {}
        total_variants += len(vs)
        for vid in vs:
            parsed = json.loads(vid)
            kernel_name = parsed[0] if isinstance(parsed, list) and parsed else ""
            if kernel_name.startswith("nbxtensor.ops."):
                legacy_keys.append(kernel_name)
            elif not _KERNEL_NAME_RE.match(kernel_name):
                malformed_keys.append(kernel_name)
            if _short_id(vid) == "76da2253bf3c471d":
                has_sub_strided_3a = True
    assert not legacy_keys, (
        f"ew_tile_proof.json contains {len(legacy_keys)} legacy nbxtensor.ops.* keys "
        f"(first: {legacy_keys[0]})"
    )
    assert not malformed_keys, (
        f"ew_tile_proof.json contains {len(malformed_keys)} malformed kernel names "
        f"(first: {malformed_keys[0]})"
    )
    assert total_variants >= 676, f"Expected full Volta catalogue proof (>=676), got {total_variants}"
    assert has_sub_strided_3a, "Missing binary_strided.sub_strided_nd variant 76da2253bf3c471d"
