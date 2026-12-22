"""The preprocessing member of a vision language container (contract 2.5), for tests that walk its flow."""
import json


def front_end(root, kind="native_patch_grid", **settings) -> None:
    """Write `modules/processor/preprocessor_config.json` under `root`: images of `kind`, with `settings`."""
    member = root / "modules" / "processor" / "preprocessor_config.json"
    member.parent.mkdir(parents=True, exist_ok=True)
    member.write_text(json.dumps({"type": kind, **settings}))
