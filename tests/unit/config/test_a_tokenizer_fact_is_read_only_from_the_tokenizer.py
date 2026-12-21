"""A BOS, EOS, pad or unk id is read from the tokenizer's contract facts, never from runtime defaults (red line 23).

The container contract places `bos_token_id`, `eos_token_id`, `pad_token_id`, `pad_token` and `unk_token_id` in
`modules/<tok>/tokenizer_config.json` alone (section 2.3) and deletes them, with `special_token_ids`, from
`runtime/defaults.json` (section 2.8). The engine reads them once, through `TokenizerFacts`, and every flow asks its
tokenizer (`contract.facts_of`). This scan of both engine branches fails on any `.get("<key>")`, `["<key>"]` or
`getattr(x, "<key>", default)` whose receiver is the container's defaults or a parsed tokenizer_config.json: a second
source, a chain of sources or a substituted default would read there.

A site that must stay is listed in ALLOWED with its reason, and the scan proves each listed site still exists, so
the list never outlives what it excuses.
"""
import ast
from pathlib import Path

KEYS = {"bos_token_id", "eos_token_id", "pad_token_id", "pad_token", "unk_token_id", "special_token_ids",
        "decoder_start_token_id", "image_token", "boi_token", "eoi_token"}
ROOT = Path(__file__).resolve().parents[3] / "src" / "neurobrix"

# (file relative to src/neurobrix, key) -> why it is not a tokenizer fact read from the wrong member
ALLOWED = {
    ("pytorch/core/flow/tts_llm.py", "eos_token_id"):
        "chatterbox T3 speech-vocabulary stop (6562, T3Config.stop_speech_token): not its text tokenizer's EOS "
        "([STOP] = 0); waits for its own closed key cited to the creator T3 config (the next contract amendment, "
        "QA row on #3701), then this entry goes",
    ("pytorch/core/flow/tts_llm.py", "bos_token_id"):
        "chatterbox T3 speech-vocabulary start (6561, T3Config.start_speech_token): not its text tokenizer's BOS "
        "([START] = 255); waits for its own closed key cited to the creator T3 config (the next contract "
        "amendment), then this entry goes",
    ("triton/flow/tts_llm.py", "eos_token_id"): "the Triton twin of the compiled tts_llm speech stop above",
    ("triton/flow/tts_llm.py", "bos_token_id"): "the Triton twin of the compiled tts_llm speech start above",
    ("pytorch/core/flow/encoder_decoder.py", "decoder_start_token_id"):
        "falls back on the EOS id when the defaults lack it (a fallback under red line 23); waits for its own key "
        "from the creator generation_config (the next contract amendment), then read by read_fact and this entry goes",
    ("triton/flow/encoder_decoder.py", "decoder_start_token_id"): "the Triton twin of the compiled read above",
    ("core/flow/shared_steps.py", "image_token"):
        "re-read from tokenizer_config.json with an empty fallback; waits for its line in 2.3 or its derivation from "
        "added_tokens_decoder (the next contract amendment), then read from the tokenizer facts and this entry goes",
    ("core/flow/shared_steps.py", "boi_token"): "same as image_token above (the image-start text of the VLM prompt)",
    ("core/flow/shared_steps.py", "eoi_token"): "same as image_token above (the image-end text of the VLM prompt)",
}


def _src(text, node):
    """The node's source as Python spells it (`ast.unparse`: linear in the node, where a segment lookup re-splits the
    whole file at every call)."""
    return ast.unparse(node)


def _tokenizer_config_names(tree, text):
    """Names bound to a tokenizer_config.json path, or to the json parse of one."""
    names = set()
    if "tokenizer_config" not in text:
        return names
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            value = _src(text, node.value)
            parses_a_bound_path = "json.load" in value and any(
                isinstance(n, ast.Name) and n.id in names for n in ast.walk(node.value))
            hit = "tokenizer_config" in value or parses_a_bound_path
            if not hit:
                continue
            for target in node.targets:
                for n in ast.walk(target):
                    if isinstance(n, ast.Name) and n.id not in names:
                        names.add(n.id)
                        changed = True
    return names


def _is_model_member(receiver, text, tc_names):
    source = _src(text, receiver)
    if "defaults" in source or "tokenizer_config" in source:
        return True
    return isinstance(receiver, ast.Name) and receiver.id in tc_names


def _reads(path):
    """(key, line, source) of every read of a tokenizer key from the defaults or a parsed tokenizer_config."""
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    tc_names = _tokenizer_config_names(tree, text)
    for node in ast.walk(tree):
        key = receiver = None
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("get", "pop", "setdefault") and node.args
                and isinstance(node.args[0], ast.Constant) and node.args[0].value in KEYS):
            key, receiver = node.args[0].value, node.func.value
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
              and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and node.args[1].value in KEYS):
            key, receiver = node.args[1].value, node.args[0]
        elif (isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant)
              and node.slice.value in KEYS):
            key, receiver = node.slice.value, node.value
        if key is not None and _is_model_member(receiver, text, tc_names):
            yield key, node.lineno, _src(text, node)


def _all_reads():
    out = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        out.extend((rel, key, line, source) for key, line, source in _reads(path))
    return out


def test_no_flow_reads_a_tokenizer_fact_from_the_defaults_or_a_reparsed_tokenizer_config():
    offenders = [f"{rel}:{line} {key} <- {source}" for rel, key, line, source in _all_reads()
                 if (rel, key) not in ALLOWED]
    assert not offenders, (
        "a tokenizer fact read outside the tokenizer's contract facts (red line 23; ask `facts_of(tokenizer, ...)`):\n"
        + "\n".join(offenders))


def test_every_allowed_site_still_exists():
    present = {(rel, key) for rel, key, _line, _source in _all_reads()}
    gone = sorted(set(ALLOWED) - present)
    assert not gone, f"ALLOWED lists sites that no longer exist; remove them: {gone}"


def test_the_scan_sees_the_shapes_it_forbids(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import json\n"
        "def f(defaults, ctx, tok):\n"
        "    a = defaults.get('eos_token_id')\n"
        "    b = ctx.pkg.defaults['pad_token_id']\n"
        "    path = ctx.root / 'tokenizer_config.json'\n"
        "    tc = json.loads(path.read_text())\n"
        "    c = tc.get('pad_token')\n"
        "    d = getattr(defaults, 'bos_token_id', None)\n"
        "    e = (defaults.get('special_token_ids') or {}).get('eos')\n"
        "    f = tok.facts.eos_token_id\n"
        "    g = config['eos_token_id']\n",
        encoding="utf-8")
    found = sorted((key, line) for key, line, _source in _reads(probe))
    assert found == [("bos_token_id", 8), ("eos_token_id", 3), ("pad_token", 7), ("pad_token_id", 4),
                     ("special_token_ids", 9)]
