"""The braces tool-call dialect: read back as its creator reads it (transformers `_gemma4_json_to_json`), whole and cut at
every character, and written by a forced call's grammar as its parser reads it. The blocks are what Gemma 4's own chat
template writes for the calls beside them."""
import json

import pytest

from neurobrix.serving.openai_api.turn import TurnReader
from neurobrix.serving.tool_calls.envelope import envelope
from neurobrix.serving.tool_calls.parsers import BracesToolCallParser, select_parser
from tests.unit.grammar_engine import load

Q = '<|"|>'
WRITTEN = [
    ('<|tool_call>call:get_weather{city:<|"|>Paris<|"|>,days:2}<tool_call|>', "get_weather", {"city": "Paris", "days": 2}),
    ('<|tool_call>call:now{}<tool_call|>', "now", {}),
    ('<|tool_call>call:book{at:null,for:{names:[<|"|>A, {b}<|"|>,<|"|>c:d<|"|>],vip:true},price:-1.5}<tool_call|>', "book",
     {"at": None, "for": {"names": ["A, {b}", "c:d"], "vip": True}, "price": -1.5}),
    ('<|tool_call>call:note{text:<|"|>a "quoted" } line\n<|tool_call>é<|"|>}<tool_call|>', "note", {"text": 'a "quoted" } line\n<|tool_call>é'}),
    ('<|tool_call>call:mcp.read-file{my-key:[[1,2],[]],o:{}}<tool_call|>', "mcp.read-file", {"my-key": [[1, 2], []], "o": {}}),
    ('<|tool_call>call:j{"a": "x", b: [1, "y"]}<tool_call|>', "j", {"a": "x", "b": [1, "y"]}),
]
BROKEN = ['call:f{a:}', 'call:f{a:1,}', 'call:f{a:1 b:2}', 'call:f{a:<|"|>x}', 'call:f{a:1', 'call:f{a:1}}', 'call:f', 'f{a:1}', 'call:{a:1}', 'call:f{:1}',
          'call:f{a:x}', 'call:f{a:[1}', 'call:f{1}', "call:f{a:" + "[" * 100000]


class _Letters:
    """A tokenizer of one id a character, the marks one special id each."""
    marks = ["<|tool_call>", "<tool_call|>", Q, "<|channel>", "<channel|>", "<|tool_response>"]

    def encode(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            mark = next((m for m in self.marks if text.startswith(m, i)), None)
            ids.append(0x110000 + self.marks.index(mark) if mark else ord(text[i]))
            i += len(mark or text[i])
        return ids

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) if i < 0x110000 else "" if skip_special_tokens else self.marks[i - 0x110000] for i in ids)


def _read(ids, **kw):
    reader = TurnReader(_Letters(), parser=BracesToolCallParser(), **kw)
    deltas = [d for i in ids for d in reader.push(i)] + reader.finish()
    return reader.turn, deltas


@pytest.mark.parametrize("block,name,arguments", WRITTEN)
def test_a_call_is_read_as_the_template_writes_it(block, name, arguments):
    read = BracesToolCallParser().parse(f"I look.{block}")
    assert [(c.name, c.arguments) for c in read.calls] == [(name, arguments)] and read.prose == "I look." and not read.malformed


@pytest.mark.parametrize("block,name,arguments", WRITTEN)
def test_a_call_read_as_it_is_made_is_the_same(block, name, arguments):
    said = f"I look.{block}<|tool_call>call:now{{}}<tool_call|>"
    turn, deltas = _read(_Letters().encode(said))
    assert [(c.name, c.arguments) for c in turn.calls] == [(name, arguments), ("now", {})] and not turn.malformed
    assert "".join(d.text for d in deltas if d.channel == "content") == turn.content == "I look."


@pytest.mark.parametrize("body", BROKEN)
def test_a_block_that_does_not_read_stays_a_text(body):
    read = BracesToolCallParser().parse(f"<|tool_call>{body}<tool_call|>")
    assert not read.calls and len(read.malformed) == 1


def test_an_answer_cut_at_any_letter_gives_no_half_call():
    block = WRITTEN[2][0]
    ids = _Letters().encode("Well." + block)
    for cut in range(len(ids)):
        turn, _ = _read(ids[:cut])
        assert not turn.calls and ("Well." + block).startswith(turn.content) and turn.content.startswith("Well."[:cut])


def test_a_mark_in_a_string_is_read_as_the_creator_reads_it():
    """The block ends at the first closing mark and a string at the next quote, wherever they stand."""
    read = BracesToolCallParser().parse(f"<|tool_call>call:f{{a:{Q}x<tool_call|>y{Q}}}<tool_call|>")
    assert not read.calls and read.malformed
    read = BracesToolCallParser().parse(f"<|tool_call>call:f{{a:{Q}x{Q}y{Q}}}<tool_call|>")
    assert not read.calls and read.malformed


def test_the_template_s_marks_choose_the_dialect():
    assert isinstance(select_parser("{{- '<|tool_call>call:' + name }}{{- '}<tool_call|>' -}}"), BracesToolCallParser)
    assert not isinstance(select_parser("respond with <|tool_call|> followed by a JSON list"), BracesToolCallParser)


# -- a forced call ---------------------------------------------------------------------------------------------------

EOS = 1010
MARKS = {"<|tool_call>": 1000, "<tool_call|>": 1001, Q: 1002}


def _tool(name, required=None, **properties):
    return {"type": "function", "function": {"name": name, "parameters": {
        "type": "object", "properties": properties, "required": list(properties) if required is None else required}}}


TEXT, COUNT = {"type": "string", "description": "a text"}, {"type": "integer"}
TOOLS = [_tool("get", city=TEXT, days=COUNT), _tool("get_all", tz=TEXT),
         _tool("deep", unit={"type": "string", "enum": ["c", "f"]}, Of={"type": "object", "properties": {"names": {"type": "array", "items": TEXT}}, "required": ["names"]}, runs={"type": "array", "items": {"type": "array", "items": COUNT}},
               code={"enum": ["ab", 2]}), _tool("now", []), _tool("free", x=TEXT, y={"anyOf": [COUNT, TEXT]}, required=["y"])]


@pytest.mark.parametrize("single", [True, False], ids=["marks of one id", "marks spelled"])
@pytest.mark.parametrize("call,arguments", [
    ('call:get{city:<|"|>Par{is}, é<|"|>,days:2}', {"city": "Par{is}, é", "days": 2}), ('call:get_all{tz:<|"|><|"|>}', {"tz": ""}),
    ('call:deep{code:"ab",Of:{names:[]},runs:[],unit:<|"|>f<|"|>}', {"code": "ab", "Of": {"names": []}, "runs": [], "unit": "f"}),
    ('call:deep{code:"ab",Of:{names:[<|"|>x<|"|>,<|"|>y<|"|>]},runs:[[1],[2,3]],unit:<|"|>c<|"|>}', {"code": "ab", "Of": {"names": ["x", "y"]}, "runs": [[1], [2, 3]], "unit": "c"}),
    ("call:now{}", {}), ('call:free{"y": 3}', {"y": 3}), ('call:free{y:3}', {"y": 3})])
def test_a_forced_call_is_written_as_its_parser_reads_it(call, arguments, single):
    marks = MARKS if single else {}
    desc = envelope(BracesToolCallParser(), TOOLS, lambda text: [marks[text]] if text in marks else list(text.encode()))
    if single and "[<|" in call:           # a list whose items open with a token is asked in JSON, which reads alike
        call = call.replace('[<|"|>x<|"|>,<|"|>y<|"|>]', '["x", "y"]')
    block = f"<|tool_call>{call}<tool_call|>"
    held, = BracesToolCallParser().parse(block).calls
    assert held.arguments == arguments
    if call != 'call:free{"y": 3}':
        assert _walk(desc, block, marks) and _walk(desc, block * 2, marks)
        assert not _walk(desc, "Sure " + block, marks)
        one = envelope(BracesToolCallParser(), TOOLS, lambda text: [marks[text]] if text in marks else list(text.encode()), parallel=False)
        assert _walk(one, block, marks) and not _walk(one, block * 2, marks)


@pytest.mark.parametrize("call", ['call:get{city:<|"|>Paris<|"|>}', 'call:get{days:2,city:<|"|>Paris<|"|>}', 'call:get{city:<|"|>Paris<|"|>,days:two}',
                                  'call:deep{code:"ac",Of:{names:[]},runs:[],unit:<|"|>f<|"|>}', 'call:deep{code:"ab",Of:{names:[]},runs:[],unit:<|"|>k<|"|>}', "call:got{}"])
def test_a_forced_call_never_breaks_its_schema(call):
    desc = envelope(BracesToolCallParser(), TOOLS, lambda text: [MARKS[text]] if text in MARKS else list(text.encode()))
    assert not _walk(desc, f"<|tool_call>{call}<tool_call|>", MARKS)


def _walk(desc, text, marks):
    nbxgrammar = load()
    vocab = nbxgrammar.Vocab([bytes([b]) for b in range(256)] + [None] * (EOS - 255), [EOS])
    matcher, i = nbxgrammar.Matcher(nbxgrammar.Grammar.description(json.dumps(desc))), 0
    allowed = lambda t: bool((matcher.mask(vocab).view("uint32")[t >> 5] >> (t & 31)) & 1)   # noqa: E731
    while i < len(text):
        mark = next((m for m in marks if text.startswith(m, i)), None)
        ids, i = ([marks[mark]], i + len(mark)) if mark else (list(text[i].encode()), i + 1)
        for t in ids:
            if not allowed(t):
                return False
            matcher.advance(vocab, t)
    return allowed(EOS)


def test_a_template_that_holds_one_mark_of_two_declares_no_dialect():
    assert not isinstance(select_parser("{{- '<|tool_call>' }}"), BracesToolCallParser)
    assert not isinstance(select_parser("{{- '<tool_call|>' }}"), BracesToolCallParser)


def test_a_blank_after_the_arguments_is_no_fault():
    read = BracesToolCallParser().parse("<|tool_call>call:f{a:1} \n<tool_call|>")
    assert [(c.name, c.arguments) for c in read.calls] == [("f", {"a": 1})] and not read.malformed


@pytest.mark.parametrize("schema", [{"type": "object", "items": TEXT}, {"type": "array", "items": [TEXT, COUNT]}, {"type": "array", "items": True}])
def test_a_schema_whose_items_say_no_one_kind_is_written_as_its_json(schema):
    from neurobrix.serving.tool_calls.envelope import _braces_value
    assert _braces_value(schema, Q, _Letters().encode) == [{"schema": schema}]


def test_what_is_left_of_a_text_is_read_without_the_blanks_around_it():
    read = BracesToolCallParser().parse("  Well. <|tool_call>call:f{a:1}<tool_call|>\n")
    assert read.prose == "Well." and len(read.calls) == 1
    read = BracesToolCallParser().parse(" Well. <|tool_call>call:f{a:1 <tool_call <tool_call|>x <|tool_call>call \n")
    assert (read.prose, read.calls, read.malformed) == ("Well. x", [], ["<|tool_call>call:f{a:1 <tool_call <tool_call|>", "<|tool_call>call"])
    read = BracesToolCallParser().parse("Well. <tool_call|> and <|tool_call>call \n")
    assert (read.prose, read.malformed) == ("Well.", ["<tool_call|> and <|tool_call>call"])
