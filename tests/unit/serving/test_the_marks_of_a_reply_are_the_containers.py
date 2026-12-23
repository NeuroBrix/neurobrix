"""A model writes marks around its reasoning, and some around its answer: which ones is what its container says
(`core/runtime/reply_marks`), its chat template or `reply_markers`. The reply is read alike whole and letter by letter, by the
server's reader, the terminal and the conversation a model is told again."""
from types import SimpleNamespace

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.reply_marks import ReplyMarks, ReplyText, reply_marks
from neurobrix.serving.openai_api.turn import TurnReader, opens_in_reasoning, read_reply
from neurobrix.serving.tool_calls.parsers.braces import BracesToolCallParser
from tests.unit.tokenizer_facts import facts

THINK, CHANNEL = ("<think>", "</think>"), ("<|channel>thought\n", "<channel|>")
BOXED = {"reasoning": ["<think>", "</think>"], "answer": ["<answer>", "</answer>"]}
SPECIAL = ("<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", '<|"|>', "<turn|>")


class Letters:
    """A tokenizer of one token a letter, and one for each special mark."""

    def __init__(self, template="", **stated):
        self.facts = facts(chat_template=template, **stated)
        self.template = template

    def chat_template_text(self):
        return self.template

    def apply_chat_template(self, messages, tokenize=False, **kw):
        return "".join(m["content"] for m in messages)

    def ids(self, text):
        made = []
        while text:
            mark = next((m for m in SPECIAL if text.startswith(m)), None)
            made.append(1_200_000 + SPECIAL.index(mark) if mark else ord(text[0]))
            text = text[len(mark) if mark else 1:]
        return made

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) if i < 1_200_000 else "" if skip_special_tokens else SPECIAL[i - 1_200_000] for i in ids)


def _boxed():
    return Letters("{{ messages }}", reply_markers=BOXED)


@pytest.mark.parametrize("template,stated,marks", [
    ("{% if x %}<think>{% endif %}</think>", {}, ReplyMarks(THINK)),
    ("{{ '<|channel>thought\\n<channel|>' }}", {}, ReplyMarks(CHANNEL)),
    ("<think> alone", {}, None), ("no mark", {}, None),
    ("no mark", {"reply_markers": BOXED}, ReplyMarks(THINK, ("<answer>", "</answer>"))),
    ("no mark", {"reply_markers": {"reasoning": ["<r>", "</r>"], "answer": None}}, ReplyMarks(("<r>", "</r>")))])
def test_the_marks_are_what_the_container_says(template, stated, marks):
    assert reply_marks(Letters(template, **stated)) == marks


@pytest.mark.parametrize("stated", [None, {}, {"reasoning": ["<think>", "</think>"]}, {"answer": None}, {"reasoning": None, "answer": None},
                                    {"reasoning": ["<think>"], "answer": None}, {"reasoning": ["<think>", ""], "answer": None},
                                    {"reasoning": ["<think>", "</think>"], "answer": ["<a>", 3]}])
def test_marks_stated_by_halves_are_refused_by_name(stated):
    with pytest.raises(ContractRefusal, match="reply_markers"):
        reply_marks(Letters("x", reply_markers=stated))


REPLIES = [
    # tokenizer, what the model writes, whether the prompt opened the reasoning, (reasoning, content)
    (lambda: Letters("<think></think>"), "<think>so <b> it is</think>yes", False, ("so <b> it is", "yes")),
    (lambda: Letters("<think></think>"), "so</think>yes", True, ("so", "yes")),
    (lambda: Letters("<think></think>"), "so it", True, ("so it", "")),
    (lambda: Letters("<think></think>"), "yes", False, ("", "yes")),
    (lambda: Letters("<|channel>thought\n<channel|>"), "<|channel>thought\nso<channel|>yes<turn|>", False, ("so", "yes")),
    (lambda: Letters("<|channel>thought\n<channel|>"), "<|channel>thought\n<channel|>yes", False, ("", "yes")),
    (_boxed, "<think>so</think><answer>yes, <i>it</i> is</answer>", False, ("so", "yes, <i>it</i> is")),
    (_boxed, "so</think>\n<answer>yes</answer>", True, ("so", "yes")),
    (_boxed, "<think>so</think><answer>yes", False, ("so", "yes")),
    (_boxed, "<think>so</think>yes", False, ("so", "yes")),
    (_boxed, "<answer>yes</answer>", False, ("", "yes")),
]


@pytest.mark.parametrize("made,written,opens,said", REPLIES)
def test_a_reply_is_read_alike_whole_and_letter_by_letter(made, written, opens, said):
    tokenizer = made()
    marks, ids = reply_marks(tokenizer), tokenizer.ids(written)
    assert opens_in_reasoning("why?" + (marks.reasoning[0] if opens else ""), marks) is opens
    whole = read_reply(tokenizer, ids, marks, opens)
    assert (whole.reasoning, whole.content.strip()) == said
    reader = TurnReader(tokenizer, reasoning=marks.reasoning, answer=marks.answer, opens_in_reasoning=opens)
    sent = {"reasoning": "", "content": ""}
    for token in ids:
        for delta in reader.push(token):
            sent[delta.channel] += delta.text
        assert whole.reasoning.startswith(sent["reasoning"]) and whole.content.startswith(sent["content"]), "nothing sent is taken back"
    for delta in reader.finish():
        sent[delta.channel] += delta.text
    assert (sent["reasoning"], sent["content"]) == (whole.reasoning, whole.content)


def test_a_call_named_in_a_reasoning_is_not_a_call():
    call = '<|tool_call>call:f{city:<|"|>Paris<|"|>}<tool_call|>'
    tokenizer = Letters("<|channel>thought\n<channel|>")
    for written, calls, reasoning in ((f"<|channel>thought\nI may write {call}<channel|>{call}", 1, f"I may write {call}"),
                                      (f"<|channel>thought\nI may write {call}<channel|>no", 0, f"I may write {call}"), (call, 1, "")):
        reader = TurnReader(tokenizer, parser=BracesToolCallParser(), reasoning=CHANNEL)
        for token in tokenizer.ids(written):
            reader.push(token)
        reader.finish()
        assert len(reader.turn.calls) == calls and reader.turn.reasoning == reasoning
        assert reader.turn.content == ("no" if written.endswith("no") else "")


def test_the_text_shown_keeps_the_marks_and_leaves_out_an_empty_reasoning():
    tokenizer = Letters("<|channel>thought\n<channel|>")
    shown = lambda text: ReplyText(tokenizer).of(tokenizer.ids(text))   # noqa: E731
    assert shown("<|channel>thought\nso<channel|>yes<turn|>") == "<|channel>thought\nso<channel|>yes"
    assert shown("<|channel>thought\n<channel|>yes<turn|>") == "yes"
    assert ReplyText(Letters("no mark")).of(tokenizer.ids("yes<turn|>")) == "yes"


def test_an_ordinary_token_whose_letters_stand_in_a_mark_is_read_with_its_neighbours():
    """A tokenizer that writes two ordinary tokens as one word only when it reads them together; the runs before and after
    a mark leave the other special tokens out."""
    from neurobrix.core.runtime.reply_marks import MarkerDecoder

    class Joined(Letters):
        def decode(self, ids, skip_special_tokens=True):
            return super().decode(ids, skip_special_tokens).replace("th", "TH")
    tokenizer = Joined()
    ids = tokenizer.ids("<turn|>th<turn|><|channel>th<turn|><channel|>")
    assert MarkerDecoder(tokenizer, CHANNEL).decode(ids) == "TH<|channel>TH<channel|>"
    assert MarkerDecoder(tokenizer, CHANNEL).decode(ids[:-1]) == "TH<|channel>TH"


@pytest.mark.parametrize("written,said", [("<answer>\n yes</answer>", "yes"), ("<answer>yes</answer>\n more", "yesmore"),
                                          ("<answer>yes</answer> </answer>", "yes</answer>")])
def test_the_blank_beside_a_mark_of_the_answer_is_no_part_of_it(written, said):
    tokenizer = _boxed()
    marks = reply_marks(tokenizer)
    assert read_reply(tokenizer, tokenizer.ids(written), marks, False).content == said


def test_a_reader_that_was_not_told_to_hold_gives_an_unparsed_block_at_once():
    tokenizer = Letters("<|channel>thought\n<channel|>")
    reader = TurnReader(tokenizer, parser=BracesToolCallParser())
    sent = [d for token in tokenizer.ids("<|tool_call>no call<tool_call|>") for d in reader.push(token)] + reader.finish()
    assert "".join(d.text for d in sent if d.channel == "content") == "<|tool_call>no call<tool_call|>" and reader.release_held() == []


@pytest.mark.parametrize("prompt,opens", [("why?<|channel>thought", True), ("why?<|channel>thought\n", True), ("why?", False)])
def test_a_prompt_that_ends_on_the_opening_mark_opens_the_reasoning_whatever_blank_follows(prompt, opens):
    assert opens_in_reasoning(prompt, ReplyMarks(CHANNEL)) is opens
    assert not opens_in_reasoning(prompt, None)
