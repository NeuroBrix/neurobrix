"""A diffusion prompt is cleaned exactly as its creator cleans it before tokenizing (contract 2.3 text_normalization).

The expected strings are the creators' own functions run on the same texts (rhymes-ai/Allegro f395a54b
`AllegroTI2VPipeline._text_preprocessing`, both `clean_caption` values; Wan-Video/Wan2.1 9737cba9
`wan/modules/tokenizers.py` `whitespace_clean(basic_clean(text))`), in the creator venv with ftfy 6.3.1 and
beautifulsoup4 4.15.0; the engine's port gave the same 30 strings with ftfy 6.0.3, 6.1.1, 6.2.3 and 6.3.1. The texts
cover mojibake, HTML and entities, urls, nicknames, ids, dashes and quotes, CJK ranges, whitespace kinds (U+001C, which
Wan's `regex` keeps and `re` would split) and the empty prompt.
"""
from pathlib import Path

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.text.normalization import TEXT_NORMALIZATIONS, normalize_prompt, text_normalization

CREATOR = {
    "nsfw, lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry": {
        "deepfloyd_clean_caption": "nsfw, lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, artifacts, signature, watermark, username, blurry",
        "strip_lower": "nsfw, lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry",
        "wan_whitespace_clean": "nsfw, lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry",
    },
    "a red apple rotating slowly on a wooden table": {
        "deepfloyd_clean_caption": "a red apple rotating slowly on a wooden table",
        "strip_lower": "a red apple rotating slowly on a wooden table",
        "wan_whitespace_clean": "a red apple rotating slowly on a wooden table",
    },
    "  A Cat \u201cnamed\u201d Tom\u2019s \u2013 friend\u2014here   ": {
        "deepfloyd_clean_caption": "a cat \"named\" tom's - friend-here",
        "strip_lower": "a cat \u201cnamed\u201d tom\u2019s \u2013 friend\u2014here",
        "wan_whitespace_clean": "A Cat \"named\" Tom's \u2013 friend\u2014here",
    },
    "Visit https://example.com/page?x=1 or www.test.org now!! @user123 #42 #123456 file.png": {
        "deepfloyd_clean_caption": "visit ?x=1 or now!!",
        "strip_lower": "visit https://example.com/page?x=1 or www.test.org now!! @user123 #42 #123456 file.png",
        "wan_whitespace_clean": "Visit https://example.com/page?x=1 or www.test.org now!! @user123 #42 #123456 file.png",
    },
    "<b>Bold</b> &amp; &quot;quoted&quot; text\\nnext line 192.168.0.1": {
        "deepfloyd_clean_caption": "bold \"quoted\" text next line",
        "strip_lower": "<b>bold</b> &amp; &quot;quoted&quot; text\\nnext line 192.168.0.1",
        "wan_whitespace_clean": "<b>Bold</b> & \"quoted\" text\\nnext line 192.168.0.1",
    },
    "caf\u00c3\u00a9 mojibake \u00e2\u20ac\u0153smart quotes\u00e2\u20ac\u009d": {
        "deepfloyd_clean_caption": "caf\u00e3 mojibake \"smart quotes\"",
        "strip_lower": "caf\u00e3\u00a9 mojibake \u00e2\u20ac\u0153smart quotes\u00e2\u20ac\u009d",
        "wan_whitespace_clean": "caf\u00e9 mojibake \"smart quotes\"",
    },
    "this-is-my-cute-cat_and_more ***SALE*** free shipping worldwide click on here page 12": {
        "deepfloyd_clean_caption": "this is my cute cat and more sale worldwide",
        "strip_lower": "this-is-my-cute-cat_and_more ***sale*** free shipping worldwide click on here page 12",
        "wan_whitespace_clean": "this-is-my-cute-cat_and_more ***SALE*** free shipping worldwide click on here page 12",
    },
    "tabs\tand\nnewlines\u3000ideographic\u00a0nbsp\u001cfs end": {
        "deepfloyd_clean_caption": "tabs and newlines ideographic nbspfs end",
        "strip_lower": "tabs\tand\nnewlines\u3000ideographic\u00a0nbsp\u001cfs end",
        "wan_whitespace_clean": "tabs and newlines ideographic nbspfs end",
    },
    "\u4f60\u597d \u3400\u3401 \u31c0 1920x1080 jc6640 abc123def 'quoted'": {
        "deepfloyd_clean_caption": "\u4f60\u597d 'quoted",
        "strip_lower": "\u4f60\u597d \u3400\u3401 \u31c0 1920x1080 jc6640 abc123def 'quoted'",
        "wan_whitespace_clean": "\u4f60\u597d \u3400\u3401 \u31c0 1920x1080 jc6640 abc123def 'quoted'",
    },
    "": {
        "deepfloyd_clean_caption": "",
        "strip_lower": "",
        "wan_whitespace_clean": "",
    },
}

CASES = [(text, policy, want) for text, by_policy in CREATOR.items() for policy, want in by_policy.items()]


@pytest.mark.parametrize("text,policy,want", CASES)
def test_the_prompt_is_the_creators_cleaned_text(text, policy, want):
    assert normalize_prompt(text, policy) == want


def test_none_is_the_prompt_as_given():
    text = "  Keep THIS as is  "
    assert normalize_prompt(text, "none") == text


def test_an_unknown_policy_is_refused_by_name():
    with pytest.raises(ContractRefusal, match="clean_everything"):
        normalize_prompt("x", "clean_everything")


def test_the_policy_is_read_from_the_contract_or_refused():
    where = "Allegro-TI2V modules/tokenizer/tokenizer_config.json"
    assert text_normalization({"text_normalization": "deepfloyd_clean_caption"}, where) == "deepfloyd_clean_caption"
    with pytest.raises(ContractRefusal, match="text_normalization"):
        text_normalization({}, where)
    with pytest.raises(ContractRefusal, match="text_normalization"):
        text_normalization({"text_normalization": "lower"}, where)
    assert set(TEXT_NORMALIZATIONS) == {"none", "strip_lower", "deepfloyd_clean_caption", "wan_whitespace_clean",
                                        "empty_masked"}


@pytest.mark.parametrize("policy,library", [("deepfloyd_clean_caption", "ftfy"), ("deepfloyd_clean_caption", "bs4"),
                                            ("wan_whitespace_clean", "ftfy")])
def test_a_missing_creator_library_is_a_refusal_never_an_uncleaned_prompt(monkeypatch, policy, library):
    import sys
    monkeypatch.setitem(sys.modules, library, None)
    with pytest.raises(ContractRefusal, match="declared engine dependency"):
        normalize_prompt("A <b>prompt</b>", policy)


ALLEGRO_TOKENIZER = Path("/mnt/ai_datasets/runs/dell_3695/ctr/Allegro-TI2V/modules/tokenizer/spiece.model")
ALLEGRO_NEGATIVE = list(CREATOR)[0]


@pytest.mark.skipif(not ALLEGRO_TOKENIZER.exists(), reason="the Allegro-TI2V container's T5 tokenizer is not on disk")
def test_allegro_ti2v_negative_prompt_is_the_creators_60_tokens():
    """Card #3646: the creator's encoder mask counted 60 tokens on this negative prompt, ours 64 before the cleaning
    (the filename rule drops "jpeg"). Counted with the engine's own T5 SentencePiece runner, EOS included."""
    from neurobrix.core.module.tokenizer.sp_tokenizer import SPTokenizer
    from tests.unit.tokenizer_facts import facts
    tok = SPTokenizer(ALLEGRO_TOKENIZER.read_bytes(), facts(
        tokenizer_class="SentencePiece", model_max_length=512, eos_token="</s>", eos_token_id=1, pad_token="<pad>",
        pad_token_id=0, unk_token="<unk>", unk_token_id=2, add_eos_token=True))
    def counted(text):        # the creator's count: its encoder attention mask, padded to 512 like ours
        return sum(tok.encode_with_mask(text)["attention_mask"])
    assert counted(normalize_prompt(ALLEGRO_NEGATIVE, "deepfloyd_clean_caption")) == 60
    assert counted(ALLEGRO_NEGATIVE) == 64
