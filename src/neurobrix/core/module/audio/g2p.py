"""NeuroBrix-internal g2p (grapheme -> phonemes) of a phonemizer model - stdlib only, no vendor.

ZO-3 "Zero Outsider": the phoneme front-end imports no vendor g2p at inference. It reads the pronunciation lexicon
embedded in the .nbx (`modules/g2p/<lang>_lexicon.txt.gz`, `word<TAB>phonemes`) and runs a small deterministic reader
here, exactly as the tokenizer doctrine has it: vendor data captured at build time, a self-contained reader at run time.
The embedded data keeps the license of the vendor tool that wrote it (the .nbx is a transport container, no
relicensing), exactly like the embedded tokenizer vocabulary.

The context data a container ships next to a lexicon
----------------------------------------------------
`modules/g2p/index.json` ({"format": "nbx-g2p-lexicons", "version": "1", "lexicons", "contexts", "alphabets"}, each
keyed by language) names, for a lexicon, its context file (`nbx-g2p-context`) and the phoneme alphabet both are
written in. The reader applies the context data around the lexicon value, the text read from the right:

  1. the word's value: the lexicon (whole word, then its hyphen parts glued), then a regular inflection of a known
     stem (`stems`: how the stem is found from the written word, a rule's optional `last` naming the sounds the
     stem's value must end in; `suffixes`: the ordered rules writing -s, -ed, -ing after the stem's last sounds);
  2. `next_sound`: the form a word takes by the first sound of the NEXT word (`sound_classes`: vowel, consonant, or
     boundary = boundary punctuation or the end of the text); a form it does not list is the value of step 1;
  3. `case_stress`: a word written Capitalized or in ALL CAPS whose value holds no stress mark gets the declared mark
     before its first vowel; in ALL CAPS a lone secondary mark becomes the primary one; `except` words keep their form;
  4. `from_fallback_alphabet`: a word no step above reads goes to the letter-to-sound fallback below, whose output is
     converted into the lexicon's alphabet by this ordered table.
  `tagged` (forms a vendor picks with a part-of-speech tagger) is informative: with no tagger the lexicon value holds.

A lexicon the index gives no context file is read with `_WITHOUT_CONTEXT`: no next-sound form, no case stress, no
conversion, and the inflection rules this reader has always applied, written in the context file's own shape and read
by the same code. A context file in an alphabet other than the one the index declares for its lexicon (or in none) is
refused by name: a rule table written for another alphabet would rewrite the phonemes into symbols the model never saw.

Imports: json, gzip, re, unicodedata, pathlib - all stdlib. NO torch, NO numpy, NO vendor g2p. R33-safe (importable
from the triton path) and used by the compiled path too (single source of truth, both modes).
"""
import gzip
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

# ---------------------------------------------------------------------------
# Deterministic letter-to-sound fallback for OOV words (English).
# Intentionally small: a deterministic, espeak-style IPA guess. Digraphs are
# matched before single letters. A container's `from_fallback_alphabet` converts
# the guess into its lexicon's alphabet; a symbol the model's vocabulary lacks is
# dropped by the caller's char->id loop.
# ---------------------------------------------------------------------------
_LTS_DIGRAPHS = [
    ("sch", "sk"),
    ("tch", "ʧ"),
    ("dge", "ʤ"),
    ("igh", "aɪ"),
    ("ough", "ʌf"),
    ("augh", "ɔː"),
    ("sh", "ʃ"),
    ("ch", "ʧ"),
    ("th", "θ"),
    ("ph", "f"),
    ("wh", "w"),
    ("ck", "k"),
    ("ng", "ŋ"),
    ("qu", "kw"),
    ("oo", "uː"),
    ("ee", "iː"),
    ("ea", "iː"),
    ("ou", "aʊ"),
    ("ow", "aʊ"),
    ("ai", "eɪ"),
    ("ay", "eɪ"),
    ("oa", "oʊ"),
    ("oy", "ɔɪ"),
    ("oi", "ɔɪ"),
    ("ar", "ɑːɹ"),
    ("or", "ɔːɹ"),
    ("er", "ɚ"),
    ("ir", "ɜː"),
    ("ur", "ɜː"),
]
_LTS_SINGLE = {
    "a": "æ", "b": "b", "c": "k", "d": "d", "e": "ɛ", "f": "f", "g": "ɡ",
    "h": "h", "i": "ɪ", "j": "ʤ", "k": "k", "l": "l", "m": "m", "n": "n",
    "o": "ɑː", "p": "p", "q": "k", "r": "ɹ", "s": "s", "t": "t", "u": "ʌ",
    "v": "v", "w": "w", "x": "ks", "y": "j", "z": "z",
}

# token split: a run of letters/apostrophes/hyphens is a "word"; everything else
# (punctuation, whitespace) is captured so we can reproduce espeak's join. The
# apostrophe set covers ASCII ' and the unicode right single quote U+2019. A letter
# is any Unicode letter (`[^\W\d_]`), so a word written with accents ("été") is one
# word looked up whole, never split into fragments around its accented letters; on
# ASCII text the split is the one the a-z classes gave.
_APOS = "'’"
_LETTER = r"[^\W\d_]"
_TOKEN_RE = re.compile(r"((?:%s|[%s])(?:%s|[%s\-])*)|(\s+)|(\S)" % (_LETTER, _APOS, _LETTER, _APOS))


def _normalize_word(w: str) -> str:
    """NFC + lowercase + ASCII-apostrophe so contractions/possessives match the
    lexicon keys (which were stored from NFC espeak input)."""
    w = unicodedata.normalize("NFC", w)
    w = w.replace("’", "'")
    return w.lower()


# ---------------------------------------------------------------------------
# The context data a lexicon is read with (module docstring).
# ---------------------------------------------------------------------------
_INDEX = Path("modules") / "g2p" / "index.json"
_INDEX_FORMAT, _CONTEXT_FORMAT, _VERSION = "nbx-g2p-lexicons", "nbx-g2p-context", "1"
#: what a context file must hold; `case_stress`, `from_fallback_alphabet` and `tagged` are optional
_CONTEXT_KEYS = ("alphabet", "sound_classes", "next_sound", "stems", "suffixes")
#: the inflections a context file may rule, in the order a word is tried against them
_KINDS = ("s", "ed", "ing")
#: a sound's class, checked in this order (a symbol listed as a boundary and a vowel is a boundary)
_CLASSES = (("boundary", "boundary"), ("vowels", "vowel"), ("consonants", "consonant"))

#: the context data of a lexicon its container ships none for: no next-sound form, no case stress, no conversion of
#: the fallback, and the inflections this reader has always written after a stem's last sound (-s / -es / 's, -ed,
#: -ing), in the context file's own shape and order: a possessive is read as the plural of its word, and a stem left by
#: dropping -es is taken only when it ends in a hissing sound (else the word is tried as stem + s)
_SIBILANTS = "szʃʒʧʤ"
_WITHOUT_CONTEXT: Dict[str, Any] = {
    "alphabet": None,
    "sound_classes": {"vowels": "", "consonants": "", "boundary": ""},
    "next_sound": {},
    "stems": {"s": [{"min_len": 5, "ends": "e's", "strip": 3, "last": _SIBILANTS},
                    {"min_len": 4, "ends": "'s", "strip": 2},
                    {"min_len": 4, "ends": "es", "strip": 2, "last": _SIBILANTS},
                    {"min_len": 3, "ends": "s", "strip": 1}],
              "ed": [{"min_len": 4, "ends": "ed", "strip": 2}, {"min_len": 4, "ends": "ed", "strip": 1}],
              "ing": [{"min_len": 5, "ends": "ing", "strip": 3},
                      {"min_len": 5, "ends": "ing", "strip": 3, "add": "e"}]},
    "suffixes": {"s": [{"last": _SIBILANTS, "append": "ᵻz"}, {"last": "ptkfθ", "append": "s"}, {"append": "z"}],
                 "ed": [{"last": "td", "append": "ᵻd"}, {"last": "pkfθsʃʧ", "append": "t"}, {"append": "d"}],
                 "ing": [{"append": "ɪŋ"}]},
}


class Context:
    """The context data one lexicon is read with, as its file (or `_WITHOUT_CONTEXT`) states it."""

    def __init__(self, data: Mapping[str, Any]):
        self._data = data

    def following(self, phonemes: str, current: str) -> str:
        """The context `phonemes` give the word before them: the class of their first classified sound, else
        `current` (a token with no classified sound passes the context of the text after it through)."""
        classes = self._data["sound_classes"]
        for c in phonemes:
            for key, name in _CLASSES:
                if c in classes[key]:
                    return name
        return current

    def form(self, key: str, following: str, phonemes: str) -> str:
        """The next-sound form of the word `key` before a `following` sound, or `phonemes` where it lists none."""
        forms = self._data["next_sound"].get(key)
        return forms[following] if forms and following in forms else phonemes

    def stressed(self, word: str, key: str, phonemes: str) -> str:
        """`phonemes` with the case stress the written `word` takes (module docstring, step 3)."""
        cs = self._data.get("case_stress")
        if not cs or word == word.lower() or key in cs["except"]:
            return phonemes
        caps = word == word.upper()
        if caps and cs["primary"] not in phonemes and cs["secondary"] in phonemes:
            return phonemes.replace(cs["secondary"], cs["primary"])
        if cs["primary"] in phonemes or cs["secondary"] in phonemes:
            return phonemes
        vowels = self._data["sound_classes"]["vowels"]
        i = next((j for j, c in enumerate(phonemes) if c in vowels), None)
        return phonemes if i is None else phonemes[:i] + cs["all_caps" if caps else "capitalized"] + phonemes[i:]

    def inflected(self, key: str, lexicon: Mapping[str, str]) -> Optional[str]:
        """The phonemes of `key` read as a regular inflection of a stem the lexicon holds: the first stem rule (in
        the order -s, -ed, -ing) that finds a known stem decides, its suffix rules write the ending. None when no
        stem rule finds one, or the suffix rules refuse that stem."""
        for kind in _KINDS:
            stem = self._stem(key, kind, lexicon)
            if stem is not None:
                return _suffixed(lexicon[stem], self._data["suffixes"][kind])
        return None

    def _stem(self, key: str, kind: str, lexicon: Mapping[str, str]) -> Optional[str]:
        for rule in self._data["stems"].get(kind, ()):
            if len(key) < rule["min_len"]:
                continue
            if "regex" in rule:
                if not re.search(rule["regex"], key):
                    continue
            elif not key.endswith(rule["ends"]) or ("not_ends" in rule and key.endswith(rule["not_ends"])):
                continue
            stem = key[:len(key) - rule["strip"]] + rule.get("add", "")
            if stem in lexicon and ("last" not in rule or lexicon[stem][-1:] in rule["last"]):
                return stem
        return None

    def from_fallback(self, phonemes: str) -> str:
        """The letter-to-sound output `phonemes` in the lexicon's alphabet: the ordered `replace` pairs, the
        `syllabic` substitution, then the ordered `then` pairs. The table is written for a transcription that ties
        the symbols of one sound with `tie`; the fallback writes no tie, so each source is matched without it."""
        table = self._data.get("from_fallback_alphabet")
        if not table:
            return phonemes
        tie = table.get("tie") or ""
        for source, target in table.get("replace") or ():
            phonemes = _replaced(phonemes, source, target, tie)
        syllabic = table.get("syllabic")
        if syllabic:
            phonemes = re.sub(syllabic["regex"], syllabic["replace"], phonemes)
        for source, target in table.get("then") or ():
            phonemes = _replaced(phonemes, source, target, tie)
        return phonemes


def _replaced(phonemes: str, source: str, target: str, tie: str) -> str:
    source = source.replace(tie, "") if tie else source
    return phonemes.replace(source, target) if source else phonemes


def _suffixed(stem: str, rules: List[Mapping[str, Any]]) -> Optional[str]:
    """`stem` with the first suffix rule its last sounds match (`last`, `before_last`); a matching `refuse` rule, or
    no matching rule, reads nothing."""
    for rule in rules:
        if "last" in rule and stem[-1:] not in rule["last"]:
            continue
        if "before_last" in rule and (len(stem) < 2 or stem[-2] not in rule["before_last"]):
            continue
        if rule.get("refuse"):
            return None
        return stem[:len(stem) - rule.get("drop_last", 0)] + rule["append"]
    return None


def _refused(path: Path, what: str) -> RuntimeError:
    return RuntimeError(f"ZERO FALLBACK: the g2p data {path} {what}: the container is malformed (rebuild it)")


def _json_at(path: Path, fmt: str) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != fmt or data.get("version") != _VERSION:
        raise _refused(path, f"is {data.get('format')!r} version {data.get('version')!r}; this engine reads "
                             f"{fmt!r} version {_VERSION!r}")
    return data


def context_of(nbx_path, lexicon: Path) -> Context:
    """The context `lexicon` is read with: the context file the container's g2p index names for it, checked to be
    written in the alphabet the index declares for that lexicon, else `_WITHOUT_CONTEXT` (no index, or none named)."""
    root = Path(nbx_path)
    if not (root / _INDEX).is_file():
        return Context(_WITHOUT_CONTEXT)
    index = _json_at(root / _INDEX, _INDEX_FORMAT)
    language = next((lang for lang, named in (index.get("lexicons") or {}).items()
                     if (root / named).resolve() == Path(lexicon).resolve()), None)
    named = (index.get("contexts") or {}).get(language) if language else None
    if not named:
        return Context(_WITHOUT_CONTEXT)
    path = root / named
    if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
        raise _refused(root / _INDEX, f"names the context file of {language!r} as {named!r}, which the container "
                                      f"does not hold")
    data = _json_at(path, _CONTEXT_FORMAT)
    missing = [k for k in _CONTEXT_KEYS if k not in data]
    if missing:
        raise _refused(path, f"holds no {missing}")
    declared = (index.get("alphabets") or {}).get(language)
    if not declared or data["alphabet"] != declared:
        raise _refused(path, f"is written in the alphabet {data['alphabet']!r} and the index declares "
                             f"{declared!r} for the {language!r} lexicon: rules of another alphabet would write "
                             f"symbols the model never saw")
    unruled = [k for k in data["stems"] if k not in _KINDS or k not in data["suffixes"]]
    if unruled:
        raise _refused(path, f"finds stems for {unruled}, which it gives no suffix rules (it rules {list(_KINDS)})")
    return Context(data)


class G2P:
    """Embedded-lexicon g2p runner. Stdlib only."""

    def __init__(self, lexicon: Dict[str, str], context: Optional[Context] = None):
        self._lex = lexicon
        self._ctx = context if context is not None else Context(_WITHOUT_CONTEXT)

    # -- loading ------------------------------------------------------------
    @property
    def lexicon(self) -> Dict[str, str]:
        """word -> IPA, the embedded lexicon this runner reads (the text front end asks it which acronyms to spell)."""
        return self._lex

    @classmethod
    def from_path(cls, path, context: Optional[Context] = None) -> "G2P":
        """Load the embedded lexicon from a .txt or .txt.gz path (word\\tipa), read with `context`."""
        p = Path(path)
        lex: Dict[str, str] = {}
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", encoding="utf-8") as f:
            for line in f:
                if not line or line.startswith("#"):
                    continue
                line = line.rstrip("\n")
                if "\t" not in line:
                    continue
                w, ipa = line.split("\t", 1)
                if w and not ipa.strip():
                    raise ValueError(f"ZERO FALLBACK: the pronunciation lexicon {p} gives the word {w!r} no "
                                     f"pronunciation: it would be read as silence (the container is malformed, "
                                     f"rebuild it)")
                if w:
                    lex[w] = ipa
        return cls(lex, context)

    # -- conversion ---------------------------------------------------------
    def _lts(self, word: str) -> str:
        """Deterministic OOV letter-to-sound guess, in the fallback's own alphabet."""
        s = word.replace("'", "").replace("-", "")
        out = []
        i = 0
        while i < len(s):
            matched = False
            for g, ph in _LTS_DIGRAPHS:
                if s.startswith(g, i):
                    out.append(ph)
                    i += len(g)
                    matched = True
                    break
            if matched:
                continue
            ch = s[i]
            out.append(_LTS_SINGLE.get(ch, ""))
            i += 1
        return "".join(out)

    def _known(self, key: str) -> Optional[str]:
        """The value of `key` the data reads: the lexicon, the hyphen parts glued (mirrors espeak fusing
        "well-known" into one token), or a regular inflection of a known stem. None = the fallback's word."""
        ipa = self._lex.get(key)
        if ipa is not None:
            return ipa
        parts = [p for p in key.split("-") if p] if "-" in key else []
        if parts:
            return "".join(self._known(p) or self._fallback(p, p) for p in parts)
        return self._ctx.inflected(key, self._lex)

    def _fallback(self, word: str, key: str) -> str:
        """The letter-to-sound guess of `key`, converted into the lexicon's alphabet."""
        unread = sorted({ch for ch in key if ch not in _LTS_SINGLE and ch not in "'-"})
        if unread:
            raise ValueError(f"ZERO FALLBACK: the word {word!r} is not in the pronunciation lexicon and the "
                             f"letter-to-sound rules cannot read its letters {' '.join(repr(c) for c in unread)}: "
                             f"no sound is invented for them (write the word with letters the rules read, or use a "
                             f"voice whose lexicon holds it)")
        return self._ctx.from_fallback(self._lts(key))

    def _word_ipa(self, word: str, following: str) -> str:
        """The phonemes of `word` before a `following` sound: its value, its next-sound form, its case stress
        (module docstring); a word the data does not read is the fallback's."""
        key = _normalize_word(word)
        ipa = self._known(key)
        if ipa is None:
            return self._fallback(word, key)
        return self._ctx.stressed(word, key, self._ctx.form(key, following, ipa))

    def _read(self, pieces: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        """[(kind, phonemes)] of the (kind, text) pieces, read from the right: each word is read knowing the first
        sound of the token after it (the end of the text is a boundary)."""
        out: List[Tuple[str, str]] = []
        following = "boundary"
        for kind, text in reversed(pieces):
            if kind == "space":
                out.append((kind, " "))
                continue
            val = self._word_ipa(text, following) if kind == "word" else text
            following = self._ctx.following(val, following)
            out.append((kind, val))
        out.reverse()
        return out

    def convert(self, text: str) -> str:
        """text -> IPA string, reproducing espeak's word separation:
        words joined with single spaces, punctuation glued to the adjacent word
        with no surrounding space (e.g. 'fox.' -> 'fˈɑːks.')."""
        pieces = []  # list of (kind, text) where kind in {"word","punct","space"}
        for m in _TOKEN_RE.finditer(text):
            word, ws, punct = m.group(1), m.group(2), m.group(3)
            if word is not None:
                pieces.append(("word", word))
            elif ws is not None:
                pieces.append(("space", " "))
            else:
                pieces.append(("punct", punct))

        # Assemble: a single space between consecutive "content" tokens (words
        # or punctuation that follow whitespace); punctuation that immediately
        # follows a word with no whitespace is glued (no space).
        out = []
        prev_kind = None
        for kind, val in self._read(pieces):
            if kind == "space":
                prev_kind = "space"
                continue
            if not val:
                # empty word ipa (shouldn't happen) - skip but keep separator state
                prev_kind = kind
                continue
            if out:
                if kind == "punct" and prev_kind == "word":
                    pass  # glue trailing punctuation to the word: no space
                else:
                    out.append(" ")
            out.append(val)
            prev_kind = kind
        return "".join(out).strip()


# ---------------------------------------------------------------------------
# A module-level cache keyed by lexicon path keeps repeated calls cheap.
# ---------------------------------------------------------------------------
_RUNNER_CACHE: Dict[str, G2P] = {}


def _lexicon_path(root: Path, lexicon: Optional[Path]) -> Path:
    """The lexicon a runner reads: `lexicon` (the one the voice index names for the voice's language), else the
    container's one embedded lexicon; refused by name when the container does not hold it."""
    if lexicon is not None:
        if not Path(lexicon).is_file():
            raise RuntimeError(f"ZERO FALLBACK: the voice index names the lexicon {lexicon}, which the container "
                               f"does not hold: the container is malformed (rebuild it)")
        return Path(lexicon)
    for name in ("en_lexicon.txt.gz", "en_lexicon.txt"):
        cand = root / "modules" / "g2p" / name
        if cand.exists():
            return cand
    raise RuntimeError("ZERO-OUTSIDER g2p: no embedded lexicon found at "
                       f"{root / 'modules/g2p/en_lexicon.txt(.gz)'}. Rebuild the container with its g2p module "
                       "embedded (the build toolchain re-runs the ZO-3 embed step).")


def load_runner(nbx_path_str: str, lexicon: Optional[Path] = None) -> G2P:
    """Load (and cache) the G2P runner for a given .nbx path: its lexicon (`_lexicon_path`) read with the context
    data the container ships for it (`context_of`)."""
    key = str(lexicon) if lexicon is not None else str(nbx_path_str)
    runner = _RUNNER_CACHE.get(key)
    if runner is None:
        path = _lexicon_path(Path(nbx_path_str), lexicon)
        runner = _RUNNER_CACHE[key] = G2P.from_path(path, context_of(nbx_path_str, path))
    return runner


#: Kokoro names a voice `<language><gender>_<name>`: the FIRST letter is the
#: language the voicepack was trained to speak (a American English, b British
#: English, e Spanish, f French, h Hindi, i Italian, j Japanese, p Brazilian
#: Portuguese, z Mandarin). The embedded lexicon speaks ONE of them - the
#: container's `phoneme_lang` - and a request that pairs a voice of another
#: language with it is not a small divergence: the text is read by the wrong
#: language's rules, so the model says other words. Measured 2026-09-16: the
#: French voice `ff_siwis` on the American lexicon synthesised 4.97 s of fluent
#: French-sounding speech in which a third-party ASR heard none of the sentence
#: asked for (word error rate 1.42). Nothing in the engine could see it - the
#: audio has a normal level, a normal duration and no silence.
VOICE_LANGUAGE = {"a": "American English", "b": "British English", "e": "Spanish",
                  "f": "French", "h": "Hindi", "i": "Italian", "j": "Japanese",
                  "p": "Brazilian Portuguese", "z": "Mandarin"}

#: Two voice letters that share a language: an accent apart, not a language apart.
_SAME_LANGUAGE = {("a", "b"), ("b", "a")}


def language_of(letter: str) -> Optional[str]:
    """The language a Kokoro voice letter (or a `phoneme_lang`) declares."""
    return VOICE_LANGUAGE.get((letter or "")[:1].lower())


def refusal_for_language(voice: Optional[str], phoneme_lang: str) -> Optional[str]:
    """The sentence to refuse with when the requested VOICE speaks a language the
    embedded lexicon does not - or None when the pair is coherent.

    A capability gate, not a fallback: the engine cannot pronounce a language it
    has no lexicon for, and reading the text with another language's rules
    answers a different question (the doctrine's "unsupported path = capability
    gate"). The accent pair (American/British English) passes: same language.
    """
    if not voice:
        return None
    v, l = (voice or "")[:1].lower(), (phoneme_lang or "")[:1].lower()
    if not v or not l or v == l or (v, l) in _SAME_LANGUAGE:
        return None
    spoken, have = language_of(v), language_of(l)
    if spoken is None:
        return (f"ZERO FALLBACK: voice '{voice}' declares a language this engine does not "
                f"know how to name (first letter '{v}'). The container's phoneme lexicon "
                f"speaks {have or l}. Ask for a voice of that language.")
    return (f"ZERO FALLBACK: voice '{voice}' speaks {spoken}, and this container's embedded "
            f"phoneme lexicon speaks {have or l} only (`phoneme_lang: {l}`, "
            f"modules/g2p/en_lexicon.txt.gz). Phonemising {spoken} text with "
            f"{have or l} rules produces fluent-sounding speech that says other words - "
            f"measured, not feared. Either ask for a {have or l} voice "
            f"(--speaker <{l}...>), or rebuild this container with a {spoken} lexicon "
            f"embedded (the build toolchain's g2p embed step, one lexicon per language "
            f"the voicepacks cover).")


def g2p_phonemes(prompt: str, nbx_path_str: str,
                 lang: str = "en-us", kokoro_lang: str = "a", lexicon: Optional[Path] = None) -> str:
    """Embedded-lexicon mirror of the old _g2p_phonemes(): text -> IPA string, read by the lexicon at `lexicon`
    (the voice index's, for the voice's language), else the container's one embedded lexicon.
    `lang`/`kokoro_lang` are accepted for signature compatibility."""
    from neurobrix.core.module.audio.text_normalize import unspeakable, verbalize
    runner = load_runner(nbx_path_str, lexicon)
    said = verbalize(prompt, runner.lexicon)
    left = unspeakable(said)
    if left:
        raise ValueError(f"the text holds characters the voice cannot say and nothing writes out: "
                         f"{' '.join(repr(c) for c in left)} - write them as words (the voice never drops them silently)")
    return runner.convert(said)


_ESPEAK_LANG = {"a": "en-us", "b": "en-gb"}


def phoneme_lang_of(defaults) -> str:
    """The container's `phoneme_lang` (contract 2.7.5, Kokoro-82M: "a" en-us, "b" en-gb), refused by name when absent
    or outside the lexicon languages; never a default language."""
    from neurobrix.core.config.container_contract import read_fact
    return read_fact(defaults or {}, "phoneme_lang", where="runtime/defaults.json", kind=str,
                     allowed=tuple(_ESPEAK_LANG))

#: the espeak language families the text front end reads: `text_normalize` writes numbers, symbols and units out in
#: English words, and the letter-to-sound fallback above follows English spelling. A lexicon of another
#: language does not teach them that language, so a voice of one is refused until rules for it exist.
_FRONT_END_LANGUAGES = ("en",)


def refusal_for_front_end(voice: str, espeak: str) -> Optional[str]:
    """The sentence to refuse with when the text front end cannot read the language `voice` speaks (its espeak code),
    or None when it can (American and British English share the English normaliser and fallbacks)."""
    if (espeak or "").split("-")[0].lower() in _FRONT_END_LANGUAGES:
        return None
    return (f"ZERO FALLBACK: voice '{voice}' speaks {espeak}, and this engine's text front end writes numbers and "
            f"symbols out in English words and reads unknown words by English spelling rules: its lexicon alone would "
            f"read {espeak} text with English rules (speech that says other words). Ask for an English voice; "
            f"{espeak} needs language rules this version does not have.")


def request_voice(resolved: Dict, defaults: Dict) -> Optional[str]:
    """The voice a request asks for, read in the order the voicepack loader reads it: the
    request's speaker/voice variables, then the container's default voice."""
    for key in ("global.speaker", "speaker", "global.voice", "voice"):
        v = resolved.get(key)
        if isinstance(v, str) and v:
            return v
    v = defaults.get("voice")       # a voice NAME only: a declaration such as {"reference_clip_required": true} is none
    return v if isinstance(v, str) and v else None


def phoneme_ids(prompt: str, nbx_path_str: str, phoneme_vocab: Dict,
                phoneme_lang: str, voice: Optional[str]):
    """(IPA string, phoneme ids) for a prompt - the ONE text-to-ids path of a phonemizer model.

    Both engines' preprocessing (core/audio_frontend.py, triton/audio_frontend.py) call
    it, and so does the derived census (tools/derived_census.py), which binds the text
    components' sequence symbol from `len(ids)` without running anything: one function, so
    the census's length is the run's length. Refuses a voice whose language the embedded
    lexicon does not speak (`refusal_for_language`). A container with a voice index reads the text
    with the lexicon the index names for the voice's language, the index's default voice when the
    request names none (`voice_index.VoiceIndex.lexicon_of`, which refuses a language it holds no
    lexicon for). Ids are framed by the pad id 0 on each
    side; a character outside the vocabulary is not a phoneme the model knows and is dropped,
    as the vendor's own mapping does."""
    from neurobrix.core.module.audio.voice_index import index_of
    index, lexicon = index_of(nbx_path_str), None
    if index is not None:
        voice = voice or index.default
        if voice is None:
            raise RuntimeError(f"ZERO FALLBACK: this model ships {len(index.names)} voices and declares none as its "
                               f"default. Choose one with --speaker: {', '.join(index.names)}.")
        lexicon = index.lexicon_of(voice)
        refusal = refusal_for_front_end(voice, index.entry(voice).espeak)
        if refusal:
            raise RuntimeError(refusal)
    else:
        refusal = refusal_for_language(voice, phoneme_lang)
        if refusal:
            raise RuntimeError(refusal)
    phonemes = g2p_phonemes(prompt, nbx_path_str,
                            _ESPEAK_LANG[phoneme_lang], phoneme_lang, lexicon)
    return phonemes, [0] + [phoneme_vocab[ch] for ch in phonemes if ch in phoneme_vocab] + [0]
