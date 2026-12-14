"""NeuroBrix-internal g2p (grapheme → IPA) for Kokoro - stdlib only, no vendor.

ZO-3 "Zero Outsider": the Kokoro phoneme front-end no longer imports
``phonemizer`` / ``espeakng_loader`` / ``kokoro`` / ``misaki`` at inference.
Instead it loads an espeak-distilled pronunciation lexicon embedded in the .nbx
(``modules/g2p/en_lexicon.txt.gz``) and runs a tiny deterministic runner here.

This mirrors the tokenizer doctrine: vendor data is captured at build time and
embedded in the container; the runtime is a self-contained reader. The embedded
IPA is produced by espeak-ng (GPL-3.0) and retains that license - the .nbx is a
transport container (no relicensing), exactly like the embedded tokenizer vocab.

Imports: json, gzip, re, unicodedata, pathlib - all stdlib. NO torch, NO numpy,
NO vendor g2p. R33-safe (importable from the triton path) and used by the
compiled path too (single source of truth, both modes).

Fidelity vs the live espeak path
--------------------------------
* Dictionary words are byte-identical to espeak's per-word output (the lexicon
  is distilled from espeak in isolation, so lookup == espeak-in-isolation).
* The runner joins per-word IPA with single spaces and glues trailing/leading
  punctuation to the adjacent word with no space, reproducing espeak's word
  separation. This matches espeak's SENTENCE output for ordinary text.
* Sentence-level context features that espeak applies (number expansion,
  abbreviation expansion like "Mr." -> "mister", a/the vowel-reduction by
  following context, hyphen word-fusion) are NOT reproduced - those need the
  espeak text normalizer. They are a measured, bounded divergence (see the ZO-3
  parity report); Kokoro remains intelligible because the per-word phonemes are
  correct. OOV words use a deterministic letter-to-sound fallback whose output
  is filtered to the Kokoro phoneme vocab.
"""
import gzip
import re
import unicodedata
from pathlib import Path
from typing import Dict, Optional

# ---------------------------------------------------------------------------
# Deterministic letter-to-sound fallback for OOV words (English).
# Intentionally small: the task does not require correct OOV phonemes, only a
# deterministic, phoneme_vocab-mappable IPA. Digraphs are matched before single
# letters. Every emitted symbol is in the Kokoro 'a' phoneme vocab; anything the
# runtime can't map is dropped by the caller's char->id loop anyway.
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


class G2P:
    """Embedded-lexicon g2p runner. Stdlib only."""

    def __init__(self, lexicon: Dict[str, str]):
        self._lex = lexicon

    # -- loading ------------------------------------------------------------
    @property
    def lexicon(self) -> Dict[str, str]:
        """word -> IPA, the embedded lexicon this runner reads (the text front end asks it which acronyms to spell)."""
        return self._lex

    @classmethod
    def from_path(cls, path) -> "G2P":
        """Load the embedded lexicon from a .txt or .txt.gz path (word\\tipa)."""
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
                if w:
                    lex[w] = ipa
        return cls(lex)

    @classmethod
    def from_nbx(cls, nbx_path_str: str) -> Optional["G2P"]:
        """Load from a Kokoro .nbx: modules/g2p/en_lexicon.txt(.gz). Returns None
        if no g2p module is embedded (lets the caller raise an actionable error)."""
        base = Path(nbx_path_str) / "modules" / "g2p"
        for name in ("en_lexicon.txt.gz", "en_lexicon.txt"):
            cand = base / name
            if cand.exists():
                return cls.from_path(cand)
        return None

    # -- conversion ---------------------------------------------------------
    def _lts(self, word: str) -> str:
        """Deterministic OOV fallback. Output only Kokoro-vocab IPA symbols."""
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

    def _inflect(self, key: str) -> Optional[str]:
        """Regular-inflection fallback: the misaki word inventory is missing many
        inflected forms (e.g. 'makes' OOV though 'make' is present - ~58% of
        stems lack their '+s' form). When a word is a regular inflection of a
        stem that IS in the lexicon, append the inflection phone with English
        voicing assimilation. Deterministic, intra-word morphology (NOT
        sentence prosody). Returns None if no rule applies."""
        # -s / -es plural / 3sg: voicing from the stem's final phone.
        if key.endswith("es") and len(key) > 3:
            stem = self._lex.get(key[:-2])
            if stem is not None:
                # sibilant-final stem -> 'ɪz', else handled by the -s branch.
                if stem.rstrip("ˈˌ")[-1:] in ("s", "z", "ʃ", "ʒ", "ʧ", "ʤ"):
                    return stem + "ᵻz"
        if key.endswith("s") and len(key) > 2:
            stem = self._lex.get(key[:-1])
            if stem is not None:
                last = stem.rstrip("ˈˌ")[-1:]
                if last in ("s", "z", "ʃ", "ʒ", "ʧ", "ʤ"):
                    return stem + "ᵻz"
                # voiceless obstruents -> 's', everything voiced -> 'z'.
                return stem + ("s" if last in ("p", "t", "k", "f", "θ") else "z")
        # -ed past: 'ɪd' after t/d, 't' after voiceless, 'd' otherwise.
        if key.endswith("ed") and len(key) > 3:
            stem = self._lex.get(key[:-2]) or self._lex.get(key[:-1])
            if stem is not None:
                last = stem.rstrip("ˈˌ")[-1:]
                if last in ("t", "d"):
                    return stem + "ᵻd"
                return stem + ("t" if last in ("p", "k", "f", "θ", "s",
                                               "ʃ", "ʧ") else "d")
        # -ing: append 'ɪŋ' to the stem (drop a trailing 'e' if needed).
        if key.endswith("ing") and len(key) > 4:
            stem = (self._lex.get(key[:-3]) or self._lex.get(key[:-3] + "e"))
            if stem is not None:
                return stem + "ɪŋ"
        return None

    def _word_ipa(self, word: str) -> str:
        key = _normalize_word(word)
        ipa = self._lex.get(key)
        if ipa is not None:
            return ipa
        # hyphenated compound not in the lexicon: phonemize each part, glue with
        # no space (mirrors espeak fusing "well-known" -> one token).
        if "-" in key:
            parts = [p for p in key.split("-") if p]
            if parts:
                return "".join(self._word_ipa(p) for p in parts)
        # possessive 'X's -> stem IPA + plural-style 's'/'z'/'ɪz'.
        if key.endswith("'s") and len(key) > 2:
            infl = self._inflect(key[:-2] + "s")
            if infl is not None:
                return infl
        infl = self._inflect(key)
        if infl is not None:
            return infl
        unread = sorted({ch for ch in key if ch not in _LTS_SINGLE and ch not in "'-"})
        if unread:
            # A reading rule, not a fallback: an accented spelling the lexicon lacks is looked up as the lexicon
            # spells it, its accents stripped (Unicode NFD minus combining marks: cafe with an acute -> cafe). The
            # lexicon still decides the sound; when it holds neither spelling the word is refused below.
            bare = "".join(ch for ch in unicodedata.normalize("NFD", key) if not unicodedata.combining(ch))
            if bare != key:
                ipa = self._lex.get(bare) or self._inflect(bare)
                if ipa is not None:
                    return ipa
            raise ValueError(f"ZERO FALLBACK: the word {word!r} is not in the pronunciation lexicon and the "
                             f"letter-to-sound rules cannot read its letters {' '.join(repr(c) for c in unread)}: "
                             f"no sound is invented for them (the lexicon holds neither this spelling nor "
                             f"{bare!r}; write the word with letters the rules read, or use a voice whose lexicon "
                             f"holds it)")
        return self._lts(key)

    def convert(self, text: str) -> str:
        """text -> IPA string, reproducing espeak's word separation:
        words joined with single spaces, punctuation glued to the adjacent word
        with no surrounding space (e.g. 'fox.' -> 'fˈɑːks.')."""
        pieces = []  # list of (kind, ipa) where kind in {"word","punct","space"}
        for m in _TOKEN_RE.finditer(text):
            word, ws, punct = m.group(1), m.group(2), m.group(3)
            if word is not None:
                pieces.append(("word", self._word_ipa(word)))
            elif ws is not None:
                pieces.append(("space", " "))
            else:
                pieces.append(("punct", punct))

        # Assemble: a single space between consecutive "content" tokens (words
        # or punctuation that follow whitespace); punctuation that immediately
        # follows a word with no whitespace is glued (no space).
        out = []
        prev_kind = None
        for kind, val in pieces:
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
# drop-in replacement for the old _g2p_phonemes(prompt, lang, kokoro_lang).
# A module-level cache keyed by lexicon path keeps repeated calls cheap.
# ---------------------------------------------------------------------------
_RUNNER_CACHE: Dict[str, G2P] = {}


def load_runner(nbx_path_str: str, lexicon: Optional[Path] = None) -> G2P:
    """Load (and cache) the G2P runner for a given .nbx path: the lexicon at `lexicon` (the one the voice index names
    for the voice's language), else the container's one embedded lexicon. Raises a clean, actionable error if the
    lexicon module is missing from the container."""
    key = str(lexicon) if lexicon is not None else str(nbx_path_str)
    runner = _RUNNER_CACHE.get(key)
    if runner is None and lexicon is not None:
        if not Path(lexicon).is_file():
            raise RuntimeError(f"ZERO FALLBACK: the voice index names the lexicon {lexicon}, which the container "
                               f"does not hold: the container is malformed (rebuild it)")
        runner = _RUNNER_CACHE[key] = G2P.from_path(lexicon)
    if runner is None:
        runner = G2P.from_nbx(nbx_path_str)
        if runner is None:
            raise RuntimeError(
                "ZERO-OUTSIDER g2p: no embedded lexicon found at "
                f"{Path(nbx_path_str) / 'modules/g2p/en_lexicon.txt(.gz)'}. "
                "Rebuild the Kokoro .nbx with the g2p module embedded "
                "(the build toolchain re-runs the ZO-3 embed step).")
        _RUNNER_CACHE[key] = runner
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

#: the espeak language families the text front end reads: `text_normalize` writes numbers, symbols and units out in
#: English words, and the letter-to-sound and inflection fallbacks above follow English spelling. A lexicon of another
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
                            _ESPEAK_LANG.get(phoneme_lang, "en-us"), phoneme_lang, lexicon)
    return phonemes, [0] + [phoneme_vocab[ch] for ch in phonemes if ch in phoneme_vocab] + [0]
