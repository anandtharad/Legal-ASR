"""
Builds one span's training text (build_target): start from BODHAN's words and, wherever they differ from
the court transcript, decide which side to keep. Used by curate.py, which writes the result as the target.

The words are lined up with a word diff. Where they agree, or where only one side has words, BODHAN is
kept (the transcript may contain text nobody said). Where a group of words differs, `decide()` applies
these rules in order and the first one that answers wins:

  1. too different to be the same speech (over 4 words, or very different lengths)  -> keep BODHAN
  2. the same number written differently ("three seventy" / "370")                   -> keep BODHAN
  3. the transcript uses digits                                                        -> keep words
  4. house rules: a reviewed verdict (verdicts.json), a proper name, spacing or
     punctuation only, a contraction, a roman numeral, a canonical spelling
     (honourable, defence), or a plural/apostrophe variant decided by the other models
  5. the two sound alike: take the transcript's word unless the corpus shows BODHAN's
     word is a real court word; the other models (Whisper, Hima) can settle it; still
     undecided pairs keep BODHAN's word (listed by review_words.py)
  6. anything else (they sound different)                                              -> keep BODHAN
"""

import difflib
import json
from collections import Counter
from pathlib import Path

from ... import textnorm
from . import repair

MIN_PHONETIC = 0.55   # sound-alike threshold (repair.phonetic_ratio)
MAX_PHRASE = 4        # longer differing groups are not compared
MIN_ATTESTED = 5      # a word used this often in the transcripts is a real court word
WITNESS_SPAN = 5      # words either side looked at in the other models' text

CANONICAL = {         # one spelling for words the transcripts write several ways
    "honorable": "honourable", "honourable": "honourable", "hon'ble": "honourable",
    "honble": "honourable", "honorables": "honourable",
    "defense": "defence", "defence": "defence", "defenses": "defences", "defences": "defences",
}
CONTRACTIONS = {"s": ("is", "has", "us"), "m": ("am",), "ve": ("have",), "re": ("are",),
                "ll": ("will", "shall"), "d": ("would", "had")}
ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9,
         "x": 10, "xi": 11, "xii": 12, "xiii": 13, "xiv": 14, "xv": 15, "xvi": 16, "xvii": 17,
         "xviii": 18, "xix": 19, "xx": 20, "xxi": 21, "xxii": 22, "xxv": 25, "xxx": 30,
         "xl": 40, "l": 50}
NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
    "eighth": 8, "ninth": 9, "tenth": 10,
}


# ---------------------------------------------------------------- corpus and verdicts

def corpus_vocab(texts):
    """How often every word and word pair appears in the transcripts."""
    v = Counter()
    for t in texts:
        w = textnorm.loose(t or "").split()
        v.update(w)
        v.update(" ".join(pair) for pair in zip(w, w[1:]))
    return dict(v)


def load_verdicts(path):
    """Reviewed decisions for recurring word pairs, keyed by (BODHAN words, transcript words)."""
    path = Path(path)
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {(textnorm.loose(v["spine"]), textnorm.loose(v["transcript"])): v
            for v in raw.get("verdicts", [])}


def pick_by_corpus(hs, ts, vocab):
    """Rule 5: transcript's word, unless BODHAN's word is attested in the corpus.
    Returns (word, why, note); why is 'applied', 'attested' or 'absent'."""
    if vocab is not None and vocab.get(hs, 0) >= MIN_ATTESTED:
        return hs, "attested", f"kept {hs!r} (attested {vocab.get(hs)}x) over {ts!r}"
    if vocab is not None and not vocab.get(ts) and vocab.get(hs):
        return hs, "absent", f"kept {hs!r} over {ts!r} (absent from corpus)"
    return ts, "applied", f"{hs!r} -> {ts!r}"


# ---------------------------------------------------------------- the other models (witnesses)

def word_map(a, b):
    """Position in word list a -> position in b, from their matching blocks."""
    m = {}
    for i, j, size in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        for k in range(size):
            m[i + k] = j + k
    return m


def witness_counts(hyp, wits, maps, i, hw, tw):
    """How many other models have the transcript's word (not BODHAN's) near position i, and vice versa."""
    for_t = for_h = 0
    for wt, m in zip(wits, maps):
        if not wt:
            continue
        near = [m[j] for j in range(max(0, i - WITNESS_SPAN), min(len(hyp), i + WITNESS_SPAN + 1))
                if j in m]
        if near:
            centre = near[len(near) // 2]
        elif hyp:
            centre = int(i * len(wt) / len(hyp))
        else:
            continue
        win = wt[max(0, centre - WITNESS_SPAN):centre + WITNESS_SPAN + 1]
        if tw in win and hw not in win:
            for_t += 1
        elif hw in win and tw not in win:
            for_h += 1
    return for_t, for_h


def witnesses_agree(hyp, wits, maps, i, hw, tw):
    """True if every model that takes a side has the transcript's word, False if all have BODHAN's, else None."""
    for_t, for_h = witness_counts(hyp, wits, maps, i, hw, tw)
    if for_t and not for_h:
        return True
    if for_h and not for_t:
        return False
    return None


# ---------------------------------------------------------------- rule 4: house rules

def letters(text, spaces=True, apos=True):
    if spaces:
        text = text.replace(" ", "")
    if apos:
        text = text.replace("'", "")
    return text


def expands_contraction(hs, ts):
    """BODHAN wrote a contraction the transcript spells out ("it's" / "it is")."""
    if "'" not in hs or " " in hs:
        return False
    t = ts.split()
    if hs.endswith("n't"):
        return t == [hs[:-3], "not"]
    if len(t) != 2:
        return False
    stem, _, suffix = hs.partition("'")
    return bool(stem) and t[0] == stem and t[1] in CONTRACTIONS.get(suffix, ())


def is_plural_pair(a, b):
    """Same word, one with a trailing s/es."""
    x, y = sorted((a, b), key=len)
    if not x or x == y or " " in a or " " in b:
        return False
    return y in (x + "s", x + "es") or (y.endswith("s") and y[:-1] == x)


def apply_verdict(hs, ts, hyp, wits, maps, i, verdicts, wnames):
    """A reviewed decision for this exact pair, if verdicts.json has one."""
    v = (verdicts or {}).get((hs, ts))
    if v is None:
        return None
    when = v.get("when") or ""
    if when.startswith("after:") and (i == 0 or hyp[i - 1] != when.split(":", 1)[1]):
        return None                                   # verdict only applies after a given word
    call = v.get("verdict")
    if call == "spine":
        return hs, f"kept {hs!r} over {ts!r} (verdict)"
    if call == "transcript":
        return ts, f"{hs!r} -> {ts!r} (verdict)"
    if wnames and call in wnames and " " not in hs and " " not in ts:   # "let whisper decide"
        k = wnames.index(call)
        seen = witnesses_agree(hyp, [wits[k]], [maps[k]], i, hs, ts)
        if seen is True:
            return ts, f"{hs!r} -> {ts!r} (verdict: {call} has it here)"
        if seen is False:
            return hs, f"kept {hs!r} over {ts!r} (verdict: {call} does not)"
        return hs, f"kept {hs!r} over {ts!r} (verdict: {call} is not at this position)"
    return None


def house_rules(hs, ts, hyp, wits, maps, i, names, verdicts, wnames):
    """Rule 4. Returns (text, note) or None if no house rule applies."""
    hl, tl = textnorm.loose(hs), textnorm.loose(ts)

    ruled = apply_verdict(hl, tl, hyp, wits, maps, i, verdicts, wnames)
    if ruled is not None:
        return ruled
    hit = (set(hl.split()) | set(tl.split())) & (names or set())
    if hit:                                           # names are BODHAN's to keep
        return hs, f"kept {hs!r} over {ts!r} (name: {sorted(hit)[0]!r})"
    if letters(hl, apos=False) == letters(tl, apos=False):
        return hs, f"kept {hs!r} over {ts!r} (whitespace only)"
    if letters(hl) == letters(tl):
        respacing = (" " in hl) != (" " in tl)
        if respacing and "'" in tl and "'" not in hl:
            return ts, f"{hs!r} -> {ts!r} (contraction)"
        if respacing:
            return hs, f"kept {hs!r} over {ts!r} (punctuation only)"
    if expands_contraction(hl, tl):
        return hs, f"kept {hs!r} over {ts!r} (contraction kept)"
    if " " not in hl and " " not in tl and tl in ROMAN and hl in NUMBER_WORDS \
            and ROMAN[tl] == NUMBER_WORDS[hl]:
        return hs, f"kept {hs!r} over {ts!r} (roman numeral)"
    if " " not in hl and " " not in tl:
        ch, ct = CANONICAL.get(hl), CANONICAL.get(tl)
        if ch or ct:
            target = ct or ch
            if target == hl:
                return hs, f"kept {hs!r} over {ts!r} (canonical spelling)"
            return target, f"{hs!r} -> {target!r} (canonical spelling)"
        apostrophe_variant = ("'" in hl or "'" in tl) and letters(hl, spaces=False) == letters(tl, spaces=False)
        if is_plural_pair(hl, tl) or apostrophe_variant:   # majority of BODHAN + transcript + other models
            kind = "apostrophe" if apostrophe_variant else "plural"
            for_t, for_h = witness_counts(hyp, wits, maps, i, hl, tl)
            for_t, for_h = for_t + 1, for_h + 1
            if for_t > for_h:
                return ts, f"{hs!r} -> {ts!r} ({kind}, {for_t}-{for_h} majority)"
            return hs, (f"kept {hs!r} over {ts!r} ({kind}, {for_h}-{for_t}"
                        f"{' majority' if for_h > for_t else ' tie'})")
    return None


# ---------------------------------------------------------------- one differing group

def decide(h, t, i, hyp, wits, maps, wnames, vocab, names, verdicts):
    """BODHAN words h vs transcript words t at position i. Returns (words, note or None, undecided pair or None)."""
    # rule 1: too different to be the same speech
    if not h or not t or len(h) > MAX_PHRASE or len(t) > MAX_PHRASE:
        return h, None, None
    if len(h) > len(t):                               # BODHAN longer: only if nearly the same letters
        a, c = "".join(h).replace("'", ""), "".join(t).replace("'", "")
        if 1 - textnorm.edit_distance(a, c) / max(1, len(a), len(c)) < 0.90:
            return h, None, None
    elif len(t) - len(h) > 1:
        return h, None, None
    # rule 2: same number, different notation
    if textnorm.numbers_to_digits(" ".join(h)) == textnorm.numbers_to_digits(" ".join(t)):
        return h, None, None
    hs, ts = " ".join(h), " ".join(t)

    # rule 3: the transcript has digits -> keep numbers as words (other words may still be corrected)
    if any(c.isdigit() for c in ts) and not any(c.isdigit() for c in hs):
        if len(h) == len(t):
            mixed = [hw if (any(c.isdigit() for c in tw) or repair.phonetic_ratio(hw, tw) < MIN_PHONETIC)
                     else pick_by_corpus(hw, tw, vocab)[0] for hw, tw in zip(h, t)]
            if mixed != h:
                return mixed, f"{hs!r} -> {' '.join(mixed)!r} (numeral kept in word form)", None
        return h, f"kept {hs!r} over {ts!r} (numeral: the target keeps numbers in word form)", None

    # rule 4: house rules
    ruled = house_rules(hs, ts, hyp, wits, maps, i, names, verdicts, wnames)
    if ruled is not None:
        return ruled[0].split(), ruled[1], None

    # rule 6: they do not sound alike -> keep BODHAN
    if repair.phonetic_ratio(hs, ts) < MIN_PHONETIC:
        return h, None, None

    # rule 5: they sound alike -> corpus decides, the other models can overrule
    chosen, why, note = pick_by_corpus(hs, ts, vocab)
    if wits and len(h) == 1 and len(t) == 1 and why != "applied":
        seen = witnesses_agree(hyp, wits, maps, i, h[0], t[0])
        if seen is True:
            return t, (f"{hs!r} -> {ts!r} (transcript, corroborated at this position "
                       f"by {len(wits)} other model(s))"), None
        if seen is False:
            return h, f"kept {hs!r} over {ts!r} (corroborated at this position by {len(wits)} other model(s))", None
    undecided = {"spine": hs, "transcript": ts} if why != "applied" else None   # BODHAN kept, see review_words.py
    return chosen.split(), note, undecided


def build_target(spine, window, vocab=None, queue=None, witnesses=None, names=None, verdicts=None):
    """BODHAN's text (spine) + the span's transcript window -> (target text, list of change notes).
    witnesses: {model name: text} of the other models. Undecided pairs are appended to `queue` (review_words.py lists them)."""
    hyp = textnorm.loose(textnorm.strip_fillers(spine or "")).split()
    ref = textnorm.loose(window or "").split()
    if not hyp:
        return "", []
    if not ref:
        return " ".join(hyp), []

    wnames, wits = [], []
    for name, text in (witnesses or {}).items():
        toks = textnorm.loose(textnorm.strip_fillers(text or "")).split()
        if toks:
            wnames.append(name)
            wits.append(toks)
    maps = [word_map(hyp, w) for w in wits]

    out, log = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, hyp, ref, autojunk=False).get_opcodes():
        if tag in ("equal", "delete"):                # agree, or words only BODHAN has: keep
            out += hyp[i1:i2]
        elif tag == "replace":
            words, note, review = decide(hyp[i1:i2], ref[j1:j2], i1, hyp, wits, maps, wnames,
                                         vocab, names, verdicts)
            out += words
            if note:
                log.append(note)
            if review and queue is not None:
                queue.append(review)
        # "insert": words only the transcript has are not added
    return textnorm.strip_non_latin(" ".join(out)), log
