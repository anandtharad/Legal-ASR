"""
Domain-term repair of a target, and the helpers arbitrate.py uses (sound-alike test, speaker names).
BODHAN writes courtroom terms wrong in recurring ways ("malad", "milot" for "my lord"; "inter area" for
"inter alia") and splits contractions ("it s", "don t"). curate.py runs repair_text and join_contractions
on every target, after arbitration. Every change traces to the transcript, the phrase list, or other models.
"""

import re
from collections import Counter

from ... import textnorm

TOL = 0.72                 # sound-alike threshold for the seed phrases: accepts milot / my lord
MINED_TOL = 0.85           # stricter for phrases mined from the transcripts (ordinary words: "notice to")
KNOWN_WORD = 2             # a word seen this often in the transcripts is real English and never replaced
MIN_CORPUS_COUNT = 4       # a mined phrase must occur this often in the transcripts
MIN_PEER_VOTES = 2         # other models that must agree when there is no transcript window

# Known manglings of address forms, as the models returned them. Always applied.
OBSERVED = {
    "milot": "my lord", "milots": "my lords", "malad": "my lord", "mrit": "my lord",
    "malteo": "my lord", "milord": "my lord", "milords": "my lords", "scoreships": "lordships",
    "lord ship": "lordship", "lord ships": "lordships",
}

# Courtroom phrases protected even where rare. Every one appears in the court transcripts.
SEED_PHRASES = [
    "my lord", "my lords", "my lordship", "your lordship", "your lordships",
    "your honour", "learned counsel", "learned brother", "learned friend",
    "learned senior counsel", "amicus curiae",
    "inter alia", "prima facie", "suo motu", "sub judice", "ultra vires",
    "res judicata", "locus standi", "ratio decidendi", "obiter dicta",
    "mutatis mutandis", "ex parte", "ex facie", "mandamus", "certiorari",
    "quo warranto", "habeas corpus", "audi alteram partem",
    "special leave petition", "writ petition", "impugned judgment",
    "impugned order", "constitution bench", "division bench",
]

# Mined phrases must carry a real content word; these alone never qualify.
FUNCTION_WORDS = set("""
a an and are as at be been being but by can could did do does for from had
has have he her him his how i if in into is it its me my no nor not of on
one or our out over said say she should so some such than that the their
them then there these they this those to too up us was we were what when
where which who whom why will with would you your yours it's that's we're
""".split())
STOP_NGRAMS = {"of the", "in the", "to the", "and the", "that the", "it is",
               "this is", "there is", "we have", "i have", "the court", "your honor"}

_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def skeleton(word):
    """Consonant skeleton: a crude phonetic key (milot and my lord share m-l-t / m-l-r-t)."""
    w = re.sub(r"[^a-z]", "", (word or "").lower())
    for a, b in (("ph", "f"), ("ck", "k"), ("qu", "k"), ("sh", "s"),
                 ("ch", "s"), ("th", "t"), ("wr", "r"), ("kn", "n")):
        w = w.replace(a, b)
    fold = {"b": "p", "d": "t", "g": "k", "v": "f", "z": "s", "j": "s", "c": "k", "x": "ks"}
    out, prev = [], ""
    for ch in w:
        ch = fold.get(ch, ch)
        if ch in "aeiouyh" or ch == prev:
            continue
        out.append(ch)
        prev = ch
    return "".join(out)


def phonetic_ratio(a, b):
    ka, kb = skeleton(a), skeleton(b)
    if not ka or not kb:
        return 0.0
    longest = max(len(ka), len(kb))
    if longest < 3:                        # a 1-2 letter skeleton matches too much
        return 1.0 if ka == kb else 0.0
    return 1 - textnorm.edit_distance(ka, kb) / longest


def sounds_like(a, b, tol=TOL):
    """Close consonant skeletons that start with the same consonant (so "already" is not "my lord")."""
    ka, kb = skeleton(a), skeleton(b)
    return bool(ka) and bool(kb) and ka[0] == kb[0] and phonetic_ratio(a, b) >= tol


TITLES = frozenset("""
mr mrs ms dr justice chief cji attorney general solicitor advocate
senior counsel court speaker unclear the and for
claimant petitioner respondent appellant intervenor amicus curiae
judge master nodal bench registry
""".split())


def proper_names(ref_texts):
    """Names, taken from the transcripts' speaker labels (" 1 MR. SIBAL:")."""
    out = set()
    label = re.compile(r"^\s*(?:\d{1,4}\s+)?([A-Z][A-Z.'\- ]{2,40}?)\s*:", re.M)
    for text in ref_texts:
        for m in label.finditer(text or ""):
            for tok in _WORD.findall(m.group(1).lower()):
                if len(tok) > 2 and tok not in TITLES:
                    out.add(tok)
    return out


def build_lexicon(ref_texts, max_n=4):
    """Courtroom phrases: the seed list plus 2-4 word phrases frequent in the transcripts."""
    counts = Counter()
    for text in ref_texts:
        toks = _WORD.findall(textnorm.loose(text))
        for n in range(2, max_n + 1):
            for i in range(len(toks) - n + 1):
                counts[" ".join(toks[i:i + n])] += 1
    lexicon = set(SEED_PHRASES)
    for phrase, c in counts.items():
        toks = phrase.split()
        content = [w for w in toks if w not in FUNCTION_WORDS]
        if (c >= MIN_CORPUS_COUNT and phrase not in STOP_NGRAMS and content
                and toks[0] not in FUNCTION_WORDS and toks[-1] not in FUNCTION_WORDS   # never add "is", "the"
                and any(len(w) >= 5 for w in content) and len(content) / len(toks) >= 0.5):
            lexicon.add(phrase)
    return lexicon


def word_error(a, b):
    """Word error rate of b against a."""
    a, b = textnorm.loose(a).split(), textnorm.loose(b).split()
    return textnorm.edit_distance(a, b) / max(1, len(a))


def window_is_trustworthy(text, window, peers):
    """False when the other models agree with the target but all disagree with the window: wrong window."""
    live = [p for p in peers if (p or "").strip()]
    if not live:
        return bool(window.strip())
    mutual = sum(word_error(text, p) for p in live) / len(live)
    return not (mutual < 0.40 and word_error(window, text) > 0.70)


def count_phrase(words, phrase):
    """How many times `phrase` occurs in the word list."""
    p = phrase.split()
    return sum(words[i:i + len(p)] == p for i in range(len(words) - len(p) + 1))


def phrases_in(ref_words, lexicon, max_n=4):
    """Lexicon phrases in the window, with their counts."""
    found = Counter()
    for n in range(1, max_n + 1):
        for i in range(len(ref_words) - n + 1):
            phrase = " ".join(ref_words[i:i + n])
            if phrase in lexicon:
                found[phrase] += 1
    return found


def _replace_sound_alike(words, phrase, lexicon=(), tol=TOL, vocab=None):
    """Replace the run of 1 to n+1 words (n = the phrase's word count) that sounds most like `phrase`.
    Only runs of non-words are replaced: "malad" is, "majority" or "my learned" are real words and stay.
    A run that already contains a lexicon phrase ("my lord may" when the phrase is "my lords") is left alone."""
    vocab = vocab or {}
    target = phrase.replace(" ", "")
    n = len(phrase.split())
    best = None                            # (ratio, -length difference, start, size)
    for size in range(1, n + 2):
        for i in range(len(words) - size + 1):
            joined = "".join(words[i:i + size])
            run = words[i:i + size]
            holds_phrase = any(" ".join(run[a:b]) in lexicon or " ".join(run[a:b]) == phrase
                               for a in range(size) for b in range(a + 1, size + 1))
            real_word = any(vocab.get(w, 0) >= KNOWN_WORD for w in run)
            p_words = phrase.split()
            repeats = ((i > 0 and words[i - 1] == p_words[0])                       # "basha says" before "says"
                       or (i + size < len(words) and words[i + size] == p_words[-1]))
            if holds_phrase or real_word or repeats or abs(len(joined) - len(target)) > max(3, len(target) // 2):
                continue                   # already a phrase; or length guard (short skeletons match anything)
            if sounds_like(joined, target, tol):
                key = (phonetic_ratio(joined, target), -abs(len(joined) - len(target)), i, size)
                if best is None or key[:2] > best[:2]:
                    best = key
    if best is None:
        return words, None
    _, _, i, size = best
    return words[:i] + phrase.split() + words[i + size:], " ".join(words[i:i + size])


def repair_text(text, window, lexicon, peers=(), vocab=None):
    """Returns (repaired text, list of "before -> after" edits). `vocab`: transcript word counts."""
    words = textnorm.loose(text).split()
    edits = []

    # 1. known manglings (one or two words)
    i = 0
    while i < len(words):
        two = " ".join(words[i:i + 2])
        key = two if two in OBSERVED else words[i] if words[i] in OBSERVED else None
        if key:
            new = OBSERVED[key].split()
            edits.append(f"{key} -> {OBSERVED[key]}")
            words[i:i + len(key.split())] = new
            i += len(new)
        else:
            i += 1

    # 2. phrases the transcript window contains, where the target has a sound-alike run instead
    trusted = window_is_trustworthy(" ".join(words), window, list(peers))
    ref = textnorm.loose(window).split() if trusted else []
    for phrase, count in sorted(phrases_in(ref, lexicon).items(), key=lambda kv: -len(kv[0].split())):
        while count_phrase(words, phrase) < count:
            tol = TOL if phrase in SEED_PHRASES else MINED_TOL
            words, before = _replace_sound_alike(words, phrase, lexicon, tol, vocab)
            if not before:
                break
            edits.append(f"{before} -> {phrase} (transcript)")

    # 3. no usable window: a phrase at least 2 other models wrote
    if not ref:
        peer_words = [textnorm.loose(p).split() for p in peers]
        for phrase in SEED_PHRASES:
            votes = sum(count_phrase(p, phrase) > 0 for p in peer_words)
            if votes >= MIN_PEER_VOTES and count_phrase(words, phrase) == 0:
                words, before = _replace_sound_alike(words, phrase, lexicon, TOL, vocab)
                if before:
                    edits.append(f"{before} -> {phrase} ({votes} models)")
    return " ".join(words), edits


NEGATIONS = {"don", "doesn", "didn", "can", "couldn", "won", "wouldn", "shouldn", "isn", "aren",
             "wasn", "weren", "haven", "hasn", "hadn", "ain", "mustn", "needn"}
PRONOUNS = {"i", "you", "we", "they", "he", "she", "it", "that", "there", "who", "what", "where"}


def join_contractions(text):
    """Rejoin contractions split by the models: "it s" -> "it's", "don t" -> "don't", "i ll" -> "i'll"."""
    out, words = [], text.split()
    for i, w in enumerate(words):
        prev = out[-1] if out else ""
        after = words[i + 1] if i + 1 < len(words) else ""
        spelled = len(after) == 1 and after not in ("a", "i")                    # "s c c", not "it s a"
        if ((w == "s" and len(prev) > 1 and prev.isalpha() and not spelled)
                or (w == "t" and prev in NEGATIONS)
                or (w in ("ll", "re", "ve", "d") and prev in PRONOUNS)
                or (w == "m" and prev == "i")):
            out[-1] = f"{prev}'{w}"
        else:
            out.append(w)
    return " ".join(out)
