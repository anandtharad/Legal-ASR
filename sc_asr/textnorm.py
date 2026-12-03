"""
Text normalisation shared by every stage.
  loose(text)    lowercase, no punctuation, Latin letters only: used to compare and align texts.
  scoring(text)  loose + contractions expanded + number words as digits: used for every WER and NED,
                 on both sides, so "it's two" and "it is 2" count as the same.
Also: strip_fillers (um, uh), strip_non_latin, numbers_to_digits, edit_distance.
"""

import re
import unicodedata

PUNCT = re.compile(r"[^\w\s']")                        # everything except letters, digits, space, apostrophe
WS = re.compile(r"\s+")
NON_LATIN = re.compile("[^" + chr(0) + "-" + chr(127) + "]")   # anything outside ASCII
FILLER = re.compile(r"\b(um+|uh+|erm?|hmm+|mm+|ah+|eh+|huh)\b", re.I)


def strip_fillers(text):
    """Remove um/uh/hmm..., keeping case and punctuation, and tidy the commas left behind."""
    t = FILLER.sub(" ", text or "")
    t = re.sub(r"[ \t]+([,.;:?!])", r"\g<1>", t)       # no space before punctuation
    t = re.sub(r"([,;:])(?:[ \t]*[,;:])+", r"\g<1>", t)  # ", ," -> ","
    t = re.sub(r"^[\s,;:]+", "", t)                     # no leading comma
    return WS.sub(" ", t).strip()


def strip_non_latin(text):
    """Remove non-Latin characters (e.g. Devanagari), keeping case and punctuation."""
    t = unicodedata.normalize("NFKC", text or "")
    t = t.replace(chr(8217), "'").replace(chr(8216), "'")   # curly quotes -> '
    t = NON_LATIN.sub(" ", t)
    return WS.sub(" ", t).strip()


def loose(text):
    """Lowercase, Latin letters, digits and apostrophes only, single spaces."""
    t = unicodedata.normalize("NFKC", text or "")
    t = t.replace("’", "'").replace("‘", "'")
    t = NON_LATIN.sub(" ", t).lower()
    t = PUNCT.sub(" ", t)
    return WS.sub(" ", t).strip()


def edit_distance(a, b):
    """Levenshtein distance between two strings or two word lists."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# ---------------------------------------------------------------- numbers

UNITS = {"zero": 0, "oh": 0, "o": 0, "nought": 0, "one": 1, "two": 2, "three": 3, "four": 4,
         "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
         "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
         "seventeen": 17, "eighteen": 18, "nineteen": 19}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60,
        "seventy": 70, "eighty": 80, "ninety": 90}
SCALES = {"hundred": 100, "thousand": 1000, "lakh": 100_000, "lakhs": 100_000,
          "crore": 10_000_000, "crores": 10_000_000, "million": 1_000_000, "billion": 1_000_000_000}
ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
    "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13,
    "fourteenth": 14, "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18,
    "nineteenth": 19, "twentieth": 20, "thirtieth": 30, "fortieth": 40, "fiftieth": 50,
    "sixtieth": 60, "seventieth": 70, "eightieth": 80, "ninetieth": 90, "hundredth": 100,
}
NUMBER_WORDS = set(UNITS) | set(TENS) | set(SCALES) | set(ORDINALS) | {"and"}
DIGITS = re.compile(r"^\d+(?:st|nd|rd|th)?$")


def run_to_digits(run):
    """One run of number words -> digits: "three hundred and five" -> "305", "three seventy" -> "370"."""
    words = [w for w in run if w != "and"]
    if not words:
        return ""
    if any(w in SCALES for w in words):                  # with hundred/thousand/lakh...: add it up
        total = chunk = 0
        for w in words:
            if w in SCALES:
                scale = SCALES[w]
                if scale >= 1000:
                    total += max(chunk, 1) * scale
                    chunk = 0
                else:
                    chunk = max(chunk, 1) * scale
            else:
                chunk += UNITS.get(w, TENS.get(w, ORDINALS.get(w, 0)))
        return str(total + chunk)
    parts, pending = [], None                            # without: digits side by side ("three seventy")
    for w in words:
        if w in TENS:
            if pending is not None:
                parts.append(pending)
            pending = TENS[w]
        else:
            val = UNITS.get(w, ORDINALS.get(w))
            if val is None:
                continue
            if pending is not None and pending % 10 == 0 and val < 10:   # "seventy five" -> 75
                parts.append(pending + val)
                pending = None
            else:
                if pending is not None:
                    parts.append(pending)
                pending = val
    if pending is not None:
        parts.append(pending)
    return "".join(str(p) for p in parts)


def numbers_to_digits(text):
    """Every spoken number as digits; "21st" -> "21"."""
    out, run = [], []
    for tok in (text or "").split():
        if tok in NUMBER_WORDS:
            run.append(tok)
            continue
        if run:
            got = run_to_digits(run)
            out.append(got) if got else out.extend(run)
            run = []
        out.append(re.sub(r"(?:st|nd|rd|th)$", "", tok) if DIGITS.match(tok) else tok)
    if run:
        got = run_to_digits(run)
        out.append(got) if got else out.extend(run)
    return " ".join(out)


# ---------------------------------------------------------------- contractions

S_IS = {"that", "it", "there", "what", "who", "he", "she", "here", "where", "how", "this", "which",
        "one", "nothing", "something", "everything", "somebody", "nobody", "everybody", "when",
        "why", "all"}                                    # after these, 's means "is"
SPECIAL = {"won't": "will not", "can't": "can not", "cannot": "can not", "shan't": "shall not",
           "ain't": "is not", "let's": "let us", "y'all": "you all", "o'clock": "oclock"}
SUFFIX = (("n't", " not"), ("'ll", " will"), ("'ve", " have"), ("'re", " are"), ("'m", " am"),
          ("'d", " would"))


def expand_contractions(text):
    """it's -> it is, don't -> do not, lordship's -> lordships."""
    out = []
    for tok in (text or "").split():
        if "'" not in tok:
            out.append(tok)
        elif tok in SPECIAL:
            out.append(SPECIAL[tok])
        else:
            for suf, repl in SUFFIX:
                if tok.endswith(suf) and len(tok) > len(suf):
                    out.append(tok[:-len(suf)] + repl)
                    break
            else:
                if tok.endswith("'s") and len(tok) > 2:
                    stem = tok[:-2]
                    out.append(stem + (" is" if stem in S_IS else "s"))
                else:
                    out.append(tok.replace("'", ""))
    return WS.sub(" ", " ".join(out)).strip()


def scoring(text):
    """The form every WER and NED is computed on."""
    return WS.sub(" ", numbers_to_digits(expand_contractions(loose(text)))).strip()
