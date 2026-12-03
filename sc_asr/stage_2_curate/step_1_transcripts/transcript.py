"""
Turns each transcript PDF into plain reference text in <root>/reference/<id>.json.
Alignment (step 2.4), target correction (2.5) and NED filtering (stage 3) compare against it.
Run: python -m sc_asr.stage_2_curate.step_1_transcripts.transcript ~/sc_asr_data
"""

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

# A speaker label: capitals, digits, apostrophes, dots, spaces, then a colon.
# It can appear mid-line, because pdftotext joins short turns together.
LABEL = re.compile(r"(?:(?<=^)|(?<=[\s.?!\"]))([A-Z][A-Z0-9' .\-]{1,60}):(?=\s|$)")
MAX_LABEL_WORDS = 7

LINE_NUMBER = re.compile(r"^\s*(\d{1,2})\s+(.*)$")
PAGE_NUMBER = re.compile(r"^\d{1,4}$")
# Places where the audio and the text do not match.
MARKER = re.compile(r"\[(UNCLEAR|INAUDIBLE|NO AUDIO|OVERLAP|CROSSTALK)[^\]]*\]", re.I)
# Apostrophes at the edge of a word ('the, of') are quote marks, not part of
# the word. Ones inside a word (hon'ble, it's) are kept.
EDGE_QUOTE = re.compile(r"(?<![A-Za-z0-9])'+|'+(?![A-Za-z0-9])")


@dataclass
class Turn:
    speaker: str
    text: str
    markers: list = field(default_factory=list)


def pdf_to_text(pdf_path):
    """Extract the PDF's text. Reuses <id>.txt next to the PDF if it exists."""
    pdf_path = Path(pdf_path)
    txt_path = pdf_path.with_suffix(".txt")
    if not txt_path.exists() or txt_path.stat().st_size == 0:
        subprocess.run(["pdftotext", "-enc", "UTF-8", "-layout",
                        str(pdf_path), str(txt_path)], check=True)
    return txt_path.read_text(encoding="utf-8", errors="replace")


def body_lines(raw_text):
    """Drop empty lines, footers, page numbers and per-line numbers."""
    lines = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.lower().startswith("transcribed by"):
            continue
        if PAGE_NUMBER.fullmatch(stripped):
            continue
        # "5 CHIEF JUSTICE: ..." -> drop the 5, but keep "1950 was the year".
        m = LINE_NUMBER.match(line)
        if m and 1 <= int(m.group(1)) <= 45:
            stripped = m.group(2).strip()
        if stripped:
            lines.append(stripped)
    return lines


def parse_turns(raw_text):
    """Split the text into speaker turns. The cover page ends at the first label."""
    joined = " \n".join(body_lines(raw_text))
    labels = [m for m in LABEL.finditer(joined)
              if len(m.group(1).split()) <= MAX_LABEL_WORDS]

    turns = []
    for i, m in enumerate(labels):
        end = labels[i + 1].start() if i + 1 < len(labels) else len(joined)
        text = joined[m.end():end]
        markers = [x.group(1).upper() for x in MARKER.finditer(text)]
        text = " ".join(MARKER.sub(" ", text).split())
        if text:
            turns.append(Turn(m.group(1).strip(), text, markers))
    return turns


def full_text(turns):
    """The reference text: every turn joined, without speaker labels."""
    return EDGE_QUOTE.sub("", " ".join(t.text for t in turns))


def words(text):
    """Lowercase word tokens."""
    return re.findall(r"[a-z0-9']+", text.lower())


def load(pdf_path):
    """PDF -> (turns, reference text)."""
    turns = parse_turns(pdf_to_text(pdf_path))
    return turns, full_text(turns)


def run(root, hearing_ids=None):
    """Parse every transcript under <root>/transcripts. Returns the number of failures."""
    root = Path(root)
    out_dir = root / "reference"
    out_dir.mkdir(parents=True, exist_ok=True)
    pdfs = sorted((root / "transcripts").glob("*.pdf"))
    if hearing_ids:
        pdfs = [p for p in pdfs if p.stem in hearing_ids]

    failed = 0
    for pdf in pdfs:
        try:
            raw = pdf_to_text(pdf)
            turns = parse_turns(raw)
            text = full_text(turns)
            n_words = len(words(text))
            (out_dir / f"{pdf.stem}.json").write_text(json.dumps({
                "hearing_id": pdf.stem,
                "words": n_words,
                "text": text,
                "turns": [t.__dict__ for t in turns],
                "raw_text": raw,       # pdftotext output; step 2.5 counts words and names in it
            }, ensure_ascii=False, indent=1))
            print(f"  [ ok] {pdf.stem:26} {len(turns):5} turns  {n_words:6} words")
        except Exception as e:
            failed += 1
            print(f"  [FAIL] {pdf.stem:26} {e}")
    print(f"\n  {len(pdfs) - failed} parsed, {failed} failed")
    return failed


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Parse the downloaded transcript PDFs into plain reference "
                    "text, one JSON file per hearing in <root>/reference.")
    parser.add_argument("root", help="data folder holding <root>/transcripts/*.pdf")
    parser.add_argument("--hearings", nargs="*",
                        help="only these hearing ids (default: all)")
    parser.add_argument("--show", metavar="HEARING_ID",
                        help="print the first turns of one hearing instead")
    args = parser.parse_args()

    if args.show:
        turns, text = load(Path(args.root) / "transcripts" / f"{args.show}.pdf")
        print(f"{len(turns)} turns, {len(words(text))} words\n")
        for t in turns[:5]:
            print(f"  {t.speaker}: {t.text[:90]}")
        sys.exit(0)

    sys.exit(1 if run(args.root, args.hearings) else 0)
