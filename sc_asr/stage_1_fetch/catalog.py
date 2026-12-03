"""
Reads the assignment CSV into a list of hearings (id, case, duration, URLs).
Used by every later step to know which hearings exist and where to download them.
Run: python -m sc_asr.stage_1_fetch.catalog hearings.csv
"""

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Hearing:
    hearing_id: str
    case_name: str
    hearing_date: str
    duration_min: float
    transcript_url: str
    audio_url: str

    @property
    def case_key(self):
        # Hearings of the same case share the first part of the id.
        return self.hearing_id.split("_")[0]


def load(csv_path):
    hearings = []
    case_name = ""
    with open(csv_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            transcript_url = row["Transcript Link [Outdated]"].strip()
            audio_url = row["mp3 format link"].strip()
            if not transcript_url or not audio_url:
                continue  # the total row at the bottom

            # Later days of a case leave the name blank.
            case_name = row["Case Name"].strip() or case_name

            pdf_name = row["Transcript PDF Name"].strip() or transcript_url
            hearings.append(Hearing(
                hearing_id=Path(pdf_name).stem,
                case_name=case_name,
                hearing_date=row["Hearing Date"].strip(),
                duration_min=float(row["Hearing Duration(in Minutes)"] or 0),
                # The old transcript host no longer resolves.
                transcript_url=transcript_url.replace("main.sci.gov.in", "api.sci.gov.in"),
                # dl=1 makes Dropbox send the file instead of a web page.
                audio_url=audio_url.replace("dl=0", "dl=1"),
            ))
    return hearings


def summary(hearings):
    return {
        "hearings": len(hearings),
        "hours": round(sum(h.duration_min for h in hearings) / 60, 2),
        "cases": len({h.case_key for h in hearings}),
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Read the assignment CSV and list every hearing with its "
                    "duration and case name.")
    parser.add_argument("csv", help="path to the assignment CSV")
    args = parser.parse_args()

    hearings = load(args.csv)
    print(summary(hearings))
    for h in hearings:
        print(f"{h.hearing_id:24} {h.duration_min:5.0f} min  {h.case_name[:50]}")
