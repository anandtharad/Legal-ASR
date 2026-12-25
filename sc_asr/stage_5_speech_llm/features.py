"""
Runs the frozen Whisper encoder once over a manifest and stores the frames, so that every layer of the sweep trains
on identical inputs and the encoder is not run again. About 0.92 GB per hour of speech: 27 GB for all of
train, dev and test.
Run: python -m sc_asr.stage_5_speech_llm.features ~/sc_asr_data/manifests/dev_manifest.jsonl ~/sc_asr_data/features/dev
"""

import json
import random
from pathlib import Path

import numpy as np
import torch


class Features:
    """The stored clips of one manifest: rows[i] is its manifest row, frames(i) its [frames, d] array."""

    def __init__(self, folder):
        meta = json.loads((Path(folder) / "index.json").read_text(encoding="utf-8"))
        self.rows, self.d = meta["rows"], meta["d"]
        self.data = np.memmap(Path(folder) / "frames.f16", dtype=np.float16, mode="r").reshape(-1, self.d)

    def __len__(self):
        return len(self.rows)

    def frames(self, i):
        r = self.rows[i]
        return torch.from_numpy(np.array(self.data[r["offset"]:r["offset"] + r["frames"]])).float()

    def batch(self, idx):
        """(padded [B, T, d], frames per clip, texts)"""
        xs = [self.frames(i) for i in idx]
        return (torch.nn.utils.rnn.pad_sequence(xs, batch_first=True), torch.tensor([len(x) for x in xs]),
                [self.rows[i]["text"] for i in idx])


def limit_hours(rows, hours, seed=1234):
    """A fixed random subset of about `hours` of speech, in manifest order."""
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    keep, total = [], 0.0
    for i in order:
        if total >= hours * 3600:
            break
        keep.append(i)
        total += rows[i]["duration"]
    return [rows[i] for i in sorted(keep)]


def extract(rows, folder, encoder, batch_size=8):
    """Encode every row's clip into `folder`. Does nothing if it is already there for the same clips."""
    import soundfile as sf
    folder = Path(folder)
    index = folder / "index.json"
    if index.is_file():
        have = [r["audio_filepath"] for r in json.loads(index.read_text(encoding="utf-8"))["rows"]]
        if have == [r["audio_filepath"] for r in rows]:
            print(f"  {folder} exists, skipped")
            return
        raise SystemExit(f"{folder} holds features of other clips; delete it or choose another folder")
    folder.mkdir(parents=True, exist_ok=True)
    enc = encoder()
    out, offset = [], 0
    with open(folder / "frames.f16", "wb") as f:
        for s in range(0, len(rows), batch_size):
            part = rows[s:s + batch_size]
            for r, x in zip(part, enc([sf.read(r["audio_filepath"], dtype="float32")[0] for r in part])):
                f.write(x.tobytes())
                out.append({**r, "offset": offset, "frames": len(x)})
                offset += len(x)
            if s // batch_size % 50 == 0:
                print(f"  {len(out)}/{len(rows)} clips", flush=True)
    index.write_text(json.dumps({"d": x.shape[1], "rows": out}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    import argparse
    from .speech_llm import ENCODER, WhisperEncoder
    p = argparse.ArgumentParser(description="Store Whisper encoder frames for every clip of a manifest.")
    p.add_argument("manifest")
    p.add_argument("out", help="folder to write")
    p.add_argument("--encoder", default=ENCODER)
    p.add_argument("--hours", type=float, help="only a fixed random subset of this many hours")
    p.add_argument("--batch-size", type=int, default=8)
    a = p.parse_args()
    rows = [json.loads(x) for x in open(a.manifest, encoding="utf-8") if x.strip()]
    if a.hours:
        rows = limit_hours(rows, a.hours)
    extract(rows, a.out, lambda: WhisperEncoder(a.encoder), a.batch_size)
