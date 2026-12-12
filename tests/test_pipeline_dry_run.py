"""
End-to-end smoke test: tools/dry_run.py builds a synthetic hearing and runs steps 2.1, 2.4 and 2.5
and stage 3 on the real code, including ffmpeg clip cutting. Catches the breakages unit tests miss:
a changed field name, a renamed output folder, a step that no longer writes what the next one reads.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    out = tmp_path_factory.mktemp("dry")
    r = subprocess.run([sys.executable, str(REPO / "tools" / "dry_run.py"), "--root", str(out)],
                       capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0, r.stdout + r.stderr
    return out


def rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def test_every_stage_wrote_its_output(root):
    for folder in ("reference", "spans", "hypothesis", "aligned", "targets", "clips", "manifests", "proc"):
        assert (root / folder).is_dir(), folder
        assert any((root / folder).rglob("*")), folder


def test_the_three_manifests_exist_and_are_not_empty(root):
    for split in ("train", "dev", "test"):
        m = rows(root / "manifests" / f"{split}_manifest.jsonl")
        assert m, split
        for r in m:
            assert set(r) == {"audio_filepath", "duration", "text", "clean", "span_id"}
            assert Path(r["audio_filepath"]).is_file()
            assert r["duration"] > 0


def test_no_target_leaves_the_models_alphabet(root):
    allowed = set("abcdefghijklmnopqrstuvwxyz' ")
    for split in ("train", "dev", "test"):
        for r in rows(root / "manifests" / f"{split}_manifest.jsonl"):
            assert not set(r["text"]) - allowed, r


def test_a_case_group_is_never_in_two_splits(root):
    seen = {}
    for split in ("train", "dev", "test"):
        for r in rows(root / "manifests" / f"{split}_manifest.jsonl"):
            group = r["span_id"].split("_")[0]
            assert seen.setdefault(group, split) == split, group


def test_the_filter_actually_rejected_some_spans(root):
    """The corrupted hypotheses are meant to produce both keeps and drops; if nothing is dropped the
    NED gate is not doing anything."""
    kept = sum(len(rows(root / "manifests" / f"{s}_manifest.jsonl")) for s in ("train", "dev", "test"))
    produced = sum(len(rows(p)) for p in (root / "targets").glob("*.jsonl"))
    assert 0 < kept < produced


def test_every_aligned_row_carries_all_three_models_and_a_window(root):
    for p in (root / "aligned").glob("*.jsonl"):
        for r in rows(p):
            assert {"span_id", "hearing_id", "start_s", "duration_s", "ref_text",
                    "whisper", "hima", "bodhan"} <= set(r)
