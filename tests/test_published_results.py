"""
Regression test on the committed runs in results/: re-score every saved prediction file and check
the numbers still match the README. If the scorer, the normaliser or a prediction file changes,
these fail, so a published figure can never drift silently.

Re-scoring is done by sc_asr.stage_4_train.compare_runs, the same code the README table comes from.
"""

import json

import pytest

from sc_asr.stage_4_train.compare_runs import RESULTS, scores

# run -> checkpoint -> (test all, test clean, LibriSpeech as a multiple of the base model)
README = {
    "wide-adapter": {
        "base/base":       (0.14175, 0.09565, 1.00),
        "lora/saved-best": (0.08330, 0.04130, 1.40),
        "lora/avg-top3":   (0.08078, 0.03931, 1.40),
    },
    "clean-adapter": {
        "base/base":       (0.14175, 0.09565, 1.00),
        "lora/saved-best": (0.09914, 0.04926, 1.36),
        "lora/avg-top3":   (0.08993, 0.04528, 1.62),
    },
    "clean-full-and-peft-lora": {
        "base/base":       (0.14175, 0.09565, 1.00),
        "full/saved-best": (0.10732, 0.05618, 2.48),
        "full/avg-top3":   (0.10492, 0.05396, 2.41),
        "lora/saved-best": (0.11581, 0.05841, 6.60),
        "lora/avg-top3":   (0.11242, 0.05945, 7.34),
    },
}


@pytest.fixture(scope="module")
def rescored():
    return {run.name: scores(run) for run in RESULTS.iterdir()
            if run.is_dir() and scores(run) is not None}


def test_every_run_in_the_readme_is_in_results(rescored):
    assert set(README) <= set(rescored)


@pytest.mark.parametrize("run, checkpoint", [(r, c) for r, cs in README.items() for c in cs])
def test_rescoring_the_saved_predictions_reproduces_the_readme(rescored, run, checkpoint):
    want_all, want_clean, want_ls = README[run][checkpoint]
    got_all, got_clean, got_ls, _ = rescored[run][checkpoint]
    assert round(got_all, 5) == want_all
    assert round(got_clean, 5) == want_clean
    assert round(got_ls, 2) == want_ls


def test_the_base_model_is_identical_in_every_run(rescored):
    """Every run is scored on the same test set, so the base model's WER must not move between runs."""
    assert len({tuple(round(x, 5) for x in table["base/base"][:2]) for table in rescored.values()}) == 1


def test_the_adapter_beats_full_fine_tuning_and_forgets_less(rescored):
    """The headline claim, checked against the numbers rather than the prose."""
    adapter = rescored["clean-adapter"]["lora/saved-best"]
    full = rescored["clean-full-and-peft-lora"]["full/saved-best"]
    assert adapter[0] < full[0] and adapter[1] < full[1]      # better in domain, all and clean spans
    assert adapter[2] < full[2]                               # and keeps more general English


def test_peft_lora_collapses_on_general_english(rescored):
    """Why LoRA was dropped after round 1: 6.6x the base model's LibriSpeech WER."""
    assert rescored["clean-full-and-peft-lora"]["lora/saved-best"][2] > 6.0


@pytest.mark.parametrize("run", list(README))
def test_every_checkpoint_of_a_run_was_scored_on_the_same_test_set(run):
    """Guards against the one mistake that would invalidate a whole table: a checkpoint evaluated on
    a different set of spans than the others."""
    counts = {}
    for f in (RESULTS / run).glob("predictions/**/*.jsonl"):
        rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
        counts[f.relative_to(RESULTS / run).as_posix()] = (len(rows), sum(r["ref_words"] for r in rows),
                                                           sum(r["clean_band"] for r in rows))
    assert len(set(counts.values())) == 1, counts


@pytest.mark.parametrize("run", list(README))
def test_the_per_span_wer_saved_in_each_prediction_file_is_self_consistent(run):
    """errors / ref_words must equal the saved wer for every span: the files were not edited by hand."""
    from sc_asr import textnorm
    for f in sorted((RESULTS / run).glob("predictions/**/*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            ref, hyp = textnorm.scoring(r["ref"]).split(), textnorm.scoring(r["hyp"]).split()
            assert len(ref) == r["ref_words"], f"{f.name} {r['id']}"
            assert textnorm.edit_distance(ref, hyp) == r["errors"], f"{f.name} {r['id']}"


def test_the_test_spans_come_only_from_the_held_out_case_groups():
    """No training case may appear in the test predictions."""
    from sc_asr.stage_3_process.create_and_filter_manifest import SPLITS
    test_groups = set(json.loads(SPLITS.read_text())["test"])
    rows = [json.loads(x) for x in
            (RESULTS / "wide-adapter" / "predictions" / "base.jsonl").read_text().splitlines() if x.strip()]
    hearings = {r["hearing"] for r in rows}
    assert hearings
    assert {h.split("_")[0] for h in hearings} <= test_groups
