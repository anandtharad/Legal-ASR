"""
splits.json decides which hearings are dev and test. The split is by CASE GROUP, because 16 of the
24 hearings are later days of a case already in the corpus; a split by hearing would put the same
case, bench, advocates and party names on both sides and measure memorisation.
"""

from sc_asr.stage_3_process.create_and_filter_manifest import load_splits

HEARINGS = [
    "161132009_2023-12-12",      # test group
    "296862017_2023-11-22",      # test group, day 1
    "296862017_2024-04-16",      # test group, day 2 -- the CSV writes its case number differently
    "479282023_2024-04-23",      # test group
    "129962005_2024-04-02",      # dev group
    "202342022_2023-02-21",      # dev group
    "279352017_2023-11-02",      # train: the electoral bonds matter
    "103822024_2024-03-11",      # train: merged into 279352017
    "118052024_2024-03-15",      # train: merged into 279352017
    "921002023_2024-01-09",      # train
]


def test_both_days_of_one_case_land_in_the_same_split():
    split_of, group_of, _ = load_splits(HEARINGS)
    assert split_of["296862017_2023-11-22"] == split_of["296862017_2024-04-16"] == "test"
    assert group_of["296862017_2023-11-22"] == group_of["296862017_2024-04-16"]


def test_the_electoral_bonds_hearings_are_merged_into_one_group():
    """103822024's case number is literally "MA 486/2024 in W.P.(C) No. 880/2017", which is
    279352017's, so the three prefixes are one case and must not be split."""
    _, group_of, _ = load_splits(HEARINGS)
    groups = {group_of[h] for h in ("279352017_2023-11-02", "103822024_2024-03-11", "118052024_2024-03-15")}
    assert len(groups) == 1


def test_no_case_group_appears_in_two_splits():
    split_of, group_of, _ = load_splits(HEARINGS)
    by_group = {}
    for h in HEARINGS:
        by_group.setdefault(group_of[h], set()).add(split_of[h])
    assert all(len(s) == 1 for s in by_group.values())


def test_an_unlisted_hearing_defaults_to_train():
    """The safe direction: a newly added hearing dilutes training instead of contaminating the test set."""
    split_of, _, _ = load_splits(["999999999_2025-01-01"])
    assert split_of["999999999_2025-01-01"] == "train"


def test_the_hearing_whose_transcript_does_not_match_its_audio_is_excluded():
    _, _, excluded = load_splits(HEARINGS)
    assert "92872006_2024-01-30" in excluded


def test_dev_and_test_groups_do_not_overlap():
    import json
    from sc_asr.stage_3_process.create_and_filter_manifest import SPLITS
    cfg = json.loads(SPLITS.read_text())
    assert not set(cfg["dev"]) & set(cfg["test"])
