"""The next-question planner on invented rows."""
import numpy as np
import pytest

from agridialogue_ai.improved import SLOTS, NextDetailPlanner

TOPICS = ("soil", "variety", "market")


@pytest.fixture(scope="module")
def planner():
    rng, n = np.random.default_rng(0), 120
    target, none = [TOPICS[i % 3] for i in range(n)], [set()] * n
    vectors = np.array([np.eye(4)[TOPICS.index(t)] for t in target]) + rng.normal(0, .05, (n, 4))
    return NextDetailPlanner().fit(["timing"] * n, ["teff"] * n, none, none, none, [0] * n, vectors, target)


def rank(planner, mentioned=frozenset(), asked=frozenset(), skip=frozenset(), axis=0):
    return planner.rank("timing", "teff", set(mentioned), set(mentioned), set(asked), set(skip), np.eye(4)[axis])


def test_follows_the_text(planner):
    assert [rank(planner, axis=i)[0] for i in range(3)] == list(TOPICS)


def test_skipped_details_never_come_back(planner):
    assert "soil" not in rank(planner, skip={"soil"})
    assert rank(planner, skip=set(SLOTS)) == []


def test_a_mentioned_detail_moves_up_and_none_is_barred(planner):
    before, after = rank(planner, axis=1), rank(planner, mentioned={"market"}, axis=1)
    assert after.index("market") <= before.index("market") and set(before) == set(SLOTS)


def test_unknown_type_crop_and_earlier_crop_question_are_accepted(planner):
    assert planner.rank(None, None, set(), set(), {"crop"}, set(), np.eye(4)[0])[0] == "soil"
