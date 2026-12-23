"""The second model answers Amharic messages only. Invented rows."""
import numpy as np

from agridialogue_ai.improved import EmbeddingRouter

EN, AM = "The leaves of my wheat are yellow", "የስንዴ ቅጠሎች ቢጫ ሆነዋል"


def test_amharic_rows_change_amharic_only():
    x, y = np.eye(4)[[0, 1] * 6], ["diagnosis", "market"] * 6
    plain = EmbeddingRouter().fit(x, y)
    both = EmbeddingRouter().fit(x, y, (np.eye(4)[[2, 3] * 6], ["market", "diagnosis"] * 6))
    for v in np.eye(4):
        assert both.route(EN, v) == plain.route(EN, v)
    assert both.route(AM, np.eye(4)[2])["best_guess"] == "market" and both.route(AM, np.eye(4)[3])["best_guess"] == "diagnosis"


def test_amharic_is_never_sure():
    x, y = np.eye(4)[[0, 1] * 6], ["diagnosis", "market"] * 6
    r = EmbeddingRouter().fit(x, y, (x, y)).route(AM, np.eye(4)[0])
    assert r["unsure"] and r["decision_type"] is None
