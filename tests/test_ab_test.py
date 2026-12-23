import numpy as np
import pandas as pd
import pytest

from listing_assistant.ab_test import evaluate, sellers_per_group

PLAN = {
    "sellers": 2000,
    "smallest_useful_gain": 0.03,
    "permitted_increase_wrong_category": 0.01,
    "permitted_increase_waiting_ms": 50,
}


def test_number_of_sellers_agrees_with_the_textbook():
    # Two groups, 5 % significance, 80 % power, effect of half a standard deviation: 63 per group
    assert sellers_per_group(1.0, 0.5) == 63


def make_events(manual_b=0.2, wrong_b=0.01, waiting_b=30.0, sellers_b=1000) -> pd.DataFrame:
    """2000 sellers with 5 products. Version A needs manual work for 30 % of the products."""
    rng = np.random.default_rng(0)
    n = 5 * 2000
    seller = np.repeat(np.arange(2000), 5)
    is_b = seller < sellers_b
    manual = rng.random(n) < np.where(is_b, manual_b, 0.3)
    wrong = ~manual & (rng.random(n) < np.where(is_b, wrong_b, 0.01))
    return pd.DataFrame(
        {
            "seller": seller,
            "version": np.where(is_b, "B", "A"),
            "product": "p",
            "suggested": np.where(manual, None, np.where(wrong, "rug", "sofa")),
            "category": np.where(wrong, "rug", "sofa"),
            "waited_ms": np.where(is_b, waiting_b, 30.0),
        }
    )


TRUTH = pd.Series({"p": "sofa"})


def test_a_better_version_is_released():
    result = evaluate(make_events(), TRUTH, PLAN)
    assert result["release_b"]
    assert result["manual_work"]["low"] < -0.1 < result["manual_work"]["high"] < 0


@pytest.mark.parametrize(
    ("change", "broken_rule"),
    [
        ({"manual_b": 0.3}, "the gain is significant"),
        ({"manual_b": 0.28}, "the gain is useful"),
        ({"wrong_b": 0.05}, "not more wrong categories"),
        ({"waiting_b": 90.0}, "not slower"),
        ({"sellers_b": 1200}, "the split of the sellers is fair"),
    ],
)
def test_each_rule_can_stop_the_release(change, broken_rule):
    result = evaluate(make_events(**change), TRUTH, PLAN)
    assert not result["rules"][broken_rule] and not result["release_b"]


def test_no_decision_before_the_planned_end():
    with pytest.raises(SystemExit):
        evaluate(make_events().query("seller < 1500"), TRUTH, PLAN)
