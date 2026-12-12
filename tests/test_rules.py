import pytest
from retainiq.rules import (MessagePlan, campaign_cost, net_contribution,
                            breakeven_save_rate, is_eligible)


def test_cost_per_contact_matches_assignment():
    assert MessagePlan().cost_per_contact == pytest.approx(1.05)


def test_campaign_cost_matches_deck():
    # Deck: 5,110 customers contacted -> about $5,366 per month
    assert campaign_cost(5110) == pytest.approx(5365.5)


def test_net_contribution_sign():
    assert net_contribution(1000, 0, 50, 6) < 0
    assert net_contribution(1000, 100, 50, 6) > 0


def test_breakeven_can_exceed_one():
    assert breakeven_save_rate(0.01, 30, 3) > 1


def test_breakeven_rejects_zero_chance():
    with pytest.raises(ValueError):
        breakeven_save_rate(0, 50, 6)


def test_eligibility_rules():
    ok, _ = is_eligible({}, budget_left=100)
    assert ok
    assert not is_eligible({}, 100, contact_consent=False)[0]
    assert not is_eligible({}, 0.5)[0]
    assert not is_eligible({}, 100, contacted_recently=True)[0]
