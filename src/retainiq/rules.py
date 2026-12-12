"""Deterministic business rules: cost, break-even and eligibility.

The LLM never computes these numbers. It calls these functions as tools.
All defaults are ASSUMPTIONS from the assignment, not measured values.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class MessagePlan:
    message_cost: float = 0.05      # $ per message sent
    credit_value: float = 10.0      # $ loyalty credit
    credit_takeup: float = 0.10     # share of recipients who redeem the credit
    contribution_margin: float = 0.60   # ASSUMED, unsourced

    @property
    def cost_per_contact(self) -> float:
        return self.message_cost + self.credit_takeup * self.credit_value


def campaign_cost(n_contacted: int, plan: MessagePlan = MessagePlan()) -> float:
    """Total cost of contacting n customers (staff and platform costs excluded)."""
    if n_contacted < 0:
        raise ValueError("n_contacted must be >= 0")
    return n_contacted * plan.cost_per_contact


def net_contribution(n_contacted, extra_kept, monthly_revenue, months_protected,
                     plan: MessagePlan = MessagePlan()) -> float:
    """Contribution protected by saves minus campaign cost."""
    protected = extra_kept * monthly_revenue * plan.contribution_margin * months_protected
    return protected - campaign_cost(n_contacted, plan)


def breakeven_save_rate(chance_of_leaving, monthly_revenue, months_protected,
                        plan: MessagePlan = MessagePlan()) -> float:
    """Share of would-be leavers that must be kept for the action to pay.

    Returns a value that can exceed 1.0, meaning it cannot break even.
    """
    if chance_of_leaving <= 0:
        raise ValueError("chance_of_leaving must be > 0")
    value_per_save = monthly_revenue * plan.contribution_margin * months_protected
    return plan.cost_per_contact / (chance_of_leaving * value_per_save)


def is_eligible(customer: dict, budget_left: float, plan: MessagePlan = MessagePlan(),
                contact_consent: bool = True, contacted_recently: bool = False):
    """Return (eligible, reason). Rules are deterministic and auditable."""
    if not contact_consent:
        return False, "no contact consent"
    if contacted_recently:
        return False, "contacted too recently"
    if budget_left < plan.cost_per_contact:
        return False, "budget exhausted"
    return True, "eligible"
