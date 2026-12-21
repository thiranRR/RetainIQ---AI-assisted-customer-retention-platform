from retainiq import tools as t
cid = 1057208      # the highest-risk held-out customer
print(t.score_customer(cid))
print(t.explain_drivers(cid))
print(t.estimate_breakeven(cid, 6))
print(t.check_eligibility(cid, 5000.0, True, False))
print(t.search_policy("Who approves a customer-facing action?")[:1])
print(t.score_customer(1))            # should return an error, not crash

drivers = t.explain_drivers(cid)["drivers"]
assert all("missing" in driver and "description" in driver for driver in drivers)
change_mou = next(driver for driver in drivers if driver["column"] == "change_mou")
assert change_mou["missing"] is True
assert change_mou["description"] == t.FEATURE_NOTES["change_mou"]

default_result = t.estimate_breakeven(cid)
assert default_result["assumed"]["months_protected"] == 6
assert default_result["assumptions"]["months_protected"] == 6

zero_result = t.estimate_breakeven(cid, months_protected=0)
assert zero_result == {
    "error": "months_protected must be a positive integer"
}