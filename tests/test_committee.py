import pytest

from src.models.schemas import CommitteeDecision


def test_committee_decision_schema():
    d = CommitteeDecision(
        decision="GO",
        thesis="Strong setup",
        bull_case=["High score"],
        bear_case=["Market risk"],
        capital_allocation_pct=0.75,
    )
    assert d.decision == "GO"
    assert d.capital_allocation_pct == 0.75
