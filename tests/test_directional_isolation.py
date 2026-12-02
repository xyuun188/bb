from __future__ import annotations

import pytest

from services.directional_isolation import (
    MIN_SIDE_EXPECTANCY_OBSERVATIONS,
    effective_isolated_sides,
    isolated_entry_sides,
    measured_side_expectancy,
    sides_isolated_by_evidence,
)


def _rows(side: str, value: float, count: int) -> list[dict]:
    return [
        {"side": side, "fee_after_return_pct": value} for _ in range(count)
    ]


def test_empty_configuration_isolates_nothing() -> None:
    assert isolated_entry_sides(None) == set()
    assert isolated_entry_sides("") == set()
    assert isolated_entry_sides("   ") == set()


def test_unknown_side_names_are_dropped() -> None:
    assert isolated_entry_sides("long,sideways,bogus") == {"long"}
    assert isolated_entry_sides("LONG SHORT") == {"long", "short"}
    assert isolated_entry_sides(["long", "", None, "nope"]) == {"long"}


def test_a_side_needs_enough_samples_before_it_is_judged() -> None:
    short_sample = _rows("long", -1.0, MIN_SIDE_EXPECTANCY_OBSERVATIONS - 1)
    stats = measured_side_expectancy(short_sample)["long"]
    assert stats["sample_count"] == MIN_SIDE_EXPECTANCY_OBSERVATIONS - 1
    assert stats["sufficient"] is False
    assert stats["negative_expectancy"] is False
    assert sides_isolated_by_evidence(short_sample)["blocked_sides"] == []


def test_a_proven_negative_side_is_isolated_and_a_profitable_one_is_not() -> None:
    rows = _rows("long", -0.05, 40) + _rows("short", 0.08, 40)
    result = sides_isolated_by_evidence(rows)
    assert result["blocked_sides"] == ["long"]
    assert result["per_side"]["short"]["negative_expectancy"] is False
    assert result["per_side"]["long"]["mean_pct"] == pytest.approx(-0.05)


def test_a_flat_side_is_not_isolated() -> None:
    # Exactly break-even after fees has not been shown to lose money.
    stats = measured_side_expectancy(_rows("long", 0.0, 40))["long"]
    assert stats["sufficient"] is True
    assert stats["mean_pct"] == 0.0
    assert stats["negative_expectancy"] is False
    assert sides_isolated_by_evidence(_rows("long", 0.0, 40))["blocked_sides"] == []


def test_a_noisy_negative_side_still_isolates() -> None:
    # Dispersion is irrelevant to the predicate: enough samples and a negative
    # fee-after mean is what isolates a side.
    rows = [
        {"side": "long", "fee_after_return_pct": value}
        for value in ([-0.2] * 49 + [8.0])
    ]
    stats = measured_side_expectancy(rows)["long"]
    assert stats["mean_pct"] < 0.0
    assert stats["sufficient"] is True
    assert stats["negative_expectancy"] is True
    assert sides_isolated_by_evidence(rows)["blocked_sides"] == ["long"]


def test_operator_switch_is_never_unblocked_by_evidence() -> None:
    rows = _rows("long", -0.05, 40) + _rows("short", 0.08, 40)
    result = effective_isolated_sides("short", rows)
    assert result["blocked_sides"] == ["long", "short"]
    assert result["configured_sides"] == ["short"]
    assert result["evidence_sides"] == ["long"]


def test_missing_evidence_leaves_both_directions_trading() -> None:
    result = effective_isolated_sides("", [])
    assert result["blocked_sides"] == []
    assert result["per_side"]["long"]["sufficient"] is False
    assert result["per_side"]["short"]["sufficient"] is False


def test_malformed_rows_are_ignored() -> None:
    rows = [None, "x", 7, {"side": "sideways", "fee_after_return_pct": 1.0}]
    stats = measured_side_expectancy(rows)
    assert stats["long"]["sample_count"] == 0
    assert stats["short"]["sample_count"] == 0
    assert stats["long"]["negative_expectancy"] is False