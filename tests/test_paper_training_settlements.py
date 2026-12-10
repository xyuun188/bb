from datetime import UTC, datetime, timedelta

import pytest

from services.paper_training_settlements import (
    CROSS_SYMBOL_WINDOW_START,
    TAKE_PROFIT_DISTANCE_FIX_DEPLOYED_AT,
    TAKE_PROFIT_LOCK_FIX_DEPLOYED_AT,
    _settled_model_versions,
    build_training_profiles,
    training_feedback,
)

# Kept well after the take-profit lock fix so every settlement in this file
# falls inside the window the cross-symbol guard reads.
NOW = datetime(2026, 12, 10, 18, tzinfo=UTC)


def _row(i, **changes):
    return {
        "id": i, "symbol": f"SYM{i}/USDT", "side": "long", "version": "model1",
        "horizon": 240, "closed": NOW - timedelta(minutes=30), "pnl": -2.0,
        **changes,
    }


def _feedback(rows, **kwargs):
    params = {"side": "long", "version": "model1", "horizon": 240}
    return training_feedback(build_training_profiles(rows, now=NOW), **(params | kwargs))


def test_correlated_training_losses_follow_the_model_across_symbols_not_other_cohorts():
    rows = [_row(i) for i in range(4)]
    for changes in ({"side": "short"}, {"version": "model2"}, {"horizon": 30}):
        assert not _feedback(rows, **changes)["blocked"]
    assert _feedback(rows)["blocked"]
    repeated = [_row(i, symbol="BTC/USDT") for i in range(8)]
    assert not _feedback(repeated)["blocked"]
    assert not _feedback(rows[:3] + [rows[0]])["blocked"]


def test_training_guard_recovers_and_does_not_use_future_or_expired_settlements():
    rows = [_row(i) for i in range(3)]
    for closed in (NOW + timedelta(seconds=1), NOW - timedelta(days=1, seconds=1)):
        assert not _feedback([*rows, _row(4, closed=closed)])["blocked"]
    assert not _feedback([*rows, _row(4), _row(5, pnl=9.0)])["blocked"]


def test_settlements_closed_before_the_take_profit_lock_fix_do_not_block():
    # Live shape: nine shorts of one model cohort closed before the fix, eight
    # losing symbols, net -12.94 USDT.  They were closed by the former exit
    # policy that harvested nearly the whole position at one stop distance, so
    # they say nothing about whether the fixed policy earns.  Keeping them
    # blocked every new short and the window could never turn positive.
    losing = [_row(i, pnl=-1.44) for i in range(9)]
    before = [
        _row(i, pnl=-1.44, closed=TAKE_PROFIT_LOCK_FIX_DEPLOYED_AT - timedelta(minutes=1))
        for i in range(9)
    ]
    assert _feedback(losing)["blocked"] is True
    assert _feedback(before)["blocked"] is False
    assert _feedback(before)["reason"] == "no_cross_symbol_training_loss"
    # A loss closed after the fix, inside the one-day window, still blocks.
    after = [_row(i, pnl=-2.0) for i in range(4)]
    assert _feedback([*before, *after])["blocked"] is True
    # The audit field shows which window was actually read: the fix instant
    # while it is less than a day old, the rolling one-day window afterwards.
    profiles = build_training_profiles([*before, *after], now=NOW)
    assert profiles["window_start"] == (NOW - timedelta(days=1)).isoformat()
    early = build_training_profiles([], now=CROSS_SYMBOL_WINDOW_START + timedelta(hours=1))
    assert early["window_start"] == CROSS_SYMBOL_WINDOW_START.isoformat()


def test_positions_opened_before_the_take_profit_distance_fix_do_not_block():
    # Live shape: seven shorts opened 12:26-12:37 UTC under the 1:1 target and
    # closed after the 1.5R deploy at 14:31 UTC, net -12.16 USDT.  They were
    # counted as evidence against the 1.5R policy and froze every new short,
    # so no position could ever be opened under the new target.  The exit
    # policy is fixed at entry: judge a settlement by its OPEN time.
    stale = [
        _row(
            i,
            pnl=-1.74,
            opened=TAKE_PROFIT_DISTANCE_FIX_DEPLOYED_AT - timedelta(minutes=1),
            closed=TAKE_PROFIT_DISTANCE_FIX_DEPLOYED_AT + timedelta(hours=1),
        )
        for i in range(7)
    ]
    result = _feedback(stale)
    assert result["blocked"] is False
    assert result["reason"] == "no_cross_symbol_training_loss"
    assert "sample_count" not in result
    # Opened after the fix and losing: still blocks.
    fresh = [_row(i, pnl=-2.0, opened=NOW - timedelta(hours=1)) for i in range(4)]
    assert _feedback([*stale, *fresh])["blocked"] is True
    # Opened after the fix and winning: the cohort is not negative.
    winning = [_row(i, pnl=2.0, opened=NOW - timedelta(hours=1)) for i in range(4)]
    assert not _feedback([*stale, *winning])["blocked"]
    # Rows without an open time keep the close-time bound.
    old_unknown = [_row(i, pnl=-2.0, closed=NOW - timedelta(hours=2)) for i in range(4)]
    assert _feedback(old_unknown)["blocked"] is True


def test_training_guard_uses_net_pnl_across_symbols_instead_of_majority_vote():
    losses = [-6.0, -5.0, -4.5, -3.0, -2.67485666]
    wins = [1.8, 1.8, 1.8, 1.8, 1.8]
    rows = [_row(i, pnl=pnl) for i, pnl in enumerate(losses + wins)]
    result = _feedback(rows)
    assert result["net_usdt"] == pytest.approx(-12.17485666)
    assert result["losing_symbols"] == 5
    assert result["symbol_count"] == 10
    assert result["blocked"] is True
    assert result["reason"] == "cross_symbol_training_loss"
    assert _feedback([*rows, _row(10, pnl=1.0)])["blocked"] is True
    assert _feedback([*rows, _row(10, pnl=15.0)])["blocked"] is False
    assert _feedback([_row(0, pnl=-50), *[_row(i, pnl=1) for i in range(1, 4)]])["blocked"] is False


def test_losses_under_another_training_risk_budget_do_not_block_the_current_budget():
    # Live shape: the short cohort lost under the former 0.5% budget while the
    # channel now sizes training entries at 0.1%.  Those settlements are not
    # evidence about the entries the current budget produces.
    old_cap, new_cap = 0.005, 0.001
    rows = [_row(i, risk_fraction_cap=old_cap) for i in range(4)]

    old = _feedback(rows, risk_fraction_cap=old_cap)
    assert old["blocked"] and old["reason"] == "cross_symbol_training_loss"
    assert old["cohort"] == f"model1|long|240|cap{old_cap:g}"

    current = _feedback(rows, risk_fraction_cap=new_cap)
    assert not current["blocked"]
    assert current["reason"] == "no_cross_symbol_training_loss"
    assert current["cohort"] == f"model1|long|240|cap{new_cap:g}"
    assert "previous_losing_cohort" not in current
    assert "other_family_losing_cohort" not in current

    # Rows without a persisted cap, and invalid caps, form their own bucket.
    assert not _feedback(rows)["blocked"]
    assert not _feedback(
        [_row(i, risk_fraction_cap="bad") for i in range(4)], risk_fraction_cap=new_cap,
    )["blocked"]
    assert not _feedback(
        [_row(i, risk_fraction_cap=None) for i in range(4)], risk_fraction_cap=new_cap,
    )["blocked"]

    # Losses inside the same budget still block, for the same version and for
    # a newer artifact of the same lane.
    same_budget = [_row(i, risk_fraction_cap=new_cap) for i in range(4)]
    assert _feedback(same_budget, risk_fraction_cap=new_cap)["blocked"]
    earlier = "20261120T060000000000Z-11111111"
    newer = "20261120T100000000000Z-33333333"
    previous = [_row(i, version=earlier, risk_fraction_cap=new_cap) for i in range(4)]
    carried = _feedback(previous, version=newer, risk_fraction_cap=new_cap)
    assert carried["reason"] == "previous_version_cross_symbol_training_loss"
    assert carried["previous_losing_cohort"]["cohort"] == (
        f"{earlier}|long|240|cap{new_cap:g}"
    )
    # A previous version's loss under another budget does not carry over.
    previous_old = [_row(i, version=earlier, risk_fraction_cap=old_cap) for i in range(4)]
    assert not _feedback(previous_old, version=newer, risk_fraction_cap=new_cap)["blocked"]
    # The other-family comparison stays inside the same budget as well.
    # The other-family comparison needs a registered artifact version and a
    # current model that has no evidence of its own yet.
    other_old = [
        _row(i, family="local_ai_tools", version=newer, risk_fraction_cap=old_cap)
        for i in range(4)
    ]
    assert not _feedback(
        other_old, version=newer, risk_fraction_cap=new_cap,
    )["blocked"]
    other_same = [
        _row(i, family="local_ai_tools", version=newer, risk_fraction_cap=new_cap)
        for i in range(4)
    ]
    other = _feedback(other_same, version=newer, risk_fraction_cap=new_cap)
    assert other["reason"] == "other_model_family_cross_symbol_training_loss"
    assert other["other_family_losing_cohort"]["cohort"] == (
        f"local_ai_tools|{newer}|long|240|cap{new_cap:g}"
    )


def test_server_settlements_do_not_contaminate_the_local_model_cohort():
    rows = [_row(i, family="local_ai_tools") for i in range(4)]
    assert _feedback(rows, family="local_ai_tools")["blocked"]
    assert not _feedback(rows)["blocked"]
    assert not _feedback(rows, family="local_ai_tools", version="model2")["blocked"]


def test_new_registry_versions_cannot_clear_recent_losses_in_the_same_training_lane():
    earlier = "20261120T060000000000Z-11111111"
    intermediate = "20261120T080000000000Z-22222222"
    current = "20261120T100000000000Z-33333333"
    future = "20261120T120000000000Z-44444444"
    rows = [
        *[_row(i, version=earlier, family="local_ai_tools") for i in range(4)],
        _row(5, version=intermediate, family="local_ai_tools", pnl=4.0),
        *[_row(i, version=future, family="local_ai_tools", pnl=4.0) for i in range(6, 10)],
    ]
    result = _feedback(rows, family="local_ai_tools", version=current)
    assert result["blocked"]
    assert result["reason"] == "previous_version_cross_symbol_training_loss"
    # Rows without a persisted risk cap live in their own budget bucket.
    assert result["previous_losing_cohort"]["cohort"] == (
        f"local_ai_tools|{earlier}|long|240|cap_unknown"
    )
    assert "sample_count" not in result
    for changes in ({"family": "local_ml"}, {"side": "short"}, {"horizon": 30}):
        params = {"family": "local_ai_tools", "version": current} | changes
        assert not _feedback(rows, **params)["blocked"]
    assert not training_feedback(
        build_training_profiles(rows, now=NOW + timedelta(days=1)),
        family="local_ai_tools", version=current, side="long", horizon=240,
    )["blocked"]

    current_wins = [_row(i, version=current, family="local_ai_tools", pnl=2.0) for i in range(10, 14)]
    assert _feedback(rows + current_wins[:3], family="local_ai_tools", version=current)["blocked"]
    assert not _feedback(rows + current_wins, family="local_ai_tools", version=current)["blocked"]
    intermediate_wins = [
        _row(i, version=intermediate, family="local_ai_tools", pnl=2.0) for i in range(14, 17)
    ]
    assert not _feedback(
        rows + intermediate_wins, family="local_ai_tools", version=current,
    )["blocked"]


@pytest.mark.parametrize(("losing_family", "candidate_family"), [
    ("local_ai_tools", "local_ml"), ("local_ml", "local_ai_tools"),
])
def test_unproven_family_cannot_replace_losing_training_exposure(losing_family, candidate_family):
    candidate = "20261117T122054073866Z-1c026b5b"
    profitable = "20261119T080000000000Z-11111111"
    losing = "20261120T080000000000Z-22222222"
    recovered = "20261120T100000000000Z-33333333"
    rows = [
        *[_row(i, version=profitable, family=losing_family, pnl=5.0) for i in range(4)],
        *[_row(i, version=losing, family=losing_family) for i in range(4, 8)],
    ]
    params = {"family": candidate_family, "version": candidate}
    result = _feedback(rows, **params)
    assert result["blocked"]
    assert result["reason"] == "other_model_family_cross_symbol_training_loss"
    assert result["other_family_losing_cohort"]["family"] == losing_family
    assert "sample_count" not in result
    assert not _feedback(rows, **(params | {"side": "short"}))["blocked"]
    assert not _feedback(rows, **(params | {"horizon": 60}))["blocked"]

    wins = [_row(i, version=candidate, family=candidate_family, pnl=1.0) for i in range(8, 12)]
    assert _feedback(rows + wins[:3], **params)["blocked"]
    assert not _feedback(rows + wins, **params)["blocked"]
    recovered_wins = [
        _row(i, version=recovered, family=losing_family, pnl=1.0) for i in range(12, 16)
    ]
    assert not _feedback(rows + recovered_wins, **params)["blocked"]


def test_settlement_uses_frozen_family_version_before_legacy_route_metadata():
    families = ["local_ai_tools"]
    assert _settled_model_versions(families, {"local_ai_tools": "v2"}, "ml", "v1", "v1") == {
        "local_ai_tools": "v2",
    }
    assert _settled_model_versions(families, None, "ml", "v1", "v1") == {"local_ai_tools": "v1"}
    assert _settled_model_versions(families, None, "ml", "v1", "v2") == {}
    assert _settled_model_versions(families, {"local_ai_tools": None}, "ml", "v1", "v1") == {}


@pytest.mark.parametrize("profiles", [None, {"status": "incomplete"}])
def test_missing_settlements_are_not_a_successful_empty_query(profiles):
    assert training_feedback(profiles, version="model1", side="long", horizon=240)["blocked"]
    assert not _feedback([])["blocked"]
