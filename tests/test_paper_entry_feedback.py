"""Regression tests for paper entry feedback and final execution diagnostics."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from services.daily_side_performance import DailySidePerformanceService
from services.entry_direction_support import _recent_side_loss_guard
from services.entry_funnel_diagnostics import classify_entry_funnel_reason
from services.symbol_side_performance import SymbolSidePerformanceService

NOW = datetime(2026, 12, 12, 14, 26, 58, tzinfo=UTC)


def leg(entry, pnl, minutes=1, **overrides):
    data = dict(
        symbol="OP/USDT",
        side="short",
        model_name="ensemble_trader",
        execution_mode="paper",
        entry_exchange_order_id=str(entry),
        close_exchange_order_id=f"close-{entry}-{minutes}",
        okx_pos_id="reused",
        realized_pnl=pnl,
        created_at=NOW - timedelta(hours=3, minutes=minutes),
        closed_at=NOW - timedelta(minutes=minutes),
    )
    return SimpleNamespace(**{**data, **overrides})


def test_daily_feedback_nets_only_today_legs_even_for_older_entries():
    service = DailySidePerformanceService(clock=lambda: NOW)
    midnight = NOW.replace(hour=16, minute=0, second=0) - timedelta(days=1)
    opened = NOW - timedelta(days=5)
    rows = [
        leg(1, -50, 1500, created_at=opened, closed_at=midnight - timedelta(microseconds=1)),
        leg(1, 1, 3, created_at=opened, closed_at=midnight),
        leg(1, 1, 2, created_at=opened),
        leg(1, -3, 1, created_at=opened),
        leg(1, 200, is_open=True),
        leg(1, 100, settlement_status="settlement_unresolved"),
    ]
    today = service.build(reversed(rows))["short"]
    assert today == service.build([leg(1, -1)])["short"]
    assert today["count"] == today["losses"] == 1
    assert today["win_rate"] == 0 and today["pnl"] == -1
    assert service.build_window(rows)["short"]["count"] == 0


def test_replay_excludes_later_closes_before_grouping_and_guard_threshold():
    rows = [leg(i, -1, 0) for i in range(29)] + [leg(29, -1, -1), leg(0, 10, -2)]
    svc = DailySidePerformanceService(clock=lambda: NOW)
    window = svc.build_window(rows)
    profiles = SymbolSidePerformanceService(clock=lambda: NOW).build_profiles(rows)
    for sample in [svc.build(rows)["short"], window["short"], profiles["OP/USDT|short"]]:
        assert sample["count"] == 29
        assert sample["pnl"] == -29
    later = DailySidePerformanceService(clock=lambda: NOW + timedelta(minutes=1))
    assert later.build_window(rows)["short"]["count"] == 30
    assert later.build_window(rows)["short"]["pnl"] == -30


def test_strategy_side_quality_does_not_add_today_to_overlapping_history():
    from services.entry_strategy_mode import EntryStrategyModeContextPolicy

    svc = DailySidePerformanceService(clock=lambda: NOW)
    rows = [leg(1, 1), leg(2, -3), leg(3, 2, 1500)]
    today, history = svc.build(rows), svc.build_window(rows)
    quality = EntryStrategyModeContextPolicy._side_quality
    result = quality(today, history)["short"]
    assert result["sample_count"] == 3 and result["fee_after_pnl_usdt"] == 0
    assert result["today_profit_factor"] == pytest.approx(1 / 3)
    assert result["multiday_profit_factor"] == 1
    assert result["production_permission"] is False
    assert quality(today)["short"]["fee_after_pnl_usdt"] == -2
    assert quality(today, svc.build_window([]))["short"]["sample_count"] == 0


def test_split_exits_do_not_trigger_whole_side_pause_early():
    rows = [leg(i, -1) for i in range(22)] + [leg(i % 22, 0.1, i + 2) for i in range(28)]
    service = DailySidePerformanceService(clock=lambda: NOW)
    for n in (22, 29, 30):
        window = service.build_window(rows + [leg(i, -1) for i in range(22, n)])
        assert window["short"]["count"] == n
        assert window["short"]["pnl"] == pytest.approx(2.8 - n)
        assert window["short"]["losses"] == n
        assert window["short"]["profit"] == 0
        strategy = {
            "side_performance_multiday": window,
            "strategy_context_performance": {
                "available": True,
                "status": "fresh",
                "source": "background_performance_snapshot",
            },
        }
        guard = _recent_side_loss_guard(strategy_mode=strategy, side="short", symbol="BTC/USDT")
        assert guard["side_blocked"] is (n >= 30)


def test_symbol_distribution_nets_legs_before_counting_and_preserves_latest_close():
    rows = [leg("2,1", 1.2, 4), leg("1|2", -2), leg("3", 0.3, 3)]
    rows += [leg("3", 100, settlement_status="settlement_unresolved"), leg("3", 50, 11000)]
    for ordered in (rows, reversed(rows)):
        profiles = SymbolSidePerformanceService(clock=lambda: NOW).build_profiles(ordered)
        for key in ("OP/USDT|short", "OP/USDT|all"):
            p = profiles[key]
            assert p["count"] == p["policy_provenance"]["sample_count"] == 2
            assert p["wins"] == p["losses"] == 1
            assert p["largest_loss"] == -0.8
            assert p["profit_factor"] == 0.375
            assert p["last_closed_at"] == rows[1].closed_at.isoformat()
            assert p["first_closed_at"] == rows[2].closed_at.isoformat()
            assert p["production_permission"] is False


def test_independent_entries_and_live_rows_are_not_merged():
    rows = [
        leg(1, -1),
        leg(1, 0.5),
        leg(1, -1, symbol="BTC/USDT"),
        leg(1, -1, model_name="another"),
        leg(1, -1, side="long"),
        leg(1, -1, execution_mode="live"),
        leg(1, -1, execution_mode="live"),
        leg(1, 20, close_exchange_order_id=None),
        leg(1, 10, is_open=True),
    ]
    window = DailySidePerformanceService(clock=lambda: NOW).build_window(rows)
    assert window["short"]["count"] == 5
    assert window["short"]["pnl"] == -4.5
    assert window["long"]["count"] == 1


def test_failed_paper_instrument_probe_outranks_incidental_opinion_conflict():
    raw = {
        "market_entry_instrument_recheck": {"available": False, "mode": "paper"},
        "opinions": [{"reason": "direction_conflict"}],
    }
    args = dict(raw=raw, action="long", has_order=False)
    assert classify_entry_funnel_reason(**args, was_executed=False) == "execution_blocked"
    assert classify_entry_funnel_reason(**args, was_executed=True) is None
    raw["market_entry_instrument_recheck"]["available"] = True
    assert classify_entry_funnel_reason(**args, was_executed=False) == "direction_conflict"
