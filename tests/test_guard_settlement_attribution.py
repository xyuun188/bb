"""Paper loss guards must see the whole entry, including OKX-synced exits."""

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from db.repositories.trade_repo import TradeRepository
from models.decision import AIDecision
from models.trade import Order, Position
from services.daily_side_performance import DailySidePerformanceService
from services.symbol_side_performance import SymbolSidePerformanceService


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["long", "short"])
async def test_synced_exit_net_by_verified_paper_entry(side):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    now = datetime(2026, 12, 14, 10, tzinfo=UTC)
    model = "ensemble_trader"
    symbol = "SLX/USDT"
    try:
        async with engine.begin() as conn:
            for cls in (Order, AIDecision, Position):
                await conn.run_sync(cls.__table__.create)
        async with sessions.begin() as session:
            session.add(
                AIDecision(
                    id=1,
                    model_name=model,
                    symbol=symbol,
                    action=side,
                    confidence=0.8,
                    is_paper=True,
                    was_executed=True,
                )
            )
            order = dict(
                model_name=model,
                execution_mode="paper",
                symbol=symbol,
                side="buy" if side == "long" else "sell",
                order_type="limit",
                quantity=285,
                decision_id=1,
                status="filled",
                okx_state="filled",
                okx_fill_contracts=285,
            )
            session.add(Order(exchange_order_id="123", **order))
            for ref, changes in [
                ("124", {"execution_mode": "live"}),
                ("125", {"model_name": "other"}),
                ("126", {"okx_fill_contracts": 0}),
                ("127", {"decision_id": None}),
                ("128", {"symbol": "BTC/USDT"}),
                ("129", {"side": "sell" if side == "long" else "buy"}),
            ]:
                session.add(Order(exchange_order_id=ref, **(order | changes)))
            sync = "okx_authoritative_sync"
            legs = [
                (model, "123", 0.11484104, "reconciled"),
                (sync, "123", -1.03944515, "reconciled"),
                (model, "123", -0.9627226, "superseded_position_residual"),
                (sync, "123", 100, "pending"),
                ("other", "123", 100, "reconciled"),
            ]
            legs.extend((sync, str(i), 100, "reconciled") for i in range(124, 131))
            for n, (owner, ref, pnl, state) in enumerate(legs):
                session.add(
                    Position(
                        model_name=owner,
                        execution_mode="paper",
                        symbol=symbol,
                        side=side,
                        quantity=1,
                        entry_price=1,
                        is_open=False,
                        created_at=now - timedelta(days=1),
                        closed_at=now - timedelta(minutes=2),
                        entry_exchange_order_id=ref,
                        close_exchange_order_id=str(900 + n),
                        settlement_status=state,
                        realized_pnl=pnl,
                    )
                )
        options = dict(session_factory=sessions, model_name=model, clock=lambda: now)
        daily = DailySidePerformanceService(**options)
        for report in (await daily.state("paper"), await daily.multiday_state("paper")):
            assert report[side]["count"] == report[side]["losses"] == 1
            assert report[side]["pnl"] == pytest.approx(-0.92460411, abs=1e-6)
        profiles = await SymbolSidePerformanceService(**options).recent("paper")
        assert profiles[f"{symbol}|{side}"]["avg_pnl"] == pytest.approx(-0.92460411)
        assert (await daily.state("live"))[side]["count"] == 0
        async with sessions() as session:
            rows = await TradeRepository(session).get_position_records(
                execution_mode="paper", model_name=model
            )
            assert len(rows) == 2

        # The background entry snapshot must agree with the standalone review,
        # without admitting unverified sync rows, live trades or superseded legs.
        from services.daily_performance_service import DailyPerformanceService
        from services.strategy_context_performance import StrategyContextPerformanceService

        context = StrategyContextPerformanceService(
            session_factory=sessions,
            model_name=model,
            daily_performance=DailyPerformanceService(clock=lambda: now),
            daily_side_performance=daily,
            symbol_side_performance=SymbolSidePerformanceService(**options),
        )
        snapshot = await context.recent("paper")
        assert snapshot["multiday_side_perf"][side]["pnl"] == pytest.approx(-0.92460411, abs=1e-6)
        assert snapshot["today_side_perf"] == await daily.state("paper")
        assert snapshot["symbol_side_perf"] == profiles
        assert snapshot["daily_perf"]["today_realized_pnl"] == pytest.approx(-0.92460411)
        assert (await context.recent("live"))["multiday_side_perf"][side]["count"] == 0

        # Three small winners bring this instrument to its four-entry threshold.
        # Ignoring the verified sync exit reverses the sign and permits another trade.
        async with sessions.begin() as session:
            for n in range(3):
                session.add(
                    Position(
                        model_name=model,
                        execution_mode="paper",
                        symbol=symbol,
                        side=side,
                        quantity=1,
                        entry_price=1,
                        is_open=False,
                        created_at=now - timedelta(hours=2),
                        closed_at=now - timedelta(minutes=20 + n),
                        entry_exchange_order_id=str(500 + n),
                        close_exchange_order_id=str(600 + n),
                        settlement_status="reconciled",
                        realized_pnl=0.1,
                    )
                )
        # A floating gain larger than the settled loss must not reopen this side.
        async with sessions.begin() as session:
            session.add(
                Position(
                    model_name=model,
                    execution_mode="paper",
                    symbol=symbol,
                    side=side,
                    quantity=1,
                    entry_price=10,
                    is_open=True,
                    created_at=now - timedelta(minutes=1),
                    entry_exchange_order_id="700",
                    unrealized_pnl=2.0,
                )
            )
        snapshot = await context.recent("paper")
        day = snapshot["daily_perf"]
        assert day["open_unrealized_pnl"] == 2.0
        assert day["today_realized_pnl"] == pytest.approx(-0.62460411, abs=1e-6)
        assert day["today_total_pnl"] == pytest.approx(1.37539589, abs=1e-6)
        assert snapshot["multiday_side_perf"][side]["count"] == 4
        from services.daily_performance_service import DailyPerformanceService

        # Standalone daily telemetry and the unified entry snapshot must agree
        # on verified close ownership and fee-after PnL, while keeping open PnL
        # separate from the closed-trade sample.
        standalone = await DailyPerformanceService(
            session_factory=sessions, model_name=model, clock=lambda: now
        ).state("paper")
        assert standalone == pytest.approx(day)
        assert standalone["today_realized_pnl"] == pytest.approx(-0.62460411, abs=1e-6)
        assert standalone["open_unrealized_pnl"] == pytest.approx(2.0)

        profile = snapshot["symbol_side_perf"][f"{symbol}|{side}"]
        assert profile["count"] == 4
        assert profile["pnl"] == pytest.approx(-0.62460411, abs=1e-6)
        selection = _select(
            side,
            symbol,
            {
                "strategy_context_performance": _fresh(),
                "paper_training_settlements": _settlements(),
                "symbol_side_performance": snapshot["symbol_side_perf"],
                "side_performance_multiday": snapshot["multiday_side_perf"],
            },
        )
        assert selection["selected_side"] == "neutral"
        assert "direction_support_recent_side_loss" in selection["blocking_reasons"]
        guard = selection["by_side"][side]["recent_side_loss_guard"]
        assert guard["reason"] == "recent_trusted_symbol_side_loss"
        assert guard["training_cohort"]["available"] is True
    finally:
        await engine.dispose()


def _fresh():
    return {"available": True, "status": "fresh", "source": "background_performance_snapshot"}


def _select(side, symbol, strategy):
    from services.entry_direction_support import assess_paper_model_trade_support
    from services.normal_paper_trade import select_normal_paper_trade_side

    row = {
        "source": "local_ml",
        "model_version": "test-v1",
        "decision_eligible": True,
        "horizon_minutes": 30,
        "raw_expected_return_pct": 0.6,
        "objective_expected_return_pct": 0.4,
        "loss_probability": 0.3,
        "return_distribution_contract": {"tail_loss_probability": 0.3},
        "paper_return_quality_governance": {"paper_execution_permission": False},
    }
    opposite = "short" if side == "long" else "long"
    other = {**row, "raw_expected_return_pct": -0.6, "objective_expected_return_pct": -0.8}
    support = assess_paper_model_trade_support(
        {side: {"evidence": [row]}, opposite: {"evidence": [other]}},
        [],
        side,
        execution_cost_pct=0.1,
        strategy_mode=strategy,
        symbol=symbol,
    )
    return select_normal_paper_trade_side({side: support})


def _settlements():
    # A complete read with no previous losses in this model's training cohort.
    return {"status": "complete", "profiles": {}}


@pytest.mark.asyncio
async def test_open_paper_exposure_does_not_compete_with_the_closed_history_limit():
    from sqlalchemy import event

    from services.daily_performance_service import DailyPerformanceService
    from services.strategy_context_performance import StrategyContextPerformanceService

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    now = datetime(2026, 12, 19, 10, tzinfo=UTC)
    model = "ensemble_trader"
    common = dict(
        model_name=model,
        execution_mode="paper",
        symbol="BTC/USDT",
        side="long",
        quantity=1,
        entry_price=1,
        created_at=now - timedelta(days=1),
    )
    try:
        async with engine.begin() as conn:
            for cls in (Order, AIDecision, Position):
                await conn.run_sync(cls.__table__.create)
            await conn.execute(
                Position.__table__.insert(),
                [
                    dict(
                        **common,
                        is_open=False,
                        closed_at=now - timedelta(seconds=i + 1),
                        entry_exchange_order_id=str(1000 + i),
                        close_exchange_order_id=str(2000 + i),
                        settlement_status="reconciled",
                        realized_pnl=1.0 if i < 500 else 100.0,
                    )
                    for i in range(501)
                ],
            )
        async with sessions.begin() as session:
            for owner, mode, pnl in [
                (model, "paper", -3.0),
                (model, "paper", 0.75),
                ("other", "paper", 100.0),
                (model, "live", 200.0),
            ]:
                session.add(
                    Position(
                        **(common | {"model_name": owner, "execution_mode": mode}),
                        is_open=True,
                        unrealized_pnl=pnl,
                    )
                )
        async with sessions() as session:
            closed = await TradeRepository(session).paper_guard_settlements(
                model_name=model, limit=1
            )
            assert len(closed) == 1 and not closed[0].is_open
        statements = []
        event.listen(
            engine.sync_engine, "before_cursor_execute", lambda *args: statements.append(args[2])
        )
        snapshot = await StrategyContextPerformanceService(
            session_factory=sessions,
            model_name=model,
            daily_performance=DailyPerformanceService(clock=lambda: now),
            daily_side_performance=DailySidePerformanceService(clock=lambda: now),
            symbol_side_performance=SymbolSidePerformanceService(clock=lambda: now),
        ).recent("paper")
        assert len(statements) == 1
        assert snapshot["daily_perf"]["open_unrealized_pnl"] == -2.25
        assert snapshot["daily_perf"]["today_total_pnl"] == 497.75
        assert snapshot["daily_perf"]["today_realized_pnl"] == 500
        assert snapshot["multiday_side_perf"]["long"]["count"] == 500
        assert snapshot["symbol_side_perf"]["BTC/USDT|long"]["pnl"] == 500
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["market", "position", "full"])
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("losing", [True, False], ids=["pause", "recover"])
async def test_current_paper_snapshot_overrides_cached_learning_at_selection(scope, side, losing):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from services.trading_service import TradingService, _analysis_scope_context

    def window(negative):
        return {
            side: {
                "count": 30,
                "profit": 6 if negative else 12,
                "loss": 10,
                "pnl": -4 if negative else 2,
                "lookback_days": 5.0,
            }
        }

    # Isolate the whole-side guard: no instrument-level or training-cohort loss.
    cached = {
        "strategy_context_performance": _fresh(),
        "paper_training_settlements": _settlements(),
        "side_performance_multiday": window(not losing),
        "current_production_strategy": {"id": "learned"},
    }
    current = {
        "multiday_side_perf": window(losing),
        "today_side_perf": window(losing),
        "symbol_side_perf": {},
        "paper_training_settlements": _settlements(),
        "daily_perf": {
            "today_total_pnl": -3.0 if losing else 2.0,
            "today_high_water_pnl": 1.0 if losing else 2.0,
        },
    }
    before = _select(side, "BTC/USDT", cached)
    service = TradingService.__new__(TradingService)
    service._strategy_learning_context_cache = {
        "paper": {"created_at": datetime.now(UTC), "context": cached}
    }
    service.entry_position_exposure = SimpleNamespace(context=lambda _: {})
    service.entry_symbol_universe = SimpleNamespace(open_position_group_count=lambda _: 0)
    service._recent_strategy_context_performance_snapshot = lambda _: (current, _fresh())
    service._strategy_context_account_equity = AsyncMock(return_value=200.0)
    service._continuous_model_weight_report = lambda **_: {}
    service._refresh_dynamic_capacity = lambda **kwargs: kwargs["strategy_context"]
    service.strategy_learning_service = object()
    service.strategy_learning_context_wait_timeout_seconds = lambda _: 0.0
    pending = asyncio.get_running_loop().create_future()
    service._start_strategy_learning_context_refresh = lambda **_: pending
    token = _analysis_scope_context.set(scope)
    try:
        result = await service._strategy_mode_context("paper", {}, [])
    finally:
        pending.cancel()
        _analysis_scope_context.reset(token)

    assert result["current_production_strategy"] == {"id": "learned"}
    assert result["strategy_learning_cache_status"] == (
        "stale_timeout" if scope == "full" else "stale_background_refresh"
    )
    after = _select(side, "BTC/USDT", result)
    guard = after["by_side"][side]["recent_side_loss_guard"]
    assert guard["training_cohort"]["available"] is True
    assert guard["training_cohort"]["blocked"] is False
    assert guard["side_blocked"] is losing
    assert guard["blocked"] is losing
    assert before["selected_side"] == (side if losing else "neutral")
    assert after["selected_side"] == ("neutral" if losing else side)
    assert result["side_performance_multiday"] == window(losing)
    assert result["side_performance"] == current["today_side_perf"]
    assert result["symbol_side_performance"] == current["symbol_side_perf"]
    assert result["side_quality"][side]["fee_after_pnl_usdt"] == window(losing)[side]["pnl"]
    assert result["today_total_pnl"] == current["daily_perf"]["today_total_pnl"]
    assert result["today_high_water_pnl"] == current["daily_perf"]["today_high_water_pnl"]
    assert result["drawdown_usdt"] == (4.0 if losing else 0.0)
    assert result["drawdown_pressure"] == pytest.approx(0.02 if losing else 0.0)


@pytest.mark.parametrize("side", ["long", "short"])
def test_recovery_does_not_bypass_missing_training_settlements(side):
    strategy = {
        "strategy_context_performance": _fresh(),
        "side_performance_multiday": {side: {"count": 30, "profit": 12, "loss": 10, "pnl": 2}},
        "paper_training_settlements": None,
    }
    selection = _select(side, "BTC/USDT", strategy)
    guard = selection["by_side"][side]["recent_side_loss_guard"]
    assert guard["side_blocked"] is False
    assert guard["reason"] == "training_settlements_unavailable"
    assert selection["selected_side"] == "neutral"
