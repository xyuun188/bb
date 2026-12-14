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
    finally:
        await engine.dispose()
