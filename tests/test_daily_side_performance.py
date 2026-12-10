from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from services.daily_side_performance import DailySidePerformanceService
from services.trading_service import TradingService


@pytest.mark.asyncio
async def test_daily_side_performance_state_splits_today_pnl_by_side() -> None:
    now = datetime(2026, 6, 9, 8, 0, tzinfo=UTC)
    rows = [
        SimpleNamespace(side="long", realized_pnl=10.0, closed_at=now - timedelta(hours=1)),
        SimpleNamespace(side="long", realized_pnl=-4.0, closed_at=now),
        SimpleNamespace(side="short", realized_pnl=6.0, closed_at=now),
        SimpleNamespace(side="short", realized_pnl=-2.0, closed_at=now - timedelta(hours=2)),
        SimpleNamespace(side="long", realized_pnl=100.0, closed_at=now - timedelta(days=2)),
        SimpleNamespace(side="short", realized_pnl=5.0, closed_at=None),
    ]
    calls: list[dict[str, Any]] = []

    class FakeTradeRepository:
        def __init__(self, _session: object) -> None:
            pass

        async def get_position_records(self, **kwargs: Any) -> list[Any]:
            calls.append(kwargs)
            return rows

    @asynccontextmanager
    async def session_factory():
        yield object()

    service = DailySidePerformanceService(
        session_factory=session_factory,
        trade_repository_factory=FakeTradeRepository,
        model_name="ensemble_trader",
        clock=lambda: now,
    )

    state = await service.state("paper")

    assert calls == [
        {
            "execution_mode": "paper",
            "model_name": "ensemble_trader",
            "is_open": False,
            "limit": 5000,
        }
    ]
    assert state["long"]["count"] == 2
    assert state["long"]["wins"] == 1
    assert state["long"]["losses"] == 1
    assert state["long"]["pnl"] == pytest.approx(6.0)
    assert state["long"]["avg_pnl"] == pytest.approx(3.0)
    assert state["long"]["win_rate"] == pytest.approx(0.5)
    assert state["short"]["count"] == 2
    assert state["short"]["pnl"] == pytest.approx(4.0)
    assert state["short"]["profit"] == pytest.approx(6.0)
    assert state["short"]["loss"] == pytest.approx(2.0)


def test_multiday_window_ignores_positions_opened_before_the_exit_policy_fix() -> None:
    # Live shape: every short in the five-day window was opened before the
    # 1.5R take-profit fix and closed under the former 1:1 target (103 trades,
    # net -32.16 USDT).  They paused every new short while no position had
    # yet been opened under the new target.
    now = datetime(2026, 12, 10, 18, 0, tzinfo=UTC)
    service = DailySidePerformanceService(clock=lambda: now)
    stale = SimpleNamespace(
        side="short",
        realized_pnl=-1.5,
        created_at=datetime(2026, 12, 9, 12, 30, tzinfo=UTC),
        closed_at=datetime(2026, 12, 9, 14, 40, tzinfo=UTC),
    )
    fresh_loss = SimpleNamespace(
        side="short",
        realized_pnl=-2.0,
        created_at=now - timedelta(hours=3),
        closed_at=now - timedelta(hours=1),
    )
    fresh_win = SimpleNamespace(
        side="short",
        realized_pnl=3.0,
        created_at=now - timedelta(hours=3),
        closed_at=now - timedelta(hours=1),
    )

    stale_only = service.build_window([stale] * 40)
    assert stale_only["short"]["count"] == 0
    assert stale_only["short"]["pnl"] == 0.0

    mixed = service.build_window([stale] * 40 + [fresh_loss] * 2 + [fresh_win])
    assert mixed["short"]["count"] == 3
    assert mixed["short"]["pnl"] == pytest.approx(-1.0)

    # A row without an open time keeps the close-time bound.
    unknown_open = SimpleNamespace(
        side="short", realized_pnl=-2.0, closed_at=now - timedelta(hours=1)
    )
    assert service.build_window([unknown_open])["short"]["count"] == 1


def test_daily_side_performance_build_returns_empty_buckets_without_today_rows() -> None:
    now = datetime(2026, 6, 9, 8, 0, tzinfo=UTC)
    service = DailySidePerformanceService(clock=lambda: now)

    state = service.build(
        [
            SimpleNamespace(
                side="long",
                realized_pnl=10.0,
                closed_at=now - timedelta(days=3),
            )
        ]
    )

    assert state["long"]["count"] == 0
    assert state["long"]["pnl"] == 0.0
    assert state["long"]["win_rate"] == 0.0
    assert state["short"]["count"] == 0


@pytest.mark.asyncio
async def test_trading_service_today_side_performance_delegates_to_service() -> None:
    service = object.__new__(TradingService)
    calls: list[str] = []

    class FakeDailySidePerformance:
        async def state(self, mode: str):
            calls.append(mode)
            return {"long": {"pnl": 1.0}, "short": {"pnl": -1.0}}

    service.daily_side_performance_service = FakeDailySidePerformance()

    assert await service._today_side_performance("paper") == {
        "long": {"pnl": 1.0},
        "short": {"pnl": -1.0},
    }
    assert calls == ["paper"]
