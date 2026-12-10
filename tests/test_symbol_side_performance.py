from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from services.symbol_side_performance import SymbolSidePerformanceService


@pytest.mark.asyncio
async def test_symbol_side_performance_builds_observation_only_return_profiles() -> None:
    now = datetime(2026, 6, 9, 12, 0, tzinfo=UTC)
    rows = [
        SimpleNamespace(
            symbol="BTC-USDT", side="long", realized_pnl=-20.0, closed_at=now - timedelta(hours=1)
        ),
        SimpleNamespace(
            symbol="BTC-USDT", side="long", realized_pnl=-10.0, closed_at=now - timedelta(hours=2)
        ),
        SimpleNamespace(
            symbol="BTC-USDT", side="short", realized_pnl=6.0, closed_at=now - timedelta(days=1)
        ),
        SimpleNamespace(
            symbol="BTC-USDT", side="long", realized_pnl=999.0, closed_at=now - timedelta(days=20)
        ),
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

    service = SymbolSidePerformanceService(
        session_factory=session_factory,
        trade_repository_factory=FakeTradeRepository,
        normalize_symbol=lambda symbol: str(symbol or "").replace("-", "/"),
        model_name="ensemble_trader",
        lookback_limit=100,
        lookback_days=7.0,
        clock=lambda: now,
    )

    profiles = await service.recent("paper")

    assert calls == [
        {"execution_mode": "paper", "model_name": "ensemble_trader", "is_open": False, "limit": 100}
    ]
    long_profile = profiles["BTC/USDT|long"]
    assert long_profile["count"] == 2
    assert long_profile["losses"] == 2
    assert long_profile["pnl"] == pytest.approx(-30.0)
    assert long_profile["avg_pnl"] == pytest.approx(-15.0)
    assert long_profile["return_lcb_usdt"] < long_profile["avg_pnl"]
    assert long_profile["profit_factor"] == 0.0
    assert long_profile["largest_loss"] == pytest.approx(-20.0)
    assert long_profile["production_permission"] is False
    assert long_profile["policy_provenance"]["sample_count"] == 2
    assert not any(key.startswith("cooldown") for key in long_profile)
    assert profiles["BTC/USDT|all"]["count"] == 3
    assert profiles["BTC/USDT|all"]["pnl"] == pytest.approx(-24.0)


def test_symbol_side_performance_has_no_time_based_authorization_boundary() -> None:
    now = datetime(2026, 6, 9, 12, 0, tzinfo=UTC)
    service = SymbolSidePerformanceService(clock=lambda: now, lookback_days=7.0)

    profiles = service.build_profiles(
        [
            SimpleNamespace(
                symbol="BTC-USDT",
                side="long",
                realized_pnl=-30.0,
                closed_at=now - timedelta(hours=6),
            )
        ]
    )

    long_profile = profiles["BTC-USDT|long"]
    assert long_profile["count"] == 1
    assert long_profile["return_lcb_usdt"] == pytest.approx(-60.0)
    assert long_profile["production_permission"] is False
    assert not any(key.startswith("cooldown") for key in long_profile)


def test_symbol_side_performance_ignores_positions_opened_before_the_exit_policy_fix() -> None:
    # The per-instrument guard also judged positions that were opened under
    # the former 1:1 take-profit target and merely closed after the fix.
    now = datetime(2026, 12, 10, 18, 0, tzinfo=UTC)
    service = SymbolSidePerformanceService(clock=lambda: now, lookback_days=7.0)
    stale = SimpleNamespace(
        symbol="DOGE/USDT",
        side="short",
        realized_pnl=-1.5,
        created_at=datetime(2026, 12, 9, 12, 30, tzinfo=UTC),
        closed_at=datetime(2026, 12, 9, 14, 40, tzinfo=UTC),
    )
    fresh = SimpleNamespace(
        symbol="DOGE/USDT",
        side="short",
        realized_pnl=-1.5,
        created_at=now - timedelta(hours=2),
        closed_at=now - timedelta(hours=1),
    )

    profiles = service.build_profiles([stale] * 6)
    assert "DOGE/USDT|short" not in profiles

    profiles = service.build_profiles([stale] * 6 + [fresh])
    assert profiles["DOGE/USDT|short"]["count"] == 1
    assert profiles["DOGE/USDT|short"]["pnl"] == pytest.approx(-1.5)


def test_symbol_side_performance_ignores_stale_or_empty_rows() -> None:
    now = datetime(2026, 6, 9, 12, 0, tzinfo=UTC)
    service = SymbolSidePerformanceService(clock=lambda: now, lookback_days=1.0)

    profiles = service.build_profiles(
        [
            SimpleNamespace(
                symbol="ETH/USDT", side="long", realized_pnl=-5.0, closed_at=now - timedelta(days=2)
            ),
            SimpleNamespace(symbol="", side="long", realized_pnl=5.0, closed_at=now),
            SimpleNamespace(symbol="SOL/USDT", side="long", realized_pnl=5.0, closed_at=None),
        ]
    )

    assert profiles == {}
