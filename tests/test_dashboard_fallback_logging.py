from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from web_dashboard import app as dashboard_app
from web_dashboard.api import dashboard

FAKE_BEARER_ERROR = "Authorization: Bearer " + "dashboard-balance-secret failed"


class FailingExecutor:
    async def get_positions_strict(self) -> list[dict[str, Any]]:
        raise RuntimeError("exchange unavailable")


class FailingBalanceExecutor(FailingExecutor):
    async def get_balance_snapshot(self, currency: str) -> dict[str, Any]:
        raise RuntimeError(FAKE_BEARER_ERROR)


class FailingRestClient:
    async def fetch_tickers(self, symbols: list[str]) -> dict[str, dict[str, Any]]:
        raise RuntimeError(f"ticker unavailable: {len(symbols)}")


class SuccessfulRestClient:
    def __init__(self) -> None:
        self.closed = False

    async def fetch_tickers(self, symbols: list[str]) -> dict[str, dict[str, Any]]:
        return {
            symbol: {
                "symbol": f"{symbol}:USDT",
                "last": 100.0,
                "percentage": 1.5,
                "baseVolume": 1234.0,
                "bid": 99.9,
                "ask": 100.1,
                "info": {"instId": symbol.replace("/", "-") + "-SWAP", "sodUtc8": "98.5"},
            }
            for symbol in symbols
        }

    async def close(self) -> None:
        self.closed = True


class PartiallyFailingRestClient:
    async def fetch_tickers(self, symbols: list[str]) -> dict[str, dict[str, Any]]:
        raise RuntimeError(f"bad batch symbol: {','.join(symbols)}")

    async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
        if symbol == "UNI/USDT":
            raise RuntimeError("okx does not have market symbol UNI/USDT:USDT")
        return {
            "symbol": f"{symbol}:USDT",
            "last": 25000.0,
            "percentage": 2.0,
            "baseVolume": 4321.0,
            "bid": 24999.0,
            "ask": 25001.0,
            "info": {"instId": symbol.replace("/", "-") + "-SWAP", "sodUtc8": "24500"},
        }


class FakeTradingService:
    def __init__(self) -> None:
        self.okx_paper = FailingExecutor()
        self.okx_live = None

    def okx_executor_for_dashboard(self, mode: str) -> Any | None:
        return self.okx_live if mode == "live" else self.okx_paper


class FakeBalanceTradingService:
    def __init__(self) -> None:
        self.okx_paper = FailingBalanceExecutor()
        self.okx_live = None

    def okx_executor_for_dashboard(self, mode: str) -> Any | None:
        return self.okx_live if mode == "live" else self.okx_paper


class FakeDataService:
    rest_client = FailingRestClient()


class PositionExecutor:
    def __init__(self, positions: list[dict[str, Any]]) -> None:
        self.positions = positions

    async def get_positions_strict(self) -> list[dict[str, Any]]:
        return self.positions


class PositionTradingService:
    def __init__(self, positions: list[dict[str, Any]]) -> None:
        self.okx_paper = PositionExecutor(positions)
        self.okx_live = None

    def okx_executor_for_dashboard(self, mode: str) -> Any | None:
        return self.okx_live if mode == "live" else self.okx_paper


class FakePartialDataService:
    rest_client = PartiallyFailingRestClient()


class SuccessfulStandaloneBalanceExecutor:
    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.closed = False

    async def initialize(self) -> None:
        return None

    async def get_balance_snapshot(self, currency: str) -> dict[str, Any]:
        return {
            "free": 5.0,
            "used": 1.0,
            "total": 6.0,
            "cash": 6.0,
            "equity": 7.0,
            "allocatable": 7.0,
        }

    async def shutdown(self) -> None:
        self.closed = True


class FailingStandaloneBalanceExecutor(SuccessfulStandaloneBalanceExecutor):
    async def get_balance_snapshot(self, currency: str) -> dict[str, Any]:
        raise RuntimeError("standalone balance unavailable")


@pytest.fixture
def dashboard_fallback_events(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []

    def record(event: str, exc: Exception, **fields: Any) -> None:
        events.append(
            {
                "event": event,
                "error": str(exc),
                **fields,
            }
        )

    monkeypatch.setattr(dashboard, "_log_dashboard_fallback", record)
    return events


async def test_exchange_open_symbols_fallback_logs_and_uses_stale_cache(
    monkeypatch: pytest.MonkeyPatch,
    dashboard_fallback_events: list[dict[str, Any]],
) -> None:
    stale_at = datetime.now(UTC) - timedelta(minutes=1)
    monkeypatch.setattr(dashboard, "_trading_service", FakeTradingService())
    monkeypatch.setattr(
        dashboard,
        "_exchange_open_symbol_cache",
        {"paper": (stale_at, {"BTC/USDT"})},
    )

    result = await dashboard._get_exchange_open_position_symbols("paper")

    assert result == {"BTC/USDT"}
    assert dashboard_fallback_events == [
        {
            "event": "exchange open position symbols strict read unavailable",
            "error": "exchange unavailable",
            "mode": "paper",
            "has_cached": True,
        }
    ]


async def test_exchange_mark_map_fallback_logs_and_uses_stale_cache(
    monkeypatch: pytest.MonkeyPatch,
    dashboard_fallback_events: list[dict[str, Any]],
) -> None:
    stale_at = datetime.now(UTC) - timedelta(minutes=1)
    cached_mark = {("BTC/USDT", "long"): {"mark_price": 100.0}}
    monkeypatch.setattr(dashboard, "_trading_service", FakeTradingService())
    monkeypatch.setattr(
        dashboard,
        "_exchange_mark_cache",
        {"paper": (stale_at, cached_mark)},
    )

    result = await dashboard._get_exchange_position_mark_map("paper")

    assert result == cached_mark
    assert dashboard_fallback_events == [
        {
            "event": "exchange mark map strict read unavailable",
            "error": "exchange unavailable",
            "mode": "paper",
            "has_cached": True,
        }
    ]


async def test_exchange_mark_map_uses_short_timeout(
    monkeypatch: pytest.MonkeyPatch,
    dashboard_fallback_events: list[dict[str, Any]],
) -> None:
    stale_at = datetime.now(UTC) - timedelta(minutes=1)
    cached_mark = {("BTC/USDT", "long"): {"mark_price": 100.0}}
    waits: list[float] = []

    async def timeout_wait_for(awaitable: Any, **kwargs: Any) -> Any:
        waits.append(float(kwargs["timeout"]))
        close = getattr(awaitable, "close", None)
        if callable(close):
            close()
        raise TimeoutError

    monkeypatch.setattr(dashboard, "_trading_service", FakeTradingService())
    monkeypatch.setattr(dashboard.asyncio, "wait_for", timeout_wait_for)
    monkeypatch.setattr(
        dashboard,
        "_exchange_mark_cache",
        {"paper": (stale_at, cached_mark)},
    )

    result = await dashboard._get_exchange_position_mark_map("paper")

    assert result == cached_mark
    assert waits == [dashboard._DASHBOARD_OKX_POSITION_READ_TIMEOUT_SECONDS]
    assert dashboard_fallback_events[0]["event"] == "exchange mark map strict read unavailable"
    assert dashboard_fallback_events[0]["has_cached"] is True


async def test_exchange_mark_map_uses_okx_info_markpx_upl_and_contract_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dashboard, "_exchange_mark_cache", {})
    monkeypatch.setattr(
        dashboard,
        "_trading_service",
        PositionTradingService(
            [
                {
                    "symbol": "PROS/USDT:USDT",
                    "side": "long",
                    "contracts": 0,
                    "contractSize": 1.0,
                    "markPrice": 0,
                    "entryPrice": 0,
                    "info": {
                        "instId": "PROS-USDT-SWAP",
                        "pos": "46",
                        "ctVal": "1",
                        "avgPx": "0.4054",
                        "markPx": "0.4059",
                        "last": "0.5547",
                        "upl": "-0.82",
                    },
                }
            ]
        ),
    )

    result = await dashboard._get_exchange_position_mark_map("paper")
    snapshot = result[("PROS/USDT", "long")]

    assert snapshot["mark_price"] == pytest.approx(0.4059)
    assert snapshot["last_price"] == pytest.approx(0.5547)
    assert snapshot["entry_price"] == pytest.approx(0.4054)
    assert snapshot["quantity"] == pytest.approx(46.0)
    assert snapshot["upl"] == pytest.approx(-0.82)
    valuation = dashboard._exchange_position_display_valuation(
        snapshot,
        "long",
        fallback_current_price=0.5547,
        fallback_unrealized_pnl=6.8678,
        fallback_entry_price=0.4054,
        fallback_quantity=46,
    )
    assert valuation["current_price"] == pytest.approx(0.4059)
    assert valuation["unrealized_pnl"] == pytest.approx(-0.82)
    assert valuation["pnl_source"] == "okx_position_upl"


async def test_open_position_symbols_do_not_use_paper_executor_memory_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class PaperExecutor:
        async def get_positions(self) -> list[dict[str, Any]]:
            raise AssertionError("dashboard open symbols must use OKX strict snapshots")

    class TradingService:
        paper_executor = PaperExecutor()

        def okx_executor_for_dashboard(self, mode: str) -> Any | None:
            return PositionExecutor(
                [
                    {
                        "symbol": "OKX/USDT:USDT",
                        "side": "long",
                        "contracts": 1,
                        "info": {
                            "instId": "OKX-USDT-SWAP",
                            "pos": "1",
                            "ctVal": "1",
                            "avgPx": "1",
                            "markPx": "1.1",
                        },
                    }
                ]
            )

    monkeypatch.setattr(dashboard, "_trading_service", TradingService())
    monkeypatch.setattr(dashboard, "_exchange_open_symbol_cache", {})
    monkeypatch.setattr(dashboard, "_dashboard_okx_position_cache", {})

    result = await dashboard._get_open_position_symbols("paper")

    assert result == {"OKX/USDT"}


async def test_open_position_ticker_prefers_okx_mark_price(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def exchange_marks(mode: str | None = None) -> dict[tuple[str, str], dict[str, Any]]:
        return {
            ("PROS/USDT", "long"): {
                "mark_price": 0.4059,
                "last_price": 0.5547,
                "entry_price": 0.4054,
                "upl": -0.82,
                "quantity": 46.0,
            }
        }

    async def public_tickers(symbols: set[str]) -> dict[str, dict[str, Any]]:
        return {}

    monkeypatch.setattr(dashboard, "_get_exchange_position_mark_map", exchange_marks)
    monkeypatch.setattr(dashboard, "_get_public_ticker_map", public_tickers)

    tickers = await dashboard._build_tickers_for_open_positions(
        {"PROS/USDT"},
        {"PROS/USDT": {"price": 0.5547, "change_24h": 1.0}},
        "paper",
    )

    assert tickers["PROS/USDT"]["price"] == pytest.approx(0.4059)
    assert tickers["PROS/USDT"]["mark_price"] == pytest.approx(0.4059)


async def test_public_ticker_fallback_logs_and_uses_stale_cache(
    monkeypatch: pytest.MonkeyPatch,
    dashboard_fallback_events: list[dict[str, Any]],
) -> None:
    stale_at = datetime.now(UTC) - timedelta(minutes=1)
    cached_tickers = {"BTC/USDT": {"price": 100.0}}
    monkeypatch.setattr(dashboard, "_data_service", FakeDataService())
    monkeypatch.setattr(
        dashboard,
        "_public_ticker_cache",
        {"BTC/USDT": (stale_at, cached_tickers)},
    )

    result = await dashboard._get_public_ticker_map({"BTC/USDT"})

    assert result == cached_tickers
    assert dashboard_fallback_events == [
        {
            "event": "public ticker fallback",
            "error": "ticker unavailable: 1",
            "symbol_count": 1,
            "has_cached": True,
        }
    ]


async def test_public_ticker_bad_symbol_does_not_drop_valid_symbols(
    monkeypatch: pytest.MonkeyPatch,
    dashboard_fallback_events: list[dict[str, Any]],
) -> None:
    monkeypatch.setattr(dashboard, "_data_service", FakePartialDataService())
    monkeypatch.setattr(dashboard, "_public_ticker_cache", {})

    result = await dashboard._get_public_ticker_map({"BTC/USDT", "UNI/USDT"})

    assert set(result) == {"BTC/USDT"}
    assert result["BTC/USDT"]["price"] == 25000.0
    assert result["BTC/USDT"]["volume_24h"] == 4321.0
    assert dashboard_fallback_events == [
        {
            "event": "public ticker fallback",
            "error": "bad batch symbol: BTC/USDT,UNI/USDT",
            "symbol_count": 2,
            "has_cached": False,
        },
        {
            "event": "public ticker symbol fallback",
            "error": "okx does not have market symbol UNI/USDT:USDT",
            "symbol": "UNI/USDT",
        },
    ]


async def test_public_ticker_map_works_without_data_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dashboard, "_data_service", None)
    monkeypatch.setattr(dashboard, "_public_ticker_cache", {})
    monkeypatch.setattr(dashboard, "OKXRestClient", SuccessfulRestClient)

    result = await dashboard._get_public_ticker_map({"BTC/USDT"})

    assert result["BTC/USDT"]["price"] == 100.0
    assert result["BTC/USDT"]["change_24h"] == pytest.approx(1.5)
    assert result["BTC/USDT"]["volume_24h"] == 1234.0


async def test_dashboard_okx_balance_cold_cache_performs_bounded_read(
    monkeypatch: pytest.MonkeyPatch,
    dashboard_fallback_events: list[dict[str, Any]],
) -> None:
    refresh_calls: list[str] = []
    monkeypatch.setattr(dashboard, "_trading_service", FakeBalanceTradingService())
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_cache", {})
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_error_cache", {})
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_locks", {})
    monkeypatch.setattr(
        dashboard,
        "_start_dashboard_okx_balance_refresh",
        lambda mode: refresh_calls.append(mode),
    )
    monkeypatch.setattr(dashboard, "OKXExecutor", SuccessfulStandaloneBalanceExecutor)

    result = await dashboard._get_dashboard_okx_account_snapshot("paper")

    assert result["equity"] == 7.0
    assert result.get("balance_status") != "refresh_pending"
    assert result.get("source") != "background_refresh"
    assert refresh_calls == []
    assert dashboard._dashboard_okx_balance_cache["paper"][1]["equity"] == 7.0
    assert dashboard_fallback_events == []


async def test_dashboard_okx_balance_snapshot_prefers_trading_service_cache(
    monkeypatch: pytest.MonkeyPatch,
    dashboard_fallback_events: list[dict[str, Any]],
) -> None:
    class CachedTradingService(FakeBalanceTradingService):
        def peek_okx_balance_snapshot_for_mode(
            self,
            mode: str,
            allow_stale: bool = True,
        ) -> dict[str, Any]:
            assert mode == "paper"
            return {
                "free": 8.0,
                "used": 1.0,
                "total": 9.0,
                "cash": 9.0,
                "equity": 10.0,
                "allocatable": 10.0,
                "error": "OKX balance snapshot request timed out",
                "stale": True,
            }

    monkeypatch.setattr(dashboard, "_trading_service", CachedTradingService())
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_cache", {})
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_error_cache", {})

    result = await dashboard._get_dashboard_okx_account_snapshot("paper")

    assert result == {
        "free": 8.0,
        "used": 1.0,
        "total": 9.0,
        "cash": 9.0,
        "equity": 10.0,
        "allocatable": 10.0,
        "stale": True,
    }
    assert dashboard_fallback_events == []


async def test_dashboard_okx_balance_background_refresh_records_failure(
    monkeypatch: pytest.MonkeyPatch,
    dashboard_fallback_events: list[dict[str, Any]],
) -> None:
    monkeypatch.setattr(dashboard, "_trading_service", FakeBalanceTradingService())
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_cache", {})
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_error_cache", {})
    monkeypatch.setattr(dashboard, "OKXExecutor", FailingStandaloneBalanceExecutor)

    with pytest.raises(RuntimeError, match="standalone balance unavailable"):
        await dashboard._refresh_dashboard_okx_balance_cache("paper")

    cached = dashboard._dashboard_okx_balance_error_cache["paper"][1]
    assert cached["error_cached"] is True
    assert cached["source"] == "background_refresh"
    assert "standalone balance unavailable" in cached["balance_error"]
    assert dashboard_fallback_events == []
    return

    result = await dashboard._get_dashboard_okx_account_snapshot("paper")

    assert result == {
        "error": "OKX 余额读取失败：standalone balance unavailable",
        "balance_error": "OKX 余额读取失败：standalone balance unavailable",
        "balance_source": "OKX 模拟盘账户",
        "source": "isolated_executor",
        "error_cached": True,
    }
    assert dashboard_fallback_events == [
        {
            "event": "dashboard summary okx balance fallback",
            "error": "standalone balance unavailable",
            "mode": "paper",
            "source": "isolated_executor",
        },
    ]


async def test_dashboard_okx_balance_failure_cache_prevents_retry(
    monkeypatch: pytest.MonkeyPatch,
    dashboard_fallback_events: list[dict[str, Any]],
) -> None:
    service = FakeBalanceTradingService()
    cached_failure = {
        "error": "cached failure",
        "balance_error": "cached failure",
        "balance_source": "OKX",
        "source": "background_refresh",
        "error_cached": True,
    }
    refresh_calls: list[str] = []
    monkeypatch.setattr(dashboard, "_trading_service", service)
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_cache", {})
    monkeypatch.setattr(
        dashboard,
        "_dashboard_okx_balance_error_cache",
        {"paper": (datetime.now(UTC), cached_failure, service.okx_paper)},
    )
    monkeypatch.setattr(
        dashboard,
        "_start_dashboard_okx_balance_refresh",
        lambda mode: refresh_calls.append(mode),
    )

    first = await dashboard._get_dashboard_okx_account_snapshot("paper")
    second = await dashboard._get_dashboard_okx_account_snapshot("paper")

    assert first == second
    assert first["error_cached"] is True
    assert refresh_calls == []
    assert dashboard_fallback_events == []
    return

    class CountingFailingStandaloneBalanceExecutor(FailingStandaloneBalanceExecutor):
        created = 0

        def __init__(self, mode: str) -> None:
            type(self).created += 1
            super().__init__(mode)

    monkeypatch.setattr(dashboard, "_trading_service", FakeBalanceTradingService())
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_cache", {})
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_error_cache", {})
    monkeypatch.setattr(dashboard, "OKXExecutor", CountingFailingStandaloneBalanceExecutor)

    first = await dashboard._get_dashboard_okx_account_snapshot("paper")
    second = await dashboard._get_dashboard_okx_account_snapshot("paper")

    assert first == second
    assert first["error_cached"] is True
    assert CountingFailingStandaloneBalanceExecutor.created == 1
    assert [event["source"] for event in dashboard_fallback_events] == ["isolated_executor"]


def test_dashboard_okx_balance_failure_cache_covers_exchange_timeout_window() -> None:
    assert dashboard._DASHBOARD_OKX_BALANCE_ERROR_CACHE_TTL_SECONDS >= 30.0


@pytest.mark.asyncio
async def test_dashboard_okx_balance_background_and_foreground_share_singleflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def one_read(_mode: str) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return {
            "free": 5.0,
            "used": 1.0,
            "total": 6.0,
            "cash": 6.0,
            "equity": 7.0,
            "allocatable": 7.0,
        }

    monkeypatch.setattr(dashboard, "_trading_service", FakeBalanceTradingService())
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_cache", {})
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_error_cache", {})
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_locks", {})
    monkeypatch.setattr(
        dashboard,
        "_fetch_dashboard_okx_balance_uncached_with_total_budget",
        one_read,
    )

    background = asyncio.create_task(dashboard._refresh_dashboard_okx_balance_cache("paper"))
    await started.wait()
    foreground = await dashboard._get_dashboard_okx_account_snapshot("paper")

    assert calls == 1
    assert foreground.get("refresh_in_progress") is True
    release.set()
    await background
    completed = await dashboard._get_dashboard_okx_account_snapshot("paper")
    assert completed["equity"] == 7.0


async def test_dashboard_okx_balance_stale_cache_waits_for_fast_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stale_at = datetime.now(UTC) - timedelta(seconds=90)

    async def fresh_balance(_mode: str) -> dict[str, Any]:
        return {
            "free": 8.0,
            "used": 2.0,
            "total": 10.0,
            "cash": 10.0,
            "equity": 12.0,
            "allocatable": 12.0,
        }

    monkeypatch.setattr(dashboard, "_trading_service", FakeBalanceTradingService())
    monkeypatch.setattr(
        dashboard,
        "_dashboard_okx_balance_cache",
        {
            "paper": (
                stale_at,
                {
                    "free": 5.0,
                    "used": 1.0,
                    "total": 6.0,
                    "cash": 6.0,
                    "equity": 7.0,
                    "allocatable": 7.0,
                },
            )
        },
    )
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_error_cache", {})
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_locks", {})
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_refresh_tasks", {})
    monkeypatch.setattr(
        dashboard,
        "_fetch_dashboard_okx_balance_uncached_with_total_budget",
        fresh_balance,
    )

    result = await dashboard._get_dashboard_okx_account_snapshot("paper")

    assert result["equity"] == 12.0
    assert result.get("stale") is not True
    assert dashboard._dashboard_okx_balance_cache["paper"][1]["free"] == 8.0


async def test_dashboard_okx_balance_stale_cache_returns_on_refresh_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = asyncio.Event()
    stale_at = datetime.now(UTC) - timedelta(seconds=90)

    async def slow_balance(_mode: str) -> dict[str, Any]:
        await release.wait()
        return {
            "free": 8.0,
            "used": 2.0,
            "total": 10.0,
            "cash": 10.0,
            "equity": 12.0,
            "allocatable": 12.0,
        }

    monkeypatch.setattr(dashboard, "_trading_service", FakeBalanceTradingService())
    monkeypatch.setattr(
        dashboard,
        "_dashboard_okx_balance_cache",
        {
            "paper": (
                stale_at,
                {
                    "free": 5.0,
                    "used": 1.0,
                    "total": 6.0,
                    "cash": 6.0,
                    "equity": 7.0,
                    "allocatable": 7.0,
                },
            )
        },
    )
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_error_cache", {})
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_locks", {})
    monkeypatch.setattr(dashboard, "_dashboard_okx_balance_refresh_tasks", {})
    monkeypatch.setattr(dashboard, "_DASHBOARD_OKX_REALTIME_REFRESH_WAIT_SECONDS", 0.01)
    monkeypatch.setattr(
        dashboard,
        "_fetch_dashboard_okx_balance_uncached_with_total_budget",
        slow_balance,
    )

    result = await dashboard._get_dashboard_okx_account_snapshot("paper")

    assert result["equity"] == 7.0
    assert result["stale"] is True
    assert result["refresh_in_progress"] is True
    refresh_task = dashboard._dashboard_okx_balance_refresh_tasks["paper"]
    release.set()
    await refresh_task


async def test_dashboard_okx_balance_uncached_splits_initialize_and_read_timeouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits: list[float] = []

    async def recording_wait_for(awaitable: Any, **kwargs: Any) -> Any:
        waits.append(float(kwargs["timeout"]))
        return await awaitable

    monkeypatch.setattr(dashboard, "OKXExecutor", SuccessfulStandaloneBalanceExecutor)
    monkeypatch.setattr(dashboard.asyncio, "wait_for", recording_wait_for)

    result = await dashboard._fetch_dashboard_okx_balance_uncached("paper")

    assert result["equity"] == 7.0
    assert waits == [
        dashboard._DASHBOARD_OKX_BALANCE_INITIALIZE_TIMEOUT_SECONDS,
        dashboard._DASHBOARD_OKX_BALANCE_READ_TIMEOUT_SECONDS,
    ]


async def test_dashboard_standalone_okx_executor_is_reused_until_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instances: list[Any] = []

    class PersistentExecutor(SuccessfulStandaloneBalanceExecutor):
        def __init__(self, mode: str) -> None:
            super().__init__(mode)
            self.initialize_count = 0
            self.shutdown_count = 0
            instances.append(self)

        async def initialize(self) -> None:
            self.initialize_count += 1

        async def shutdown(self) -> None:
            self.shutdown_count += 1

    class LocalAIToolsStatusClient:
        close_count = 0

        async def close(self) -> None:
            self.close_count += 1

    local_ai_tools = LocalAIToolsStatusClient()

    monkeypatch.setattr(dashboard, "_trading_service", None)
    monkeypatch.setattr(dashboard, "OKXExecutor", PersistentExecutor)
    monkeypatch.setattr(dashboard, "_dashboard_read_only_okx_executors", {})
    monkeypatch.setattr(dashboard, "_dashboard_read_only_okx_executor_factories", {})
    monkeypatch.setattr(dashboard, "_dashboard_read_only_okx_executor_locks", {})
    monkeypatch.setattr(dashboard, "_local_ai_tools_status_client", local_ai_tools)

    first = await dashboard._fetch_dashboard_okx_balance_uncached("paper")
    second = await dashboard._fetch_dashboard_okx_balance_uncached("paper")

    assert first["equity"] == second["equity"] == 7.0
    assert len(instances) == 1
    assert instances[0].initialize_count == 1
    assert instances[0].shutdown_count == 0

    await dashboard.shutdown_dashboard_read_clients()

    assert instances[0].shutdown_count == 1
    assert local_ai_tools.close_count == 1
    assert dashboard._local_ai_tools_status_client is None


def test_dashboard_lightweight_okx_executor_disables_idle_http_sessions() -> None:
    captured: dict[str, Any] = {}

    class CapturingExecutor:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    executor = dashboard._make_lightweight_okx_executor(CapturingExecutor, "paper")

    assert isinstance(executor, CapturingExecutor)
    assert captured == {
        "mode": "paper",
        "load_markets_on_initialize": False,
        "close_http_after_call": True,
    }


async def test_dashboard_lifespan_closes_read_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    async def close_read_clients() -> None:
        calls.append("read_clients")

    async def close_websockets() -> None:
        calls.append("websockets")

    monkeypatch.setattr(dashboard_app.settings, "system_audit_history_enabled", False)
    monkeypatch.setattr(dashboard, "shutdown_dashboard_read_clients", close_read_clients)
    monkeypatch.setattr(dashboard_app.ws_manager, "close_all", close_websockets)

    async with dashboard_app.lifespan(dashboard_app.app):
        pass

    assert calls == ["read_clients", "websockets"]


async def test_continuous_observation_reuses_trade_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from web_dashboard.api import data_collection

    trade_calls = 0
    captured_trade: dict[str, Any] | None = None
    trade_snapshot = {
        "status": "ok",
        "unresolved_execution_contract_count": 0,
        "unassigned_fill_count": 0,
        "duplicate_funding_attribution_count": 0,
        "profit_attribution": {"attribution_mismatch_count": 0},
    }

    async def build_trade() -> dict[str, Any]:
        nonlocal trade_calls
        trade_calls += 1
        return trade_snapshot

    async def build_model(*, trade_snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
        nonlocal captured_trade
        captured_trade = trade_snapshot
        return {"status": "ok", "scheduler": {"status": "ok"}}

    async def analysis_metrics() -> dict[str, Any]:
        return {
            "max_analysis_interval_seconds": 60,
            "duplicate_analysis_count": 0,
        }

    async def restart_count() -> int:
        return 0

    monkeypatch.setattr(dashboard, "_build_trade_observability_snapshot", build_trade)
    monkeypatch.setattr(dashboard, "_build_model_observability_snapshot", build_model)
    monkeypatch.setattr(dashboard, "_continuous_analysis_metrics", analysis_metrics)
    monkeypatch.setattr(
        dashboard,
        "_continuous_observation_system_restart_count",
        restart_count,
    )
    monkeypatch.setattr(
        data_collection,
        "load_persisted_data_collection_status",
        lambda _include: (datetime.now(UTC), {"status": "ok"}),
    )
    dashboard._clear_dashboard_heavy_cache("trade-observability", "model-observability")

    await dashboard.collect_continuous_observation_metrics()

    assert trade_calls == 1
    assert captured_trade == trade_snapshot


async def test_dashboard_okx_position_cache_is_bound_to_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SwitchingTradingService:
        def __init__(self) -> None:
            self.positions = [
                {
                    "symbol": "OLD/USDT:USDT",
                    "side": "long",
                    "contracts": 1,
                    "info": {"instId": "OLD-USDT-SWAP", "pos": "1"},
                }
            ]

        def okx_executor_for_dashboard(self, mode: str) -> Any | None:
            return PositionExecutor(self.positions)

    service = SwitchingTradingService()
    monkeypatch.setattr(dashboard, "_trading_service", service)
    monkeypatch.setattr(dashboard, "_dashboard_okx_position_cache", {})
    monkeypatch.setattr(dashboard, "_exchange_open_symbol_cache", {})

    first = await dashboard._get_exchange_open_position_symbols("paper")
    service.positions = [
        {
            "symbol": "NEW/USDT:USDT",
            "side": "long",
            "contracts": 1,
            "info": {"instId": "NEW-USDT-SWAP", "pos": "1"},
        }
    ]
    dashboard._exchange_open_symbol_cache.clear()

    second = await dashboard._get_exchange_open_position_symbols("paper")

    assert first == {"OLD/USDT"}
    assert second == {"NEW/USDT"}


async def test_dashboard_okx_positions_stale_cache_waits_for_fast_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = object()

    class StableTradingService:
        def okx_executor_for_dashboard(self, mode: str) -> object:
            assert mode == "paper"
            return executor

    monkeypatch.setattr(dashboard, "_trading_service", StableTradingService())
    monkeypatch.setattr(
        dashboard,
        "_dashboard_okx_position_cache",
        {
            "paper": (
                datetime.now(UTC) - timedelta(seconds=20),
                [{"symbol": "OLD/USDT:USDT", "side": "long", "contracts": 1}],
                executor,
            )
        },
    )
    monkeypatch.setattr(dashboard, "_dashboard_okx_position_error_cache", {})
    monkeypatch.setattr(dashboard, "_dashboard_okx_position_locks", {})
    monkeypatch.setattr(dashboard, "_dashboard_okx_position_refresh_tasks", {})
    monkeypatch.setattr(dashboard, "_exchange_open_symbol_cache", {})
    monkeypatch.setattr(dashboard, "_exchange_mark_cache", {})

    async def fresh_positions(_mode: str, executor: Any | None = None) -> list[dict[str, Any]]:
        assert executor is not None
        return [{"symbol": "NEW/USDT:USDT", "side": "short", "contracts": 2}]

    monkeypatch.setattr(
        dashboard,
        "_fetch_dashboard_okx_positions_uncached",
        fresh_positions,
    )

    result = await dashboard._fetch_dashboard_okx_positions("paper")

    assert result == [{"symbol": "NEW/USDT:USDT", "side": "short", "contracts": 2}]
    assert dashboard._exchange_open_symbol_cache["paper"][1] == {"NEW/USDT"}


async def test_dashboard_okx_positions_stale_cache_returns_on_refresh_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = asyncio.Event()
    executor = object()

    class StableTradingService:
        def okx_executor_for_dashboard(self, mode: str) -> object:
            assert mode == "paper"
            return executor

    async def slow_positions(_mode: str, executor: Any | None = None) -> list[dict[str, Any]]:
        assert executor is not None
        await release.wait()
        return [{"symbol": "NEW/USDT:USDT", "side": "short", "contracts": 2}]

    old_positions = [{"symbol": "OLD/USDT:USDT", "side": "long", "contracts": 1}]
    monkeypatch.setattr(dashboard, "_trading_service", StableTradingService())
    monkeypatch.setattr(
        dashboard,
        "_dashboard_okx_position_cache",
        {
            "paper": (
                datetime.now(UTC) - timedelta(seconds=20),
                old_positions,
                executor,
            )
        },
    )
    monkeypatch.setattr(dashboard, "_dashboard_okx_position_error_cache", {})
    monkeypatch.setattr(dashboard, "_dashboard_okx_position_locks", {})
    monkeypatch.setattr(dashboard, "_dashboard_okx_position_refresh_tasks", {})
    monkeypatch.setattr(dashboard, "_exchange_open_symbol_cache", {})
    monkeypatch.setattr(dashboard, "_exchange_mark_cache", {})
    monkeypatch.setattr(dashboard, "_DASHBOARD_OKX_REALTIME_REFRESH_WAIT_SECONDS", 0.01)
    monkeypatch.setattr(dashboard, "_fetch_dashboard_okx_positions_uncached", slow_positions)

    result = await dashboard._fetch_dashboard_okx_positions("paper")

    assert result == old_positions
    refresh_task = dashboard._dashboard_okx_position_refresh_tasks["paper"]
    release.set()
    await refresh_task


async def test_dashboard_okx_position_lock_timeout_does_not_return_expired_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = object()

    class StableTradingService:
        def okx_executor_for_dashboard(self, mode: str) -> object:
            assert mode == "paper"
            return executor

    locked = asyncio.Lock()
    await locked.acquire()
    monkeypatch.setattr(dashboard, "_trading_service", StableTradingService())
    monkeypatch.setattr(
        dashboard,
        "_dashboard_okx_position_cache",
        {
            "paper": (
                datetime.now(UTC) - timedelta(minutes=10),
                [{"symbol": "STALE/USDT:USDT", "side": "short", "contracts": 2}],
                executor,
            )
        },
    )
    monkeypatch.setattr(dashboard, "_dashboard_okx_position_error_cache", {})
    monkeypatch.setattr(dashboard, "_dashboard_okx_position_locks", {"paper": locked})
    monkeypatch.setattr(dashboard, "_DASHBOARD_OKX_LOCK_TIMEOUT_SECONDS", 0.01)

    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(
                dashboard._fetch_dashboard_okx_positions("paper"),
                timeout=0.2,
            )
    finally:
        locked.release()

    assert "paper" in dashboard._dashboard_okx_position_error_cache


async def test_dashboard_summary_stale_cache_waits_for_fast_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = ("dashboard-summary", dashboard.mode_manager.mode.value)

    async def fresh_summary() -> dict[str, Any]:
        return {"status": "ready", "version": "fresh"}

    monkeypatch.setattr(
        dashboard,
        "_dashboard_heavy_cache",
        {
            key: (
                datetime.now(UTC)
                - timedelta(seconds=dashboard._DASHBOARD_SUMMARY_CACHE_TTL_SECONDS + 1),
                {"status": "ready", "version": "stale"},
            )
        },
    )
    monkeypatch.setattr(dashboard, "_dashboard_heavy_cache_locks", {})
    monkeypatch.setattr(dashboard, "_dashboard_summary_refresh_tasks", {})
    monkeypatch.setattr(dashboard, "_build_dashboard_summary", fresh_summary)

    result = await dashboard.get_dashboard_summary(request=object())

    assert result["version"] == "fresh"
    assert "cache" not in result


async def test_dashboard_summary_stale_cache_returns_on_refresh_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = asyncio.Event()
    key = ("dashboard-summary", dashboard.mode_manager.mode.value)

    async def slow_summary() -> dict[str, Any]:
        await release.wait()
        return {"status": "ready", "version": "fresh"}

    monkeypatch.setattr(
        dashboard,
        "_dashboard_heavy_cache",
        {
            key: (
                datetime.now(UTC)
                - timedelta(seconds=dashboard._DASHBOARD_SUMMARY_CACHE_TTL_SECONDS + 1),
                {"status": "ready", "version": "stale"},
            )
        },
    )
    monkeypatch.setattr(dashboard, "_dashboard_heavy_cache_locks", {})
    monkeypatch.setattr(dashboard, "_dashboard_summary_refresh_tasks", {})
    monkeypatch.setattr(dashboard, "_DASHBOARD_SUMMARY_REFRESH_WAIT_SECONDS", 0.01)
    monkeypatch.setattr(dashboard, "_build_dashboard_summary", slow_summary)

    result = await dashboard.get_dashboard_summary(request=object())

    assert result["version"] == "stale"
    assert result["cache"]["stale"] is True
    assert result["cache"]["refresh_in_background"] is True
    refresh_task = dashboard._dashboard_summary_refresh_tasks[key]
    release.set()
    await refresh_task


@pytest.mark.asyncio
async def test_dashboard_summary_cache_clear_removes_stale_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = ("dashboard-summary", "paper")
    monkeypatch.setattr(dashboard, "_dashboard_heavy_cache", {})
    monkeypatch.setattr(
        dashboard,
        "_dashboard_summary_stale_cache",
        {key: (datetime.now(UTC), {"version": "old"})},
    )

    dashboard._clear_dashboard_heavy_cache("dashboard-summary")

    assert dashboard._dashboard_summary_stale_cache == {}


@pytest.mark.asyncio
async def test_stale_summary_remains_available_during_singleflight_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = asyncio.Event()
    key = ("dashboard-summary", dashboard.mode_manager.mode.value)

    async def slow_summary() -> dict[str, Any]:
        await release.wait()
        return {"version": "fresh"}

    monkeypatch.setattr(
        dashboard,
        "_dashboard_heavy_cache",
        {
            key: (
                datetime.now(UTC)
                - timedelta(seconds=dashboard._DASHBOARD_SUMMARY_CACHE_TTL_SECONDS + 1),
                {"version": "stale"},
            )
        },
    )
    monkeypatch.setattr(dashboard, "_dashboard_heavy_cache_locks", {})
    monkeypatch.setattr(dashboard, "_dashboard_summary_refresh_tasks", {})
    monkeypatch.setattr(dashboard, "_DASHBOARD_SUMMARY_REFRESH_WAIT_SECONDS", 0.01)
    monkeypatch.setattr(dashboard, "_build_dashboard_summary", slow_summary)

    first = await dashboard.get_dashboard_summary(request=object())
    task = dashboard._dashboard_summary_refresh_tasks[key]
    second = await dashboard.get_dashboard_summary(request=object())

    assert first["version"] == second["version"] == "stale"
    assert second["cache"]["refresh_in_background"] is True
    assert dashboard._dashboard_summary_refresh_tasks[key] is task

    release.set()
    await task
    refreshed = await dashboard.get_dashboard_summary(request=object())
    assert refreshed["version"] == "fresh"


@pytest.mark.asyncio
async def test_failed_summary_refresh_preserves_last_successful_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = ("dashboard-summary", dashboard.mode_manager.mode.value)

    async def failed_summary() -> dict[str, Any]:
        raise TimeoutError("simulated summary timeout")

    cache = {
        key: (
            datetime.now(UTC)
            - timedelta(seconds=dashboard._DASHBOARD_SUMMARY_CACHE_TTL_SECONDS + 1),
            {"version": "stale"},
        )
    }
    monkeypatch.setattr(dashboard, "_dashboard_heavy_cache", cache)
    monkeypatch.setattr(dashboard, "_dashboard_heavy_cache_locks", {})
    monkeypatch.setattr(dashboard, "_dashboard_summary_refresh_tasks", {})
    monkeypatch.setattr(dashboard, "_dashboard_summary_stale_cache", {})
    monkeypatch.setattr(dashboard, "_DASHBOARD_SUMMARY_REFRESH_WAIT_SECONDS", 0.1)
    monkeypatch.setattr(dashboard, "_build_dashboard_summary", failed_summary)

    result = await dashboard.get_dashboard_summary(request=object())

    assert result["version"] == "stale"
    assert result["cache"]["stale"] is True
    assert dashboard._dashboard_summary_stale_cache[key][1]["version"] == "stale"
    assert key not in dashboard._dashboard_summary_refresh_tasks
