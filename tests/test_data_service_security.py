from __future__ import annotations

import asyncio
import threading
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from core.feature_availability import (
    COMPONENT_AVAILABILITY_VERSION,
    ObservedKlines,
)
from core.market_facts import MARKET_SOURCE_CONSISTENCY_VERSION
from data_feed.feature_vector import build_feature_vector
from services import data_service as data_service_module
from services.data_service import DataService, _merge_late_native_derivatives_facts


def _service() -> DataService:
    service = object.__new__(DataService)
    service._sentiment_cache = {}
    service._headlines_cache = {}
    service._news_items_cache = {}
    service._indicator_snapshot_cache = {}
    service._indicator_snapshot_tasks = {}
    service._indicator_cached_read_tasks = {}
    service._indicator_cached_read_semaphore = asyncio.Semaphore(
        data_service_module.INDICATOR_CACHED_READ_CONCURRENCY
    )
    service._indicator_compute_semaphore = asyncio.Semaphore(
        data_service_module.INDICATOR_COMPUTE_CONCURRENCY
    )
    service._indicator_compute_tasks = set()
    service._indicator_remote_refresh_semaphore = asyncio.Semaphore(
        max(1, int(data_service_module.INDICATOR_REMOTE_REFRESH_CONCURRENCY))
    )
    service._indicator_snapshot_build_semaphore = asyncio.Semaphore(
        max(1, int(data_service_module.INDICATOR_SNAPSHOT_BUILD_CONCURRENCY))
    )
    service._indicator_snapshot_priority_gate = data_service_module._PriorityBuildGate(
        max(1, int(data_service_module.INDICATOR_SNAPSHOT_BUILD_CONCURRENCY))
    )
    service._native_market_snapshot_priority_gate = data_service_module._PriorityBuildGate(
        max(1, int(data_service_module.NATIVE_MARKET_REMOTE_CONCURRENCY))
    )
    service._kline_fetch_tasks = {}
    service._kline_background_refresh_tasks = {}
    service._kline_refresh_scheduled_at = {}
    service._kline_coverage_refresh_task = None
    service._kline_coverage_symbols = []
    service._kline_coverage_index = 0
    service._derivatives_cache = {}
    service._derivatives_refresh_tasks = {}
    service._derivatives_priority_refresh_tasks = {}
    service._ticker_persisted_at = {}
    service._ticker_persist_inflight = set()
    service._ticker_persist_semaphore = asyncio.Semaphore(
        data_service_module.TICKER_PERSIST_CONCURRENCY
    )
    service._available_symbols_cache = []
    service._available_symbols_cache_updated_at = None
    service._available_symbols_refresh_task = None
    service._stopping = False
    return service


def test_late_native_reference_facts_complete_a_timed_out_snapshot() -> None:
    partial = {
        "derivatives_route_status": {
            "completed": ["orderbook"],
            "failed": [],
            "timed_out": ["reference_prices"],
        },
        "derivatives_required_routes": ["orderbook", "reference_prices"],
        "derivatives_snapshot_partial": True,
        "reference_prices_data_available": False,
    }
    native = {
        "reference_prices": {
            "mark_price": 101.0,
            "index_price": 100.5,
            "mark_price_fact": {"price": 101.0},
            "index_price_fact": {"price": 100.5},
            "reference_prices_data_available": True,
        }
    }

    result = _merge_late_native_derivatives_facts(
        partial,
        native,
        required_routes={"orderbook", "reference_prices"},
    )

    assert result["reference_prices_data_available"] is True
    assert result["derivatives_required_data_available"] is True
    assert result["derivatives_snapshot_partial"] is False
    assert result["derivatives_route_status"] == {
        "completed": ["orderbook", "reference_prices"],
        "failed": [],
        "timed_out": [],
    }
    assert result["native_derivatives_late_cache_recheck"] == ["reference_prices"]


def test_late_native_facts_do_not_promote_incomplete_routes() -> None:
    partial = {
        "derivatives_route_status": {
            "completed": [],
            "failed": [],
            "timed_out": ["reference_prices"],
        },
        "derivatives_snapshot_partial": True,
    }

    result = _merge_late_native_derivatives_facts(
        partial,
        {"reference_prices": {"index_price_fact": {"price": 100.5}}},
        required_routes={"orderbook", "reference_prices"},
    )

    assert result == partial


def _observed(rows: list[list[float]]) -> ObservedKlines:
    return ObservedKlines(rows, received_at=datetime.now(UTC).isoformat())


def _observed_technical_contract() -> dict[str, Any]:
    received = datetime.now(UTC)
    return {
        "version": COMPONENT_AVAILABILITY_VERSION,
        "available_at": received.isoformat(),
        "timeframes": "1m",
        "source_delivery_observed": True,
        "1m_closed_at": (received - timedelta(seconds=1)).isoformat(),
        "1m_received_at": received.isoformat(),
        "1m_input_fingerprint": "1" * 64,
        "input_fingerprint": "2" * 64,
    }


@pytest.mark.asyncio
async def test_prioritized_feature_vector_wraps_native_sources_in_priority_gate() -> None:
    service = _service()
    acquired: list[bool] = []
    release_count = 0

    class Gate:
        async def acquire(self, *, priority: bool) -> None:
            acquired.append(priority)

        def release(self) -> None:
            nonlocal release_count
            release_count += 1

    async def no_sentiment(_symbol: str, *, wait_for_initial: bool) -> None:
        assert wait_for_initial is False

    async def ticker(_symbol: str, *, block_on_remote: bool) -> dict[str, Any]:
        assert block_on_remote is True
        return {"last_price": 100.0, "bid": 99.9, "ask": 100.1}

    async def indicators(_symbol: str, **_kwargs: Any) -> dict[str, Any]:
        return {"indicator_snapshot_available": True, "close": 100.0}

    async def derivatives(_symbol: str, **_kwargs: Any) -> dict[str, Any]:
        return {"orderbook_bid_depth": 10.0, "orderbook_ask_depth": 10.0}

    service._native_market_snapshot_gate = lambda: Gate()  # type: ignore[method-assign]
    service._ensure_sentiment_for_analysis = no_sentiment  # type: ignore[method-assign]
    service._get_feature_ticker_snapshot = ticker  # type: ignore[method-assign]
    service._get_feature_indicator_snapshot = indicators  # type: ignore[method-assign]
    service._get_feature_derivatives_snapshot = derivatives  # type: ignore[method-assign]
    service._attach_market_source_consistency = (  # type: ignore[method-assign]
        lambda _symbol, ticker_snapshot, _derivatives_snapshot: ticker_snapshot
    )

    vector = await service.get_feature_vector(
        "BTC/USDT",
        wait_for_sentiment=False,
        prioritize_native_market_data=True,
    )

    assert vector.current_price == 100.0
    assert acquired == [True, True]
    assert release_count == 2


@pytest.mark.asyncio
async def test_derivatives_background_refresh_concurrency_is_bounded() -> None:
    service = _service()
    service._derivatives_background_refresh_semaphore = asyncio.Semaphore(2)
    active = 0
    peak = 0
    two_started = asyncio.Event()
    release = asyncio.Event()

    async def refresh(symbol: str) -> dict[str, Any]:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 2:
            two_started.set()
        try:
            await release.wait()
            return {"symbol": symbol}
        finally:
            active -= 1

    service._refresh_derivatives_snapshot = refresh  # type: ignore[method-assign]
    for symbol in ("BTC/USDT", "ETH/USDT", "SOL/USDT"):
        service._schedule_derivatives_background_refresh(symbol)

    await asyncio.wait_for(two_started.wait(), timeout=0.2)
    assert peak == 2
    assert active == 2

    tasks = list(service._derivatives_refresh_tasks.values())
    release.set()
    await asyncio.gather(*tasks)
    assert peak == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("require_funding", [False, True])
async def test_background_derivatives_refresh_only_requires_funding_for_positions(
    require_funding: bool,
) -> None:
    service = _service()
    calls: list[tuple[str, bool, bool]] = []

    async def refresh(
        symbol: str,
        *,
        required_only: bool = False,
        require_funding: bool = False,
    ) -> dict[str, Any]:
        calls.append((symbol, required_only, require_funding))
        return {"symbol": symbol}

    service._refresh_derivatives_snapshot = refresh  # type: ignore[method-assign]

    result = await service._refresh_derivatives_snapshot_in_background(
        "ETH/USDT", require_funding=require_funding,
    )

    assert result == {"symbol": "ETH/USDT"}
    assert calls == [("ETH/USDT", True, require_funding)]


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_age", [None, 1, 60])
@pytest.mark.parametrize("funding_available", [False, True])
async def test_position_funding_refresh_is_nonblocking_even_with_fresh_price_cache(
    cache_age: int | None,
    funding_available: bool,
) -> None:
    service = _service()
    service._derivatives_update_interval = 20.0
    if cache_age is not None:
        service._derivatives_cache["ETH/USDT"] = {
            "updated_at": datetime.now(UTC) - timedelta(seconds=cache_age),
            "data": {
                "funding_data_available": funding_available,
                "funding_rate": 0.001,
                "funding_interval_minutes": 480,
                "next_funding_time": (datetime.now(UTC) + timedelta(hours=1)).isoformat(),
                "funding_rate_observed_at": (datetime.now(UTC) - timedelta(hours=1)).isoformat(),
                "funding_rate_received_at": (datetime.now(UTC) - timedelta(hours=1)).isoformat(),
            },
        }
    service._derivatives_cache_has_required_facts = lambda _data: True
    release = asyncio.Event()
    calls = []

    async def refresh(symbol, **kwargs):
        calls.append((symbol, kwargs))
        await release.wait()
        return {"funding_data_available": True}

    service._refresh_derivatives_snapshot = refresh
    result = await asyncio.wait_for(
        service._get_derivatives_snapshot(
            "ETH/USDT", block_on_remote=False, require_funding=True,
        ),
        timeout=0.1,
    )
    assert result["derivatives_refresh_in_background"] is True
    task = service._derivatives_refresh_tasks["ETH/USDT"]
    release.set()
    await task
    assert calls == [("ETH/USDT", {"required_only": True, "require_funding": True})]


@pytest.mark.asyncio
async def test_priority_queue_wait_does_not_consume_native_provider_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    monkeypatch.setattr(data_service_module, "FEATURE_SNAPSHOT_TIMEOUT_SECONDS", 0.5)

    class SlowGate:
        async def acquire(self, *, priority: bool) -> None:
            assert priority is True
            await asyncio.sleep(0.3)

        def release(self) -> None:
            return None

    async def no_sentiment(_symbol: str, *, wait_for_initial: bool) -> None:
        assert wait_for_initial is False

    async def ticker(_symbol: str, *, block_on_remote: bool) -> dict[str, Any]:
        assert block_on_remote is True
        await asyncio.sleep(0.3)
        return {"last_price": 100.0, "bid": 99.9, "ask": 100.1}

    async def indicators(_symbol: str, **_kwargs: Any) -> dict[str, Any]:
        return {"indicator_snapshot_available": True, "close": 100.0}

    async def derivatives(_symbol: str, **_kwargs: Any) -> dict[str, Any]:
        await asyncio.sleep(0.3)
        return {"orderbook_bid_depth": 10.0, "orderbook_ask_depth": 10.0}

    service._native_market_snapshot_gate = lambda: SlowGate()  # type: ignore[method-assign]
    service._ensure_sentiment_for_analysis = no_sentiment  # type: ignore[method-assign]
    service._get_feature_ticker_snapshot = ticker  # type: ignore[method-assign]
    service._get_feature_indicator_snapshot = indicators  # type: ignore[method-assign]
    service._get_feature_derivatives_snapshot = derivatives  # type: ignore[method-assign]
    service._attach_market_source_consistency = (  # type: ignore[method-assign]
        lambda _symbol, ticker_snapshot, _derivatives_snapshot: ticker_snapshot
    )

    vector = await service.get_feature_vector(
        "BTC/USDT",
        wait_for_sentiment=False,
        prioritize_native_market_data=True,
    )

    assert vector.current_price == 100.0


@pytest.mark.asyncio
async def test_indicator_computation_does_not_block_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    computation_started = threading.Event()

    async def cached_klines(
        _symbol: str,
        _timeframe_limits: dict[str, int],
    ) -> dict[str, list[list[float]]]:
        return {"1m": []}

    def slow_compute(_grouped: dict[str, list[list[float]]]) -> dict[str, Any]:
        computation_started.set()
        time.sleep(0.25)
        return {"indicator_snapshot_available": True}

    service._load_recent_cached_klines_for_timeframes = cached_klines  # type: ignore[method-assign]
    monkeypatch.setattr(service, "_indicator_features_from_timeframes", slow_compute)

    compute_task = asyncio.create_task(
        service._indicator_features_from_cached_klines("BTC/USDT")
    )
    await asyncio.wait_for(
        asyncio.to_thread(computation_started.wait, 0.2),
        timeout=0.3,
    )

    heartbeat_started = time.perf_counter()
    await asyncio.sleep(0.01)
    heartbeat_elapsed = time.perf_counter() - heartbeat_started

    assert heartbeat_elapsed < 0.1
    assert await compute_task == {"indicator_snapshot_available": True}


@pytest.mark.asyncio
async def test_indicator_cpu_concurrency_is_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    service._indicator_compute_semaphore = asyncio.Semaphore(2)
    compute_lock = threading.Lock()
    two_computations_started = threading.Event()
    release_computations = threading.Event()
    active_computations = 0
    peak_computations = 0

    def bounded_compute(_grouped: dict[str, list[list[float]]]) -> dict[str, Any]:
        nonlocal active_computations, peak_computations
        with compute_lock:
            active_computations += 1
            peak_computations = max(peak_computations, active_computations)
            if active_computations == 2:
                two_computations_started.set()
        release_computations.wait(timeout=1.0)
        with compute_lock:
            active_computations -= 1
        return {"indicator_snapshot_available": True}

    monkeypatch.setattr(service, "_indicator_features_from_timeframes", bounded_compute)
    tasks = [
        asyncio.create_task(service._compute_indicator_features_off_loop({"1m": []}))
        for _index in range(4)
    ]
    await asyncio.wait_for(
        asyncio.to_thread(two_computations_started.wait, 0.5),
        timeout=0.7,
    )

    assert peak_computations == 2
    release_computations.set()
    await asyncio.gather(*tasks)
    assert peak_computations == 2
    assert service._indicator_compute_tasks == set()


@pytest.mark.asyncio
async def test_cancelled_indicator_awaiter_holds_cpu_permit_until_thread_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    service._indicator_compute_semaphore = asyncio.Semaphore(1)
    first_started = threading.Event()
    release_first = threading.Event()
    second_started = threading.Event()

    def slow_compute(grouped: dict[str, list[list[float]]]) -> dict[str, Any]:
        if "first" in grouped:
            first_started.set()
            release_first.wait(timeout=1.0)
        else:
            second_started.set()
        return {"indicator_snapshot_available": True}

    monkeypatch.setattr(service, "_indicator_features_from_timeframes", slow_compute)
    first_request = asyncio.create_task(
        service._compute_indicator_features_off_loop({"first": []})
    )
    await asyncio.wait_for(
        asyncio.to_thread(first_started.wait, 0.5),
        timeout=0.7,
    )
    first_request.cancel()
    await asyncio.gather(first_request, return_exceptions=True)

    second_request = asyncio.create_task(
        service._compute_indicator_features_off_loop({"second": []})
    )
    await asyncio.sleep(0.05)

    assert service._indicator_compute_semaphore.locked() is True
    assert second_started.is_set() is False
    assert len(service._indicator_compute_tasks) == 1

    release_first.set()
    await asyncio.wait_for(
        asyncio.to_thread(second_started.wait, 0.5),
        timeout=0.7,
    )
    assert await second_request == {"indicator_snapshot_available": True}
    assert service._indicator_compute_tasks == set()


@pytest.mark.asyncio
async def test_ticker_persistence_is_bounded_below_database_pool_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    active_sessions = 0
    peak_sessions = 0
    persisted_symbols: list[str] = []

    class FakeSessionContext:
        async def __aenter__(self) -> object:
            nonlocal active_sessions, peak_sessions
            active_sessions += 1
            peak_sessions = max(peak_sessions, active_sessions)
            await asyncio.sleep(0)
            return object()

        async def __aexit__(self, *_args: object) -> None:
            nonlocal active_sessions
            await asyncio.sleep(0.01)
            active_sessions -= 1

    class FakeMarketRepository:
        def __init__(self, _session: object) -> None:
            pass

        async def upsert_ticker(self, symbol: str, _payload: dict[str, Any]) -> None:
            persisted_symbols.append(symbol)
            await asyncio.sleep(0.01)

    monkeypatch.setattr(data_service_module, "get_session_ctx", FakeSessionContext)
    monkeypatch.setattr(data_service_module, "MarketRepository", FakeMarketRepository)

    await asyncio.gather(
        *(
            service._persist_ticker_snapshot(
                f"COIN{index}/USDT",
                {
                    "last_price": index + 1,
                    "bid": index + 0.9,
                    "ask": index + 1.1,
                    "timestamp": "2026-07-16T00:00:00Z",
                },
            )
            for index in range(40)
        )
    )

    assert peak_sessions == data_service_module.TICKER_PERSIST_CONCURRENCY
    assert peak_sessions < int(data_service_module.settings.database_pool_size)
    assert len(persisted_symbols) == 40


@pytest.mark.asyncio
async def test_ticker_callback_caps_inflight_persistence_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    service._started = True
    service._ticker_persist_tasks = {
        asyncio.create_task(asyncio.sleep(60))
        for _ in range(data_service_module.TICKER_PERSIST_TASK_LIMIT)
    }
    service._ticker_persist_inflight = set()
    monkeypatch.setattr(data_service_module, "TICKER_PERSIST_TASK_LIMIT", 2)
    service._ticker_persist_tasks = {
        asyncio.create_task(asyncio.sleep(60)) for _ in range(2)
    }

    service._on_ticker_update("BTC/USDT", {"last_price": 100.0})

    assert service._ticker_persist_dropped_count == 1
    assert "BTC/USDT" not in service._ticker_persist_inflight
    for task in service._ticker_persist_tasks:
        task.cancel()
    await asyncio.gather(*service._ticker_persist_tasks, return_exceptions=True)


def test_indicator_snapshot_ignores_incomplete_latest_kline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    now = data_service_module.pd.Timestamp.now(tz="UTC")
    complete_start = now - data_service_module.pd.Timedelta(minutes=22)
    klines = [
        [
            (complete_start + data_service_module.pd.Timedelta(minutes=index)).timestamp() * 1000.0,
            100.0,
            101.0,
            99.0,
            100.0 + index,
            10.0,
        ]
        for index in range(21)
    ]
    latest_incomplete = now.floor("min").timestamp() * 1000.0
    klines.append([latest_incomplete, 100.0, 101.0, 99.0, 999.0, 99999.0])

    monkeypatch.setattr(data_service_module, "compute_all_indicators", lambda df: df)
    monkeypatch.setattr(
        data_service_module,
        "extract_latest_features",
        lambda df: {
            "close": float(df["close"].iloc[-1]),
            "volume": float(df["volume"].iloc[-1]),
        },
    )

    features, df = service._features_from_klines(klines, "1m")

    assert len(df) == 21
    assert features["close"] != pytest.approx(999.0)
    assert features["volume"] == pytest.approx(10.0)


@pytest.mark.asyncio
async def test_indicator_snapshot_persists_all_training_timeframes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    fetch_calls: list[tuple[str, int]] = []
    persisted: list[tuple[str, str, int]] = []

    class FakeRestClient:
        async def fetch_ohlcv(
            self,
            symbol: str,
            timeframe: str = "1h",
            limit: int = 100,
        ) -> list[list[float]]:
            fetch_calls.append((timeframe, limit))
            return _observed([
                [1_700_000_000_000 + index * 60_000, 100.0, 101.0, 99.0, 100.5, 10.0]
                for index in range(limit)
            ])

    async def fake_persist(symbol: str, timeframe: str, klines: list[Any]) -> None:
        persisted.append((symbol, timeframe, len(klines)))

    service.rest_client = FakeRestClient()
    service._persist_klines = fake_persist  # type: ignore[method-assign]
    monkeypatch.setattr(data_service_module, "compute_all_indicators", lambda df: df)
    monkeypatch.setattr(
        data_service_module,
        "extract_latest_features",
        lambda df: {"close": float(df["close"].iloc[-1])},
    )
    monkeypatch.setattr(service, "_kline_anomaly_snapshot", lambda df: {"abnormal": 0})

    features = await service._get_indicator_snapshot("BTC/USDT")

    assert features["close"] == 100.5
    assert features["indicator_snapshot_available"] is True
    assert set(fetch_calls) == set(data_service_module.KLINE_PERSIST_TIMEFRAME_LIMITS.items())
    assert {timeframe for _symbol, timeframe, _count in persisted} == {
        "1m",
        "5m",
        "15m",
        "1h",
    }
    assert dict((timeframe, count) for _symbol, timeframe, count in persisted)["1h"] == 100


@pytest.mark.asyncio
async def test_feature_vector_source_timeouts_do_not_block_analysis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    service._last_sentiment_update = None
    service._sentiment_refresh_task = None
    service.ws_client = type("Ws", (), {"latest_tickers": {}})()
    monkeypatch.setattr(data_service_module.settings, "sentiment_blocking_timeout_seconds", 0.01)

    async def noop_sentiment(_symbols):
        return None

    async def slow_source(_symbol):
        await asyncio.sleep(60)
        return {"last_price": 100.0}

    async def fast_source(_symbol):
        return {"current_price": 101.0, "close": 101.0}

    service.refresh_sentiment = noop_sentiment  # type: ignore[method-assign]
    service._get_ticker_snapshot = slow_source  # type: ignore[method-assign]
    service._get_indicator_snapshot = fast_source  # type: ignore[method-assign]
    service._get_derivatives_snapshot = slow_source  # type: ignore[method-assign]

    fv = await service.get_feature_vector("BTC/USDT")

    assert fv.symbol == "BTC/USDT"
    assert fv.current_price == 101.0


@pytest.mark.asyncio
async def test_feature_vector_timeout_does_not_wait_for_stubborn_source_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    cancellation_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    cleanup_finished = asyncio.Event()
    monkeypatch.setattr(data_service_module, "FEATURE_SNAPSHOT_TIMEOUT_SECONDS", 0.5)

    async def noop_sentiment(_symbol: str, *, wait_for_initial: bool) -> None:
        return None

    async def ticker(_symbol: str, *, block_on_remote: bool) -> dict[str, Any]:
        return {"last_price": 101.0, "bid": 100.0, "ask": 102.0}

    async def indicators(
        _symbol: str,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        return {"close": 101.0}

    async def stubborn_derivatives(
        _symbol: str,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancellation_started.set()
            await release_cleanup.wait()
        finally:
            cleanup_finished.set()
        return {}

    service._ensure_sentiment_for_analysis = noop_sentiment  # type: ignore[method-assign]
    service._get_feature_ticker_snapshot = ticker  # type: ignore[method-assign]
    service._get_feature_indicator_snapshot = indicators  # type: ignore[method-assign]
    service._get_feature_derivatives_snapshot = stubborn_derivatives  # type: ignore[method-assign]
    service._attach_market_source_consistency = (  # type: ignore[method-assign]
        lambda _symbol, ticker_snapshot, _derivatives: ticker_snapshot
    )

    started = asyncio.get_running_loop().time()
    vector = await service.get_feature_vector("BTC/USDT", wait_for_sentiment=False)
    elapsed = asyncio.get_running_loop().time() - started

    assert vector.current_price == pytest.approx(101.0)
    assert cancellation_started.is_set()
    assert elapsed < 0.8

    release_cleanup.set()
    await asyncio.wait_for(cleanup_finished.wait(), timeout=0.2)


@pytest.mark.asyncio
async def test_completed_snapshot_failure_is_consumed_during_outer_cancellation() -> None:
    loop = asyncio.get_running_loop()
    unhandled_contexts: list[dict[str, Any]] = []
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: unhandled_contexts.append(context))

    async def fail_after_parent_started() -> None:
        raise TimeoutError("snapshot source timeout")

    try:
        task = asyncio.create_task(fail_after_parent_started())
        await asyncio.sleep(0)
        assert task.done()

        data_service_module._cancel_and_consume_task_result(task)
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous_handler)

    assert unhandled_contexts == []


@pytest.mark.asyncio
async def test_feature_vector_fetches_sentiment_concurrently_with_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    service._last_sentiment_update = None
    service._sentiment_refresh_task = None
    service.ws_client = type("Ws", (), {"latest_tickers": {}})()
    monkeypatch.setattr(data_service_module.settings, "sentiment_blocking_timeout_seconds", 1.0)
    monkeypatch.setattr(data_service_module, "FEATURE_SNAPSHOT_TIMEOUT_SECONDS", 1.0)

    sentiment_started = asyncio.Event()
    sentiment_done = asyncio.Event()
    ticker_started_before_sentiment_done = False

    async def slow_sentiment(_symbols):
        sentiment_started.set()
        await asyncio.sleep(0.05)
        service._sentiment_cache["BTC/USDT"] = {"news_sentiment_avg": 0.25}
        sentiment_done.set()

    async def ticker_source(_symbol):
        nonlocal ticker_started_before_sentiment_done
        await sentiment_started.wait()
        ticker_started_before_sentiment_done = not sentiment_done.is_set()
        return {"last_price": 100.0, "bid": 99.0, "ask": 101.0}

    async def indicator_source(_symbol):
        return {"close": 100.0}

    async def derivatives_source(_symbol):
        return {}

    service.refresh_sentiment = slow_sentiment  # type: ignore[method-assign]
    service._get_ticker_snapshot = ticker_source  # type: ignore[method-assign]
    service._get_indicator_snapshot = indicator_source  # type: ignore[method-assign]
    service._get_derivatives_snapshot = derivatives_source  # type: ignore[method-assign]

    fv = await asyncio.wait_for(service.get_feature_vector("BTC/USDT"), timeout=1.0)

    assert fv.current_price == pytest.approx(100.0)
    assert ticker_started_before_sentiment_done is True


@pytest.mark.asyncio
async def test_feature_vector_can_skip_initial_sentiment_wait_for_market_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    service._last_sentiment_update = None
    service._sentiment_refresh_task = None
    service.ws_client = type("Ws", (), {"latest_tickers": {}})()
    monkeypatch.setattr(data_service_module.settings, "sentiment_blocking_timeout_seconds", 1.0)
    monkeypatch.setattr(data_service_module, "FEATURE_SNAPSHOT_TIMEOUT_SECONDS", 1.0)

    async def slow_sentiment(_symbols):
        await asyncio.sleep(60)

    async def ticker_source(_symbol):
        return {"last_price": 100.0, "bid": 99.0, "ask": 101.0}

    async def indicator_source(_symbol):
        return {"close": 100.0}

    async def derivatives_source(_symbol):
        return {}

    service.refresh_sentiment = slow_sentiment  # type: ignore[method-assign]
    service._get_ticker_snapshot = ticker_source  # type: ignore[method-assign]
    service._get_indicator_snapshot = indicator_source  # type: ignore[method-assign]
    service._get_derivatives_snapshot = derivatives_source  # type: ignore[method-assign]

    try:
        fv = await asyncio.wait_for(
            service.get_feature_vector("BTC/USDT", wait_for_sentiment=False),
            timeout=0.2,
        )
    finally:
        task = service._sentiment_refresh_task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    assert fv.current_price == pytest.approx(100.0)


@pytest.mark.asyncio
async def test_market_feature_vector_does_not_build_indicators_from_cached_klines() -> None:
    service = _service()
    service.ws_client = type(
        "Ws",
        (),
        {
            "latest_tickers": {
                "BTC/USDT": {
                    "last_price": 100.0,
                    "bid": 99.0,
                    "ask": 101.0,
                    "timestamp": int(time.time() * 1000),
                    "source": "websocket",
                }
            }
        },
    )()
    service._last_sentiment_update = None
    service._sentiment_refresh_task = None
    build_attempted = False

    async def noop_sentiment(_symbols):
        return None

    async def cached_kline_build(_symbol):
        nonlocal build_attempted
        build_attempted = True
        return {"indicator_snapshot_available": True, "close": 100.0}

    service.refresh_sentiment = noop_sentiment  # type: ignore[method-assign]
    service._indicator_features_from_cached_klines = cached_kline_build  # type: ignore[method-assign]

    fv = await service.get_feature_vector(
        "BTC/USDT",
        wait_for_sentiment=False,
        block_on_remote_indicators=False,
        allow_cached_indicator_build=False,
        allow_indicator_background_refresh=False,
    )

    assert fv.current_price == pytest.approx(100.0)
    assert fv.indicator_snapshot_available is False
    assert build_attempted is False
    assert service._indicator_snapshot_tasks.get("BTC/USDT") is None


@pytest.mark.asyncio
async def test_normal_feature_vector_can_build_indicators_from_cached_klines() -> None:
    service = _service()
    service.ws_client = type(
        "Ws",
        (),
        {
            "latest_tickers": {
                "BTC/USDT": {
                    "last_price": 100.0,
                    "bid": 99.0,
                    "ask": 101.0,
                    "timestamp": int(time.time() * 1000),
                    "source": "websocket",
                }
            }
        },
    )()
    service._last_sentiment_update = None
    service._sentiment_refresh_task = None

    async def noop_sentiment(_symbols):
        return None

    async def cached_kline_build(_symbol):
        return {
            "indicator_snapshot_available": True,
            "technical_indicator_timeframe": "1h",
            "close": 100.0,
            "volume_ratio": 1.2,
            "technical_availability": _observed_technical_contract(),
        }

    service.refresh_sentiment = noop_sentiment  # type: ignore[method-assign]
    service._indicator_features_from_cached_klines = cached_kline_build  # type: ignore[method-assign]

    fv = await service.get_feature_vector(
        "BTC/USDT",
        wait_for_sentiment=False,
        block_on_remote_indicators=False,
    )

    assert fv.current_price == pytest.approx(100.0)
    assert fv.indicator_snapshot_available is True
    assert fv.technical_indicator_timeframe == "1h"
    assert fv.volume_ratio == pytest.approx(1.2)


@pytest.mark.asyncio
async def test_available_symbols_uses_fresh_cache_without_rest_call() -> None:
    service = _service()
    service._available_symbols_cache = [{"symbol": "BTC/USDT"}]
    service._available_symbols_cache_updated_at = data_service_module.datetime.now(
        data_service_module.UTC
    )

    class FailingRestClient:
        async def get_available_symbols(self) -> list[dict[str, Any]]:
            raise AssertionError("fresh available-symbol cache should not call REST")

    service.rest_client = FailingRestClient()

    symbols = await service.get_available_symbols()

    assert symbols == [{"symbol": "BTC/USDT"}]


@pytest.mark.asyncio
async def test_available_symbols_cache_preserves_public_asset_class_metadata() -> None:
    service = _service()
    service._instrument_spec_cache = {}
    instrument = {
        "instId": "BTC-USDT-SWAP",
        "instType": "SWAP",
        "uly": "BTC-USDT",
        "ctVal": "0.01",
        "ctMult": "1",
        "instCategory": "1",
        "category": "1",
        "openType": "fix_price",
    }

    class RestClient:
        _exchange = SimpleNamespace(
            markets={
                "BTC/USDT:USDT": {
                    "id": "BTC-USDT-SWAP",
                    "symbol": "BTC/USDT:USDT",
                    "info": instrument,
                }
            }
        )

        async def get_available_symbols(self) -> list[dict[str, str]]:
            return [{"symbol": "BTC/USDT"}]

    service.rest_client = RestClient()

    symbols = await service._refresh_available_symbols_cache()

    assert symbols == [{"symbol": "BTC/USDT"}]
    cached_spec = service._instrument_spec_cache["BTC/USDT"]
    assert cached_spec["instCategory"] == "1"
    assert cached_spec["category"] == "1"
    assert cached_spec["openType"] == "fix_price"


@pytest.mark.asyncio
async def test_available_symbols_returns_stale_cache_while_refreshing_background() -> None:
    service = _service()
    service._available_symbols_cache = [{"symbol": "BTC/USDT"}]
    service._available_symbols_cache_updated_at = data_service_module.datetime.now(
        data_service_module.UTC
    ) - timedelta(seconds=data_service_module.AVAILABLE_SYMBOLS_CACHE_TTL_SECONDS + 1.0)
    release_refresh = asyncio.Event()
    rest_calls: list[str] = []

    class SlowRestClient:
        async def get_available_symbols(self) -> list[dict[str, Any]]:
            rest_calls.append("called")
            await release_refresh.wait()
            return [{"symbol": "ETH/USDT"}]

    service.rest_client = SlowRestClient()

    started_at = time.monotonic()
    symbols = await asyncio.wait_for(service.get_available_symbols(), timeout=0.05)
    elapsed = time.monotonic() - started_at

    assert symbols == [{"symbol": "BTC/USDT"}]
    assert elapsed < 0.05
    for _ in range(3):
        await asyncio.sleep(0)
        if rest_calls:
            break
    assert rest_calls == ["called"]

    release_refresh.set()
    for _ in range(20):
        await asyncio.sleep(0.01)
        if service._available_symbols_cache == [{"symbol": "ETH/USDT"}]:
            break

    assert service._available_symbols_cache == [{"symbol": "ETH/USDT"}]


@pytest.mark.asyncio
async def test_indicator_snapshot_uses_minute_returns_and_hourly_trend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()

    class FakeRestClient:
        async def fetch_ohlcv(
            self,
            symbol: str,
            timeframe: str = "1h",
            limit: int = 100,
        ) -> list[list[float]]:
            base_price = {
                "1m": 10.0,
                "5m": 20.0,
                "15m": 30.0,
                "1h": 100.0,
            }[timeframe]
            return _observed([
                [
                    1_700_000_000_000 + index * 60_000,
                    base_price + index * 0.01,
                    base_price + index * 0.01 + 0.1,
                    base_price + index * 0.01 - 0.1,
                    base_price + index * 0.01,
                    10.0,
                ]
                for index in range(limit)
            ])

    async def fake_persist(symbol: str, timeframe: str, klines: list[Any]) -> None:
        return None

    def fake_extract_latest_features(df: Any) -> dict[str, float]:
        latest_close = float(df["close"].iloc[-1])
        if latest_close < 15:
            return {
                "close": latest_close,
                "volume": 10.0,
                "volume_ratio": 1.35,
                "returns_1": 0.011,
                "returns_5": 0.055,
                "returns_20": 0.12,
                "volatility_20": 0.033,
                "price_vs_sma20": -0.25,
                "price_vs_sma50": -0.35,
            }
        return {
            "close": latest_close,
            "volume": 10.0,
            "volume_ratio": 0.04,
            "returns_1": -0.001,
            "returns_5": -0.002,
            "returns_20": -0.003,
            "volatility_20": 0.004,
            "price_vs_sma20": 0.21,
            "price_vs_sma50": 0.34,
        }

    service.rest_client = FakeRestClient()
    service._persist_klines = fake_persist  # type: ignore[method-assign]
    monkeypatch.setattr(data_service_module, "compute_all_indicators", lambda df: df)
    monkeypatch.setattr(
        data_service_module,
        "extract_latest_features",
        fake_extract_latest_features,
    )
    monkeypatch.setattr(service, "_kline_anomaly_snapshot", lambda df: {"abnormal": 0})

    features = await service._get_indicator_snapshot("BTC/USDT")

    assert features["short_returns_timeframe"] == "1m"
    assert features["technical_indicator_timeframe"] == "1h"
    assert features["volume_ratio_timeframe"] == "1h"
    assert features["indicator_snapshot_available"] is True
    assert features["volume_ratio"] == pytest.approx(0.04)
    assert features["entry_activity_volume_ratio"] == pytest.approx(1.35)
    assert features["entry_activity_volume_timeframe"] == "1m"
    assert features["returns_1"] == pytest.approx(0.011)
    assert features["returns_5"] == pytest.approx(0.055)
    assert features["returns_20"] == pytest.approx(0.12)
    assert features["volatility_20"] == pytest.approx(0.033)
    assert features["price_vs_sma20"] == pytest.approx(0.21)
    assert features["price_vs_sma50"] == pytest.approx(0.34)
    assert features["sequence_timeframe"] == "1m"
    assert features["sequence_length"] == data_service_module.KLINE_FEATURE_SEQUENCE_LIMIT
    assert len(features["close_sequence"]) == data_service_module.KLINE_FEATURE_SEQUENCE_LIMIT
    assert len(features["volume_sequence"]) == data_service_module.KLINE_FEATURE_SEQUENCE_LIMIT
    assert features["close_sequence"][-1] == pytest.approx(11.19)


@pytest.mark.asyncio
async def test_indicator_snapshot_refreshes_when_cached_klines_lack_receipt_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    fetch_calls = 0

    class FakeRestClient:
        async def fetch_ohlcv(
            self,
            symbol: str,
            timeframe: str = "1h",
            limit: int = 100,
        ) -> list[list[float]]:
            nonlocal fetch_calls
            fetch_calls += 1
            return []

    async def cached_klines(
        symbol: str,
        timeframe_limits: dict[str, int],
    ) -> dict[str, list[list[float]]]:
        return {
            timeframe: [
                [
                    1_700_000_000_000 + index * 60_000,
                    100.0,
                    101.0,
                    99.0,
                    100.5,
                    10.0,
                ]
                for index in range(limit)
            ]
            for timeframe, limit in timeframe_limits.items()
        }

    service.rest_client = FakeRestClient()
    service._load_recent_cached_klines_for_timeframes = cached_klines  # type: ignore[method-assign]
    monkeypatch.setattr(data_service_module, "compute_all_indicators", lambda df: df)
    monkeypatch.setattr(
        data_service_module,
        "extract_latest_features",
        lambda df: {"close": float(df["close"].iloc[-1]), "returns_5": 0.01},
    )
    monkeypatch.setattr(service, "_kline_anomaly_snapshot", lambda df: {"abnormal": 0})
    monkeypatch.setattr(service, "_schedule_kline_background_refresh", lambda _symbol: None)

    features = await service._get_indicator_snapshot("BTC/USDT")

    assert features["indicator_snapshot_available"] is False
    assert features["indicator_snapshot_reason"] == "indicator_source_delivery_unobserved"
    assert fetch_calls == len(data_service_module.KLINE_PERSIST_TIMEFRAME_LIMITS)


@pytest.mark.asyncio
async def test_indicator_snapshot_does_not_wait_for_kline_persistence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    persistence_started = asyncio.Event()
    release_persistence = asyncio.Event()

    class FakeRestClient:
        async def fetch_ohlcv(
            self,
            symbol: str,
            timeframe: str = "1h",
            limit: int = 100,
        ) -> list[list[float]]:
            return _observed([
                [
                    1_700_000_000_000 + index * 60_000,
                    100.0,
                    101.0,
                    99.0,
                    100.0 + index * 0.01,
                    10.0,
                ]
                for index in range(limit)
            ])

    async def no_cache(symbol: str, timeframe: str, limit: int) -> list[list[float]]:
        return []

    async def slow_persist(symbol: str, timeframe: str, klines: list[Any]) -> None:
        persistence_started.set()
        await release_persistence.wait()

    service.rest_client = FakeRestClient()
    service._load_recent_cached_klines = no_cache  # type: ignore[method-assign]
    service._persist_klines = slow_persist  # type: ignore[method-assign]
    monkeypatch.setattr(data_service_module, "compute_all_indicators", lambda df: df)
    monkeypatch.setattr(
        data_service_module,
        "extract_latest_features",
        lambda df: {
            "close": float(df["close"].iloc[-1]),
            "returns_1": 0.001,
            "returns_5": 0.002,
            "returns_20": 0.003,
            "volatility_20": 0.004,
        },
    )
    monkeypatch.setattr(service, "_kline_anomaly_snapshot", lambda df: {"abnormal": 0})

    features = await asyncio.wait_for(
        service._get_indicator_snapshot("ATOM/USDT"),
        timeout=0.3,
    )

    assert features["indicator_snapshot_available"] is True
    assert features["short_returns_timeframe"] == "1m"
    await asyncio.wait_for(persistence_started.wait(), timeout=0.2)
    persistence_tasks = list(service._kline_persist_task_map().values())
    assert persistence_tasks
    release_persistence.set()
    await asyncio.gather(*persistence_tasks)


@pytest.mark.asyncio
async def test_cancelled_indicator_wait_keeps_shared_build_tracked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    build_started = asyncio.Event()
    release_build = asyncio.Event()

    async def slow_build(symbol: str) -> dict[str, Any]:
        assert symbol == "BTC/USDT"
        build_started.set()
        await release_build.wait()
        return {"indicator_snapshot_available": True}

    monkeypatch.setattr(service, "_build_indicator_snapshot", slow_build)

    request = asyncio.create_task(service._get_indicator_snapshot("BTC/USDT"))
    await asyncio.wait_for(build_started.wait(), timeout=0.2)
    request.cancel()
    await asyncio.gather(request, return_exceptions=True)

    tracked = service._indicator_snapshot_tasks.get("BTC/USDT")
    assert tracked is not None
    assert tracked.done() is False
    release_build.set()
    await tracked
    await asyncio.sleep(0)
    assert "BTC/USDT" not in service._indicator_snapshot_tasks


@pytest.mark.asyncio
async def test_cached_indicator_timeout_keeps_database_read_running_and_caches_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    read_started = asyncio.Event()
    release_read = asyncio.Event()

    async def slow_cached_klines(
        symbol: str,
        timeframe_limits: dict[str, int],
    ) -> dict[str, list[list[float]]]:
        assert symbol == "BTC/USDT"
        assert timeframe_limits == data_service_module.KLINE_PERSIST_TIMEFRAME_LIMITS
        read_started.set()
        await release_read.wait()
        return {"1m": []}

    service._load_recent_cached_klines_for_timeframes = slow_cached_klines  # type: ignore[method-assign]
    monkeypatch.setattr(
        service,
        "_indicator_features_from_timeframes",
        lambda _grouped: {"close": 100.5, "indicator_snapshot_available": True},
    )

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            service._indicator_features_from_cached_klines("BTC/USDT"),
            timeout=0.01,
        )
    await asyncio.wait_for(read_started.wait(), timeout=0.2)

    tracked = service._indicator_cached_read_tasks.get("BTC/USDT")
    assert tracked is not None
    assert tracked.cancelled() is False
    assert tracked.done() is False
    release_read.set()
    await tracked
    await asyncio.sleep(0)

    cached = service._indicator_snapshot_cache["BTC/USDT"]
    assert cached["data"]["close"] == pytest.approx(100.5)
    assert "BTC/USDT" not in service._indicator_cached_read_tasks


@pytest.mark.asyncio
async def test_concurrent_cached_indicator_reads_reuse_one_database_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    read_started = asyncio.Event()
    release_read = asyncio.Event()
    read_calls = 0

    async def slow_cached_klines(
        _symbol: str,
        _timeframe_limits: dict[str, int],
    ) -> dict[str, list[list[float]]]:
        nonlocal read_calls
        read_calls += 1
        read_started.set()
        await release_read.wait()
        return {"1m": []}

    service._load_recent_cached_klines_for_timeframes = slow_cached_klines  # type: ignore[method-assign]
    monkeypatch.setattr(
        service,
        "_indicator_features_from_timeframes",
        lambda _grouped: {"indicator_snapshot_available": True},
    )

    first = asyncio.create_task(
        service._indicator_features_from_cached_klines("ETH/USDT")
    )
    await asyncio.wait_for(read_started.wait(), timeout=0.2)
    second = asyncio.create_task(
        service._indicator_features_from_cached_klines("ETH/USDT")
    )
    await asyncio.sleep(0)

    assert read_calls == 1
    assert len(service._indicator_cached_read_tasks) == 1
    release_read.set()
    first_result, second_result = await asyncio.gather(first, second)
    assert first_result == second_result


@pytest.mark.asyncio
async def test_cached_indicator_database_read_concurrency_and_backlog_are_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    service._indicator_cached_read_semaphore = asyncio.Semaphore(2)
    monkeypatch.setattr(data_service_module, "INDICATOR_CACHED_READ_TASK_LIMIT", 3)
    two_reads_started = asyncio.Event()
    release_reads = asyncio.Event()
    active_reads = 0
    peak_reads = 0

    async def slow_cached_klines(
        _symbol: str,
        _timeframe_limits: dict[str, int],
    ) -> dict[str, list[list[float]]]:
        nonlocal active_reads, peak_reads
        active_reads += 1
        peak_reads = max(peak_reads, active_reads)
        if active_reads == 2:
            two_reads_started.set()
        await release_reads.wait()
        active_reads -= 1
        return {"1m": []}

    service._load_recent_cached_klines_for_timeframes = slow_cached_klines  # type: ignore[method-assign]
    monkeypatch.setattr(
        service,
        "_indicator_features_from_timeframes",
        lambda _grouped: {"indicator_snapshot_available": True},
    )
    reads = [
        asyncio.create_task(
            service._indicator_features_from_cached_klines(f"COIN-{index}/USDT")
        )
        for index in range(3)
    ]
    await asyncio.wait_for(two_reads_started.wait(), timeout=0.2)

    overflow_result = await asyncio.wait_for(
        service._indicator_features_from_cached_klines("OVERFLOW/USDT"),
        timeout=0.2,
    )
    assert overflow_result == {}
    assert len(service._indicator_cached_read_tasks) == 3
    assert peak_reads == 2

    release_reads.set()
    await asyncio.gather(*reads)
    assert peak_reads == 2


@pytest.mark.asyncio
async def test_data_service_stop_drains_orphaned_cached_indicator_database_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    read_started = asyncio.Event()
    release_read = asyncio.Event()

    async def slow_cached_klines(
        _symbol: str,
        _timeframe_limits: dict[str, int],
    ) -> dict[str, list[list[float]]]:
        read_started.set()
        await release_read.wait()
        return {"1m": []}

    async def no_op() -> None:
        return None

    class FakeClosable:
        async def close(self) -> None:
            return None

    class FakeExternalEventService:
        async def stop(self) -> None:
            return None

    service._load_recent_cached_klines_for_timeframes = slow_cached_klines  # type: ignore[method-assign]
    service._stop_kline_coverage_refresh = no_op  # type: ignore[method-assign]
    service._stop_kline_persistence = no_op  # type: ignore[method-assign]
    service.ws_client = FakeClosable()
    service.rest_client = FakeClosable()
    service.news_fetcher = FakeClosable()
    service.sentiment_scraper = FakeClosable()
    service.external_event_service = FakeExternalEventService()
    monkeypatch.setattr(
        service,
        "_indicator_features_from_timeframes",
        lambda _grouped: {"indicator_snapshot_available": True},
    )

    request = asyncio.create_task(
        service._indicator_features_from_cached_klines("SOL/USDT")
    )
    await asyncio.wait_for(read_started.wait(), timeout=0.2)
    request.cancel()
    await asyncio.gather(request, return_exceptions=True)

    stop_task = asyncio.create_task(service.stop())
    await asyncio.sleep(0)
    tracked = service._indicator_cached_read_tasks.get("SOL/USDT")
    assert service._stopping is True
    assert tracked is not None
    assert tracked.cancelled() is False
    assert stop_task.done() is False

    release_read.set()
    await asyncio.wait_for(stop_task, timeout=0.2)
    assert service._indicator_cached_read_tasks == {}
    assert "SOL/USDT" in service._indicator_snapshot_cache


@pytest.mark.asyncio
async def test_indicator_snapshot_nonblocking_returns_stale_cache_and_refreshes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    service._indicator_snapshot_cache["BTC/USDT"] = {
        "updated_at": data_service_module.datetime.now(data_service_module.UTC)
        - timedelta(seconds=999),
        "data": {
            "close": 100.5,
            "indicator_snapshot_available": True,
        },
    }
    scheduled: list[str] = []
    monkeypatch.setattr(
        service,
        "_schedule_indicator_snapshot_refresh",
        lambda symbol: scheduled.append(symbol),
    )

    features = await service._get_indicator_snapshot("BTC/USDT", block_on_remote=False)

    assert features["indicator_snapshot_available"] is False
    assert "close" not in features
    assert features["indicator_snapshot_reason"] == (
        "indicator_cached_source_delivery_unobserved"
    )
    assert scheduled == ["BTC/USDT"]


@pytest.mark.asyncio
async def test_indicator_snapshot_nonblocking_does_not_wait_for_remote_without_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    remote_started = asyncio.Event()

    class FakeRestClient:
        async def fetch_ohlcv(
            self,
            symbol: str,
            timeframe: str = "1h",
            limit: int = 100,
        ) -> list[list[float]]:
            remote_started.set()
            await asyncio.sleep(60)
            return []

    async def no_cached_klines(
        symbol: str,
        timeframe: str,
        limit: int,
    ) -> list[list[float]]:
        return []

    service.rest_client = FakeRestClient()
    service._load_recent_cached_klines = no_cached_klines  # type: ignore[method-assign]
    monkeypatch.setattr(data_service_module, "compute_all_indicators", lambda df: df)
    monkeypatch.setattr(
        data_service_module,
        "extract_latest_features",
        lambda df: {"close": float(df["close"].iloc[-1])},
    )

    features = await asyncio.wait_for(
        service._get_indicator_snapshot("BTC/USDT", block_on_remote=False),
        timeout=0.2,
    )

    assert features["indicator_snapshot_available"] is False
    assert features["indicator_snapshot_refresh_in_background"] is True
    task = service._indicator_snapshot_tasks.get("BTC/USDT")
    assert task is not None
    await asyncio.wait_for(remote_started.wait(), timeout=0.2)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_nonblocking_indicator_cached_build_outlives_its_source_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    release_read = asyncio.Event()
    monkeypatch.setattr(data_service_module, "FEATURE_SNAPSHOT_TIMEOUT_SECONDS", 0.1)

    async def slow_cached_features(_symbol: str) -> dict[str, Any]:
        await release_read.wait()
        return {"close": 100.5, "indicator_snapshot_available": True}

    service._indicator_features_from_cached_klines = slow_cached_features  # type: ignore[method-assign]

    started = asyncio.get_running_loop().time()
    result = await service._get_indicator_snapshot(
        "BTC/USDT",
        block_on_remote=False,
        allow_cached_build=True,
        allow_background_refresh=False,
    )
    elapsed = asyncio.get_running_loop().time() - started

    assert elapsed < 0.5
    assert result["indicator_snapshot_available"] is False
    assert result["indicator_snapshot_reason"] == "indicator_cached_build_in_progress"
    assert result["indicator_snapshot_refresh_in_background"] is True

    release_read.set()
    await asyncio.sleep(0)
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_concurrent_kline_fetches_are_deduplicated() -> None:
    service = _service()
    fetch_calls = 0
    release = asyncio.Event()

    class FakeRestClient:
        async def fetch_ohlcv(
            self,
            symbol: str,
            timeframe: str = "1h",
            limit: int = 100,
        ) -> list[list[float]]:
            nonlocal fetch_calls
            fetch_calls += 1
            await release.wait()
            return [
                [1_700_000_000_000 + index * 60_000, 100.0, 101.0, 99.0, 100.5, 10.0]
                for index in range(limit)
            ]

    async def fake_persist(symbol: str, timeframe: str, klines: list[Any]) -> None:
        return None

    async def no_cache(symbol: str, timeframe: str, limit: int) -> list[list[float]]:
        return []

    service.rest_client = FakeRestClient()
    service._persist_klines = fake_persist  # type: ignore[method-assign]
    service._load_recent_cached_klines = no_cache  # type: ignore[method-assign]

    first = asyncio.create_task(service._fetch_and_persist_klines("BTC/USDT", "1m", 120))
    second = asyncio.create_task(service._fetch_and_persist_klines("BTC/USDT", "1m", 120))
    await asyncio.sleep(0)
    release.set()
    first_result, second_result = await asyncio.gather(first, second)

    assert fetch_calls == 1
    assert first_result[0] == "1m"
    assert second_result[0] == "1m"
    assert len(first_result[1]) == 120
    assert len(second_result[1]) == 120


@pytest.mark.asyncio
async def test_background_kline_refresh_does_not_block_foreground_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    release = asyncio.Event()
    fetch_calls: list[str] = []

    async def slow_background(symbol: str, timeframe: str, limit: int) -> list[Any]:
        fetch_calls.append(timeframe)
        await release.wait()
        return []

    async def fast_foreground(symbol: str, timeframe: str, limit: int) -> list[Any]:
        return [["foreground"]]

    monkeypatch.setattr(service, "_fetch_and_persist_klines_uncached", slow_background)
    service._schedule_kline_background_refresh("BTC/USDT")
    await asyncio.sleep(0)

    monkeypatch.setattr(service, "_fetch_and_persist_klines_uncached", fast_foreground)
    timeframe, rows = await service._fetch_and_persist_klines("BTC/USDT", "1m", 120)
    release.set()
    await asyncio.sleep(0)

    assert timeframe == "1m"
    assert rows == [["foreground"]]
    assert "1m" in fetch_calls


@pytest.mark.asyncio
async def test_kline_coverage_refresh_rotates_symbols_and_timeframes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    service.ws_client = type(
        "Ws", (), {"_subscribe_symbols": ["BTC/USDT", "ETH/USDT", "SOL/USDT"]}
    )()
    calls: list[tuple[str, str, int]] = []

    async def fake_fetch(symbol: str, timeframe: str, limit: int) -> tuple[str, list[Any]]:
        calls.append((symbol, timeframe, limit))
        return timeframe, []

    monkeypatch.setattr(data_service_module, "KLINE_COVERAGE_REFRESH_BATCH_SIZE", 2)
    monkeypatch.setattr(data_service_module, "KLINE_COVERAGE_REFRESH_SYMBOL_CAP", 3)
    service._fetch_and_persist_klines = fake_fetch  # type: ignore[method-assign]

    first = await service.refresh_kline_coverage_once()
    second = await service.refresh_kline_coverage_once()

    assert first["refreshed_symbols"] == ["BTC/USDT", "ETH/USDT"]
    assert second["refreshed_symbols"] == ["SOL/USDT", "BTC/USDT"]
    assert {(symbol, timeframe) for symbol, timeframe, _limit in calls} >= {
        ("BTC/USDT", "1m"),
        ("BTC/USDT", "5m"),
        ("ETH/USDT", "15m"),
        ("SOL/USDT", "1h"),
    }


def test_kline_coverage_targets_all_subscribed_symbols_even_above_config_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    service._kline_coverage_symbols = ["BTC/USDT", "ETH/USDT"]
    service.ws_client = type(
        "Ws",
        (),
        {
            "_subscribe_symbols": [
                "BTC/USDT",
                "ETH/USDT",
                "SOL/USDT",
                "ADA/USDT",
                "FIL/USDT",
            ]
        },
    )()

    monkeypatch.setattr(data_service_module, "KLINE_COVERAGE_REFRESH_SYMBOL_CAP", 2)

    assert service._kline_coverage_target_symbols()[:5] == [
        "BTC/USDT",
        "ETH/USDT",
        "SOL/USDT",
        "ADA/USDT",
        "FIL/USDT",
    ]


def test_feature_vector_keeps_market_feature_source_timeframes() -> None:
    from data_feed.feature_vector import build_feature_vector

    vector = build_feature_vector(
        "BTC/USDT",
        indicators={
            "returns_1": 0.01,
            "returns_5": 0.02,
            "volatility_20": 0.03,
            "short_returns_timeframe": "1m",
            "technical_indicator_timeframe": "1h",
            "volume_ratio_timeframe": "1h",
            "entry_activity_volume_ratio": 1.4,
            "entry_activity_volume_timeframe": "1m",
            "close_sequence": [100.0 + index for index in range(60)],
            "volume_sequence": [10.0 + index for index in range(60)],
            "sequence_timeframe": "1m",
        },
    )

    assert vector.short_returns_timeframe == "1m"
    assert vector.technical_indicator_timeframe == "1h"
    assert vector.volume_ratio_timeframe == "1h"
    assert vector.indicator_snapshot_available is True
    assert vector.entry_activity_volume_ratio == pytest.approx(1.4)
    assert vector.sequence_length == 60
    assert vector.close_sequence[-1] == pytest.approx(159.0)
    assert vector.volume_sequence[-1] == pytest.approx(69.0)
    assert vector.to_dict()["close_sequence"][-1] == pytest.approx(159.0)
    assert "short_returns=1m" in vector.to_llm_context()
    assert "trend=1h" in vector.to_llm_context()
    assert "activity_volume=1m" in vector.to_llm_context()


def test_feature_vector_keeps_fresh_ticker_when_indicator_close_diverges() -> None:
    from data_feed.feature_vector import build_feature_vector

    vector = build_feature_vector(
        "PROS/USDT",
        ticker={
            "last_price": 0.5666,
            "bid": 0.5665,
            "ask": 0.5667,
            "high_24h": 0.569,
            "low_24h": 0.5491,
            "source": "rest",
        },
        indicators={"close": 0.3902, "returns_1": 0.01},
    )

    assert vector.current_price == pytest.approx(0.5666)
    assert vector.close == pytest.approx(0.5666)
    assert vector.indicator_close_price == pytest.approx(0.3902)
    assert vector.indicator_price_gap_pct > 20
    assert vector.price_reconciliation_warning == (
        "ticker_current_price_kept_indicator_close_diverged"
    )


def test_feature_vector_drops_sequence_when_indicator_price_diverges() -> None:
    from data_feed.feature_vector import build_feature_vector

    vector = build_feature_vector(
        "PROS/USDT",
        ticker={"last_price": 0.5666, "bid": 0.5665, "ask": 0.5667},
        indicators={
            "close": 0.3902,
            "close_sequence": [0.39 + index * 0.0001 for index in range(60)],
            "volume_sequence": [100.0 for _ in range(60)],
            "sequence_timeframe": "1m",
        },
    )

    assert vector.close_sequence == []
    assert vector.volume_sequence == []
    assert vector.sequence_length == 0
    assert vector.sequence_quality_warning == "indicator_sequence_dropped_due_to_ticker_gap"


def test_feature_vector_keeps_okx_swap_volume_units_separate() -> None:
    from data_feed.feature_vector import build_feature_vector

    vector = build_feature_vector(
        "PEPE/USDT",
        ticker={
            "last_price": 0.000002355,
            "volume_24h": 5_357_584.8,
            "volume_24h_contracts": 5_357_584.8,
            "volume_24h_base": 53_575_848_000_000,
            "notional_24h_usdt": 126_171_122.04,
            "volume_24h_source": "quote",
        },
    )

    assert vector.volume_24h_contracts == pytest.approx(5_357_584.8)
    assert vector.volume_24h == pytest.approx(53_575_848_000_000)
    assert vector.volume_24h_base == pytest.approx(53_575_848_000_000)
    assert vector.notional_24h_usdt == pytest.approx(126_171_122.04)
    assert vector.volume_24h_source == "quote"


@pytest.mark.asyncio
async def test_ticker_snapshot_refreshes_stale_ws_cache_from_swap_rest() -> None:
    service = _service()
    stale_timestamp_ms = int(
        (time.time() - data_service_module.TICKER_CACHE_MAX_AGE_SECONDS - 60) * 1000
    )

    class FakeWsClient:
        latest_tickers = {
            "PROS/USDT": {
                "symbol": "PROS/USDT",
                "last_price": 0.3902,
                "bid": 0.3901,
                "ask": 0.3903,
                "timestamp": stale_timestamp_ms,
            }
        }

    class FakeRestClient:
        def __init__(self) -> None:
            self.symbols: list[str] = []

        async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
            self.symbols.append(symbol)
            return {
                "last": 0.5666,
                "bid": 0.5665,
                "ask": 0.5667,
                "high": 0.569,
                "low": 0.5491,
                "baseVolume": 1234,
                "percentage": 1.2,
                "timestamp": int(time.time() * 1000),
                "info": {"instId": "PROS-USDT-SWAP"},
            }

    service.ws_client = FakeWsClient()
    rest_client = FakeRestClient()
    service.rest_client = rest_client

    snapshot = await service._get_ticker_snapshot("PROS/USDT")

    assert rest_client.symbols == ["PROS/USDT"]
    assert snapshot["last_price"] == pytest.approx(0.5666)
    assert snapshot["source"] == "rest"
    assert snapshot["inst_type"] == "SWAP"
    assert service.ws_client.latest_tickers["PROS/USDT"]["last_price"] == pytest.approx(0.5666)


@pytest.mark.asyncio
async def test_ticker_snapshot_can_defer_rest_for_market_batch_scan() -> None:
    service = _service()
    stale_timestamp_ms = int(
        (time.time() - data_service_module.TICKER_CACHE_MAX_AGE_SECONDS - 60) * 1000
    )

    class FakeWsClient:
        latest_tickers = {
            "PROS/USDT": {
                "symbol": "PROS/USDT",
                "last_price": 0.3902,
                "bid": 0.3901,
                "ask": 0.3903,
                "timestamp": stale_timestamp_ms,
            }
        }

    class FakeRestClient:
        def __init__(self) -> None:
            self.symbols: list[str] = []

        async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
            self.symbols.append(symbol)
            return {
                "last": 0.5666,
                "bid": 0.5665,
                "ask": 0.5667,
                "timestamp": int(time.time() * 1000),
            }

    service.ws_client = FakeWsClient()
    rest_client = FakeRestClient()
    service.rest_client = rest_client

    snapshot = await service._get_ticker_snapshot("PROS/USDT", block_on_remote=False)

    assert rest_client.symbols == []
    assert snapshot["last_price"] == pytest.approx(0.3902)
    assert snapshot["stale"] is True
    assert snapshot["ticker_remote_refresh_deferred"] is True


@pytest.mark.asyncio
async def test_native_consistency_bars_are_singleflight_and_short_cached() -> None:
    service = _service()
    calls = 0
    snapshot_timestamp = int(time.time() * 1000)
    snapshot_minute = (snapshot_timestamp // 60_000) * 60_000

    class FakeRestClient:
        async def fetch_ohlcv(
            self, _symbol: str, *, timeframe: str, limit: int
        ) -> list[list[float]]:
            nonlocal calls
            assert timeframe == "1m"
            assert limit >= 1
            calls += 1
            await asyncio.sleep(0.01)
            return [[float(snapshot_minute), 1.0, 1.1, 0.9, 1.05, 10.0]]

    service.rest_client = FakeRestClient()
    snapshots = [{"timestamp": snapshot_timestamp}]

    first, second = await asyncio.gather(
        service._fetch_native_consistency_bars("BTC/USDT", snapshots),
        service._fetch_native_consistency_bars("BTC/USDT", snapshots),
    )
    third = await service._fetch_native_consistency_bars("BTC/USDT", snapshots)

    assert first == second == third
    assert calls == 1


@pytest.mark.asyncio
async def test_native_consistency_background_refreshes_are_bounded() -> None:
    service = _service()
    timestamp = int(time.time() * 1000)
    minute = timestamp - timestamp % 60_000
    calls: list[tuple[str, bool]] = []
    release = asyncio.Event()

    class FakeRestClient:
        async def fetch_native_consistency_ohlcv(
            self,
            symbol: str,
            *,
            limit: int,
            end_timestamp_ms: int | None = None,
            priority: bool = False,
        ) -> list[list[float]]:
            assert limit >= 1
            calls.append((symbol, priority))
            await release.wait()
            return [[float(end_timestamp_ms or minute), 1.0, 1.1, 0.9, 1.05, 10.0]]

    service.rest_client = FakeRestClient()
    for index in range(data_service_module.NATIVE_CONSISTENCY_BACKGROUND_TASK_LIMIT):
        await service._fetch_native_consistency_bars(
            f"ASSET{index}/USDT",
            [{"timestamp": timestamp}],
            wait_for_completion=False,
        )

    await service._fetch_native_consistency_bars(
        "OVERFLOW/USDT",
        [{"timestamp": timestamp}],
        wait_for_completion=False,
    )
    await asyncio.sleep(0)
    await asyncio.sleep(0.01)

    tasks = list(service._native_consistency_bars_tasks.values())
    assert len(tasks) == data_service_module.NATIVE_CONSISTENCY_BACKGROUND_TASK_LIMIT
    assert len(calls) == data_service_module.NATIVE_CONSISTENCY_BACKGROUND_TASK_LIMIT
    assert all(priority is False for _symbol, priority in calls)

    release.set()
    await asyncio.gather(*tasks)
    await asyncio.sleep(0)
    assert not service._native_consistency_bars_tasks


@pytest.mark.asyncio
async def test_native_consistency_priority_refresh_bypasses_background_task() -> None:
    service = _service()
    timestamp = int(time.time() * 1000)
    minute = timestamp - timestamp % 60_000
    low_started = asyncio.Event()
    release_low = asyncio.Event()
    calls: list[bool] = []

    class FakeRestClient:
        async def fetch_native_consistency_ohlcv(
            self,
            _symbol: str,
            *,
            limit: int,
            end_timestamp_ms: int | None = None,
            priority: bool = False,
        ) -> list[list[float]]:
            assert limit >= 1
            calls.append(priority)
            if not priority:
                low_started.set()
                await release_low.wait()
            return [[float(end_timestamp_ms or minute), 1.0, 1.1, 0.9, 1.05, 10.0]]

    service.rest_client = FakeRestClient()
    snapshots = [{"timestamp": timestamp}]
    background = asyncio.create_task(
        service._fetch_native_consistency_bars(
            "BTC/USDT",
            snapshots,
            wait_for_completion=False,
            priority=False,
        )
    )
    await background
    await asyncio.wait_for(low_started.wait(), timeout=1.0)

    authoritative = await asyncio.wait_for(
        service._fetch_native_consistency_bars(
            "BTC/USDT",
            snapshots,
            wait_for_completion=True,
            priority=True,
        ),
        timeout=1.0,
    )

    assert int(authoritative[0][0]) == minute
    assert calls == [False, True]
    release_low.set()
    await asyncio.gather(*service._native_consistency_bars_tasks.values())


@pytest.mark.asyncio
async def test_native_consistency_bars_refresh_when_cache_misses_fact_window() -> None:
    service = _service()
    calls = 0
    current_timestamp = int(time.time() * 1000)
    current_minute = (current_timestamp // 60_000) * 60_000
    previous_minute = current_minute - 60_000

    class FakeRestClient:
        async def fetch_ohlcv(
            self, _symbol: str, *, timeframe: str, limit: int
        ) -> list[list[float]]:
            nonlocal calls
            assert timeframe == "1m"
            assert limit >= 1
            calls += 1
            open_time = previous_minute if calls == 1 else current_minute
            return [[float(open_time), 1.0, 1.1, 0.9, 1.05, 10.0]]

    service.rest_client = FakeRestClient()
    previous = await service._fetch_native_consistency_bars(
        "BTC/USDT",
        [{"timestamp": previous_minute}],
    )
    current = await service._fetch_native_consistency_bars(
        "BTC/USDT",
        [{"timestamp": current_timestamp}],
    )

    assert int(previous[0][0]) == previous_minute
    assert int(current[0][0]) == current_minute
    assert calls == 2


@pytest.mark.asyncio
async def test_native_consistency_bars_do_not_join_an_older_inflight_window() -> None:
    service = _service()
    current_minute = (int(time.time() * 1000) // 60_000) * 60_000
    previous_minute = current_minute - 60_000
    previous_started = asyncio.Event()
    release_previous = asyncio.Event()
    requested_windows: list[int | None] = []

    class FakeRestClient:
        async def fetch_ohlcv(
            self,
            _symbol: str,
            *,
            timeframe: str,
            limit: int,
            end_timestamp_ms: int | None = None,
        ) -> list[list[float]]:
            assert timeframe == "1m"
            assert limit >= 1
            requested_windows.append(end_timestamp_ms)
            if end_timestamp_ms == previous_minute:
                previous_started.set()
                await release_previous.wait()
            return [[float(end_timestamp_ms or 0), 1.0, 1.1, 0.9, 1.05, 10.0]]

    service.rest_client = FakeRestClient()
    previous_task = asyncio.create_task(
        service._fetch_native_consistency_bars(
            "BTC/USDT",
            [{"timestamp": previous_minute}],
        )
    )
    await previous_started.wait()

    current = await service._fetch_native_consistency_bars(
        "BTC/USDT",
        [{"timestamp": current_minute}],
    )
    release_previous.set()
    previous = await previous_task

    assert int(previous[0][0]) == previous_minute
    assert int(current[0][0]) == current_minute
    assert requested_windows == [previous_minute, current_minute]
    cached_rows = service._native_consistency_bars_cache["BTC/USDT"][1]
    assert {int(row[0]) for row in cached_rows} == {previous_minute, current_minute}


@pytest.mark.asyncio
async def test_native_consistency_bar_cache_evicts_oldest_symbols_at_bound() -> None:
    service = _service()
    current_timestamp = int(time.time() * 1000)
    current_minute = (current_timestamp // 60_000) * 60_000
    calls: list[str] = []

    class FakeRestClient:
        async def fetch_ohlcv(
            self, symbol: str, *, timeframe: str, limit: int
        ) -> list[list[float]]:
            assert timeframe == "1m"
            assert limit >= 1
            calls.append(symbol)
            return [[float(current_minute), 1.0, 1.1, 0.9, 1.05, 10.0]]

    service.rest_client = FakeRestClient()
    for index in range(data_service_module.NATIVE_CONSISTENCY_BARS_CACHE_MAX_KEYS + 1):
        await service._fetch_native_consistency_bars(
            f"ASSET{index}/USDT",
            [{"timestamp": current_timestamp}],
        )

    cache = service._native_consistency_bars_cache
    assert len(cache) == data_service_module.NATIVE_CONSISTENCY_BARS_CACHE_MAX_KEYS
    assert "ASSET0/USDT" not in cache
    assert (
        f"ASSET{data_service_module.NATIVE_CONSISTENCY_BARS_CACHE_MAX_KEYS}/USDT"
        in cache
    )
    assert len(calls) == data_service_module.NATIVE_CONSISTENCY_BARS_CACHE_MAX_KEYS + 1


@pytest.mark.asyncio
async def test_shadow_market_fact_path_is_anchored_to_result_minute() -> None:
    service = _service()
    entry_ms = 1_780_000_059_900
    result_ms = 1_780_000_300_100
    first_open = entry_ms - entry_ms % 60_000
    last_open = result_ms - result_ms % 60_000
    requested: dict[str, Any] = {}

    class FakeRestClient:
        async def fetch_ohlcv(
            self,
            symbol: str,
            *,
            timeframe: str,
            limit: int,
            end_timestamp_ms: int | None = None,
        ) -> list[list[float]]:
            requested.update(
                symbol=symbol,
                timeframe=timeframe,
                limit=limit,
                end_timestamp_ms=end_timestamp_ms,
            )
            return [
                [float(open_time), 100.0, 101.0, 99.0, 100.5, 10.0]
                for open_time in range(first_open, last_open + 60_000, 60_000)
            ]

    service.rest_client = FakeRestClient()
    entry_fact = {
        "symbol": "BTC/USDT",
        "source_timestamp_ms": entry_ms,
    }
    result_fact = {
        "symbol": "BTC/USDT",
        "source_timestamp_ms": result_ms,
    }

    await service.verify_market_fact_path(entry_fact, result_fact)

    assert requested == {
        "symbol": "BTC/USDT",
        "timeframe": "1m",
        "limit": ((last_open - first_open) // 60_000) + 3,
        "end_timestamp_ms": last_open + 60_000,
    }


@pytest.mark.asyncio
async def test_shadow_market_fact_path_prefers_isolated_native_lane() -> None:
    service = _service()
    entry_ms = 1_780_000_059_900
    result_ms = 1_780_000_300_100
    first_open = entry_ms - entry_ms % 60_000
    last_open = result_ms - result_ms % 60_000
    requested: dict[str, Any] = {}

    class FakeRestClient:
        async def fetch_native_consistency_ohlcv(
            self,
            symbol: str,
            *,
            limit: int,
            end_timestamp_ms: int | None = None,
            priority: bool = True,
        ) -> list[list[float]]:
            requested.update(
                symbol=symbol,
                limit=limit,
                end_timestamp_ms=end_timestamp_ms,
                priority=priority,
            )
            return [
                [float(open_time), 100.0, 101.0, 99.0, 100.5, 10.0]
                for open_time in range(first_open, last_open + 60_000, 60_000)
            ]

        async def fetch_ohlcv(self, *_args: Any, **_kwargs: Any) -> list[list[float]]:
            raise AssertionError("shadow verification must use the isolated native lane")

    service.rest_client = FakeRestClient()

    await service.verify_market_fact_path(
        {"symbol": "BTC/USDT", "source_timestamp_ms": entry_ms},
        {"symbol": "BTC/USDT", "source_timestamp_ms": result_ms},
    )

    assert requested == {
        "symbol": "BTC/USDT",
        "limit": ((last_open - first_open) // 60_000) + 3,
        "end_timestamp_ms": last_open,
        "priority": False,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cached_high", "fresh_high", "result_minute_open", "expected_status", "pending", "calls"),
    [
        (103.0, 103.0, True, "clean", False, 0),
        (101.0, 103.0, True, "clean", False, 1),
        (101.0, 101.0, True, "quarantined", True, 1),
        (101.0, 101.0, False, "quarantined", False, 1),
    ],
)
async def test_shadow_path_rechecks_outdated_result_candle(
    monkeypatch: pytest.MonkeyPatch,
    cached_high: float,
    fresh_high: float,
    result_minute_open: bool,
    expected_status: str,
    pending: bool,
    calls: int,
) -> None:
    service = _service()
    symbol = "BTC/USDT"
    last_open = 1_780_000_320_000
    first_open = last_open - 60_000
    result_ms = last_open + 15_000
    clock_ms = last_open + (16_000 if result_minute_open else 61_000)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromtimestamp(clock_ms / 1000, tz)

    monkeypatch.setattr(data_service_module, "datetime", FixedDateTime)
    identity = {
        "inst_id": "BTC-USDT-SWAP",
        "inst_type": "SWAP",
        "uly": "BTC-USDT",
        "contract_spec_version": "test-spec",
    }
    entry = {
        "symbol": symbol,
        "source_timestamp_ms": first_open + 10_000,
        "prices": {"last": 100.0},
        "native_identity": identity,
    }
    result = {
        **entry,
        "source_timestamp_ms": result_ms,
        "prices": {"last": 102.0},
    }

    def candles(result_high: float) -> list[list[float]]:
        return [
            [first_open, 100.0, 101.0, 99.0, 100.0, 10.0],
            [last_open, 100.0, result_high, 99.0, 100.0, 10.0],
        ]

    requests = []

    class FakeRestClient:
        async def fetch_native_consistency_ohlcv(
            self, requested_symbol, *, limit, end_timestamp_ms, priority
        ):
            requests.append((requested_symbol, end_timestamp_ms, priority))
            return candles(fresh_high)

    service.rest_client = FakeRestClient()
    service._native_consistency_bars_cache = {
        symbol: (asyncio.get_running_loop().time(), candles(cached_high)),
    }

    path = await service.verify_market_fact_path(entry, result)

    assert path["status"] == expected_status
    assert path.get("pending_result_candle", False) is pending
    assert requests == [(symbol, last_open, False)] * calls


@pytest.mark.asyncio
async def test_feature_vector_can_defer_ticker_rest_for_market_batch_scan() -> None:
    service = _service()
    stale_timestamp_ms = int(
        (time.time() - data_service_module.TICKER_CACHE_MAX_AGE_SECONDS - 60) * 1000
    )

    class FakeWsClient:
        latest_tickers = {
            "PROS/USDT": {
                "symbol": "PROS/USDT",
                "last_price": 0.3902,
                "bid": 0.3901,
                "ask": 0.3903,
                "timestamp": stale_timestamp_ms,
            }
        }

    class FakeRestClient:
        def __init__(self) -> None:
            self.symbols: list[str] = []

        async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
            self.symbols.append(symbol)
            return {
                "last": 0.5666,
                "bid": 0.5665,
                "ask": 0.5667,
                "timestamp": int(time.time() * 1000),
            }

    async def noop_sentiment(_symbols):
        return None

    service.ws_client = FakeWsClient()
    rest_client = FakeRestClient()
    service.rest_client = rest_client
    service._last_sentiment_update = None
    service._sentiment_refresh_task = None
    service.refresh_sentiment = noop_sentiment  # type: ignore[method-assign]

    vector = await service.get_feature_vector(
        "PROS/USDT",
        wait_for_sentiment=False,
        block_on_remote_ticker=False,
        block_on_remote_indicators=False,
        allow_cached_indicator_build=False,
        allow_indicator_background_refresh=False,
    )

    assert rest_client.symbols == []
    assert vector.current_price == pytest.approx(0.3902)
    assert vector.price_source == "stale_websocket"


@pytest.mark.asyncio
async def test_ticker_snapshot_refreshes_fresh_but_inconsistent_ws_cache() -> None:
    service = _service()
    fresh_timestamp_ms = int(time.time() * 1000)

    class FakeWsClient:
        latest_tickers = {
            "PROS/USDT": {
                "symbol": "PROS/USDT",
                "last_price": 0.3902,
                "bid": 0.3901,
                "ask": 0.3903,
                "high_24h": 0.569,
                "low_24h": 0.5491,
                "timestamp": fresh_timestamp_ms,
                "source": "websocket",
            }
        }

    class FakeRestClient:
        def __init__(self) -> None:
            self.symbols: list[str] = []

        async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
            self.symbols.append(symbol)
            return {
                "last": 0.5531,
                "bid": 0.5530,
                "ask": 0.5533,
                "high": 0.578,
                "low": 0.5491,
                "baseVolume": 1234,
                "percentage": 1.2,
                "timestamp": int(time.time() * 1000),
                "info": {"instId": "PROS-USDT-SWAP"},
            }

    service.ws_client = FakeWsClient()
    rest_client = FakeRestClient()
    service.rest_client = rest_client

    snapshot = await service._get_ticker_snapshot("PROS/USDT")

    assert rest_client.symbols == ["PROS/USDT"]
    assert snapshot["last_price"] == pytest.approx(0.5531)
    assert snapshot["source"] == "rest"
    assert service.ws_client.latest_tickers["PROS/USDT"]["last_price"] == pytest.approx(0.5531)


@pytest.mark.asyncio
async def test_authoritative_ticker_refresh_never_falls_back_to_websocket_cache() -> None:
    service = _service()
    fresh_timestamp_ms = int(time.time() * 1000)

    class FakeWsClient:
        latest_tickers = {
            "PROS/USDT": {
                "symbol": "PROS/USDT",
                "last_price": 0.3902,
                "bid": 0.3901,
                "ask": 0.3903,
                "timestamp": fresh_timestamp_ms,
                "source": "websocket",
            }
        }

    class FakeRestClient:
        async def fetch_ticker(self, _symbol: str, **kwargs: Any) -> dict[str, Any]:
            assert kwargs == {
                "wait_for_completion": True,
                "priority": True,
            }
            return {
                "ticker_refresh_in_background": True,
                "ticker_timeout": True,
            }

    service.ws_client = FakeWsClient()
    service.rest_client = FakeRestClient()

    snapshot = await service._get_ticker_snapshot(
        "PROS/USDT",
        require_authoritative_snapshot=True,
    )

    assert snapshot["ticker_snapshot_available"] is False
    assert snapshot["ticker_authoritative_required"] is True
    assert snapshot["ticker_remote_refresh_in_background"] is True
    assert "last_price" not in snapshot
    assert snapshot["source"] == "unavailable"


@pytest.mark.asyncio
async def test_authoritative_ticker_reuses_complete_websocket_native_snapshot() -> None:
    service = _service()
    timestamp_ms = int(time.time() * 1000)
    ticker = {
        "symbol": "PROS/USDT",
        "last_price": 0.3902,
        "bid": 0.3901,
        "ask": 0.3903,
        "high_24h": 0.4000,
        "low_24h": 0.3800,
        "timestamp": timestamp_ms,
        "source_timestamp_ms": timestamp_ms,
        "source": "websocket",
    }
    ready = {
        **ticker,
        "orderbook_fact": {"bid": 0.3901, "ask": 0.3903},
        "mark_price_fact": {"price": 0.3902},
        "index_price_fact": {"price": 0.3900},
        "native_consistency_bars_1m": [[timestamp_ms, 0.39, 0.391, 0.389, 0.3902, 1.0]],
        "market_source_consistency": {
            "version": MARKET_SOURCE_CONSISTENCY_VERSION,
            "status": "clean",
            "reasons": [],
            "assertions": {
                "native_identity_verified": True,
                "executable_quotes_verified": True,
                "tick_alignment_verified": True,
                "reference_prices_verified": True,
                "market_continuity_verified": True,
            },
        },
        "market_fact": {"quality": {"status": "clean"}},
    }

    class FakeWsClient:
        latest_tickers = {"PROS/USDT": ticker}

    class FakeRestClient:
        async def fetch_ticker(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise AssertionError("complete websocket facts must suppress duplicate REST ticker")

    async def attach(_symbol: str, _snapshot: dict[str, Any], *, block_on_remote: bool) -> dict[str, Any]:
        assert block_on_remote is False
        return ready

    service.ws_client = FakeWsClient()
    service.rest_client = FakeRestClient()
    service._attach_native_market_fact = attach  # type: ignore[method-assign]

    snapshot = await service._get_ticker_snapshot(
        "PROS/USDT",
        require_authoritative_snapshot=True,
    )

    assert snapshot["source"] == "websocket"
    assert snapshot["ticker_authoritative_source"] == "websocket"


@pytest.mark.asyncio
async def test_blocking_ticker_refresh_keeps_rest_as_primary_over_fresh_ws_cache() -> None:
    service = _service()
    fresh_timestamp_ms = int(time.time() * 1000)

    class FakeWsClient:
        latest_tickers = {
            "PROS/USDT": {
                "symbol": "PROS/USDT",
                "last_price": 0.3902,
                "bid": 0.3901,
                "ask": 0.3903,
                "high_24h": 0.4000,
                "low_24h": 0.3800,
                "timestamp": fresh_timestamp_ms,
                "source": "websocket",
            }
        }

    class FakeRestClient:
        async def fetch_ticker(self, _symbol: str) -> dict[str, Any]:
            return {
                "last": 0.5666,
                "bid": 0.5665,
                "ask": 0.5667,
                "high": 0.5700,
                "low": 0.5500,
                "baseVolume": 1234,
                "timestamp": fresh_timestamp_ms + 1,
                "info": {"instId": "PROS-USDT-SWAP"},
            }

    service.ws_client = FakeWsClient()
    service.rest_client = FakeRestClient()

    snapshot = await service._get_ticker_snapshot("PROS/USDT")

    assert snapshot["source"] == "rest"
    assert snapshot["last_price"] == pytest.approx(0.5666)
    assert [item["source"] for item in snapshot["market_source_snapshots"]] == [
        "rest",
        "websocket",
    ]


@pytest.mark.asyncio
async def test_blocking_ticker_refresh_excludes_stale_ws_comparison_source() -> None:
    service = _service()
    rest_timestamp_ms = int(time.time() * 1000)

    class FakeWsClient:
        latest_tickers = {
            "PROS/USDT": {
                "symbol": "PROS/USDT",
                "last_price": 0.3902,
                "bid": 0.3901,
                "ask": 0.3903,
                "high_24h": 0.4000,
                "low_24h": 0.3800,
                "timestamp": rest_timestamp_ms - 5_000,
                "source": "websocket",
            }
        }

    class FakeRestClient:
        async def fetch_ticker(self, _symbol: str) -> dict[str, Any]:
            return {
                "last": 0.5666,
                "bid": 0.5665,
                "ask": 0.5667,
                "high": 0.5700,
                "low": 0.5500,
                "baseVolume": 1234,
                "timestamp": rest_timestamp_ms,
                "info": {"instId": "PROS-USDT-SWAP"},
            }

    service.ws_client = FakeWsClient()
    service.rest_client = FakeRestClient()

    snapshot = await service._get_ticker_snapshot("PROS/USDT")

    assert snapshot["source"] == "rest"
    assert [item["source"] for item in snapshot["market_source_snapshots"]] == [
        "rest",
    ]


def test_last_trade_outside_current_book_is_not_cache_corruption() -> None:
    service = _service()

    issue = service._ticker_snapshot_consistency_issue(
        {
            "last_price": 0.5530,
            "bid": 0.5531,
            "ask": 0.5532,
            "high_24h": 0.56,
            "low_24h": 0.54,
        }
    )

    assert issue is None


@pytest.mark.asyncio
async def test_market_batch_does_not_schedule_derivatives_refresh() -> None:
    service = _service()
    scheduled: list[str] = []
    service._schedule_derivatives_background_refresh = lambda symbol, **_kwargs: scheduled.append(symbol)  # type: ignore[method-assign]

    result = await service._get_derivatives_snapshot(
        "PROS/USDT",
        block_on_remote=False,
        allow_background_refresh=False,
    )

    assert result == {}
    assert scheduled == []


@pytest.mark.asyncio
async def test_blocking_derivatives_read_refreshes_stale_cache() -> None:
    service = _service()
    service._derivatives_update_interval = 20.0
    service._derivatives_cache["PROS/USDT"] = {
        "updated_at": datetime.now(UTC) - timedelta(seconds=30),
        "data": {"funding_rate": 0.001},
    }
    refresh_calls: list[str] = []

    async def refresh(symbol: str) -> dict[str, Any]:
        refresh_calls.append(symbol)
        return {"funding_rate": 0.002, "source": "fresh_rest"}

    service._refresh_derivatives_snapshot = refresh  # type: ignore[method-assign]

    result = await service._get_derivatives_snapshot(
        "PROS/USDT",
        block_on_remote=True,
    )

    assert refresh_calls == ["PROS/USDT"]
    assert result == {"funding_rate": 0.002, "source": "fresh_rest"}
    assert "derivatives_snapshot_stale" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "funding_age_seconds, settlement_seconds",
    [(None, 3600), (1, 3600), (30, 3600), (1, -1), (1, 0)],
)
async def test_final_derivatives_cache_age_uses_funding_receipt(
    funding_age_seconds,
    settlement_seconds,
) -> None:
    service = _service()
    service._derivatives_update_interval = 20.0
    now = datetime.now(UTC)
    reference = {
        "price": 100.0,
        "source_timestamp_ms": int(now.timestamp() * 1000),
        "received_at": now.isoformat(),
    }
    cached = {
        "orderbook_data_available": True,
        "orderbook_bid_depth": 10.0,
        "orderbook_ask_depth": 11.0,
        "orderbook_fact": {**reference, "bid": 100.0, "ask": 100.1},
        "reference_prices_data_available": True,
        "mark_price_fact": dict(reference),
        "index_price_fact": dict(reference),
        "derivatives_required_data_available": True,
        "funding_data_available": True,
        "funding_rate": 0.0001,
        "funding_interval_minutes": 480.0,
        "next_funding_time": (now + timedelta(seconds=settlement_seconds)).isoformat(),
        "funding_rate_observed_at": (now - timedelta(seconds=31)).isoformat(),
    }
    if funding_age_seconds is not None:
        cached["funding_rate_received_at"] = (
            now - timedelta(seconds=funding_age_seconds)
        ).isoformat()
    # A broad market refresh just updated the executable routes while
    # retaining the funding receipt from an earlier final analysis.
    service._derivatives_cache["ETH/USDT"] = {
        "updated_at": now,
        "data": cached,
    }
    calls = []

    async def refresh(symbol, **kwargs):
        calls.append((symbol, kwargs.get("require_funding")))
        return {"funding_data_available": True, "refreshed": True}

    service._refresh_derivatives_snapshot = refresh

    result = await service._get_derivatives_snapshot("ETH/USDT", require_funding=True)

    if funding_age_seconds == 1 and settlement_seconds > 0:
        assert calls == []
        assert result == cached
    else:
        assert calls == [("ETH/USDT", True)]
        assert result["refreshed"] is True


@pytest.mark.asyncio
async def test_incomplete_derivatives_cache_is_not_reused_as_fresh() -> None:
    service = _service()
    service._derivatives_update_interval = 20.0
    service._derivatives_cache["PROS/USDT"] = {
        "updated_at": datetime.now(UTC),
        "data": {
            "funding_rate": 0.001,
            "derivatives_required_data_available": False,
            "orderbook_data_available": False,
        },
    }
    refresh_calls: list[str] = []

    async def refresh(symbol: str) -> dict[str, Any]:
        refresh_calls.append(symbol)
        return {
            "derivatives_required_data_available": True,
            "orderbook_data_available": True,
            "orderbook_bid_depth": 10.0,
            "orderbook_ask_depth": 11.0,
            "mark_price": 100.0,
            "mark_price_fact": {
                "price": 100.0,
                "source_timestamp_ms": int(time.time() * 1000),
            },
        }

    service._refresh_derivatives_snapshot = refresh  # type: ignore[method-assign]

    result = await service._get_derivatives_snapshot("PROS/USDT", block_on_remote=True)

    assert refresh_calls == ["PROS/USDT"]
    assert result["derivatives_required_data_available"] is True


@pytest.mark.asyncio
async def test_recent_incomplete_derivatives_cache_suppresses_retry_storm() -> None:
    service = _service()
    service._derivatives_update_interval = 20.0
    service._derivatives_cache["PROS/USDT"] = {
        "updated_at": datetime.now(UTC),
        "data": {
            "derivatives_required_data_available": False,
            "orderbook_data_available": False,
        },
    }
    scheduled: list[str] = []
    service._schedule_derivatives_background_refresh = lambda symbol, **_kwargs: scheduled.append(symbol)  # type: ignore[method-assign]

    result = await service._get_derivatives_snapshot(
        "PROS/USDT",
        block_on_remote=False,
    )

    assert scheduled == []
    assert result["derivatives_snapshot_stale"] is True
    assert result["derivatives_required_data_available"] is False
    assert result["derivatives_refresh_suppressed"] is True
    assert result["derivatives_refresh_retry_after_seconds"] > 0


@pytest.mark.asyncio
async def test_incomplete_derivatives_cache_retries_after_backoff() -> None:
    service = _service()
    service._derivatives_update_interval = 20.0
    service._derivatives_cache["PROS/USDT"] = {
        "updated_at": datetime.now(UTC) - timedelta(seconds=16),
        "data": {
            "derivatives_required_data_available": False,
            "orderbook_data_available": False,
        },
    }
    scheduled: list[str] = []
    service._schedule_derivatives_background_refresh = lambda symbol, **_kwargs: scheduled.append(symbol)  # type: ignore[method-assign]

    result = await service._get_derivatives_snapshot(
        "PROS/USDT",
        block_on_remote=False,
    )

    assert scheduled == ["PROS/USDT"]
    assert result["derivatives_refresh_in_background"] is True
    assert result["derivatives_required_data_available"] is False


@pytest.mark.asyncio
async def test_derivatives_refresh_timeout_keeps_shared_task_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    monkeypatch.setattr(data_service_module, "DERIVATIVES_REFRESH_TIMEOUT_SECONDS", 0.01)
    started = asyncio.Event()
    release = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow_refresh(_symbol: str) -> dict[str, Any]:
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return {"funding_rate": 0.002}

    service._refresh_derivatives_snapshot = slow_refresh  # type: ignore[method-assign]

    result = await service._get_derivatives_snapshot("ETH/USDT", block_on_remote=True)

    assert result["derivatives_refresh_in_background"] is True
    assert result["derivatives_refresh_timeout"] is True
    await asyncio.wait_for(started.wait(), timeout=0.2)
    task = service._derivatives_priority_refresh_tasks["ETH/USDT"]
    assert not task.cancelled()

    release.set()
    completed = await asyncio.wait_for(task, timeout=0.2)
    assert completed["funding_rate"] == pytest.approx(0.002)
    assert not cancelled.is_set()
    await asyncio.sleep(0)
    assert "ETH/USDT" not in service._derivatives_priority_refresh_tasks


@pytest.mark.asyncio
async def test_blocking_market_derivatives_refresh_skips_optional_routes() -> None:
    service = _service()
    service._derivatives_failed_at = {}
    service._derivatives_refresh_tasks = {}
    calls: list[tuple[bool, bool, bool]] = []
    service._get_instrument_spec = (  # type: ignore[method-assign]
        lambda _symbol, **_kwargs: asyncio.sleep(
            0,
            result={"instId": "ETH-USDT-SWAP"},
        )
    )

    class FakeRestClient:
        async def fetch_derivatives_snapshot(
            self,
            _symbol: str,
            *,
            contract_spec: dict,
            required_only: bool = False,
            require_funding: bool = False,
            priority: bool = False,
            native_market_facts: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            calls.append((required_only, require_funding, priority))
            return {"orderbook_bid_depth": 10.0}

    service.rest_client = FakeRestClient()

    await service._get_derivatives_snapshot("ETH/USDT", block_on_remote=True)

    assert calls == [(True, False, True)]


@pytest.mark.asyncio
async def test_priority_derivatives_refresh_does_not_wait_for_background_refresh() -> None:
    service = _service()
    background_started = asyncio.Event()
    release_background = asyncio.Event()
    calls: list[bool] = []

    async def refresh(
        _symbol: str,
        *,
        required_only: bool = False,
        require_funding: bool = False,
        priority: bool = False,
    ) -> dict[str, Any]:
        calls.append(priority)
        if priority:
            return {"refresh_lane": "priority"}
        background_started.set()
        await release_background.wait()
        return {"refresh_lane": "background"}

    service._refresh_derivatives_snapshot = refresh  # type: ignore[method-assign]
    service._schedule_derivatives_background_refresh("ETH/USDT")
    await asyncio.wait_for(background_started.wait(), timeout=0.2)

    result = await asyncio.wait_for(
        service._get_derivatives_snapshot("ETH/USDT", block_on_remote=True),
        timeout=0.2,
    )

    assert calls == [False, True]
    assert result["refresh_lane"] == "priority"
    background_task = service._derivatives_refresh_tasks["ETH/USDT"]
    assert not background_task.done()
    release_background.set()
    await asyncio.wait_for(background_task, timeout=0.2)


@pytest.mark.asyncio
async def test_derivatives_refresh_records_success_without_missing_cache_state() -> None:
    service = _service()
    service._derivatives_failed_at = {}
    service._derivatives_refresh_tasks = {}
    priorities: list[bool] = []
    service._get_instrument_spec = (  # type: ignore[method-assign]
        lambda _symbol, **_kwargs: asyncio.sleep(0, result={"instId": "PROS-USDT-SWAP"})
    )

    class FakeRestClient:
        async def fetch_derivatives_snapshot(
            self,
            _symbol: str,
            *,
            contract_spec: dict,
            required_only: bool = False,
            require_funding: bool = False,
            priority: bool = False,
            native_market_facts: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            assert contract_spec["instId"] == "PROS-USDT-SWAP"
            priorities.append(priority)
            return {"funding_rate": 0.001, "orderbook_bid_depth": 10.0}

    service.rest_client = FakeRestClient()

    result = await service._refresh_derivatives_snapshot("PROS/USDT")

    assert result["funding_rate"] == pytest.approx(0.001)
    assert priorities == [False]
    assert "PROS/USDT" not in service._derivatives_failed_at
    assert service._derivatives_cache["PROS/USDT"]["data"] == result


@pytest.mark.asyncio
async def test_market_derivatives_refresh_requests_required_routes_only() -> None:
    service = _service()
    service._derivatives_failed_at = {}
    service._derivatives_refresh_tasks = {}
    service._get_instrument_spec = (  # type: ignore[method-assign]
        lambda _symbol, **_kwargs: asyncio.sleep(0, result={"instId": "ETH-USDT-SWAP"})
    )
    calls: list[tuple[bool, bool]] = []

    class FakeRestClient:
        async def fetch_derivatives_snapshot(
            self,
            _symbol: str,
            *,
            contract_spec: dict,
            required_only: bool = False,
            priority: bool = False,
        ) -> dict[str, Any]:
            assert contract_spec["instId"] == "ETH-USDT-SWAP"
            calls.append((required_only, priority))
            return {
                "orderbook_data_available": True,
                "orderbook_bid_depth": 10.0,
                "orderbook_ask_depth": 12.0,
                "mark_price": 100.0,
                "mark_price_fact": {"price": 100.0, "source_timestamp_ms": 1},
                "derivatives_required_data_available": True,
            }

    service.rest_client = FakeRestClient()

    result = await service._get_derivatives_snapshot(
        "ETH/USDT",
        block_on_remote=True,
        allow_background_refresh=False,
    )

    assert calls == [(True, True)]
    assert result["derivatives_required_data_available"] is True


@pytest.mark.asyncio
async def test_final_derivatives_refresh_blocks_when_contract_spec_is_unavailable() -> None:
    service = _service()
    service._derivatives_failed_at = {}
    service._derivatives_refresh_tasks = {}

    async def missing_spec(_symbol: str, **_kwargs: Any) -> dict[str, Any]:
        return {}

    service._get_instrument_spec = missing_spec  # type: ignore[method-assign]

    class FakeRestClient:
        async def fetch_derivatives_snapshot(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise AssertionError("must not fetch derivatives without native contract spec")

    service.rest_client = FakeRestClient()

    result = await service._refresh_derivatives_snapshot(
        "ETH/USDT",
        required_only=True,
        require_funding=True,
    )

    assert result["derivatives_required_data_available"] is False
    assert result["derivatives_unavailable_reason"] == "contract_spec_unavailable"
    assert result["derivatives_route_status"]["failed"] == ["contract_spec"]


@pytest.mark.asyncio
async def test_final_derivatives_refresh_requires_funding_route() -> None:
    service = _service()
    service._derivatives_failed_at = {}
    service._derivatives_refresh_tasks = {}
    service._get_instrument_spec = (  # type: ignore[method-assign]
        lambda _symbol, **_kwargs: asyncio.sleep(0, result={"instId": "ETH-USDT-SWAP"})
    )
    calls: list[tuple[bool, bool, bool]] = []

    class FakeRestClient:
        async def fetch_derivatives_snapshot(
            self,
            _symbol: str,
            *,
            contract_spec: dict,
            required_only: bool = False,
            require_funding: bool = False,
            priority: bool = False,
        ) -> dict[str, Any]:
            calls.append((required_only, require_funding, priority))
            return {
                "orderbook_data_available": True,
                "orderbook_bid_depth": 10.0,
                "orderbook_ask_depth": 12.0,
                "mark_price": 100.0,
                "mark_price_fact": {"price": 100.0, "source_timestamp_ms": 1},
                "funding_data_available": True,
                "funding_rate": 0.0001,
                "funding_interval_minutes": 480.0,
                "next_funding_time": "2026-08-23T08:00:00+00:00",
                "funding_rate_observed_at": "2026-08-23T00:00:00+00:00",
                "derivatives_required_data_available": True,
            }

    service.rest_client = FakeRestClient()

    result = await service._get_derivatives_snapshot(
        "ETH/USDT",
        block_on_remote=True,
        allow_background_refresh=False,
        require_funding=True,
    )

    assert calls == [(True, True, True)]
    assert result["funding_data_available"] is True


@pytest.mark.asyncio
async def test_feature_market_fact_proves_rest_ws_book_reference_and_native_path() -> None:
    service = _service()
    timestamp = int(time.time() * 1000)
    minute_open = timestamp - timestamp % 60_000
    spec = {
        "instId": "PROS-USDT-SWAP",
        "instType": "SWAP",
        "uly": "PROS-USDT",
        "instFamily": "PROS-USDT",
        "ctType": "linear",
        "ctVal": "1",
        "ctMult": "1",
        "ctValCcy": "PROS",
        "settleCcy": "USDT",
        "lotSz": "1",
        "minSz": "1",
        "tickSz": "0.0001",
        "state": "live",
    }

    class FakeWsClient:
        latest_tickers = {
            "PROS/USDT": {
                "symbol": "PROS/USDT",
                "inst_id": "PROS-USDT-SWAP",
                "inst_type": "SWAP",
                "last_price": 0.5531,
                "bid": 0.5530,
                "ask": 0.5532,
                "high_24h": 0.56,
                "low_24h": 0.54,
                "notional_24h_usdt": 1_000_000.0,
                "volume_24h_contracts": 2_000_000.0,
                "volume_24h_base": 2_000_000.0,
                "timestamp": timestamp,
                "source": "websocket",
                "source_endpoint": "okx_ws_public",
                "source_channel": "tickers",
            }
        }

    class FakeRestClient:
        async def fetch_ticker(self, _symbol: str) -> dict[str, Any]:
            return {
                "last": 0.5531,
                "bid": 0.5530,
                "ask": 0.5532,
                "high": 0.56,
                "low": 0.54,
                "baseVolume": 2_000_000.0,
                "quoteVolume": 1_106_200.0,
                "percentage": 1.0,
                "timestamp": timestamp,
                "info": {
                    "instId": "PROS-USDT-SWAP",
                    "ts": str(timestamp),
                    "vol24h": "2000000",
                    "volCcy24h": "2000000",
                },
            }

        async def fetch_instrument_spec(self, _symbol: str) -> dict[str, Any]:
            return spec

        async def fetch_ohlcv(self, _symbol: str, **_kwargs) -> list[list[float]]:
            return [[minute_open, 0.5528, 0.5534, 0.5527, 0.5531, 10_000.0]]

    service.ws_client = FakeWsClient()
    service.rest_client = FakeRestClient()
    ticker = await service._get_ticker_snapshot("PROS/USDT")
    derivatives = {
        "orderbook_bid_depth": 50_000.0,
        "orderbook_ask_depth": 49_000.0,
        "mark_price": 0.5531,
        "index_price": 0.5530,
        "orderbook_fact": {
            "inst_id": "PROS-USDT-SWAP",
            "inst_type": "SWAP",
            "source_timestamp_ms": timestamp,
            "bid": 0.5530,
            "ask": 0.5532,
            "bid_depth_usdt": 50_000.0,
            "ask_depth_usdt": 49_000.0,
        },
        "mark_price_fact": {
            "inst_id": "PROS-USDT-SWAP",
            "inst_type": "SWAP",
            "source_timestamp_ms": timestamp,
            "price": 0.5531,
        },
        "index_price_fact": {
            "inst_id": "PROS-USDT",
            "inst_type": "INDEX",
            "source_timestamp_ms": timestamp,
            "price": 0.5530,
        },
    }

    enriched = service._attach_market_source_consistency(
        "PROS/USDT", ticker, derivatives
    )
    vector = build_feature_vector(
        "PROS/USDT",
        ticker=enriched,
        derivatives=derivatives,
    )

    assert len(ticker["market_source_snapshots"]) == 2
    assert vector.market_fact["source_consistency"]["status"] == "clean"
    assert vector.market_fact["quality"]["status"] == "clean"


@pytest.mark.parametrize("derivative_age_ms", [-60_000, 60_000])
def test_source_merge_keeps_the_newest_complete_orderbook(derivative_age_ms) -> None:
    service = _service()
    timestamp = 1_700_000_040_000
    book = {
        "inst_id": "BTC-USDT-SWAP", "inst_type": "SWAP",
        "source_timestamp_ms": timestamp, "bid": 99.9, "ask": 100.1,
        "bid_depth_usdt": 50_000.0, "ask_depth_usdt": 60_000.0,
    }
    ticker = {
        "timestamp": timestamp, "last_price": 100.0, "bid": 99.9, "ask": 100.1,
        "orderbook_fact": book, "orderbook_bid_depth": 50_000.0,
        "orderbook_ask_depth": 60_000.0,
    }
    derivative_book = {
        **book, "source_timestamp_ms": timestamp + derivative_age_ms,
        "bid_depth_usdt": 20_000.0, "ask_depth_usdt": 30_000.0,
    }
    merged = service._attach_market_source_consistency(
        "BTC/USDT", ticker, {
            "orderbook_fact": derivative_book,
            "orderbook_bid_depth": 20_000.0, "orderbook_ask_depth": 30_000.0,
        },
    )
    selected = book if derivative_age_ms < 0 else derivative_book
    assert merged["orderbook_fact"] == selected
    assert merged["orderbook_bid_depth"] == selected["bid_depth_usdt"]
    assert merged["orderbook_ask_depth"] == selected["ask_depth_usdt"]


@pytest.mark.asyncio
async def test_cached_native_path_covers_book_time_without_reference_clock_extension() -> None:
    service = _service()
    minute = 1_700_000_040_000
    rows = [[minute, 99.0, 101.0, 98.0, 100.0, 10.0]]
    service._native_consistency_bars_cache = {
        "BTC/USDT": (asyncio.get_running_loop().time(), rows),
    }
    snapshot = {
        "timestamp": minute + 1_000,
        "orderbook_fact": {"source_timestamp_ms": minute + 2_000},
        "mark_price_fact": {"source_timestamp_ms": minute - 180_000},
    }
    assert service._cached_native_consistency_bars("BTC/USDT", [snapshot]) == rows
    snapshot["orderbook_fact"]["source_timestamp_ms"] = minute - 60_000
    assert service._cached_native_consistency_bars("BTC/USDT", [snapshot]) == []


@pytest.mark.asyncio
async def test_feature_vector_uses_canonical_merged_book_without_second_stale_overwrite() -> None:
    service = _service()
    timestamp = 1_700_000_040_000
    book = {
        "source_timestamp_ms": timestamp, "bid": 99.9, "ask": 100.1,
        "bid_depth_usdt": 50_000.0, "ask_depth_usdt": 60_000.0,
    }
    ticker = {
        "timestamp": timestamp, "last_price": 100.0, "bid": 99.9, "ask": 100.1,
        "orderbook_fact": book, "orderbook_bid_depth": 50_000.0,
        "orderbook_ask_depth": 60_000.0,
    }
    derivatives = {
        "orderbook_fact": {**book, "source_timestamp_ms": timestamp - 120_000},
        "orderbook_bid_depth": 20_000.0, "orderbook_ask_depth": 30_000.0,
    }

    async def no_sentiment(_symbol, **_kwargs):
        return None

    service._ensure_sentiment_for_analysis = no_sentiment
    service._get_feature_ticker_snapshot = lambda *_a, **_kw: asyncio.sleep(0, result=ticker)
    service._get_feature_indicator_snapshot = lambda *_a, **_kw: asyncio.sleep(0, result={})
    service._get_feature_derivatives_snapshot = lambda *_a, **_kw: asyncio.sleep(0, result=derivatives)
    vector = await service.get_feature_vector("BTC/USDT", wait_for_sentiment=False)
    assert vector.orderbook_fact == book
    assert vector.orderbook_bid_depth == 50_000.0
    assert vector.orderbook_ask_depth == 60_000.0


@pytest.mark.asyncio
async def test_native_consistency_fetch_includes_source_timestamp_book_window() -> None:
    service = _service()
    minute = 1_700_000_040_000
    requests = []

    async def fetch(_symbol, *, limit, end_timestamp_ms, priority=False):
        requests.append((limit, end_timestamp_ms, priority))
        return [[stamp, 99, 101, 98, 100, 10] for stamp in (minute - 60_000, minute)]

    service.rest_client = SimpleNamespace(fetch_native_consistency_ohlcv=fetch)
    rows = await service._fetch_native_consistency_bars(
        "BTC/USDT", [{
            "timestamp": minute + 1_000,
            "orderbook_fact": {"source_timestamp_ms": minute - 1_000},
        }],
        priority=True,
    )
    assert len(rows) == 2
    assert requests == [(4, minute, True)]


@pytest.mark.asyncio
async def test_attach_native_market_fact_maps_rest_depth_to_canonical_fields() -> None:
    service = _service()
    spec = {
        "instId": "PEPE-USDT-SWAP",
        "instType": "SWAP",
        "uly": "PEPE-USDT",
        "instFamily": "PEPE-USDT",
        "ctType": "linear",
        "ctVal": "1",
        "ctMult": "1",
        "ctValCcy": "PEPE",
        "settleCcy": "USDT",
        "lotSz": "1",
        "minSz": "1",
        "tickSz": "0.000001",
        "state": "live",
    }

    class FakeWsClient:
        latest_orderbooks: dict[str, dict[str, Any]] = {}
        latest_mark_prices: dict[str, dict[str, Any]] = {}

    class FakeRestClient:
        async def fetch_order_book_metrics(
            self, _symbol: str, *, contract_spec: dict[str, Any]
        ) -> dict[str, Any]:
            assert contract_spec == spec
            return {
                "orderbook_data_available": True,
                "orderbook_bid_depth": 321.0,
                "orderbook_ask_depth": 456.0,
                "orderbook_imbalance": -0.173,
                "orderbook_fact": {
                    "inst_id": "PEPE-USDT-SWAP",
                    "inst_type": "SWAP",
                    "source_timestamp_ms": 1_700_000_000_000,
                    "bid": 0.000010,
                    "ask": 0.000011,
                    "bid_depth_usdt": 321.0,
                    "ask_depth_usdt": 456.0,
                },
            }

    service.ws_client = FakeWsClient()
    service.rest_client = FakeRestClient()
    service._get_instrument_spec = (  # type: ignore[method-assign]
        lambda _symbol, **_kwargs: asyncio.sleep(0, result=spec)
    )

    enriched = await service._attach_native_market_fact(
        "PEPE/USDT",
        {
            "symbol": "PEPE/USDT",
            "inst_id": "PEPE-USDT-SWAP",
            "source": "rest",
            "last_price": 0.0000105,
            "bid": 0.000010,
            "ask": 0.000011,
            "notional_24h_usdt": 1_000_000.0,
            "timestamp": 1_700_000_000_000,
        },
        block_on_remote=True,
    )

    assert enriched["orderbook_bid_depth"] == 321.0
    assert enriched["orderbook_ask_depth"] == 456.0
    assert enriched["bid_depth_usdt"] == 321.0
    assert enriched["ask_depth_usdt"] == 456.0
    assert enriched["orderbook_imbalance"] == -0.173
    assert enriched["market_fact"]["liquidity"]["bid_depth_usdt"] == 321.0
    assert enriched["market_fact"]["liquidity"]["ask_depth_usdt"] == 456.0


@pytest.mark.asyncio
async def test_attach_native_market_fact_reuses_snapshot_depth_without_rest() -> None:
    service = _service()
    rest_calls: list[str] = []
    spec = {
        "instId": "DOGE-USDT-SWAP",
        "instType": "SWAP",
        "uly": "DOGE-USDT",
        "ctVal": "10",
        "ctMult": "1",
    }

    class FakeWsClient:
        latest_orderbooks: dict[str, dict[str, Any]] = {}
        latest_mark_prices: dict[str, dict[str, Any]] = {}

    class FakeRestClient:
        async def fetch_order_book_metrics(self, symbol: str, **_kwargs) -> dict[str, Any]:
            rest_calls.append(symbol)
            return {}

    service.ws_client = FakeWsClient()
    service.rest_client = FakeRestClient()
    result = await service._attach_native_market_fact(
        "DOGE/USDT",
        {
            "contract_spec": spec,
            "orderbook_bid_depth": 784_735.0,
            "orderbook_ask_depth": 758_481.0,
            "orderbook_fact": {"source": "rest"},
        },
        block_on_remote=False,
    )

    assert rest_calls == []
    assert result["bid_depth_usdt"] == 784_735.0
    assert result["ask_depth_usdt"] == 758_481.0
    assert result["orderbook_fact"] == {"source": "rest"}
    assert result["contract_spec"] == spec


@pytest.mark.asyncio
async def test_attach_native_market_fact_nonblocking_missing_depth_skips_rest() -> None:
    service = _service()
    rest_calls: list[str] = []

    class FakeWsClient:
        latest_orderbooks: dict[str, dict[str, Any]] = {}
        latest_mark_prices: dict[str, dict[str, Any]] = {}

    class FakeRestClient:
        async def fetch_order_book_metrics(self, symbol: str, **_kwargs) -> dict[str, Any]:
            rest_calls.append(symbol)
            return {}

        async def fetch_instrument_spec(self, symbol: str) -> dict[str, Any]:
            rest_calls.append(symbol)
            return {}

    service.ws_client = FakeWsClient()
    service.rest_client = FakeRestClient()
    service._instrument_spec_cache = {}
    service._instrument_spec_tasks = {}
    service._instrument_spec_failed_at = {}

    await service._attach_native_market_fact(
        "DOGE/USDT",
        {"symbol": "DOGE/USDT"},
        block_on_remote=False,
    )

    assert rest_calls == []


@pytest.mark.asyncio
async def test_nonblocking_native_fact_starts_one_minute_path_refresh_after_service_start() -> None:
    service = _service()
    service._started = True
    timestamp = int(time.time() * 1000)
    calls: list[tuple[str, int]] = []

    class FakeWsClient:
        latest_orderbooks: dict[str, dict[str, Any]] = {}
        latest_mark_prices: dict[str, dict[str, Any]] = {}

    class FakeRestClient:
        async def fetch_native_consistency_ohlcv(
            self,
            symbol: str,
            *,
            limit: int,
            end_timestamp_ms: int | None = None,
        ) -> list[list[float]]:
            calls.append((symbol, limit))
            return [[timestamp - 60_000, 99.0, 101.0, 98.0, 100.0, 10.0]]

    service.ws_client = FakeWsClient()
    service.rest_client = FakeRestClient()
    service._get_instrument_spec = (  # type: ignore[method-assign]
        lambda _symbol, **_kwargs: asyncio.sleep(0, result={})
    )

    await service._attach_native_market_fact(
        "BTC/USDT",
        {
            "symbol": "BTC/USDT",
            "source": "websocket",
            "timestamp": timestamp,
            "source_timestamp_ms": timestamp,
            "received_at": datetime.now(UTC).isoformat(),
        },
        block_on_remote=False,
    )
    await asyncio.sleep(0.05)

    assert calls == [("BTC/USDT", 3)]


@pytest.mark.asyncio
@pytest.mark.parametrize("block_on_remote", [False, True])
@pytest.mark.parametrize("has_snapshot_book", [False, True])
async def test_stale_positive_depth_cannot_suppress_blocking_book_refresh(
    block_on_remote: bool, has_snapshot_book: bool,
) -> None:
    service = _service()
    timestamp = int(time.time() * 1000)
    stale_book = {
        "inst_id": "DOGE-USDT-SWAP", "inst_type": "SWAP",
        "source_timestamp_ms": timestamp - 600_000,
        "bid": 0.1, "ask": 0.11,
        "bid_depth_usdt": 10.0, "ask_depth_usdt": 20.0,
    }
    fresh_book = {
        **stale_book, "source_timestamp_ms": timestamp,
        "bid_depth_usdt": 300.0, "ask_depth_usdt": 400.0,
        "source_endpoint": "okx_rest_market_books",
    }
    service.ws_client = SimpleNamespace(
        latest_orderbooks={"DOGE/USDT": {
            "orderbook_fact": stale_book,
            "orderbook_bid_depth": 10.0, "orderbook_ask_depth": 20.0,
        }},
        latest_mark_prices={},
    )
    calls: list[str] = []

    async def fetch(symbol: str, **_kwargs) -> dict:
        calls.append(symbol)
        return {
            "orderbook_data_available": True,
            "orderbook_bid_depth": 300.0, "orderbook_ask_depth": 400.0,
            "orderbook_fact": fresh_book,
        }

    service.rest_client = SimpleNamespace(fetch_order_book_metrics=fetch)
    service._get_instrument_spec = lambda *_a, **_kw: asyncio.sleep(0, result={})
    snapshot = {"symbol": "DOGE/USDT", "timestamp": timestamp, "last_price": 0.105}
    if has_snapshot_book:
        snapshot.update({
            "orderbook_fact": stale_book,
            "orderbook_bid_depth": 10.0, "orderbook_ask_depth": 20.0,
        })
    result = await service._attach_native_market_fact(
        "DOGE/USDT", snapshot, block_on_remote=block_on_remote,
    )
    assert calls == (["DOGE/USDT"] if block_on_remote else [])
    if block_on_remote:
        assert result["orderbook_fact"] == fresh_book
        assert result["bid_depth_usdt"] == 300.0
        assert result["ask_depth_usdt"] == 400.0
    elif has_snapshot_book:
        assert result["orderbook_fact"] == stale_book
    else:
        assert "orderbook_fact" not in result
        assert result["market_fact"]["liquidity"]["bid_depth_usdt"] <= 0


@pytest.mark.asyncio
@pytest.mark.parametrize("ws_offset_ms", [-600_000, -1_000, 1_000])
async def test_native_cache_keeps_newest_current_book_and_mark(ws_offset_ms: int) -> None:
    service = _service()
    timestamp = int(time.time() * 1000) - 2_000
    book = {
        "inst_id": "DOGE-USDT-SWAP", "inst_type": "SWAP",
        "source_timestamp_ms": timestamp,
        "bid": 0.1, "ask": 0.11,
        "bid_depth_usdt": 300.0, "ask_depth_usdt": 400.0,
    }
    mark = {**book, "price": 0.105}
    ws_book = {
        **book, "source_timestamp_ms": timestamp + ws_offset_ms,
        "bid_depth_usdt": 500.0, "ask_depth_usdt": 600.0,
    }
    ws_mark = {**mark, "source_timestamp_ms": timestamp + ws_offset_ms, "price": 0.106}
    service.ws_client = SimpleNamespace(
        latest_orderbooks={"DOGE/USDT": {
            "orderbook_fact": ws_book,
            "orderbook_bid_depth": 500.0, "orderbook_ask_depth": 600.0,
        }},
        latest_mark_prices={"DOGE/USDT": {
            "mark_price": 0.106, "mark_price_fact": ws_mark,
        }},
    )

    async def unexpected_fetch(*_args, **_kwargs):
        raise AssertionError("current native cache should not fetch a second book")

    service.rest_client = SimpleNamespace(fetch_order_book_metrics=unexpected_fetch)
    service._get_instrument_spec = lambda *_a, **_kw: asyncio.sleep(0, result={})
    result = await service._attach_native_market_fact(
        "DOGE/USDT", {
            "timestamp": timestamp, "last_price": 0.105,
            "orderbook_fact": book, "mark_price_fact": mark, "mark_price": 0.105,
            "orderbook_bid_depth": 300.0, "orderbook_ask_depth": 400.0,
        },
        block_on_remote=True,
    )
    use_ws = ws_offset_ms > 0
    assert result["orderbook_fact"] == (ws_book if use_ws else book)
    assert result["mark_price_fact"] == (ws_mark if use_ws else mark)
    assert result["mark_price"] == (0.106 if use_ws else 0.105)
    assert result["bid_depth_usdt"] == (500.0 if use_ws else 300.0)
    assert result["ask_depth_usdt"] == (600.0 if use_ws else 400.0)


def test_cached_native_derivatives_facts_scale_contract_depth_and_bind_identity() -> None:
    service = _service()
    timestamp = int(time.time() * 1000)
    received_at = datetime.now(UTC).isoformat()
    spec = {
        "instId": "BTC-USDT-SWAP",
        "instType": "SWAP",
        "uly": "BTC-USDT",
        "ctType": "linear",
        "ctVal": "0.01",
        "ctMult": "2",
        "settleCcy": "USDT",
    }
    base_fact = {
        "source_timestamp_ms": timestamp,
        "received_at": received_at,
        "price": 100.0,
    }
    service.ws_client = SimpleNamespace(
        latest_tickers={
            "BTC/USDT": {
                "timestamp": timestamp,
                "source_timestamp_ms": timestamp,
            }
        },
        latest_orderbooks={
            "BTC/USDT": {
                "bid_depth_quote_contracts": 1000.0,
                "ask_depth_quote_contracts": 1200.0,
                "orderbook_fact": {
                    **base_fact,
                    "inst_id": "BTC-USDT-SWAP",
                    "inst_type": "SWAP",
                    "source_endpoint": "okx_ws_public",
                    "source_channel": "books5",
                    "bid": 99.9,
                    "ask": 100.1,
                },
            }
        },
        latest_mark_prices={
            "BTC/USDT": {
                "mark_price_fact": {
                    **base_fact,
                    "inst_id": "BTC-USDT-SWAP",
                    "inst_type": "SWAP",
                    "source_endpoint": "okx_ws_public",
                    "source_channel": "mark-price",
                }
            }
        },
        latest_index_prices={
            "BTC/USDT": {
                "index_price_fact": {
                    **base_fact,
                    "inst_id": "BTC-USDT",
                    "inst_type": "INDEX",
                    "source_endpoint": "okx_ws_public",
                    "source_channel": "index-tickers",
                }
            }
        },
    )

    result = service._cached_native_derivatives_facts("BTC/USDT", spec)

    assert result["orderbook"]["orderbook_bid_depth"] == pytest.approx(20.0)
    assert result["orderbook"]["orderbook_ask_depth"] == pytest.approx(24.0)
    assert result["orderbook"]["orderbook_fact"]["contract_spec_version"]
    assert result["reference_prices"]["mark_price"] == pytest.approx(100.0)
    assert result["reference_prices"]["index_price"] == pytest.approx(100.0)


def test_native_derivatives_cache_diagnostic_explains_rejected_sources() -> None:
    service = _service()
    now = datetime.now(UTC)
    timestamp = int(now.timestamp() * 1000)
    old_timestamp = timestamp - 120_000
    spec = {
        "instId": "BTC-USDT-SWAP",
        "instType": "SWAP",
        "uly": "BTC-USDT",
        "ctType": "linear",
        "ctVal": "0.01",
        "ctMult": "1",
        "settleCcy": "USDT",
    }
    service._instrument_spec_cache = {"BTC/USDT": spec}
    service.ws_client = SimpleNamespace(
        latest_tickers={
            "BTC/USDT": {
                "source_endpoint": "okx_ws_public",
                "source_timestamp_ms": timestamp,
                "timestamp": timestamp,
                "received_at": now.isoformat(),
            }
        },
        latest_orderbooks={
            "BTC/USDT": {
                "bid_depth_quote_contracts": 1000,
                "ask_depth_quote_contracts": 1200,
                "orderbook_fact": {
                    "inst_id": "BTC-USDT-SWAP",
                    "inst_type": "SWAP",
                    "source_endpoint": "okx_ws_public",
                    "source_channel": "books5",
                    "source_timestamp_ms": old_timestamp,
                    "received_at": (
                        now - timedelta(seconds=120)
                    ).isoformat(),
                    "bid": 99.9,
                    "ask": 100.1,
                },
            }
        },
        latest_mark_prices={
            "BTC/USDT": {
                "mark_price_fact": {
                    "inst_id": "BTC-USDT-SWAP",
                    "inst_type": "SWAP",
                    "source_endpoint": "okx_rest_public_mark_price",
                    "source_channel": "mark-price",
                    "source_timestamp_ms": 0,
                    "received_at": now.isoformat(),
                    "price": 100.0,
                }
            }
        },
        latest_index_prices={"BTC/USDT": {}},
    )

    facts = service._cached_native_derivatives_facts("BTC/USDT", spec)
    diagnostic = service._native_derivatives_cache_diagnostics_snapshot()

    assert facts == {}
    assert len(diagnostic) == 1
    assert diagnostic[0]["contract_spec_status"] == "complete"
    assert diagnostic[0]["orderbook"]["status"] == "stale_or_ticker_misaligned"
    assert diagnostic[0]["mark_price"]["status"] == "source_mismatch"
    assert diagnostic[0]["index_price"]["status"] == "missing"
    assert diagnostic[0]["orderbook"]["source_channel"] == "books5"


def test_native_derivatives_cache_diagnostics_are_bounded_and_copied() -> None:
    service = _service()

    for index in range(80):
        service._record_native_derivatives_cache_diagnostic(
            f"COIN{index}/USDT",
            contract_spec_status="complete",
            orderbook={"status": "missing"},
            mark_price={"status": "missing"},
            index_price={"status": "missing"},
        )

    snapshot = service._native_derivatives_cache_diagnostics_snapshot(limit=100)
    snapshot[-1]["symbol"] = "mutated"

    assert len(snapshot) == 64
    assert snapshot[0]["symbol"] == "COIN16/USDT"
    assert service._native_derivatives_cache_diagnostics_snapshot()[-1][
        "symbol"
    ] == "COIN79/USDT"


def test_market_state_exposes_only_bounded_native_cache_diagnostics() -> None:
    service = _service()
    service.ws_client = SimpleNamespace(
        latest_tickers={},
        get_stats=lambda: {"connected": True},
    )
    service._record_native_derivatives_cache_diagnostic(
        "BTC/USDT",
        contract_spec_status="complete",
        orderbook={"status": "source_mismatch"},
        mark_price={"status": "source_clock_missing"},
        index_price={"status": "missing"},
    )

    market_state = service.get_market_state()
    market_state["native_derivatives_cache_diagnostics"][0]["symbol"] = "changed"

    assert market_state["ws_stats"] == {"connected": True}
    assert len(market_state["native_derivatives_cache_diagnostics"]) == 1
    assert service._native_derivatives_cache_diagnostics_snapshot()[0][
        "symbol"
    ] == "BTC/USDT"


@pytest.mark.parametrize(
    ("fact_key", "replacement"),
    [
        ("orderbook_fact", {"source_timestamp_ms": 1}),
        ("index_price_fact", {"source_channel": "tickers"}),
        ("index_price_fact", {"inst_id": "ETH-USDT"}),
    ],
)
def test_cached_native_derivatives_facts_reject_stale_or_misbound_facts(
    fact_key: str,
    replacement: dict[str, Any],
) -> None:
    service = _service()
    timestamp = int(time.time() * 1000)
    received_at = datetime.now(UTC).isoformat()
    spec = {
        "instId": "BTC-USDT-SWAP",
        "instType": "SWAP",
        "uly": "BTC-USDT",
        "ctType": "linear",
        "ctVal": "0.01",
        "ctMult": "2",
        "settleCcy": "USDT",
    }
    book_fact = {
        "inst_id": "BTC-USDT-SWAP",
        "inst_type": "SWAP",
        "source_endpoint": "okx_ws_public",
        "source_channel": "books5",
        "source_timestamp_ms": timestamp,
        "received_at": received_at,
        "bid": 99.9,
        "ask": 100.1,
    }
    mark_fact = {
        "inst_id": "BTC-USDT-SWAP",
        "inst_type": "SWAP",
        "source_endpoint": "okx_ws_public",
        "source_channel": "mark-price",
        "source_timestamp_ms": timestamp,
        "received_at": received_at,
        "price": 100.0,
    }
    index_fact = {
        "inst_id": "BTC-USDT",
        "inst_type": "INDEX",
        "source_endpoint": "okx_ws_public",
        "source_channel": "index-tickers",
        "source_timestamp_ms": timestamp,
        "received_at": received_at,
        "price": 100.0,
    }
    target = {
        "orderbook_fact": book_fact,
        "mark_price_fact": mark_fact,
        "index_price_fact": index_fact,
    }[fact_key]
    target.update(replacement)
    service.ws_client = SimpleNamespace(
        latest_tickers={"BTC/USDT": {"timestamp": timestamp}},
        latest_orderbooks={
            "BTC/USDT": {
                "bid_depth_quote_contracts": 1000.0,
                "ask_depth_quote_contracts": 1200.0,
                "orderbook_fact": book_fact,
            }
        },
        latest_mark_prices={"BTC/USDT": {"mark_price_fact": mark_fact}},
        latest_index_prices={"BTC/USDT": {"index_price_fact": index_fact}},
    )

    result = service._cached_native_derivatives_facts("BTC/USDT", spec)

    if fact_key == "orderbook_fact":
        assert "orderbook" not in result
    else:
        assert "reference_prices" not in result


def test_cached_native_derivatives_facts_accepts_current_slow_index_channel() -> None:
    service = _service()
    timestamp = int(time.time() * 1000)
    now = datetime.fromtimestamp(timestamp / 1000, UTC)
    spec = {
        "instId": "BTC-USDT-SWAP",
        "instType": "SWAP",
        "uly": "BTC-USDT",
        "ctType": "linear",
        "ctVal": "0.01",
        "ctMult": "2",
        "settleCcy": "USDT",
    }
    mark_fact = {
        "inst_id": "BTC-USDT-SWAP",
        "inst_type": "SWAP",
        "source_endpoint": "okx_ws_public",
        "source_channel": "mark-price",
        "source_timestamp_ms": timestamp,
        "received_at": now.isoformat(),
        "price": 100.0,
    }
    index_time = now - timedelta(seconds=55)
    index_timestamp = int(index_time.timestamp() * 1000)
    index_fact = {
        "inst_id": "BTC-USDT",
        "inst_type": "INDEX",
        "source_endpoint": "okx_ws_public",
        "source_channel": "index-tickers",
        "source_timestamp_ms": index_timestamp,
        "received_at": index_time.isoformat(),
        "price": 100.0,
    }
    service.ws_client = SimpleNamespace(
        latest_tickers={
            "BTC/USDT": {
                "timestamp": timestamp,
                "source_timestamp_ms": timestamp,
            }
        },
        latest_orderbooks={},
        latest_mark_prices={"BTC/USDT": {"mark_price_fact": mark_fact}},
        latest_index_prices={"BTC/USDT": {"index_price_fact": index_fact}},
    )

    result = service._cached_native_derivatives_facts("BTC/USDT", spec)

    assert result["reference_prices"]["index_price"] == pytest.approx(100.0)


@pytest.mark.parametrize("fact_key", ["mark_price_fact", "index_price_fact"])
@pytest.mark.parametrize("replacement", ["zero_price", "missing_time", "older", "newer"])
def test_source_merge_preserves_newest_usable_reference_fact(fact_key, replacement) -> None:
    service = _service()
    timestamp = int(time.time() * 1000)
    snapshot_fact = {
        "inst_id": "DOGE-USDT-SWAP", "inst_type": "SWAP",
        "source_timestamp_ms": timestamp, "price": 0.105,
    }
    derivative_fact = {
        **snapshot_fact, "source_timestamp_ms": timestamp + 1_000, "price": 0.106,
    }
    if replacement == "zero_price":
        derivative_fact["price"] = 0
    elif replacement == "missing_time":
        derivative_fact["source_timestamp_ms"] = 0
    elif replacement == "older":
        derivative_fact["source_timestamp_ms"] = timestamp - 600_000
    price_key = fact_key.removesuffix("_fact")
    result = service._attach_market_source_consistency(
        "DOGE/USDT",
        {"timestamp": timestamp, "last_price": 0.105, fact_key: snapshot_fact, price_key: 0.105},
        {fact_key: derivative_fact, price_key: derivative_fact["price"]},
    )
    selected = derivative_fact if replacement == "newer" else snapshot_fact
    assert result[fact_key] == selected
    assert result[price_key] == selected["price"]


@pytest.mark.asyncio
async def test_authoritative_instrument_spec_refresh_rejects_incomplete_cached_identity() -> None:
    service = _service()
    service._instrument_spec_cache = {
        "PEPE/USDT": {
            "instId": "PEPE-USDT-SWAP",
            "instType": "SWAP",
        }
    }
    service._instrument_spec_tasks = {}
    service._instrument_spec_failed_at = {
        "PEPE/USDT": datetime.now(UTC),
    }
    calls: list[str] = []
    complete = {
        "instId": "PEPE-USDT-SWAP",
        "instType": "SWAP",
        "uly": "PEPE-USDT",
        "ctVal": "10000000",
        "ctMult": "1",
    }

    class FakeRestClient:
        async def fetch_instrument_spec(self, symbol: str) -> dict[str, Any]:
            calls.append(symbol)
            return complete

    service.rest_client = FakeRestClient()

    result = await service._get_instrument_spec(
        "PEPE/USDT",
        block_on_remote=True,
        force_refresh=True,
    )

    assert calls == ["PEPE/USDT"]
    assert result == complete
    assert service._instrument_spec_cache["PEPE/USDT"] == complete
    assert "PEPE/USDT" not in service._instrument_spec_failed_at


@pytest.mark.asyncio
async def test_incomplete_instrument_spec_response_is_not_cached() -> None:
    service = _service()
    service._instrument_spec_cache = {}
    service._instrument_spec_tasks = {}
    service._instrument_spec_failed_at = {}

    class FakeRestClient:
        async def fetch_instrument_spec(self, _symbol: str) -> dict[str, Any]:
            return {
                "instId": "PEPE-USDT-SWAP",
                "instType": "SWAP",
                "uly": "PEPE-USDT",
                "ctVal": "10000000",
            }

    service.rest_client = FakeRestClient()

    result = await service._get_instrument_spec(
        "PEPE/USDT",
        block_on_remote=True,
    )

    assert result == {}
    assert service._instrument_spec_cache == {}
    assert "PEPE/USDT" in service._instrument_spec_failed_at


def test_news_item_summary_keeps_safe_external_url() -> None:
    service = _service()

    item = service._news_item_summary(
        {
            "source": "unit-news",
            "title": "BTC ETF inflows rise",
            "summary": "BTC market update",
            "url": " https://news.example.invalid/article?id=1#quote ",
            "symbols_mentioned": ["BTC"],
        },
        "BTC",
        direct_match=True,
    )

    assert item["url"] == "https://news.example.invalid/article?id=1#quote"


def test_news_item_summary_drops_unsafe_external_url() -> None:
    service = _service()

    for url in (
        "javascript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "http://user:password@example.invalid/article",
    ):
        item = service._news_item_summary(
            {
                "source": "unit-news",
                "title": "BTC market update",
                "summary": "BTC market update",
                "url": url,
                "symbols_mentioned": ["BTC"],
            },
            "BTC",
            direct_match=True,
        )

        assert item["url"] == ""


def test_sentiment_cache_never_exposes_unsafe_news_urls() -> None:
    service = _service()

    service._build_sentiment_cache(
        ["BTC/USDT"],
        [
            {
                "source": "unit-news",
                "title": "BTC direct story",
                "summary": "BTC direct story",
                "url": "javascript:alert(1)",
                "symbols_mentioned": ["BTC"],
                "impact_level": 5,
            },
            {
                "source": "safe-news",
                "title": "BTC safe story",
                "summary": "BTC safe story",
                "url": "https://news.example.invalid/btc?src=unit",
                "symbols_mentioned": ["BTC"],
                "impact_level": 4,
            },
        ],
        [],
    )

    urls = [item["url"] for item in service._sentiment_cache["BTC/USDT"]["news_items"]]
    assert "" in urls
    assert "javascript:alert(1)" not in urls
    assert "https://news.example.invalid/btc?src=unit" in urls


@pytest.mark.asyncio
async def test_cached_indicator_timeframes_use_one_repository_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    session_entries = 0
    repository_calls: list[tuple[str, dict[str, int]]] = []
    now = datetime.now(UTC)

    class FakeSessionContext:
        async def __aenter__(self) -> object:
            nonlocal session_entries
            session_entries += 1
            return object()

        async def __aexit__(self, *_args: object) -> None:
            return None

    class FakeMarketRepository:
        def __init__(self, _session: object) -> None:
            pass

        async def get_klines_for_timeframes(
            self,
            symbol: str,
            timeframe_limits: dict[str, int],
        ) -> dict[str, list[SimpleNamespace]]:
            repository_calls.append((symbol, dict(timeframe_limits)))
            return {
                timeframe: [
                    SimpleNamespace(
                        open_time=now - timedelta(seconds=30),
                        open=100.0,
                        high=101.0,
                        low=99.0,
                        close=100.5,
                        volume=10.0,
                    )
                ]
                for timeframe in timeframe_limits
            }

    monkeypatch.setattr(data_service_module, "get_session_ctx", FakeSessionContext)
    monkeypatch.setattr(data_service_module, "MarketRepository", FakeMarketRepository)

    grouped = await service._load_recent_cached_klines_for_timeframes(
        "BTC/USDT",
        {"1m": 120, "1h": 100},
    )

    assert session_entries == 1
    assert repository_calls == [("BTC/USDT", {"1m": 120, "1h": 100})]
    assert set(grouped) == {"1m", "1h"}


@pytest.mark.asyncio
async def test_candidate_indicator_build_overtakes_queued_background_work() -> None:
    service = _service()
    service._indicator_snapshot_priority_gate = data_service_module._PriorityBuildGate(1)
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    build_order: list[tuple[str, bool]] = []

    async def build(
        symbol: str,
        *,
        priority: bool = False,
    ) -> dict[str, Any]:
        build_order.append((symbol, priority))
        if symbol == "BACKGROUND-1/USDT":
            first_started.set()
            await release_first.wait()
        return {"indicator_snapshot_available": True}

    service._build_indicator_snapshot_uncached = build  # type: ignore[method-assign]
    first = asyncio.create_task(service._build_indicator_snapshot("BACKGROUND-1/USDT"))
    await asyncio.wait_for(first_started.wait(), timeout=0.2)
    queued_background = asyncio.create_task(
        service._build_indicator_snapshot("BACKGROUND-2/USDT")
    )
    priority_candidate = asyncio.create_task(
        service._build_indicator_snapshot("CANDIDATE/USDT", priority=True)
    )
    await asyncio.sleep(0)
    release_first.set()

    await asyncio.gather(first, queued_background, priority_candidate)

    assert build_order == [
        ("BACKGROUND-1/USDT", False),
        ("CANDIDATE/USDT", True),
        ("BACKGROUND-2/USDT", False),
    ]


@pytest.mark.asyncio
async def test_candidate_indicator_build_marks_all_remote_klines_as_priority() -> None:
    service = _service()
    calls: list[tuple[str, bool]] = []

    async def no_cached_features(_symbol: str) -> dict[str, Any]:
        return {}

    async def fetch_indicator(
        _symbol: str,
        timeframe: str,
        _limit: int,
        *,
        priority: bool = False,
    ) -> tuple[str, list[list[float]]]:
        calls.append((timeframe, priority))
        return timeframe, [[1_780_000_000_000.0, 1.0, 1.1, 0.9, 1.05, 10.0]]

    async def compute_features(_klines: dict[str, list]) -> dict[str, Any]:
        return {
            "indicator_snapshot_available": True,
            "technical_availability": _observed_technical_contract(),
        }

    service._indicator_features_from_cached_klines = no_cached_features  # type: ignore[method-assign]
    service._fetch_indicator_klines = fetch_indicator  # type: ignore[method-assign]
    service._compute_indicator_features_off_loop = compute_features  # type: ignore[method-assign]

    result = await service._build_indicator_snapshot_uncached(
        "CANDIDATE/USDT",
        priority=True,
    )

    assert result["indicator_snapshot_available"] is True
    assert calls == [
        (timeframe, True)
        for timeframe in data_service_module.KLINE_PERSIST_TIMEFRAME_LIMITS
    ]


@pytest.mark.asyncio
async def test_candidate_indicator_prewarm_reports_unavailable_symbols() -> None:
    service = _service()
    calls: list[tuple[str, dict[str, Any]]] = []

    async def indicator_snapshot(symbol: str, **kwargs: Any) -> dict[str, Any]:
        calls.append((symbol, dict(kwargs)))
        if symbol == "ETH/USDT":
            return service._unavailable_indicator_snapshot("no_recent_klines")
        return {
            "indicator_snapshot_available": True,
            "indicator_snapshot_quality": "full",
            "technical_availability": _observed_technical_contract(),
        }

    service._get_indicator_snapshot = indicator_snapshot  # type: ignore[method-assign]

    diagnostics = await service.prewarm_indicator_snapshots(
        ["BTC/USDT", "ETH/USDT", "BTC/USDT"],
        timeout_seconds=0.2,
    )

    assert diagnostics["status"] == "partial"
    assert diagnostics["requested_count"] == 2
    assert diagnostics["available_count"] == 1
    assert diagnostics["unavailable_symbols"] == ["ETH/USDT"]
    assert diagnostics["unavailable_reasons"] == {
        "ETH/USDT": "no_recent_klines",
    }
    assert all(kwargs["prioritize_build"] is True for _symbol, kwargs in calls)


@pytest.mark.asyncio
async def test_candidate_indicator_prewarm_rejects_unobserved_source_delivery() -> None:
    service = _service()

    async def indicator_snapshot(_symbol: str, **_kwargs: Any) -> dict[str, Any]:
        return {
            "indicator_snapshot_available": True,
            "indicator_snapshot_quality": "full",
        }

    service._get_indicator_snapshot = indicator_snapshot  # type: ignore[method-assign]

    diagnostics = await service.prewarm_indicator_snapshots(
        ["BTC/USDT"],
        timeout_seconds=0.2,
    )

    assert diagnostics["status"] == "partial"
    assert diagnostics["available_count"] == 0
    assert diagnostics["unavailable_symbols"] == ["BTC/USDT"]
    assert diagnostics["unavailable_reasons"] == {
        "BTC/USDT": "indicator_source_delivery_unobserved",
    }


@pytest.mark.asyncio
async def test_latest_market_fact_keeps_valid_ticker_facts_when_derivatives_are_empty() -> None:
    service = _service()
    derivatives_calls = 0
    timestamp = 1_783_990_800_000
    spec = {
        "instId": "BTC-USDT-SWAP",
        "instType": "SWAP",
        "uly": "BTC-USDT",
        "instFamily": "BTC-USDT",
        "ctType": "linear",
        "ctVal": "0.01",
        "ctMult": "1",
        "ctValCcy": "BTC",
        "settleCcy": "USDT",
        "lotSz": "0.01",
        "minSz": "0.01",
        "tickSz": "0.1",
        "state": "live",
    }
    ticker = {
        "symbol": "BTC/USDT",
        "inst_id": "BTC-USDT-SWAP",
        "inst_type": "SWAP",
        "uly": "BTC-USDT",
        "contract_spec": spec,
        "source": "rest",
        "source_endpoint": "okx_rest_market_ticker",
        "source_channel": "tickers",
        "timestamp": timestamp,
        "last_price": 100.0,
        "bid": 99.9,
        "ask": 100.1,
        "notional_24h_usdt": 1_000_000.0,
        "volume_24h_contracts": 10_000.0,
        "volume_24h_base": 100.0,
        "orderbook_bid_depth": 500_000.0,
        "orderbook_ask_depth": 600_000.0,
        "mark_price": 100.0,
        "index_price": 100.0,
        "orderbook_fact": {
            "inst_id": "BTC-USDT-SWAP",
            "inst_type": "SWAP",
            "source_timestamp_ms": timestamp,
            "bid": 99.9,
            "ask": 100.1,
            "bid_depth_usdt": 500_000.0,
            "ask_depth_usdt": 600_000.0,
        },
        "mark_price_fact": {
            "inst_id": "BTC-USDT-SWAP",
            "inst_type": "SWAP",
            "source_timestamp_ms": timestamp,
            "price": 100.0,
        },
        "index_price_fact": {
            "inst_id": "BTC-USDT",
            "inst_type": "INDEX",
            "source_timestamp_ms": timestamp,
            "price": 100.0,
        },
        "native_consistency_bars_1m": [
            [timestamp, 99.8, 100.2, 99.7, 100.0, 1_000.0]
        ],
    }

    async def ticker_snapshot(_symbol: str, **_kwargs: Any) -> dict[str, Any]:
        return dict(ticker)

    async def derivatives_snapshot(_symbol: str, **_kwargs: Any) -> dict[str, Any]:
        nonlocal derivatives_calls
        derivatives_calls += 1
        return {
            "orderbook_bid_depth": 0.0,
            "orderbook_ask_depth": 0.0,
            "mark_price": 0.0,
            "index_price": 0.0,
            "orderbook_fact": {},
            "mark_price_fact": {},
            "index_price_fact": {},
            "derivatives_snapshot_stale": True,
        }

    service._get_ticker_snapshot = ticker_snapshot  # type: ignore[method-assign]
    service._get_derivatives_snapshot = derivatives_snapshot  # type: ignore[method-assign]

    fact = await service.get_latest_market_fact("BTC/USDT")

    assert fact["liquidity"]["bid_depth_usdt"] == pytest.approx(500_000.0)
    assert fact["liquidity"]["ask_depth_usdt"] == pytest.approx(600_000.0)
    assert fact["prices"]["mark"] == pytest.approx(100.0)
    assert fact["prices"]["index"] == pytest.approx(100.0)
    assert fact["stale"] is False
    assert fact["quality"]["status"] == "clean"
    assert derivatives_calls == 0


@pytest.mark.asyncio
async def test_latest_market_fact_refreshes_clean_cache_without_native_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    ticker_calls: list[bool] = []
    derivatives_calls = 0

    async def ticker_snapshot(
        _symbol: str,
        *,
        block_on_remote: bool,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        ticker_calls.append(block_on_remote)
        return {
            "source": "rest" if block_on_remote else "websocket",
            "native_consistency_bars_1m": (
                [[1_800_000_000_000, 99.0, 101.0, 98.0, 100.0, 10.0]]
                if block_on_remote
                else []
            ),
        }

    async def derivatives_snapshot(
        _symbol: str,
        *,
        block_on_remote: bool,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        nonlocal derivatives_calls
        assert block_on_remote is True
        derivatives_calls += 1
        return {}

    clean_consistency = {
        "version": MARKET_SOURCE_CONSISTENCY_VERSION,
        "status": "clean",
        "reasons": [],
        "assertions": {
            "native_identity_verified": True,
            "executable_quotes_verified": True,
            "tick_alignment_verified": True,
            "reference_prices_verified": True,
            "market_continuity_verified": True,
        },
    }
    service._get_ticker_snapshot = ticker_snapshot  # type: ignore[method-assign]
    service._get_derivatives_snapshot = derivatives_snapshot  # type: ignore[method-assign]
    service._attach_market_source_consistency = (  # type: ignore[method-assign]
        lambda _symbol, ticker, _derivatives: {
            **ticker,
            "market_source_consistency": clean_consistency,
        }
    )
    monkeypatch.setattr(
        data_service_module,
        "build_market_fact",
        lambda symbol, snapshot, **_kwargs: {
            "symbol": symbol,
            "source": snapshot["source"],
            "quality": {"status": "clean", "reasons": []},
        },
    )

    fact = await service.get_latest_market_fact("BTC/USDT")

    assert ticker_calls == [False, True]
    assert derivatives_calls == 1
    assert fact["source"] == "rest"


@pytest.mark.asyncio
async def test_latest_market_fact_is_single_flight_and_reuses_clean_cache() -> None:
    service = _service()
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0
    clean_fact = {
        "symbol": "BTC/USDT",
        "quality": {"status": "clean", "reasons": []},
    }

    async def build(_symbol: str) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return dict(clean_fact)

    service._build_latest_market_fact = build  # type: ignore[method-assign]
    first = asyncio.create_task(service.get_latest_market_fact("BTC/USDT"))
    second = asyncio.create_task(service.get_latest_market_fact("BTC/USDT"))
    await asyncio.wait_for(started.wait(), timeout=0.2)
    assert calls == 1
    release.set()

    first_result, second_result = await asyncio.gather(first, second)
    await asyncio.sleep(0)
    cached_result = await service.get_latest_market_fact("BTC/USDT")

    assert first_result == clean_fact
    assert second_result == clean_fact
    assert cached_result == clean_fact
    assert calls == 1
