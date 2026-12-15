"""
Data service — orchestrates data collection from all sources.
Provides a unified interface for the trading loop to get the latest data.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections import deque
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
import structlog
from sqlalchemy import select

from config.settings import settings
from core.exceptions import WebSocketConnectionError
from core.feature_availability import (
    COMPONENT_AVAILABILITY_VERSION,
    ObservedKlines,
    availability_fingerprint,
    availability_timestamp,
    sentiment_input_availability,
)
from core.market_facts import (
    build_market_fact,
    build_market_source_consistency,
    market_source_consistency_reasons,
    normalize_okx_contract_spec,
)
from core.market_facts import (
    verify_market_fact_path as verify_native_market_fact_path,
)
from core.safe_output import safe_error_text
from core.url_safety import normalize_external_http_url
from data_feed.feature_vector import FeatureVector, build_feature_vector
from data_feed.news_fetcher import NewsFetcher
from data_feed.okx_rest_client import (
    DERIVATIVES_SNAPSHOT_ROUTE_TIMEOUT_SECONDS,
    OKXRestClient,
)
from data_feed.okx_ticker_volume import okx_swap_volume_fields
from data_feed.okx_ws_client import OKXWebSocketClient
from data_feed.sentiment_scraper import SentimentScraper
from data_feed.technical_indicators import compute_all_indicators, extract_latest_features
from db.repositories.market_repo import MarketRepository
from db.session import get_session_ctx
from models.market_data import Kline
from models.news import NewsArticle, SocialPost
from services.external_event_service import ExternalEventService
from services.historical_shadow_contract import (
    build_historical_market_contract,
    build_historical_market_fact,
    compact_historical_market_contract,
)
from services.trading_params import DEFAULT_TRADING_PARAMS, EntryMarketDataQualityParams

logger = structlog.get_logger(__name__)

ENABLE_WEBSOCKET = EntryMarketDataQualityParams().enable_websocket
REST_API_POLL_INTERVAL = EntryMarketDataQualityParams().rest_api_ticker_poll_interval_seconds

ABNORMAL_WICK_LOOKBACK_HOURS = 72.0
ABNORMAL_WICK_MIN_RATIO = 1.50
INDICATOR_FEATURE_TIMEFRAME = "1h"
_MARKET_DATA_PARAMS = DEFAULT_TRADING_PARAMS.entry_market_data_quality
SHORT_RETURN_FEATURE_TIMEFRAME_PRIORITY = _MARKET_DATA_PARAMS.short_return_feature_timeframes
TREND_FEATURE_TIMEFRAME_PRIORITY = _MARKET_DATA_PARAMS.trend_feature_timeframes
SHORT_RETURN_FEATURE_KEYS = ("returns_1", "returns_5", "returns_20", "volatility_20")
MIN_INDICATOR_ROWS = _MARKET_DATA_PARAMS.min_indicator_rows
KLINE_CACHE_MAX_AGE_MULTIPLIER = _MARKET_DATA_PARAMS.kline_cache_max_age_multiplier
KLINE_CACHE_MIN_MAX_AGE_SECONDS = _MARKET_DATA_PARAMS.kline_cache_min_max_age_seconds
FEATURE_SNAPSHOT_TIMEOUT_SECONDS = _MARKET_DATA_PARAMS.feature_snapshot_timeout_seconds
KLINE_REMOTE_FETCH_TIMEOUT_SECONDS = _MARKET_DATA_PARAMS.kline_remote_fetch_timeout_seconds
INDICATOR_SNAPSHOT_CACHE_TTL_SECONDS = _MARKET_DATA_PARAMS.indicator_snapshot_cache_ttl_seconds
KLINE_BACKGROUND_REFRESH_MIN_INTERVAL_SECONDS = (
    _MARKET_DATA_PARAMS.kline_background_refresh_min_interval_seconds
)
KLINE_COVERAGE_REFRESH_INTERVAL_SECONDS = (
    _MARKET_DATA_PARAMS.kline_coverage_refresh_interval_seconds
)
KLINE_COVERAGE_REFRESH_BATCH_SIZE = _MARKET_DATA_PARAMS.kline_coverage_refresh_batch_size
KLINE_COVERAGE_REFRESH_SYMBOL_CAP = _MARKET_DATA_PARAMS.kline_coverage_refresh_symbol_cap
KLINE_COVERAGE_INITIAL_DELAY_SECONDS = _MARKET_DATA_PARAMS.kline_coverage_initial_delay_seconds
INDICATOR_REMOTE_REFRESH_CONCURRENCY = _MARKET_DATA_PARAMS.indicator_remote_refresh_concurrency
INDICATOR_SNAPSHOT_BUILD_CONCURRENCY = max(
    1,
    min(4, int(INDICATOR_REMOTE_REFRESH_CONCURRENCY)),
)
INDICATOR_CACHED_READ_CONCURRENCY = max(
    1,
    min(4, int(settings.database_pool_size or 1)),
)
INDICATOR_CACHED_READ_TASK_LIMIT = 8
# ``block_on_remote=False`` is used by the live ranking path.  Cached indicator
# construction may continue in the background, but it must not consume the
# round's scheduling budget while waiting for local I/O or CPU work.
NONBLOCKING_INDICATOR_CACHE_BUILD_TIMEOUT_SECONDS = 0.05
INDICATOR_COMPUTE_CONCURRENCY = 1
# K-line persistence is maintenance traffic, but a two-writer gate makes the
# four-timeframe coverage wave fall behind the one-minute freshness budget.
# Keep headroom for trading queries while allowing a refresh wave to drain.
KLINE_PERSIST_CONCURRENCY = 4
TICKER_PERSIST_CONCURRENCY = max(
    1,
    min(4, max(int(settings.database_pool_size or 1) // 8, 1)),
)
DERIVATIVES_STALE_MAX_AGE_SECONDS = _MARKET_DATA_PARAMS.derivatives_stale_max_age_seconds
# Only compare executable quote sources captured within the same short
# observation window. A stale websocket ticker must not invalidate a fresh
# authoritative REST snapshot.
MARKET_SOURCE_MAX_SKEW_MS = 2_000


def _consume_task_result(task: asyncio.Task[Any]) -> None:
    try:
        task.result()
    except (asyncio.CancelledError, Exception):
        return


def _cancel_and_consume_task_result(task: asyncio.Task[Any]) -> None:
    """Cancel an in-flight task or consume a result that won the cancellation race."""

    if task.done():
        _consume_task_result(task)
        return
    task.cancel()
    task.add_done_callback(_consume_task_result)


def _merge_late_native_derivatives_facts(
    data: dict[str, Any] | None,
    native_facts: dict[str, dict[str, Any]] | None,
    *,
    required_routes: set[str],
) -> dict[str, Any]:
    """Merge only complete, identity-bound native facts observed after a wait."""

    result = dict(data or {})
    native = native_facts if isinstance(native_facts, dict) else {}
    status = result.get("derivatives_route_status")
    status = status if isinstance(status, dict) else {}
    completed = {str(route) for route in (status.get("completed") or [])}
    failed = {str(route) for route in (status.get("failed") or [])}
    timed_out = {str(route) for route in (status.get("timed_out") or [])}
    merged_routes: set[str] = set()

    route_requirements = {
        "orderbook": ("orderbook_data_available", "orderbook_fact"),
        "reference_prices": (
            "reference_prices_data_available",
            "mark_price_fact",
            "index_price_fact",
        ),
    }
    for route, required_fields in route_requirements.items():
        payload = native.get(route)
        if not isinstance(payload, dict):
            continue
        if not all(
            payload.get(field) is True
            if field.endswith("_data_available")
            else isinstance(payload.get(field), dict)
            for field in required_fields
        ):
            continue
        result.update(payload)
        merged_routes.add(route)
        completed.add(route)
        failed.discard(route)
        timed_out.discard(route)

    if merged_routes:
        result["derivatives_route_status"] = {
            "completed": sorted(completed),
            "failed": sorted(failed),
            "timed_out": sorted(timed_out),
        }
        result["derivatives_required_routes"] = sorted(required_routes)
        result["derivatives_required_data_available"] = required_routes.issubset(
            completed
        ) and (
            "funding" not in required_routes
            or result.get("funding_data_available") is True
        )
        result["derivatives_snapshot_partial"] = bool(
            not result["derivatives_required_data_available"]
            or failed
            or timed_out
        )
        result["native_derivatives_late_cache_recheck"] = sorted(merged_routes)
    return result


NATIVE_MARKET_REMOTE_CONCURRENCY = max(
    1,
    int(_MARKET_DATA_PARAMS.native_market_remote_concurrency),
)
TIMEFRAME_SECONDS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}
KLINE_PERSIST_TIMEFRAME_LIMITS: dict[str, int] = {
    "1m": 120,
    "5m": 120,
    "15m": 120,
    "1h": 100,
}
KLINE_FEATURE_SEQUENCE_LIMIT = 80
OBSERVED_KLINE_CACHE_MAX_KEYS = 256
OBSERVED_KLINE_CACHE_MAX_ROWS = 300
# WebSocket quotes are authoritative in memory. Database ticker rows are a
# low-priority recovery/history aid and must not receive one write per symbol
# on every market tick.
TICKER_PERSIST_THROTTLE_SECONDS = 120.0
TICKER_PERSIST_TASK_LIMIT = 16
TICKER_PERSIST_TIMEOUT_SECONDS = 4.0
TICKER_CACHE_MAX_AGE_SECONDS = max(
    10.0,
    float(_MARKET_DATA_PARAMS.indicator_snapshot_cache_ttl_seconds),
)
# Native 1m bars are used only to verify the relationship between an
# executable ticker and the recent OKX price path.  Re-fetching them for every
# ticker refresh creates a second public request per symbol and can starve the
# actual quote route.  Keep a short single-flight cache; the market-fact
# validator still rejects missing or stale paths.
NATIVE_CONSISTENCY_BARS_CACHE_TTL_SECONDS = 30.0
NATIVE_CONSISTENCY_BARS_CACHE_MAX_KEYS = 256
# Cache-only market scans may start an evidence refresh without waiting for it.
# Keep that best-effort lane bounded so rotating the 240-symbol universe cannot
# build an unbounded queue in the isolated native REST gate.
NATIVE_CONSISTENCY_BACKGROUND_TASK_LIMIT = 4
LATEST_MARKET_FACT_CACHE_TTL_SECONDS = 15.0
AVAILABLE_SYMBOLS_CACHE_TTL_SECONDS = 600.0
CANDIDATE_INDICATOR_PREWARM_TIMEOUT_SECONDS = max(
    float(FEATURE_SNAPSHOT_TIMEOUT_SECONDS) + 2.0,
    7.0,
)
INSTRUMENT_SPEC_TIMEOUT_SECONDS = max(
    float(FEATURE_SNAPSHOT_TIMEOUT_SECONDS),
    2.0,
)
INSTRUMENT_SPEC_FAILURE_CACHE_SECONDS = 30.0
DERIVATIVES_FAILURE_CACHE_SECONDS = 15.0
DERIVATIVES_REFRESH_TIMEOUT_SECONDS = max(
    float(FEATURE_SNAPSHOT_TIMEOUT_SECONDS) * 2.0,
    float(DERIVATIVES_SNAPSHOT_ROUTE_TIMEOUT_SECONDS) + 1.0,
)
DERIVATIVES_PROVIDER_TIMEOUT_SECONDS = max(
    float(FEATURE_SNAPSHOT_TIMEOUT_SECONDS),
    float(DERIVATIVES_SNAPSHOT_ROUTE_TIMEOUT_SECONDS) + 0.25,
)
DERIVATIVES_BACKGROUND_REFRESH_CONCURRENCY = 2


class _PriorityBuildGate:
    """Bound source work while always serving queued market candidates first."""

    def __init__(self, limit: int) -> None:
        self._limit = max(1, int(limit))
        self._active = 0
        self._priority_waiters: deque[asyncio.Future[None]] = deque()
        self._normal_waiters: deque[asyncio.Future[None]] = deque()

    async def acquire(self, *, priority: bool) -> None:
        if (
            self._active < self._limit
            and not self._priority_waiters
            and not self._normal_waiters
        ):
            self._active += 1
            return

        future = asyncio.get_running_loop().create_future()
        waiters = self._priority_waiters if priority else self._normal_waiters
        waiters.append(future)
        try:
            await future
        except BaseException:
            if future.done() and not future.cancelled():
                self.release()
            else:
                future.cancel()
                self._wake_next()
            raise

    def release(self) -> None:
        if self._active <= 0:
            raise RuntimeError("priority gate released without acquisition")
        self._active -= 1
        self._wake_next()

    def _wake_next(self) -> None:
        while self._active < self._limit:
            future = self._next_waiter()
            if future is None:
                return
            self._active += 1
            future.set_result(None)

    def _next_waiter(self) -> asyncio.Future[None] | None:
        for waiters in (self._priority_waiters, self._normal_waiters):
            while waiters:
                future = waiters.popleft()
                if not future.done():
                    return future
        return None


class DataService:
    """Central data orchestration service.

    Responsibilities:
    1. Manage WebSocket connections for real-time market data
    2. Periodically fetch news and sentiment
    3. Build FeatureVectors for each symbol on demand
    4. Cache sentiment scores for quick access
    """

    def __init__(self) -> None:
        self.ws_client = OKXWebSocketClient()
        self.rest_client = OKXRestClient()
        self.news_fetcher = NewsFetcher()
        self.sentiment_scraper = SentimentScraper()
        self.external_event_service = ExternalEventService()

        # Caches
        self._sentiment_cache: dict[str, dict] = {}  # symbol -> {news_sent, social_sent, ...}
        self._headlines_cache: dict[str, list[str]] = {}
        self._news_items_cache: dict[str, list[dict[str, Any]]] = {}
        self._kline_cache: dict[str, pd.DataFrame] = {}  # symbol:tf -> DataFrame
        self._observed_klines_cache: dict[tuple[str, str], ObservedKlines] = {}
        self._indicator_snapshot_cache: dict[str, dict[str, Any]] = {}
        self._indicator_snapshot_tasks: dict[str, asyncio.Task] = {}
        self._indicator_cached_read_tasks: dict[str, asyncio.Task] = {}
        self._indicator_cached_read_semaphore = asyncio.Semaphore(
            INDICATOR_CACHED_READ_CONCURRENCY
        )
        self._indicator_compute_semaphore = asyncio.Semaphore(INDICATOR_COMPUTE_CONCURRENCY)
        self._indicator_compute_tasks: set[asyncio.Task] = set()
        self._indicator_snapshot_priority_gate = _PriorityBuildGate(
            INDICATOR_SNAPSHOT_BUILD_CONCURRENCY
        )
        self._indicator_remote_refresh_semaphore = asyncio.Semaphore(
            max(1, int(INDICATOR_REMOTE_REFRESH_CONCURRENCY))
        )
        self._native_market_snapshot_priority_gate = _PriorityBuildGate(
            NATIVE_MARKET_REMOTE_CONCURRENCY
        )
        self._kline_fetch_tasks: dict[tuple[str, str], asyncio.Task] = {}
        self._kline_background_refresh_tasks: dict[tuple[str, str], asyncio.Task] = {}
        self._kline_persist_tasks: dict[tuple[str, str], asyncio.Task] = {}
        self._kline_refresh_scheduled_at: dict[tuple[str, str], datetime] = {}
        self._kline_persist_semaphore = asyncio.Semaphore(KLINE_PERSIST_CONCURRENCY)
        self._ticker_persist_semaphore = asyncio.Semaphore(TICKER_PERSIST_CONCURRENCY)
        self._kline_coverage_refresh_task: asyncio.Task | None = None
        self._kline_coverage_symbols: list[str] = []
        self._kline_coverage_index = 0
        self._derivatives_cache: dict[str, dict[str, Any]] = {}
        self._derivatives_refresh_tasks: dict[str, asyncio.Task] = {}
        self._derivatives_priority_refresh_tasks: dict[str, asyncio.Task] = {}
        self._derivatives_failed_at: dict[str, datetime] = {}
        self._last_sentiment_update: datetime | None = None
        self._sentiment_update_interval = 300  # seconds
        self._derivatives_update_interval = 20  # seconds
        self._sentiment_lock = asyncio.Lock()
        self._last_articles: list[dict] = []
        self._last_social_posts: list[dict] = []
        self._sentiment_refresh_task: asyncio.Task | None = None
        self._ticker_persisted_at: dict[str, datetime] = {}
        self._ticker_persist_inflight: set[str] = set()
        self._available_symbols_cache: list[dict[str, Any]] = []
        self._available_symbols_cache_updated_at: datetime | None = None
        self._available_symbols_refresh_task: asyncio.Task | None = None
        self._instrument_spec_cache: dict[str, dict[str, Any]] = {}
        self._instrument_spec_tasks: dict[str, asyncio.Task] = {}
        self._instrument_spec_failed_at: dict[str, datetime] = {}
        self._ticker_persist_tasks: set[asyncio.Task] = set()
        self._ticker_persist_dropped_count = 0
        self._native_consistency_bars_cache: dict[str, tuple[float, list[Any]]] = {}
        self._native_consistency_bars_tasks: dict[
            tuple[str, int, int, bool, bool, bool], asyncio.Task[list[Any]]
        ] = {}
        self._native_derivatives_cache_diagnostics: deque[dict[str, Any]] = deque(
            maxlen=64
        )
        self._latest_market_fact_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._latest_market_fact_tasks: dict[str, asyncio.Task[dict[str, Any]]] = {}
        self._started = False
        self._stopping = False
        self._rest_api_poll_task: asyncio.Task | None = None

        # Register ticker callback for real-time price updates
        self.ws_client.on_ticker(self._on_ticker_update)

    def _on_ticker_update(self, symbol: str, data: dict) -> None:
        """Callback invoked by WebSocket client on each ticker update."""
        try:
            # Only a running service owns ticker persistence.  This prevents
            # callbacks delivered during construction/teardown from creating
            # database work on a loop that is about to close.
            if bool(getattr(self, "_stopping", False)) or not bool(
                getattr(self, "_started", False)
            ):
                return
            normalized = self._normalize_symbols([symbol])[0]
            last_persisted = getattr(self, "_ticker_persisted_at", {}).get(normalized)
            now = datetime.now(UTC)
            inflight = getattr(self, "_ticker_persist_inflight", set())
            if normalized in inflight:
                return
            if (
                last_persisted
                and (now - last_persisted).total_seconds() < TICKER_PERSIST_THROTTLE_SECONDS
            ):
                return
            loop = asyncio.get_running_loop()
            if len(getattr(self, "_ticker_persist_tasks", set())) >= TICKER_PERSIST_TASK_LIMIT:
                self._ticker_persist_dropped_count = int(
                    getattr(self, "_ticker_persist_dropped_count", 0) or 0
                ) + 1
                logger.debug(
                    "ticker persistence backlog capped; keeping websocket path responsive",
                    task_count=len(getattr(self, "_ticker_persist_tasks", set())),
                    task_limit=TICKER_PERSIST_TASK_LIMIT,
                )
                return
            inflight.add(normalized)

            async def persist_with_timeout() -> None:
                await asyncio.wait_for(
                    self._persist_ticker_snapshot(symbol, data),
                    timeout=TICKER_PERSIST_TIMEOUT_SECONDS,
                )

            task = loop.create_task(persist_with_timeout())
            persist_tasks = getattr(self, "_ticker_persist_tasks", None)
            if not isinstance(persist_tasks, set):
                persist_tasks = set()
                self._ticker_persist_tasks = persist_tasks
            persist_tasks.add(task)

            def cleanup(done: asyncio.Task) -> None:
                persist_tasks.discard(done)
                if not done.cancelled():
                    done.exception()

            task.add_done_callback(cleanup)
        except RuntimeError:
            return
        except Exception as exc:
            logger.debug(
                "ticker callback persist scheduling failed",
                symbol=symbol,
                error=safe_error_text(exc),
            )

    async def _persist_ticker_snapshot(self, symbol: str, data: dict[str, Any]) -> None:
        try:
            normalized = self._normalize_symbols([symbol])[0]
            source = str(data.get("source") or "websocket")
            timestamp = data.get("timestamp")
            last_price = self._safe_float(data.get("last_price"), 0.0)
            volume_fields = okx_swap_volume_fields(data, last_price)
            volume_24h = self._safe_float(
                volume_fields.get("volume_24h_base") or data.get("volume_24h"),
                0.0,
            )
            payload = {
                "last_price": last_price,
                "bid": self._safe_float(data.get("bid"), 0.0),
                "ask": self._safe_float(data.get("ask"), 0.0),
                "high_24h": self._safe_float(data.get("high_24h"), 0.0),
                "low_24h": self._safe_float(data.get("low_24h"), 0.0),
                "volume_24h": volume_24h,
                "change_24h_pct": self._safe_float(data.get("change_24h_pct"), 0.0),
                "raw_data": json.dumps(
                    {
                        "symbol": normalized,
                        "timestamp": timestamp,
                        "source": source,
                        "inst_type": data.get("inst_type") or "SWAP",
                        "inst_id": data.get("inst_id"),
                        "source_endpoint": data.get("source_endpoint"),
                        "source_channel": data.get("source_channel"),
                        "source_sequence": data.get("source_sequence"),
                        "received_at": data.get("received_at"),
                        "contract_spec": data.get("contract_spec"),
                        "market_fact": data.get("market_fact"),
                        **volume_fields,
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            }
            # WebSocket updates arrive for the full market at once. Keep payload
            # preparation outside the gate and bound only the short DB section so
            # cache persistence cannot consume the reconciliation/trading pool.
            async with self._ticker_persist_gate():
                async with get_session_ctx() as session:
                    repo = MarketRepository(session)
                    await repo.upsert_ticker(normalized, payload)
            self._ticker_persisted_at[normalized] = datetime.now(UTC)
        except Exception as exc:
            logger.debug(
                "persist ticker snapshot failed",
                symbol=symbol,
                error=safe_error_text(exc),
            )
        finally:
            getattr(self, "_ticker_persist_inflight", set()).discard(symbol)
            normalized = self._normalize_symbols([symbol])[0] if symbol else ""
            if normalized and normalized != symbol:
                getattr(self, "_ticker_persist_inflight", set()).discard(normalized)

    def _ticker_persist_gate(self) -> asyncio.Semaphore:
        gate = getattr(self, "_ticker_persist_semaphore", None)
        if isinstance(gate, asyncio.Semaphore):
            return gate
        gate = asyncio.Semaphore(TICKER_PERSIST_CONCURRENCY)
        self._ticker_persist_semaphore = gate
        return gate

    async def start(self) -> None:
        """Start all data feed connections."""
        self._stopping = False
        self._started = True
        sentiment_warmup = asyncio.create_task(self.refresh_sentiment())
        # Fetch all available USDT pairs for auto mode WS subscription
        try:
            available = await self._refresh_available_symbols_cache()
            all_symbols = [s["symbol"] for s in available]
            self.ws_client._subscribe_symbols = all_symbols if all_symbols else settings.symbols
            self._kline_coverage_symbols = self._normalize_symbols(all_symbols)
            logger.info(
                "ws subscribing to all symbols", count=len(self.ws_client._subscribe_symbols)
            )
        except Exception as e:
            logger.warning(
                "fetch available symbols failed, using defaults",
                error=safe_error_text(e),
            )
            self.ws_client._subscribe_symbols = settings.symbols
            self._kline_coverage_symbols = self._normalize_symbols(settings.symbols)

        # Start WebSocket or REST API polling based on configuration
        if ENABLE_WEBSOCKET:
            try:
                await self.ws_client.connect()
            except WebSocketConnectionError as exc:
                logger.warning(
                    "initial OKX WebSocket connection failed; background recovery enabled",
                    error=safe_error_text(exc),
                )
            asyncio.create_task(self.ws_client.listen())
            logger.info("WebSocket enabled")
        else:
            logger.info("WebSocket disabled, starting REST API ticker polling")
            self._rest_api_poll_task = asyncio.create_task(self._rest_api_ticker_poll_loop())
        
        self._start_kline_coverage_refresh()
        # Keep optional news/event scraping off the trading event loop unless
        # this process explicitly opts in.
        if settings.external_event_scraper_trading_process_enabled:
            await self.external_event_service.start_controller()
        else:
            logger.info(
                "external event scraper isolated from trading process",
                reason="EXTERNAL_EVENT_SCRAPER_TRADING_PROCESS_ENABLED=false",
            )
        try:
            await asyncio.wait_for(
                asyncio.shield(sentiment_warmup),
                timeout=max(
                    float(settings.sentiment_blocking_timeout_seconds or 0.0),
                    15.0,
                ),
            )
        except TimeoutError:
            logger.warning(
                "sentiment startup warmup still running; first incomplete snapshot will stay quarantined"
            )
            sentiment_warmup.add_done_callback(_consume_task_result)
        except asyncio.CancelledError:
            if not sentiment_warmup.done():
                sentiment_warmup.cancel()
                sentiment_warmup.add_done_callback(_consume_task_result)
            raise
        logger.info("data service started")


    async def _rest_api_ticker_poll_loop(self) -> None:
        """Poll tickers via REST API when WebSocket is disabled."""
        while not self._stopping:
            try:
                symbols = self.ws_client._subscribe_symbols or settings.symbols
                for symbol in symbols:
                    try:
                        ticker = await self.rest_client.fetch_ticker(symbol)
                        if ticker:
                            self._on_ticker_update(symbol, ticker)
                    except Exception as e:
                        logger.debug("rest ticker poll failed", symbol=symbol, error=safe_error_text(e))
                await asyncio.sleep(REST_API_POLL_INTERVAL)
            except Exception as e:
                logger.error("rest ticker poll loop error", error=safe_error_text(e))
                await asyncio.sleep(10)

    async def stop(self) -> None:
        """Stop all data feed connections."""
        self._stopping = True
        self._started = False
        rest_poll_task = getattr(self, "_rest_api_poll_task", None)
        if rest_poll_task is not None and not rest_poll_task.done():
            rest_poll_task.cancel()
        await self._stop_ticker_persistence()
        derivative_tasks = list(self._derivatives_refresh_task_map().values())
        for task in derivative_tasks:
            if not task.done():
                task.cancel()
        if derivative_tasks:
            await asyncio.gather(*derivative_tasks, return_exceptions=True)
        self._derivatives_refresh_task_map().clear()
        instrument_tasks = list(getattr(self, "_instrument_spec_tasks", {}).values())
        for task in instrument_tasks:
            if not task.done():
                task.cancel()
        if instrument_tasks:
            await asyncio.gather(*instrument_tasks, return_exceptions=True)
        getattr(self, "_instrument_spec_tasks", {}).clear()
        await self._stop_kline_coverage_refresh()
        await self._stop_kline_persistence()
        await self._stop_indicator_cached_reads()
        await self._stop_indicator_computations()
        await self.ws_client.close()
        await self.rest_client.close()
        await self.news_fetcher.close()
        await self.sentiment_scraper.close()
        if settings.external_event_scraper_trading_process_enabled:
            await self.external_event_service.stop()
        logger.info("data service stopped")

    async def _stop_ticker_persistence(self) -> None:
        tasks = getattr(self, "_ticker_persist_tasks", None)
        if not isinstance(tasks, set):
            return
        pending = [task for task in tasks if not task.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        tasks.clear()

    async def refresh_sentiment(self, symbols: list[str] | None = None) -> None:
        """Fetch latest news/social sentiment and cache it for requested symbols."""
        target_symbols = self._normalize_symbols(symbols or settings.symbols)
        now = datetime.now(UTC)
        if (
            self._last_sentiment_update
            and (now - self._last_sentiment_update).total_seconds()
            < self._sentiment_update_interval
            and all(symbol in self._sentiment_cache for symbol in target_symbols)
        ):
            return

        async with self._sentiment_lock:
            now = datetime.now(UTC)
            if (
                self._last_sentiment_update
                and (now - self._last_sentiment_update).total_seconds()
                < self._sentiment_update_interval
                and all(symbol in self._sentiment_cache for symbol in target_symbols)
            ):
                return

            symbols_to_refresh = self._normalize_symbols(list(settings.symbols) + target_symbols)
            if hasattr(self.news_fetcher, "set_tracked_symbols"):
                self.news_fetcher.set_tracked_symbols(symbols_to_refresh)
            if hasattr(self.sentiment_scraper, "set_tracked_symbols"):
                self.sentiment_scraper.set_tracked_symbols(symbols_to_refresh)

            fresh_enough = (
                self._last_sentiment_update
                and (now - self._last_sentiment_update).total_seconds()
                < self._sentiment_update_interval
                and (self._last_articles or self._last_social_posts)
            )
            if fresh_enough:
                self._build_sentiment_cache(
                    symbols_to_refresh, self._last_articles, self._last_social_posts
                )
                return

        try:
            # Fetch news
            articles = await self.news_fetcher.fetch_all()

            # Fetch public social/discussion posts.
            if hasattr(self.sentiment_scraper, "fetch_all_social"):
                social_posts = await self.sentiment_scraper.fetch_all_social()
            else:
                social_posts = await self.sentiment_scraper.fetch_all_reddit()

            self._last_articles = deepcopy(articles)
            self._last_social_posts = deepcopy(social_posts)
            self._build_sentiment_cache(symbols_to_refresh, articles, social_posts)
            await self._persist_sentiment_samples(articles, social_posts)

            self._last_sentiment_update = now
            logger.info("sentiment refreshed", symbols=len(self._sentiment_cache))

        except Exception as e:
            logger.error("sentiment refresh failed", error=safe_error_text(e))

    def _normalize_symbols(self, symbols: list[str]) -> list[str]:
        normalized: list[str] = []
        for symbol in symbols:
            value = str(symbol or "").strip()
            if not value:
                continue
            value = value.split(":")[0]
            if value.endswith("-SWAP"):
                value = value[:-5]
            if "/" not in value and "-" in value:
                parts = value.split("-")
                if len(parts) >= 2:
                    value = f"{parts[0]}/{parts[1]}"
            if "/" not in value:
                value = f"{value}/USDT"
            if value not in normalized:
                normalized.append(value)
        return normalized

    def _symbol_base(self, symbol: str) -> str:
        return self._normalize_symbols([symbol])[0].split("/")[0].upper()

    def _build_sentiment_cache(
        self,
        symbols: list[str],
        articles: list[dict],
        social_posts: list[dict],
    ) -> None:
        articles = deepcopy(articles)
        social_posts = deepcopy(social_posts)
        for symbol in self._normalize_symbols(symbols):
            base = self._symbol_base(symbol)
            symbol_articles = [
                a
                for a in articles
                if self._mentions_symbol(a, base, fields=("symbols_mentioned", "title", "summary"))
            ]
            contributing_articles = list(symbol_articles)
            symbol_posts = [
                p
                for p in social_posts
                if self._mentions_symbol(p, base, fields=("symbols", "title", "content"))
            ]

            news_items = [
                self._news_item_summary(a, base, direct_match=True) for a in symbol_articles
            ]
            headlines = [a.get("title", "") for a in symbol_articles if a.get("title")]
            if not headlines:
                headlines = [
                    f"[全市场] {a.get('title', '')}" for a in articles[:5] if a.get("title")
                ]
                news_items = [
                    self._news_item_summary(a, base, direct_match=False) for a in articles[:5]
                ]
                contributing_articles.extend(
                    item
                    for item in articles[:5]
                    if item.get("title")
                    and not any(item is existing for existing in contributing_articles)
                )
            news_scores = [self._weighted_news_score(a) for a in symbol_articles]
            social_scores = [
                self._safe_score(
                    p.get("sentiment_score"), f"{p.get('title', '')} {p.get('content', '')}"
                )
                for p in symbol_posts
            ]
            news_items = sorted(
                [item for item in news_items if item.get("title")],
                key=lambda item: (
                    int(item.get("direct_match") is True),
                    int(item.get("impact_level") or 0),
                    float(item.get("source_weight") or 0.0),
                    str(item.get("published_at") or ""),
                ),
                reverse=True,
            )
            self._headlines_cache[symbol] = list(headlines[:20])
            self._news_items_cache[symbol] = deepcopy(news_items[:20])
            direct_items = [item for item in news_items if item.get("direct_match")]
            self._sentiment_cache[symbol] = {
                "news_sentiment": sum(news_scores) / len(news_scores) if news_scores else 0.0,
                "social_sentiment": (
                    sum(social_scores) / len(social_scores) if social_scores else 0.0
                ),
                "mention_count": len(symbol_posts),
                "article_count": len(symbol_articles) if symbol_articles else len(news_items),
                "direct_article_count": len(symbol_articles),
                "headline_count": len([a for a in symbol_articles if a.get("title")]),
                "sentiment_data_available": bool(symbol_articles or symbol_posts or news_items),
                "direct_sentiment_data_available": bool(symbol_articles or symbol_posts),
                "news_sources": (
                    sorted(
                        {str(a.get("source") or "") for a in symbol_articles if a.get("source")}
                    )[:5]
                    if symbol_articles
                    else sorted(
                        {str(item.get("source") or "") for item in news_items if item.get("source")}
                    )[:5]
                ),
                "direct_news_sources": sorted(
                    {str(a.get("source") or "") for a in symbol_articles if a.get("source")}
                )[:5],
                "market_news_item_count": len(
                    [item for item in news_items if not item.get("direct_match")]
                ),
                "direct_news_item_count": len(direct_items),
                "news_items": news_items[:20],
                "sentiment_availability": sentiment_input_availability(
                    contributing_articles,
                    symbol_posts,
                    available_at=datetime.now(UTC),
                ),
            }

    def _mentions_symbol(self, item: dict, base: str, fields: tuple[str, ...]) -> bool:
        for field in fields:
            value = item.get(field)
            if isinstance(value, list):
                if base in {str(v).upper() for v in value}:
                    return True
            elif value:
                pattern = rf"(?<![A-Z0-9]){re.escape(base)}(?![A-Z0-9])"
                if re.search(pattern, str(value or "").upper()):
                    return True
        return False

    def _weighted_news_score(self, item: dict) -> float:
        score = self._safe_score(
            item.get("sentiment_score"), f"{item.get('title', '')} {item.get('summary', '')}"
        )
        impact = max(min(self._safe_float(item.get("impact_level"), 1.0), 5.0), 1.0)
        source_weight = max(min(self._safe_float(item.get("source_weight"), 0.55), 1.0), 0.2)
        return max(min(score * (0.7 + impact * 0.08) * source_weight, 1.0), -1.0)

    def _news_item_summary(self, item: dict, base: str, *, direct_match: bool) -> dict[str, Any]:
        title = str(item.get("title") or "").strip()
        summary = str(item.get("summary") or "").strip()
        symbols = item.get("symbols_mentioned") or []
        if not isinstance(symbols, list):
            symbols = [symbols]
        impact = int(max(min(self._safe_float(item.get("impact_level"), 1.0), 5.0), 1.0))
        match_reason = (
            f"标题/摘要或来源标签直接提到 {base}"
            if direct_match
            else "全市场新闻，仅作宏观背景，不给该币种直接加分"
        )
        return {
            "source": str(item.get("source") or "unknown")[:80],
            "title": title[:240],
            "summary": summary[:360],
            "url": self._safe_external_url(item.get("url")),
            "published_at": str(item.get("published_at") or ""),
            "received_at": deepcopy(item.get("received_at")),
            "symbols": [str(s).upper() for s in symbols if s][:12],
            "sentiment_score": round(self._weighted_news_score(item), 4),
            "event_type": str(item.get("event_type") or "market_news"),
            "impact_level": impact,
            "source_weight": round(self._safe_float(item.get("source_weight"), 0.55), 3),
            "direct_match": direct_match,
            "match_reason": match_reason,
        }

    def _safe_external_url(self, value: Any) -> str:
        try:
            return normalize_external_http_url(
                str(value or ""),
                field_name="news source URL",
                max_length=500,
            )
        except ValueError:
            return ""

    def _safe_score(self, value: Any, text: str) -> float:
        try:
            if value is not None:
                return max(min(float(value), 1.0), -1.0)
        except (TypeError, ValueError):
            pass
        return self._lexicon_sentiment(text)

    def _safe_float(self, value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _parse_datetime(self, value: Any) -> datetime | None:
        if isinstance(value, datetime):
            return value
        if not value:
            return None
        text = str(value).strip()
        if not text:
            return None
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            try:
                from email.utils import parsedate_to_datetime

                return parsedate_to_datetime(text)
            except Exception:
                return None

    async def _persist_sentiment_samples(
        self, articles: list[dict], social_posts: list[dict]
    ) -> None:
        try:
            async with get_session_ctx() as session:
                for item in articles[:500]:
                    title = str(item.get("title") or "").strip()
                    url = self._safe_external_url(item.get("url")) or f"local-news:{hash(title)}"
                    if not title:
                        continue
                    exists = await session.execute(
                        select(NewsArticle.id).where(NewsArticle.url == url).limit(1)
                    )
                    if exists.scalar_one_or_none() is not None:
                        continue
                    session.add(
                        NewsArticle(
                            source=str(item.get("source") or "unknown")[:50],
                            title=title,
                            summary=str(item.get("summary") or "")[:2000] or None,
                            url=url,
                            sentiment_score=self._safe_score(
                                item.get("sentiment_score"), f"{title} {item.get('summary', '')}"
                            ),
                            symbols_mentioned=item.get("symbols_mentioned") or [],
                            published_at=self._parse_datetime(item.get("published_at")),
                        )
                    )
                for item in social_posts[:500]:
                    post_id = str(item.get("post_id") or item.get("url") or hash(str(item)))[:100]
                    content = str(item.get("content") or item.get("title") or "").strip()
                    if not content:
                        continue
                    exists = await session.execute(
                        select(SocialPost.id).where(SocialPost.post_id == post_id).limit(1)
                    )
                    if exists.scalar_one_or_none() is not None:
                        continue
                    session.add(
                        SocialPost(
                            platform=str(item.get("platform") or "unknown")[:20],
                            post_id=post_id,
                            content=content[:2000],
                            sentiment_score=self._safe_score(item.get("sentiment_score"), content),
                            engagement_count=int(
                                self._safe_float(
                                    item.get("engagement_count") or item.get("score"), 0.0
                                )
                            ),
                            symbols=item.get("symbols") or [],
                            posted_at=self._parse_datetime(item.get("posted_at")),
                        )
                    )
                await session.flush()
        except Exception as exc:
            logger.debug("persist sentiment samples failed", error=safe_error_text(exc))

    def _lexicon_sentiment(self, text: str) -> float:
        lower = str(text or "").lower()
        positive = (
            "surge",
            "rally",
            "gain",
            "bull",
            "breakout",
            "record",
            "approval",
            "partnership",
            "launch",
            "up",
        )
        negative = (
            "crash",
            "hack",
            "lawsuit",
            "bear",
            "dump",
            "plunge",
            "ban",
            "exploit",
            "down",
            "liquidation",
        )
        score = sum(1 for word in positive if word in lower) - sum(
            1 for word in negative if word in lower
        )
        if score == 0:
            return 0.0
        return max(min(score / 4.0, 1.0), -1.0)

    async def get_feature_vector(
        self,
        symbol: str,
        *,
        wait_for_sentiment: bool = True,
        block_on_remote_ticker: bool = True,
        block_on_remote_indicators: bool = True,
        block_on_remote_derivatives: bool = True,
        allow_cached_indicator_build: bool = True,
        allow_indicator_background_refresh: bool = True,
        allow_derivatives_background_refresh: bool = True,
        require_funding: bool = False,
        prioritize_indicator_build: bool = False,
        prioritize_native_market_data: bool = False,
        require_authoritative_snapshot: bool = False,
    ) -> FeatureVector:
        """Build a complete FeatureVector for a symbol from all available data."""
        sentiment_task = asyncio.create_task(
            self._ensure_sentiment_for_analysis(
                symbol,
                wait_for_initial=wait_for_sentiment,
            )
        )

        async def bounded_snapshot(
            name: str,
            provider,
            *,
            uses_native_remote: bool = False,
        ) -> dict[str, Any]:
            timeout = max(float(FEATURE_SNAPSHOT_TIMEOUT_SECONDS), 0.5)
            source_timeout = (
                timeout * 2.0
                if uses_native_remote and prioritize_native_market_data
                else timeout
            )

            async def read() -> Any:
                if not uses_native_remote:
                    return await provider()
                gate = self._native_market_snapshot_gate()
                await gate.acquire(priority=prioritize_native_market_data)
                try:
                    return await asyncio.wait_for(provider(), timeout=source_timeout)
                finally:
                    gate.release()

            total_timeout = source_timeout
            task = asyncio.create_task(read())
            try:
                done, pending = await asyncio.wait({task}, timeout=total_timeout)
                if pending:
                    _cancel_and_consume_task_result(task)
                    await asyncio.sleep(0)
                    logger.warning(
                        "feature snapshot source timed out",
                        symbol=symbol,
                        source=name,
                        timeout_seconds=total_timeout,
                        provider_timeout_seconds=source_timeout,
                        priority_queue=bool(
                            uses_native_remote and prioritize_native_market_data
                        ),
                    )
                    return {}
                result = next(iter(done)).result()
                return result if isinstance(result, dict) else {}
            except asyncio.CancelledError:
                _cancel_and_consume_task_result(task)
                raise
            except Exception as exc:
                logger.debug(
                    "feature snapshot source failed",
                    symbol=symbol,
                    source=name,
                    error=safe_error_text(exc),
                )
                return {}

        async def ticker_provider() -> dict[str, Any]:
            if require_authoritative_snapshot:
                return await self._get_feature_ticker_snapshot(
                    symbol,
                    block_on_remote=block_on_remote_ticker,
                    require_authoritative_snapshot=True,
                )
            return await self._get_feature_ticker_snapshot(
                symbol,
                block_on_remote=block_on_remote_ticker,
            )

        ticker_task = asyncio.create_task(
            bounded_snapshot(
                "ticker",
                ticker_provider,
                uses_native_remote=block_on_remote_ticker,
            )
        )
        indicators_task = asyncio.create_task(
            bounded_snapshot(
                "indicators",
                lambda: self._get_feature_indicator_snapshot(
                    symbol,
                    block_on_remote=block_on_remote_indicators,
                    allow_cached_build=allow_cached_indicator_build,
                    allow_background_refresh=allow_indicator_background_refresh,
                    prioritize_build=prioritize_indicator_build,
                ),
            )
        )
        derivatives_task = asyncio.create_task(
            bounded_snapshot(
                "derivatives",
                lambda: self._get_feature_derivatives_snapshot(
                    symbol,
                    block_on_remote=block_on_remote_derivatives,
                    allow_background_refresh=allow_derivatives_background_refresh,
                    require_funding=require_funding,
                ),
                uses_native_remote=block_on_remote_derivatives,
            )
        )
        gather_results: tuple[Any, Any, Any, Any] = await asyncio.gather(
            ticker_task,
            indicators_task,
            derivatives_task,
            sentiment_task,
            return_exceptions=True,
        )
        ticker_result, indicators_result, derivatives_result, _sentiment_result = gather_results
        ticker = ticker_result if isinstance(ticker_result, dict) else {}
        indicators = indicators_result if isinstance(indicators_result, dict) else {}
        derivatives = derivatives_result if isinstance(derivatives_result, dict) else {}
        ticker = self._attach_market_source_consistency(symbol, ticker, derivatives)

        # Get sentiment
        sentiment = deepcopy(self._sentiment_cache.get(symbol, {}))

        # Get headlines
        headlines = list(self._headlines_cache.get(symbol, []))
        news_items = deepcopy(self._news_items_cache.get(symbol, []))
        if news_items:
            sentiment = dict(sentiment)
            sentiment["news_items"] = news_items

        return build_feature_vector(
            symbol=symbol,
            ticker=ticker,
            indicators=indicators,
            sentiment_data=sentiment,
            headlines=headlines,
            derivatives={key: ticker.get(key, value) for key, value in derivatives.items()},
        )

    async def prewarm_indicator_snapshots(
        self,
        symbols: list[str],
        *,
        timeout_seconds: float = CANDIDATE_INDICATOR_PREWARM_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        """Populate real indicator snapshots for the final market shortlist."""

        normalized_symbols = list(dict.fromkeys(self._normalize_symbols(symbols)))
        if not normalized_symbols:
            return {
                "status": "skipped",
                "requested_count": 0,
                "available_count": 0,
                "unavailable_symbols": [],
            }

        per_symbol_timeout = max(float(timeout_seconds or 0.0), 0.5)

        async def prewarm(symbol: str) -> tuple[str, dict[str, Any]]:
            try:
                snapshot = await asyncio.wait_for(
                    self._get_indicator_snapshot(
                        symbol,
                        block_on_remote=True,
                        allow_cached_build=True,
                        allow_background_refresh=False,
                        prioritize_build=True,
                    ),
                    timeout=per_symbol_timeout,
                )
                return symbol, dict(snapshot or {})
            except TimeoutError:
                logger.warning(
                    "candidate indicator prewarm timed out",
                    symbol=symbol,
                    timeout_seconds=per_symbol_timeout,
                )
                return symbol, self._unavailable_indicator_snapshot(
                    "candidate_indicator_prewarm_timeout"
                )
            except Exception as exc:
                logger.warning(
                    "candidate indicator prewarm failed",
                    symbol=symbol,
                    error=safe_error_text(exc),
                )
                return symbol, self._unavailable_indicator_snapshot(
                    "candidate_indicator_prewarm_failed"
                )

        results = await asyncio.gather(*(prewarm(symbol) for symbol in normalized_symbols))
        unavailable: list[str] = []
        unavailable_reasons: dict[str, str] = {}
        for symbol, snapshot in results:
            if not bool(snapshot.get("indicator_snapshot_available")):
                reason = str(
                    snapshot.get("indicator_snapshot_reason")
                    or "indicator_snapshot_unavailable"
                )
            elif not self._has_observed_technical_inputs(snapshot):
                # An available-looking snapshot without observed source
                # delivery is not safe to hydrate into an entry candidate.
                reason = "indicator_source_delivery_unobserved"
            else:
                continue
            unavailable.append(symbol)
            unavailable_reasons[symbol] = reason
        return {
            "status": "ok" if not unavailable else "partial",
            "requested_count": len(normalized_symbols),
            "available_count": len(normalized_symbols) - len(unavailable),
            "unavailable_count": len(unavailable),
            "unavailable_symbols": unavailable,
            "unavailable_reasons": unavailable_reasons,
            "timeout_seconds": round(per_symbol_timeout, 3),
            "priority_queue_enabled": True,
        }

    async def _ensure_sentiment_for_analysis(
        self,
        symbol: str,
        *,
        wait_for_initial: bool = True,
    ) -> None:
        """Refresh sentiment without blocking every trading decision."""
        now = datetime.now(UTC)
        cached = symbol in self._sentiment_cache
        stale = (
            self._last_sentiment_update is None
            or (now - self._last_sentiment_update).total_seconds()
            >= self._sentiment_update_interval
        )
        if cached:
            if stale:
                self._start_background_sentiment_refresh([symbol])
            return

        self._start_background_sentiment_refresh([symbol])
        task = self._sentiment_refresh_task
        if task is None:
            return
        timeout = max(float(settings.sentiment_blocking_timeout_seconds or 0.0), 0.0)
        if not wait_for_initial or timeout <= 0:
            return
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        except TimeoutError:
            logger.info(
                "sentiment refresh still running; continue with neutral cache", symbol=symbol
            )
        except Exception as e:
            logger.debug(
                "sentiment refresh unavailable for analysis",
                symbol=symbol,
                error=safe_error_text(e),
            )

    def _start_background_sentiment_refresh(self, symbols: list[str]) -> None:
        if self._sentiment_refresh_task and not self._sentiment_refresh_task.done():
            return
        self._sentiment_refresh_task = asyncio.create_task(self.refresh_sentiment(symbols))

    async def _get_ticker_snapshot(
        self,
        symbol: str,
        *,
        block_on_remote: bool = True,
        require_authoritative_snapshot: bool = False,
    ) -> dict[str, Any]:
        normalized = self._normalize_symbols([symbol])[0]
        ticker = dict(
            self.ws_client.latest_tickers.get(symbol, {})
            or self.ws_client.latest_tickers.get(normalized, {})
            or {}
        )
        ticker_consistency_issue = self._ticker_snapshot_consistency_issue(ticker)
        ticker_fresh = bool(ticker and self._is_fresh_ticker_snapshot(ticker))
        ticker_source = str(ticker.get("source") or "websocket").lower()
        websocket_candidate = bool(ticker_fresh and ticker_source == "websocket")
        if ticker_fresh and not ticker_consistency_issue:
            bid = self._safe_float(ticker.get("bid"), 0.0)
            ask = self._safe_float(ticker.get("ask"), 0.0)
            mid = (bid + ask) / 2 if bid and ask else 0.0
            if mid and "spread_pct" not in ticker:
                ticker["spread_pct"] = (ask - bid) / mid * 100 if ask >= bid else 0.0
            ticker["source"] = ticker.get("source") or "websocket"
            ticker["inst_type"] = ticker.get("inst_type") or "SWAP"
            if not block_on_remote:
                return await self._attach_native_market_fact(
                    normalized,
                    ticker,
                    block_on_remote=False,
                )
            if require_authoritative_snapshot:
                # A complete, fresh WS observation is already an authoritative
                # native fact. Reuse it to avoid a duplicate priority REST
                # request; incomplete facts remain on the strict REST path.
                websocket_snapshot = await self._attach_native_market_fact(
                    normalized,
                    dict(ticker),
                    block_on_remote=False,
                )
                if self._websocket_authoritative_snapshot_is_ready(websocket_snapshot):
                    websocket_snapshot["ticker_authoritative_source"] = "websocket"
                    return websocket_snapshot
        if ticker and ticker_consistency_issue:
            logger.warning(
                "ticker cache inconsistent; refreshing from OKX REST",
                symbol=normalized,
                issue=ticker_consistency_issue,
                age_seconds=self._ticker_snapshot_age_seconds(ticker),
            )
        elif ticker and not ticker_fresh:
            logger.info(
                "ticker cache stale; refreshing from OKX REST",
                symbol=normalized,
                age_seconds=self._ticker_snapshot_age_seconds(ticker),
            )
        if not block_on_remote:
            if ticker:
                ticker["source"] = ticker.get("source") or "stale_websocket"
                ticker["stale"] = True
                ticker["ticker_remote_refresh_deferred"] = True
                ticker["age_seconds"] = self._ticker_snapshot_age_seconds(ticker)
                if ticker_consistency_issue:
                    ticker["market_data_quality_issue"] = ticker_consistency_issue
                return await self._attach_native_market_fact(
                    normalized,
                    ticker,
                    block_on_remote=False,
                )
            return {
                "ticker_snapshot_available": False,
                "ticker_remote_refresh_deferred": True,
            }
        raw_ticker: dict[str, Any] = {}
        try:
            ticker_fetcher = self.rest_client.fetch_ticker
            if require_authoritative_snapshot:
                try:
                    raw_ticker = await ticker_fetcher(
                        normalized,
                        wait_for_completion=True,
                        priority=True,
                    )
                except TypeError as exc:
                    error_text = safe_error_text(exc)
                    if "priority" not in error_text:
                        if "wait_for_completion" not in error_text:
                            raise
                        raw_ticker = await ticker_fetcher(normalized)
                    else:
                        try:
                            raw_ticker = await ticker_fetcher(
                                normalized,
                                wait_for_completion=True,
                            )
                        except TypeError as nested_exc:
                            if "wait_for_completion" not in safe_error_text(nested_exc):
                                raise
                            raw_ticker = await ticker_fetcher(normalized)
            else:
                raw_ticker = await ticker_fetcher(normalized)
            if not isinstance(raw_ticker, dict) or (
                raw_ticker.get("ticker_refresh_in_background")
                and not raw_ticker.get("last")
            ):
                raise TimeoutError("ticker refresh is still running in background")
            ticker_info = raw_ticker.get("info") or {}
            bid = self._safe_float(raw_ticker.get("bid") or ticker_info.get("bidPx"), 0.0)
            ask = self._safe_float(raw_ticker.get("ask") or ticker_info.get("askPx"), 0.0)
            mid = (bid + ask) / 2 if bid and ask else 0.0
            last_price = self._safe_float(raw_ticker.get("last"), 0.0)
            volume_fields = okx_swap_volume_fields(raw_ticker, last_price)
            snapshot = {
                "symbol": normalized,
                "inst_id": ticker_info.get("instId"),
                "last_price": last_price,
                "bid": bid,
                "ask": ask,
                "high_24h": raw_ticker.get("high", 0),
                "low_24h": raw_ticker.get("low", 0),
                "volume_24h": volume_fields["volume_24h_base"]
                or self._safe_float(raw_ticker.get("baseVolume"), 0.0),
                **volume_fields,
                "change_24h_pct": raw_ticker.get("percentage", 0),
                "spread_pct": ((ask - bid) / mid * 100) if mid and ask and bid else 0,
                "timestamp": self._ticker_timestamp_from_raw(raw_ticker),
                "source_timestamp_ms": self._ticker_timestamp_from_raw(raw_ticker),
                "source_sequence": ticker_info.get("seqId"),
                "received_at": raw_ticker.get("received_at"),
                "source": "rest",
                "source_endpoint": "okx_rest_market_ticker",
                "source_channel": "tickers",
                "inst_type": "SWAP",
                "info": ticker_info,
            }
            rest_snapshot = await self._attach_native_market_fact(
                normalized,
                snapshot,
                block_on_remote=True,
                require_authoritative_snapshot=require_authoritative_snapshot,
            )
            source_snapshots = [rest_snapshot]
            selected = rest_snapshot
            if websocket_candidate:
                websocket_snapshot = dict(ticker)
                if ticker_consistency_issue:
                    websocket_snapshot["market_data_quality_issue"] = (
                        ticker_consistency_issue
                    )
                websocket_snapshot = await self._attach_native_market_fact(
                    normalized,
                    websocket_snapshot,
                    block_on_remote=True,
                    require_authoritative_snapshot=require_authoritative_snapshot,
                )
                # A blocking refresh has an authoritative REST snapshot. Keep
                # the websocket observation only when it belongs to the same
                # short capture window; an older comparison source would
                # otherwise quarantine the fresh REST fact.
                rest_timestamp = self._ticker_timestamp_from_raw(rest_snapshot)
                websocket_timestamp = self._ticker_timestamp_from_raw(
                    websocket_snapshot
                )
                if (
                    rest_timestamp > 0
                    and websocket_timestamp > 0
                    and abs(rest_timestamp - websocket_timestamp)
                    <= MARKET_SOURCE_MAX_SKEW_MS
                ):
                    source_snapshots.append(websocket_snapshot)
                else:
                    logger.info(
                        "skipping stale websocket comparison source",
                        symbol=normalized,
                        rest_timestamp_ms=rest_timestamp,
                        websocket_timestamp_ms=websocket_timestamp,
                        max_skew_ms=MARKET_SOURCE_MAX_SKEW_MS,
                    )

            selected = dict(selected)
            selected["market_source_snapshots"] = [
                self._market_source_snapshot_payload(item) for item in source_snapshots
            ]
            # The market scan can reuse the isolated native 1m refresh that was
            # started by the ticker snapshot.  Final entry validation still
            # calls the same helper synchronously and remains fail-closed.
            selected["native_consistency_bars_1m"] = (
                await self._fetch_native_consistency_bars(
                    normalized,
                    source_snapshots,
                    wait_for_completion=block_on_remote,
                    priority=block_on_remote,
                )
            )
            if selected.get("source") == "rest":
                self.ws_client.latest_tickers[normalized] = dict(selected)
                self._on_ticker_update(normalized, selected)
            return selected
        except Exception as e:
            logger.debug("failed to fetch ticker", symbol=symbol, error=safe_error_text(e))
            if require_authoritative_snapshot:
                return {
                    "symbol": normalized,
                    "ticker_snapshot_available": False,
                    "ticker_authoritative_required": True,
                    "ticker_remote_refresh_blocked": True,
                    "ticker_remote_refresh_in_background": bool(
                        raw_ticker.get("ticker_refresh_in_background")
                    ),
                    "market_data_quality_issue": "authoritative_ticker_unavailable",
                    "ticker_unavailable_reason": safe_error_text(e, limit=180),
                    "source": "unavailable",
                }
            if ticker:
                ticker["source"] = ticker.get("source") or "stale_websocket"
                ticker["stale"] = True
                ticker["age_seconds"] = self._ticker_snapshot_age_seconds(ticker)
                if ticker_consistency_issue:
                    ticker["market_data_quality_issue"] = ticker_consistency_issue
                return await self._attach_native_market_fact(
                    normalized,
                    ticker,
                    block_on_remote=False,
                )
            return {}

    @staticmethod
    def _market_source_snapshot_payload(snapshot: dict[str, Any]) -> dict[str, Any]:
        payload = dict(snapshot)
        for key in (
            "market_fact",
            "market_source_snapshots",
            "native_consistency_bars_1m",
            "market_source_consistency",
        ):
            payload.pop(key, None)
        return payload

    async def _fetch_native_consistency_bars(
        self,
        symbol: str,
        source_snapshots: list[dict[str, Any]],
        *,
        wait_for_completion: bool = True,
        include_result_candle: bool = False,
        priority: bool = False,
        refresh: bool = False,
    ) -> list[Any]:
        normalized = self._normalize_symbols([symbol])[0]
        now = asyncio.get_running_loop().time()
        cache = getattr(self, "_native_consistency_bars_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._native_consistency_bars_cache = cache
        tasks = getattr(self, "_native_consistency_bars_tasks", None)
        if not isinstance(tasks, dict):
            tasks = {}
            self._native_consistency_bars_tasks = tasks
        timestamp_sources: list[dict[str, Any]] = []
        for snapshot in source_snapshots:
            timestamp_sources.append(snapshot)
            # The executable 1m path proves ticker/orderbook continuity. Mark
            # and index observations are reference data and may legitimately
            # lag or arrive from a different clock; including them here can
            # expand the required candle window into an unavailable history.
            for key in ("orderbook_fact",):
                nested = snapshot.get(key)
                if isinstance(nested, dict):
                    timestamp_sources.append(nested)
        timestamps = [
            self._ticker_timestamp_from_raw(snapshot)
            for snapshot in timestamp_sources
            if self._ticker_timestamp_from_raw(snapshot) > 0
        ]
        minute_ms = 60_000
        required_first_open = (min(timestamps) // minute_ms) * minute_ms if timestamps else 0
        required_last_open = (max(timestamps) // minute_ms) * minute_ms if timestamps else 0

        def covers_required_window(rows: list[Any]) -> bool:
            if not rows or required_first_open <= 0 or required_last_open <= 0:
                return False
            open_times: set[int] = set()
            for row in rows:
                if isinstance(row, (list, tuple)) and row:
                    value = row[0]
                elif isinstance(row, dict):
                    value = row.get("open_time_ms") or row.get("timestamp")
                else:
                    continue
                try:
                    open_time = int(float(value))
                except (TypeError, ValueError):
                    continue
                open_times.add((open_time // minute_ms) * minute_ms)
            expected = set(
                range(required_first_open, required_last_open + minute_ms, minute_ms)
            )
            return bool(expected and expected.issubset(open_times))

        cached = None if refresh else cache.get(normalized)
        if cached is not None:
            cached_at, cached_rows = cached
            if (
                now - cached_at <= NATIVE_CONSISTENCY_BARS_CACHE_TTL_SECONDS
                and covers_required_window(list(cached_rows))
            ):
                return list(cached_rows)

        elapsed_minutes = (
            max((required_last_open - required_first_open) // minute_ms, 0) + 1
            if timestamps
            else 1
        )
        limit = min(elapsed_minutes + 2, 300)
        fetcher = getattr(self.rest_client, "fetch_native_consistency_ohlcv", None)
        use_native_fetcher = callable(fetcher)
        if not use_native_fetcher:
            fetcher = getattr(self.rest_client, "fetch_ohlcv", None)
        if not callable(fetcher):
            return []

        task_key = (
            normalized,
            required_first_open,
            required_last_open,
            bool(include_result_candle),
            bool(priority),
            bool(refresh),
        )
        existing = tasks.get(task_key)
        if existing is not None and not existing.done():
            if not wait_for_completion:
                return []
            try:
                rows = list(
                    await asyncio.wait_for(
                        asyncio.shield(existing),
                        timeout=max(float(KLINE_REMOTE_FETCH_TIMEOUT_SECONDS), 1.0),
                    )
                )
                return rows if covers_required_window(rows) else []
            except TimeoutError:
                return []
        if not wait_for_completion:
            pending_count = sum(
                1
                for task in tasks.values()
                if isinstance(task, asyncio.Task) and not task.done()
            )
            if pending_count >= NATIVE_CONSISTENCY_BACKGROUND_TASK_LIMIT:
                logger.debug(
                    "native consistency background refresh saturated",
                    symbol=normalized,
                    pending_count=pending_count,
                    limit=NATIVE_CONSISTENCY_BACKGROUND_TASK_LIMIT,
                )
                return []
        async def fetch() -> list[Any]:
            try:
                if use_native_fetcher:
                    # The native endpoint is cursor based and otherwise
                    # returns only the latest candles. Anchor it to the latest
                    # fact minute so delayed REST/WS observations are covered.
                    try:
                        try:
                            request = fetcher(
                                normalized,
                                limit=limit,
                                end_timestamp_ms=required_last_open,
                                priority=priority,
                            )
                        except TypeError as exc:
                            if "priority" not in safe_error_text(exc):
                                raise
                            request = fetcher(
                                normalized,
                                limit=limit,
                                end_timestamp_ms=required_last_open,
                            )
                    except TypeError as exc:
                        # Small test doubles and older adapters may not expose
                        # the optional anchor yet; keep them source-compatible.
                        if "end_timestamp_ms" not in safe_error_text(exc):
                            raise
                        request = fetcher(normalized, limit=limit)
                else:
                    try:
                        try:
                            request = fetcher(
                                normalized,
                                timeframe="1m",
                                limit=limit,
                                # The general OHLCV adapter uses OKX's exclusive
                                # `after` cursor directly. Include the last candle
                                # by anchoring one minute beyond its open time.
                                end_timestamp_ms=(
                                    required_last_open + minute_ms
                                    if include_result_candle
                                    else required_last_open
                                ),
                                priority=priority,
                            )
                        except TypeError as exc:
                            if "priority" not in safe_error_text(exc):
                                raise
                            request = fetcher(
                                normalized,
                                timeframe="1m",
                                limit=limit,
                                end_timestamp_ms=(
                                    required_last_open + minute_ms
                                    if include_result_candle
                                    else required_last_open
                                ),
                            )
                    except TypeError as exc:
                        if "end_timestamp_ms" not in safe_error_text(exc):
                            raise
                        request = fetcher(normalized, timeframe="1m", limit=limit)
                rows = await asyncio.wait_for(
                    request,
                    timeout=max(float(KLINE_REMOTE_FETCH_TIMEOUT_SECONDS), 1.0),
                )
            except Exception as exc:
                logger.warning(
                    "OKX native 1m consistency path unavailable",
                    symbol=normalized,
                    error=safe_error_text(exc),
                )
                return []
            result = rows if isinstance(rows, list) else []
            if result:
                # Concurrent requests can legitimately target adjacent minutes.
                # Merge their rows so a slower, older request cannot replace a
                # newer cached path with a window that no longer covers it.
                cached_rows = cache.get(normalized, (0.0, []))[1]
                merged_by_open: dict[int, Any] = {}
                unkeyed_rows: list[Any] = []
                for row in [*list(cached_rows), *result]:
                    if isinstance(row, (list, tuple)) and row:
                        raw_open = row[0]
                    elif isinstance(row, dict):
                        raw_open = row.get("open_time_ms") or row.get("timestamp")
                    else:
                        unkeyed_rows.append(row)
                        continue
                    try:
                        open_time = int(float(raw_open))
                    except (TypeError, ValueError):
                        unkeyed_rows.append(row)
                        continue
                    merged_by_open[open_time] = row
                merged_rows = [
                    merged_by_open[open_time]
                    for open_time in sorted(merged_by_open)[-300:]
                ]
                remaining = max(0, 300 - len(merged_rows))
                if remaining:
                    merged_rows.extend(unkeyed_rows[-remaining:])
                cache[normalized] = (asyncio.get_running_loop().time(), merged_rows)
                while len(cache) > NATIVE_CONSISTENCY_BARS_CACHE_MAX_KEYS:
                    cache.pop(next(iter(cache)))
            return result

        task = asyncio.create_task(fetch())
        tasks[task_key] = task

        def cleanup(finished: asyncio.Task[list[Any]]) -> None:
            if tasks.get(task_key) is finished:
                tasks.pop(task_key, None)
            _consume_task_result(finished)

        task.add_done_callback(cleanup)
        if not wait_for_completion:
            return []
        try:
            rows = list(
                await asyncio.wait_for(
                    asyncio.shield(task),
                    timeout=max(float(KLINE_REMOTE_FETCH_TIMEOUT_SECONDS), 1.0),
                )
            )
            return rows if covers_required_window(rows) else []
        except TimeoutError:
            return []

    async def _attach_native_market_fact(
        self,
        symbol: str,
        snapshot: dict[str, Any],
        *,
        block_on_remote: bool,
        require_authoritative_snapshot: bool = False,
    ) -> dict[str, Any]:
        logger.debug(
            "_attach_native_market_fact called",
            symbol=symbol,
            block_on_remote=block_on_remote,
        )
        enriched = dict(snapshot)
        normalized = self._normalize_symbols([symbol])[0]
        snapshot_spec = enriched.get("contract_spec")
        if (
            not require_authoritative_snapshot
            and self._instrument_spec_is_complete(normalized, snapshot_spec)
        ):
            spec = dict(snapshot_spec)
        else:
            spec = await self._get_instrument_spec(
                symbol,
                block_on_remote=block_on_remote,
                force_refresh=require_authoritative_snapshot,
            )
        normalized_spec = normalize_okx_contract_spec(spec)
        contract_base_size = (
            self._safe_float(normalized_spec.get("contract_value"), 0.0)
            * self._safe_float(normalized_spec.get("contract_multiplier"), 0.0)
        )

        # Cached depth must have a current native timestamp and a known
        # contract multiplier before it can suppress the blocking REST fallback.
        latest_orderbooks = getattr(self.ws_client, "latest_orderbooks", {})
        if not isinstance(latest_orderbooks, dict):
            latest_orderbooks = {}
        ws_orderbook = latest_orderbooks.get(symbol) or latest_orderbooks.get(normalized)
        if not isinstance(ws_orderbook, dict):
            ws_orderbook = {}

        # Ticker snapshots can already contain a valid REST order book. Reuse
        # it before consulting the websocket cache so a zero/empty cache cannot
        # erase a complete observation or trigger another remote request.
        bid_depth = self._safe_float(
            enriched.get("orderbook_bid_depth")
            or enriched.get("bid_depth_usdt"),
            0.0,
        )
        ask_depth = self._safe_float(
            enriched.get("orderbook_ask_depth")
            or enriched.get("ask_depth_usdt"),
            0.0,
        )
        snapshot_book = enriched.get("orderbook_fact")
        orderbook_available = (
            bid_depth > 0
            and ask_depth > 0
            and self._native_cached_fact_is_fresh(snapshot_book, snapshot=enriched)
        )
        if bid_depth > 0 and ask_depth > 0:
            enriched["orderbook_bid_depth"] = bid_depth
            enriched["orderbook_ask_depth"] = ask_depth
            enriched["bid_depth_usdt"] = bid_depth
            enriched["ask_depth_usdt"] = ask_depth
        ws_book = ws_orderbook.get("orderbook_fact")
        ws_bid_depth = self._safe_float(
            ws_orderbook.get("orderbook_bid_depth")
            or ws_orderbook.get("bid_depth_usdt"),
            0.0,
        )
        ws_ask_depth = self._safe_float(
            ws_orderbook.get("orderbook_ask_depth")
            or ws_orderbook.get("ask_depth_usdt"),
            0.0,
        )
        if isinstance(ws_book, dict) and ws_book.get("source_endpoint") == "okx_ws_public":
            expected_inst_id = str(normalized_spec.get("inst_id") or "").upper()
            raw_bid_depth = self._safe_float(
                ws_orderbook.get("bid_depth_quote_contracts"), 0.0
            )
            raw_ask_depth = self._safe_float(
                ws_orderbook.get("ask_depth_quote_contracts"), 0.0
            )
            if (
                expected_inst_id
                and str(ws_book.get("inst_id") or "").upper() == expected_inst_id
                and str(ws_book.get("inst_type") or "").upper() == "SWAP"
                and str(ws_book.get("source_channel") or "") == "books5"
                and contract_base_size > 0
                and raw_bid_depth > 0
                and raw_ask_depth > 0
            ):
                ws_bid_depth = raw_bid_depth * contract_base_size
                ws_ask_depth = raw_ask_depth * contract_base_size
                ws_book = {
                    **ws_book,
                    "bid_depth_usdt": ws_bid_depth,
                    "ask_depth_usdt": ws_ask_depth,
                    "contract_spec_version": normalized_spec.get("spec_version"),
                }
            elif (
                ws_book.get("contract_spec_version")
                != normalized_spec.get("spec_version")
            ):
                ws_bid_depth = 0.0
                ws_ask_depth = 0.0
        if (
            self._native_cached_fact_is_fresh(ws_book, snapshot=enriched)
            and (
                not orderbook_available
                or self._ticker_timestamp_from_raw(ws_book)
                > self._ticker_timestamp_from_raw(snapshot_book)
            )
        ):
            if ws_bid_depth > 0 and ws_ask_depth > 0:
                enriched["bid_depth_native"] = ws_orderbook.get("bid_depth_native", 0)
                enriched["ask_depth_native"] = ws_orderbook.get("ask_depth_native", 0)
                enriched["bid_depth_usdt"] = ws_bid_depth
                enriched["ask_depth_usdt"] = ws_ask_depth
                enriched["orderbook_bid_depth"] = ws_bid_depth
                enriched["orderbook_ask_depth"] = ws_ask_depth
                enriched["orderbook_imbalance"] = ws_orderbook.get("orderbook_imbalance", 0)
                enriched["orderbook_fact"] = dict(ws_book)
                orderbook_available = True
        
        logger.debug(
            "orderbook check",
            symbol=symbol,
            ws_orderbook_exists=bool(ws_orderbook),
            orderbook_available=orderbook_available,
            bid_depth=enriched.get("bid_depth_usdt"),
            ask_depth=enriched.get("ask_depth_usdt"),
        )
        
        # Only an explicitly blocking caller may perform REST fallback. Market
        # screening calls this method non-blocking and must remain cache-only.
        if not orderbook_available and block_on_remote:
            logger.debug("REST降级：WebSocket订单簿缓存为空", symbol=symbol)
            try:
                spec = await self._get_instrument_spec(
                    symbol,
                    block_on_remote=True,
                    force_refresh=require_authoritative_snapshot,
                )
                fetch_order_book = self.rest_client.fetch_order_book_metrics
                try:
                    rest_book = await fetch_order_book(
                        symbol,
                        contract_spec=spec,
                        priority=bool(require_authoritative_snapshot),
                    )
                except TypeError as exc:
                    if "priority" not in safe_error_text(exc):
                        raise
                    rest_book = await fetch_order_book(symbol, contract_spec=spec)
                if rest_book.get("orderbook_data_available"):
                    enriched["orderbook_bid_depth"] = rest_book.get("orderbook_bid_depth", 0)
                    enriched["orderbook_ask_depth"] = rest_book.get("orderbook_ask_depth", 0)
                    enriched["orderbook_imbalance"] = rest_book.get("orderbook_imbalance", 0)
                    enriched["bid_depth_usdt"] = enriched["orderbook_bid_depth"]
                    enriched["ask_depth_usdt"] = enriched["orderbook_ask_depth"]
                    enriched["bid_depth_native"] = 0  # REST doesn't provide native depth
                    enriched["ask_depth_native"] = 0
                    # Keep the authoritative REST order-book fact alongside
                    # the ticker so source-consistency validation sees the
                    # same successful data that was just used for liquidity.
                    if isinstance(rest_book.get("orderbook_fact"), dict):
                        enriched["orderbook_fact"] = dict(rest_book["orderbook_fact"])
                    orderbook_available = True
                    logger.debug(
                        "REST降级成功",
                        symbol=symbol,
                        bid_depth=rest_book.get("orderbook_bid_depth"),
                        ask_depth=rest_book.get("orderbook_ask_depth"),
                    )
                else:
                    logger.warning("REST降级失败：订单簿不可用", symbol=symbol)
            except Exception as e:
                logger.error("REST降级异常", symbol=symbol, error=str(e), exc_info=True)
        
        # Merge WebSocket cached mark price if available
        latest_mark_prices = getattr(self.ws_client, "latest_mark_prices", {})
        if not isinstance(latest_mark_prices, dict):
            latest_mark_prices = {}
        ws_mark_price = latest_mark_prices.get(symbol) or latest_mark_prices.get(normalized)
        if isinstance(ws_mark_price, dict):
            ws_mark_value = self._safe_float(ws_mark_price.get("mark_price"), 0.0)
            ws_mark_fact = ws_mark_price.get("mark_price_fact")
            snapshot_mark_fact = enriched.get("mark_price_fact")
            if (
                ws_mark_value > 0
                and self._native_cached_fact_is_fresh(ws_mark_fact, snapshot=enriched)
                and (
                    not isinstance(snapshot_mark_fact, dict)
                    or self._safe_float(snapshot_mark_fact.get("price"), 0.0) <= 0
                    or self._ticker_timestamp_from_raw(ws_mark_fact)
                    > self._ticker_timestamp_from_raw(snapshot_mark_fact)
                )
            ):
                enriched["mark_price"] = ws_mark_value
                enriched["mark_price_fact"] = dict(ws_mark_fact)
        
        if spec:
            enriched["contract_spec"] = spec
            enriched["uly"] = spec.get("uly")
        # A fresh websocket tick replaces the enriched REST snapshot in the
        # in-memory ticker map. Reuse a still-covered native 1m path from the
        # short-lived cache so the normal cache-only read does not manufacture
        # a false "path missing" diagnostic on every tick. The helper never
        # performs I/O; a cache miss remains fail-closed and is handled by the
        # blocking authoritative refresh path.
        cached_path = self._cached_native_consistency_bars(
            normalized,
            [enriched],
        )
        if cached_path:
            enriched["native_consistency_bars_1m"] = cached_path
        info = enriched.get("info") if isinstance(enriched.get("info"), dict) else {}
        enriched["inst_id"] = (
            enriched.get("inst_id")
            or info.get("instId")
            or spec.get("instId")
        )
        enriched["market_fact"] = build_market_fact(
            symbol,
            enriched,
            contract_spec=spec,
            received_at=enriched.get("received_at"),
            require_observed_receipt=True,
        )
        # Cache-only market scans must stay bounded, but they should still
        # start the isolated native 1m evidence request when the service is
        # running. A later scan can then attach a verified path instead of
        # repeatedly persisting an observation with no path at all. Tests and
        # direct callers remain read-only until ``start()`` marks the service
        # as active.
        if not block_on_remote and bool(getattr(self, "_started", False)):
            await self._fetch_native_consistency_bars(
                normalized,
                [enriched],
                wait_for_completion=False,
                priority=False,
            )
        return enriched

    def _native_cached_fact_is_fresh(
        self,
        fact: Any,
        *,
        snapshot: dict[str, Any],
    ) -> bool:
        """Bound cached native facts by both wall clock and ticker time."""

        if not isinstance(fact, dict):
            return False
        timestamp = self._ticker_timestamp_from_raw(fact)
        if timestamp <= 0:
            return False
        max_age_ms = TICKER_CACHE_MAX_AGE_SECONDS * 1000.0
        if abs(datetime.now(UTC).timestamp() * 1000.0 - timestamp) > max_age_ms:
            return False
        ticker_timestamp = self._ticker_timestamp_from_raw(snapshot)
        return (
            ticker_timestamp <= 0
            or abs(ticker_timestamp - timestamp) <= max_age_ms
        )

    def _cached_native_derivatives_facts(
        self,
        symbol: str,
        contract_spec: dict[str, Any],
    ) -> dict[str, dict[str, Any]]:
        """Project only fresh, identity-bound WebSocket facts for REST reuse."""

        normalized_symbol = self._normalize_symbols([symbol])[0]
        if not self._instrument_spec_is_complete(normalized_symbol, contract_spec):
            not_checked = {"status": "not_checked"}
            self._record_native_derivatives_cache_diagnostic(
                normalized_symbol,
                contract_spec_status="incomplete",
                orderbook=not_checked,
                mark_price=not_checked,
                index_price=not_checked,
            )
            return {}
        spec = normalize_okx_contract_spec(contract_spec)
        inst_id = str(spec.get("inst_id") or "").upper()
        uly = str(spec.get("uly") or "").upper()
        if (
            spec.get("contract_type") != "linear"
            or spec.get("settle_currency") != "USDT"
        ):
            not_checked = {"status": "not_checked"}
            self._record_native_derivatives_cache_diagnostic(
                normalized_symbol,
                contract_spec_status="unsupported_contract",
                orderbook=not_checked,
                mark_price=not_checked,
                index_price=not_checked,
            )
            return {}
        contract_base_size = (
            self._safe_float(spec.get("contract_value"), 0.0)
            * self._safe_float(spec.get("contract_multiplier"), 0.0)
        )
        if not inst_id or not uly or contract_base_size <= 0:
            not_checked = {"status": "not_checked"}
            self._record_native_derivatives_cache_diagnostic(
                normalized_symbol,
                contract_spec_status="incomplete",
                orderbook=not_checked,
                mark_price=not_checked,
                index_price=not_checked,
            )
            return {}

        ticker_cache = getattr(self.ws_client, "latest_tickers", {})
        ticker = (
            ticker_cache.get(normalized_symbol, {})
            if isinstance(ticker_cache, dict)
            else {}
        )
        ticker = ticker if isinstance(ticker, dict) else {}
        facts: dict[str, dict[str, Any]] = {}

        orderbooks = getattr(self.ws_client, "latest_orderbooks", {})
        book_cache = (
            orderbooks.get(normalized_symbol, {})
            if isinstance(orderbooks, dict)
            else {}
        )
        book_cache = book_cache if isinstance(book_cache, dict) else {}
        book_fact = book_cache.get("orderbook_fact")
        if not isinstance(book_fact, dict):
            book_status_code = "missing"
        elif str(book_fact.get("source_endpoint") or "") != "okx_ws_public":
            book_status_code = "source_mismatch"
        elif (
            str(book_fact.get("source_channel") or "") != "books5"
            or str(book_fact.get("inst_id") or "").upper() != inst_id
            or str(book_fact.get("inst_type") or "").upper() != "SWAP"
        ):
            book_status_code = "identity_mismatch"
        elif not self._native_cached_fact_is_fresh(book_fact, snapshot=ticker):
            book_status_code = "stale_or_ticker_misaligned"
        elif availability_timestamp(book_fact.get("received_at")) is None:
            book_status_code = "receipt_missing"
        else:
            book_status_code = "available"
        if (
            isinstance(book_fact, dict)
            and str(book_fact.get("source_endpoint") or "") == "okx_ws_public"
            and str(book_fact.get("source_channel") or "") == "books5"
            and str(book_fact.get("inst_id") or "").upper() == inst_id
            and str(book_fact.get("inst_type") or "").upper() == "SWAP"
            and self._native_cached_fact_is_fresh(book_fact, snapshot=ticker)
            and availability_timestamp(book_fact.get("received_at")) is not None
        ):
            bid_quote_contracts = self._safe_float(
                book_cache.get("bid_depth_quote_contracts"), 0.0
            )
            ask_quote_contracts = self._safe_float(
                book_cache.get("ask_depth_quote_contracts"), 0.0
            )
            bid_depth = bid_quote_contracts * contract_base_size
            ask_depth = ask_quote_contracts * contract_base_size
            bid = self._safe_float(book_fact.get("bid"), 0.0)
            ask = self._safe_float(book_fact.get("ask"), 0.0)
            if bid_depth > 0 and ask_depth > 0 and bid > 0 and ask >= bid:
                book_status_code = "available"
                normalized_book_fact = {
                    **book_fact,
                    "bid_depth_usdt": bid_depth,
                    "ask_depth_usdt": ask_depth,
                    "contract_spec_version": spec.get("spec_version"),
                }
                facts["orderbook"] = {
                    "spread_pct": (ask - bid) / ((ask + bid) / 2) * 100,
                    "orderbook_bid_depth": bid_depth,
                    "orderbook_ask_depth": ask_depth,
                    "orderbook_imbalance": (bid_depth - ask_depth)
                    / (bid_depth + ask_depth),
                    "orderbook_data_available": True,
                    "orderbook_fact": normalized_book_fact,
                    "orderbook_cached": True,
                }
            else:
                book_status_code = "invalid_depth_or_quote"

        reference_statuses: dict[str, str] = {}
        def fresh_reference(
            fact: Any,
            *,
            expected_id: str,
            expected_type: str,
            expected_channel: str,
            max_age_seconds: float,
        ) -> bool:
            if not isinstance(fact, dict):
                reference_statuses[expected_channel] = "missing"
                return False
            received = availability_timestamp(fact.get("received_at"))
            if (
                str(fact.get("source_endpoint") or "") != "okx_ws_public"
            ):
                reference_statuses[expected_channel] = "source_mismatch"
                return False
            if (
                str(fact.get("source_channel") or "") != expected_channel
                or str(fact.get("inst_id") or "").upper() != expected_id
                or str(fact.get("inst_type") or "").upper() != expected_type
            ):
                reference_statuses[expected_channel] = "identity_mismatch"
                return False
            if self._safe_float(fact.get("price"), 0.0) <= 0:
                reference_statuses[expected_channel] = "invalid_price"
                return False
            if received is None:
                reference_statuses[expected_channel] = (
                    "receipt_missing_or_ambiguous"
                )
                return False
            if received.timestamp() > datetime.now(UTC).timestamp() + 1.0:
                reference_statuses[expected_channel] = "receipt_in_future"
                return False
            if (datetime.now(UTC) - received).total_seconds() > max_age_seconds:
                reference_statuses[expected_channel] = "receipt_stale"
                return False
            source_ms = self._ticker_timestamp_from_raw(fact)
            if source_ms <= 0:
                reference_statuses[expected_channel] = "source_clock_missing"
                return False
            if source_ms > int(received.timestamp() * 1000):
                reference_statuses[expected_channel] = "source_after_receipt"
                return False
            if (
                abs(datetime.now(UTC).timestamp() * 1000 - source_ms)
                > max_age_seconds * 1000
            ):
                reference_statuses[expected_channel] = "source_stale"
                return False
            ticker_timestamp = self._ticker_timestamp_from_raw(ticker)
            if ticker_timestamp <= 0:
                reference_statuses[expected_channel] = "ticker_clock_missing"
                return False
            if abs(ticker_timestamp - source_ms) > max_age_seconds * 1000:
                reference_statuses[expected_channel] = "ticker_misaligned"
                return False
            reference_statuses[expected_channel] = "available"
            return True

        mark_cache = getattr(self.ws_client, "latest_mark_prices", {})
        mark_row = (
            mark_cache.get(normalized_symbol, {})
            if isinstance(mark_cache, dict)
            else {}
        )
        mark_row = mark_row if isinstance(mark_row, dict) else {}
        mark_fact = mark_row.get("mark_price_fact")

        index_cache = getattr(self.ws_client, "latest_index_prices", {})
        index_row = (
            index_cache.get(normalized_symbol, {})
            if isinstance(index_cache, dict)
            else {}
        )
        index_row = index_row if isinstance(index_row, dict) else {}
        index_fact = index_row.get("index_price_fact")
        mark_fresh = fresh_reference(
            mark_fact,
            expected_id=inst_id,
            expected_type="SWAP",
            expected_channel="mark-price",
            max_age_seconds=TICKER_CACHE_MAX_AGE_SECONDS,
        )
        index_fresh = fresh_reference(
            index_fact,
            expected_id=uly,
            expected_type="INDEX",
            expected_channel="index-tickers",
            max_age_seconds=65.0,
        )
        if mark_fresh and index_fresh:
            facts["reference_prices"] = {
                "mark_price": self._safe_float(mark_fact.get("price"), 0.0),
                "index_price": self._safe_float(index_fact.get("price"), 0.0),
                "mark_price_fact": dict(mark_fact),
                "index_price_fact": dict(index_fact),
                "reference_prices_data_available": True,
                "reference_prices_cached": True,
            }
        self._record_native_derivatives_cache_diagnostic(
            normalized_symbol,
            contract_spec_status="complete",
            orderbook=self._native_fact_diagnostic(
                book_fact,
                book_status_code,
            ),
            mark_price=self._native_fact_diagnostic(
                mark_fact,
                reference_statuses.get("mark-price", "not_checked"),
            ),
            index_price=self._native_fact_diagnostic(
                index_fact,
                reference_statuses.get("index-tickers", "not_checked"),
            ),
        )
        return facts

    @staticmethod
    def _native_fact_diagnostic(fact: Any, status: str) -> dict[str, Any]:
        """Keep bounded source/clock details outside frozen model features."""

        result: dict[str, Any] = {"status": str(status)[:64]}
        if not isinstance(fact, dict):
            return result
        for key in ("source_endpoint", "source_channel", "inst_id", "inst_type"):
            value = fact.get(key)
            if value is not None:
                result[key] = str(value)[:80]
        received = availability_timestamp(fact.get("received_at"))
        source_ms = DataService._ticker_timestamp_from_raw(fact)
        now = datetime.now(UTC)
        if received is not None:
            result["receipt_age_seconds"] = round(
                (now - received).total_seconds(), 3
            )
        if source_ms > 0:
            result["source_age_seconds"] = round(
                now.timestamp() - source_ms / 1000.0, 3
            )
        return result

    def _record_native_derivatives_cache_diagnostic(
        self,
        symbol: str,
        *,
        contract_spec_status: str,
        orderbook: dict[str, Any],
        mark_price: dict[str, Any],
        index_price: dict[str, Any],
    ) -> None:
        diagnostics = getattr(self, "_native_derivatives_cache_diagnostics", None)
        if not isinstance(diagnostics, deque):
            diagnostics = deque(maxlen=64)
            self._native_derivatives_cache_diagnostics = diagnostics
        diagnostics.append(
            {
                "observed_at": datetime.now(UTC).isoformat(),
                "symbol": str(symbol)[:40],
                "contract_spec_status": str(contract_spec_status)[:64],
                "orderbook": dict(orderbook),
                "mark_price": dict(mark_price),
                "index_price": dict(index_price),
            }
        )

    def _native_derivatives_cache_diagnostics_snapshot(
        self,
        *,
        limit: int = 32,
    ) -> list[dict[str, Any]]:
        diagnostics = getattr(self, "_native_derivatives_cache_diagnostics", None)
        if not isinstance(diagnostics, deque):
            return []
        bounded_limit = max(0, min(int(limit), 64))
        if not bounded_limit:
            return []
        return deepcopy(list(diagnostics)[-bounded_limit:])

    def _cached_native_consistency_bars(
        self,
        symbol: str,
        source_snapshots: list[dict[str, Any]],
    ) -> list[Any]:
        """Return cached 1m bars only when they cover the snapshot minute."""

        cache = getattr(self, "_native_consistency_bars_cache", None)
        if not isinstance(cache, dict):
            return []
        cached = cache.get(self._normalize_symbols([symbol])[0])
        if not isinstance(cached, tuple) or len(cached) != 2:
            return []
        cached_at, cached_rows = cached
        try:
            age = asyncio.get_running_loop().time() - float(cached_at)
        except (TypeError, ValueError):
            return []
        if age < 0 or age > NATIVE_CONSISTENCY_BARS_CACHE_TTL_SECONDS:
            return []
        timestamps: list[int] = []
        for snapshot in source_snapshots:
            if not isinstance(snapshot, dict):
                continue
            timestamp = self._ticker_timestamp_from_raw(snapshot)
            if timestamp > 0:
                timestamps.append(timestamp)
            for key in ("orderbook_fact",):
                nested = snapshot.get(key)
                if isinstance(nested, dict):
                    timestamp = self._ticker_timestamp_from_raw(nested)
                    if timestamp > 0:
                        timestamps.append(timestamp)
        if not timestamps:
            return []
        first_open = min(timestamps) // 60_000 * 60_000
        last_open = max(timestamps) // 60_000 * 60_000
        expected = set(range(first_open, last_open + 60_000, 60_000))
        available: set[int] = set()
        for row in cached_rows if isinstance(cached_rows, list) else []:
            if isinstance(row, (list, tuple)) and row:
                value = row[0]
            elif isinstance(row, dict):
                value = row.get("open_time_ms") or row.get("timestamp")
            else:
                continue
            try:
                available.add(int(float(value)) // 60_000 * 60_000)
            except (TypeError, ValueError):
                continue
        return list(cached_rows) if expected and expected.issubset(available) else []

    async def _get_instrument_spec(
        self,
        symbol: str,
        *,
        block_on_remote: bool,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        normalized = self._normalize_symbols([symbol])[0]
        cache = getattr(self, "_instrument_spec_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._instrument_spec_cache = cache
        tasks = getattr(self, "_instrument_spec_tasks", None)
        if not isinstance(tasks, dict):
            tasks = {}
            self._instrument_spec_tasks = tasks
        failed_cache = getattr(self, "_instrument_spec_failed_at", None)
        if not isinstance(failed_cache, dict):
            failed_cache = {}
            self._instrument_spec_failed_at = failed_cache
        cached = cache.get(normalized)
        if self._instrument_spec_is_complete(normalized, cached):
            return dict(cached)
        if isinstance(cached, dict) and cached:
            cache.pop(normalized, None)
            logger.warning(
                "discarding incomplete OKX instrument specification cache",
                symbol=normalized,
                missing_fields=self._instrument_spec_missing_fields(cached),
            )
        failed_at = failed_cache.get(normalized)
        if (
            not block_on_remote
            or not force_refresh
            and failed_at is not None
            and (datetime.now(UTC) - failed_at).total_seconds()
            < INSTRUMENT_SPEC_FAILURE_CACHE_SECONDS
        ):
            return {}
        task = tasks.get(normalized)
        if task and not task.done():
            if not block_on_remote:
                return {}
            try:
                result = await asyncio.wait_for(
                    asyncio.shield(task),
                    timeout=INSTRUMENT_SPEC_TIMEOUT_SECONDS,
                )
                return dict(result or {})
            except TimeoutError:
                # A caller deadline must not cancel the shared request.  It may
                # still complete and populate the native contract cache.
                return {}

        async def fetch() -> dict[str, Any]:
            try:
                result = await self.rest_client.fetch_instrument_spec(normalized)
            except Exception as exc:
                logger.warning(
                    "OKX native instrument identity unavailable",
                    symbol=normalized,
                    error=safe_error_text(exc),
                )
                return {}
            value = dict(result) if isinstance(result, dict) else {}
            if self._instrument_spec_is_complete(normalized, value):
                cache[normalized] = value
                return value
            if value:
                logger.warning(
                    "OKX instrument specification response incomplete",
                    symbol=normalized,
                    missing_fields=self._instrument_spec_missing_fields(value),
                )
            return {}

        task = asyncio.create_task(fetch())
        tasks[normalized] = task

        def cleanup(finished: asyncio.Task[dict[str, Any]]) -> None:
            if tasks.get(normalized) is finished:
                tasks.pop(normalized, None)
            try:
                value = finished.result()
            except (asyncio.CancelledError, Exception):
                failed_cache[normalized] = datetime.now(UTC)
                return
            if value:
                failed_cache.pop(normalized, None)
            else:
                failed_cache[normalized] = datetime.now(UTC)

        task.add_done_callback(cleanup)
        try:
            result = await asyncio.wait_for(
                asyncio.shield(task),
                timeout=INSTRUMENT_SPEC_TIMEOUT_SECONDS,
            )
            if result:
                failed_cache.pop(normalized, None)
            else:
                failed_cache[normalized] = datetime.now(UTC)
            return dict(result or {})
        except TimeoutError:
            # Keep the single-flight request alive so a slow OKX response can
            # still be reused by the next derivatives refresh.
            return {}

    def _instrument_spec_missing_fields(self, value: Any) -> list[str]:
        raw = value if isinstance(value, dict) else {}
        normalized = normalize_okx_contract_spec(raw)
        missing: list[str] = []
        if not str(raw.get("instId") or raw.get("inst_id") or "").strip():
            missing.append("instId")
        if not str(raw.get("instType") or raw.get("inst_type") or "").strip():
            missing.append("instType")
        if not str(normalized.get("uly") or "").strip():
            missing.append("uly")
        if self._safe_float(normalized.get("contract_value"), 0.0) <= 0:
            missing.append("ctVal")
        raw_multiplier = raw.get("ctMult") or raw.get("contract_multiplier")
        if self._safe_float(raw_multiplier, 0.0) <= 0:
            missing.append("ctMult")
        return missing

    def _instrument_spec_is_complete(self, symbol: str, value: Any) -> bool:
        if self._instrument_spec_missing_fields(value):
            return False
        raw = value if isinstance(value, dict) else {}
        normalized = normalize_okx_contract_spec(raw)
        canonical_symbol = self._normalize_symbols([symbol])[0]
        expected_inst_id = f"{canonical_symbol.replace('/', '-').upper()}-SWAP"
        return (
            str(normalized.get("inst_id") or "").upper() == expected_inst_id
            and str(normalized.get("inst_type") or "").upper() == "SWAP"
        )

    async def get_latest_market_fact(self, symbol: str) -> dict[str, Any]:
        """Return one executable, native-instrument-bound OKX market fact."""

        normalized = self._normalize_symbols([symbol])[0]
        now = asyncio.get_running_loop().time()
        cache = getattr(self, "_latest_market_fact_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._latest_market_fact_cache = cache
        tasks = getattr(self, "_latest_market_fact_tasks", None)
        if not isinstance(tasks, dict):
            tasks = {}
            self._latest_market_fact_tasks = tasks
        cached = cache.get(normalized)
        if cached is not None:
            cached_at, cached_fact = cached
            if now - cached_at <= LATEST_MARKET_FACT_CACHE_TTL_SECONDS:
                return dict(cached_fact)
            cache.pop(normalized, None)

        task = tasks.get(normalized)
        if task is None or task.done():
            task = asyncio.create_task(self._build_latest_market_fact(normalized))
            tasks[normalized] = task

            def cleanup(finished: asyncio.Task[dict[str, Any]]) -> None:
                if tasks.get(normalized) is finished:
                    tasks.pop(normalized, None)
                try:
                    fact = finished.result()
                except (asyncio.CancelledError, Exception):
                    return
                quality = fact.get("quality") if isinstance(fact, dict) else {}
                if isinstance(quality, dict) and quality.get("status") == "clean":
                    cache[normalized] = (
                        asyncio.get_running_loop().time(),
                        dict(fact),
                    )

            task.add_done_callback(cleanup)

        # Callers such as shadow maintenance have a tighter batch deadline.
        # Preserve the shared exchange request when one caller times out so the
        # next round can join it or consume its clean cached result.
        return dict(await asyncio.shield(task))

    async def _build_latest_market_fact(self, symbol: str) -> dict[str, Any]:
        # Shadow settlement is read-only maintenance. When the WebSocket has a
        # fresh ticker plus executable book/mark facts, build from that native
        # cache first instead of opening a second REST fan-out for the same
        # symbol. A cache-only snapshot may short-circuit only when its native
        # 1m path and source-consistency contract are already present and clean;
        # otherwise an unverified websocket snapshot would be persisted as a
        # settlement fact before executable evidence is available.
        cached_ticker = await self._get_ticker_snapshot(
            symbol,
            block_on_remote=False,
        )
        if cached_ticker:
            cached_enriched = self._attach_market_source_consistency(
                symbol,
                cached_ticker,
                {},
            )
            cached_fact = build_market_fact(
                symbol,
                cached_enriched,
                contract_spec=cached_enriched.get("contract_spec"),
                received_at=cached_enriched.get("received_at"),
                require_observed_receipt=True,
            )
            cached_consistency = cached_enriched.get("market_source_consistency")
            cached_path = cached_ticker.get("native_consistency_bars_1m")
            if (
                isinstance(cached_path, list)
                and bool(cached_path)
                and not market_source_consistency_reasons(cached_consistency)
                and isinstance(cached_fact.get("quality"), dict)
                and cached_fact["quality"].get("status") == "clean"
            ):
                return cached_fact

        ticker_result, derivatives_result = await asyncio.gather(
            self._get_ticker_snapshot(symbol, block_on_remote=True),
            self._get_derivatives_snapshot(symbol, block_on_remote=True),
            return_exceptions=True,
        )
        ticker = ticker_result if isinstance(ticker_result, dict) else {}
        derivatives = derivatives_result if isinstance(derivatives_result, dict) else {}
        merged = self._attach_market_source_consistency(symbol, ticker, derivatives)
        # _attach_market_source_consistency already performs the guarded merge.
        # Reapplying raw derivative placeholders here used to erase valid depth
        # and reference facts after a successful ticker/order-book refresh.
        merged["stale"] = bool(merged.get("stale"))
        return build_market_fact(
            symbol,
            merged,
            contract_spec=merged.get("contract_spec"),
            received_at=merged.get("received_at"),
            require_observed_receipt=True,
        )

    def _attach_market_source_consistency(
        self,
        symbol: str,
        ticker: dict[str, Any],
        derivatives: dict[str, Any],
    ) -> dict[str, Any]:
        if not ticker:
            return {}
        raw_sources = ticker.get("market_source_snapshots")
        source_snapshots = (
            [dict(item) for item in raw_sources if isinstance(item, dict)]
            if isinstance(raw_sources, list)
            else [dict(ticker)]
        )
        def merge_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
            """Merge derivative routes without replacing valid ticker facts with zeroes."""

            merged = {**snapshot, **derivatives}
            # A timed-out/stale derivatives route can return zero placeholders
            # while the ticker path has already fetched a valid REST order book.
            # Keep the valid observation so one slow route cannot quarantine the
            # whole native market fact after a successful fallback.
            for key in ("orderbook_bid_depth", "orderbook_ask_depth"):
                if (
                    self._safe_float(snapshot.get(key), 0.0) > 0
                    and self._safe_float(derivatives.get(key), 0.0) <= 0
                ):
                    merged[key] = snapshot[key]
            def usable_orderbook_fact(value: Any) -> bool:
                if not isinstance(value, dict) or not value:
                    return False
                return (
                    self._safe_float(value.get("bid"), 0.0) > 0
                    and self._safe_float(value.get("ask"), 0.0) > 0
                    and self._safe_float(value.get("bid_depth_usdt"), 0.0) > 0
                    and self._safe_float(value.get("ask_depth_usdt"), 0.0) > 0
                )

            snapshot_orderbook = snapshot.get("orderbook_fact")
            derivative_orderbook = derivatives.get("orderbook_fact")
            if usable_orderbook_fact(snapshot_orderbook) and (
                not usable_orderbook_fact(derivative_orderbook)
                or self._ticker_timestamp_from_raw(snapshot_orderbook)
                > self._ticker_timestamp_from_raw(derivative_orderbook)
            ):
                merged["orderbook_fact"] = snapshot_orderbook
                merged["orderbook_bid_depth"] = snapshot_orderbook["bid_depth_usdt"]
                merged["orderbook_ask_depth"] = snapshot_orderbook["ask_depth_usdt"]
                merged["bid_depth_usdt"] = snapshot_orderbook["bid_depth_usdt"]
                merged["ask_depth_usdt"] = snapshot_orderbook["ask_depth_usdt"]
                for key in ("orderbook_imbalance", "bid_depth_native", "ask_depth_native"):
                    if key in snapshot:
                        merged[key] = snapshot[key]

            def usable_reference_fact(value: Any) -> bool:
                return (
                    isinstance(value, dict)
                    and self._safe_float(value.get("price"), 0.0) > 0
                    and self._ticker_timestamp_from_raw(value) > 0
                )

            for key in ("mark_price_fact", "index_price_fact"):
                snapshot_fact = snapshot.get(key)
                derivative_fact = derivatives.get(key)
                if usable_reference_fact(snapshot_fact) and (
                    not usable_reference_fact(derivative_fact)
                    or self._ticker_timestamp_from_raw(snapshot_fact)
                    > self._ticker_timestamp_from_raw(derivative_fact)
                ):
                    merged[key] = snapshot_fact
                    merged[key.removesuffix("_fact")] = snapshot_fact["price"]
            for key in ("mark_price", "index_price"):
                if snapshot.get(key) and not derivatives.get(key):
                    merged[key] = snapshot[key]
            return merged

        enriched = merge_snapshot(ticker)

        facts = [
            build_market_fact(
                symbol,
                merge_snapshot(snapshot),
                contract_spec=snapshot.get("contract_spec") or ticker.get("contract_spec"),
                received_at=snapshot.get("received_at"),
                require_observed_receipt=True,
            )
            for snapshot in source_snapshots
        ]
        primary_fact = facts[0] if facts else {}
        enriched["market_source_consistency"] = build_market_source_consistency(
            primary_fact,
            facts[1:],
            orderbook_fact=enriched.get("orderbook_fact"),
            mark_price_fact=enriched.get("mark_price_fact"),
            index_price_fact=enriched.get("index_price_fact"),
            bars=ticker.get("native_consistency_bars_1m") or [],
        )
        return enriched

    async def verify_market_fact_path(
        self,
        entry_fact: dict[str, Any],
        result_fact: dict[str, Any],
    ) -> dict[str, Any]:
        symbol = str(entry_fact.get("symbol") or "")
        rows = await self._fetch_native_consistency_bars(
            symbol,
            [entry_fact, result_fact],
            wait_for_completion=True,
            include_result_candle=True,
            priority=False,
        )
        path = verify_native_market_fact_path(entry_fact, result_fact, rows)
        out_of_range = {"result_price_not_reachable_on_native_path"}
        if set(path["reasons"]) != out_of_range:
            return path

        # A cached, still-forming candle can predate the result quote even
        # though its open time covers the entire requested window.
        refresh_started_ms = int(datetime.now(UTC).timestamp() * 1000)
        fresh_rows = await self._fetch_native_consistency_bars(
            symbol,
            [entry_fact, result_fact],
            include_result_candle=True,
            refresh=True,
        )
        fresh_path = verify_native_market_fact_path(entry_fact, result_fact, fresh_rows)
        result_ms = path["result_source_timestamp_ms"]
        if (
            set(fresh_path["reasons"]) == out_of_range
            and result_ms is not None
            and refresh_started_ms // 60_000 == result_ms // 60_000
        ):
            fresh_path["pending_result_candle"] = True
        return fresh_path

    async def get_historical_shadow_market_path(
        self,
        symbol: str,
        entry_fact: dict[str, Any],
        due_at: datetime,
        horizon_minutes: int,
    ) -> dict[str, Any]:
        """Return a due-at historical path from preserved 1m facts, never today's quote."""

        normalized = self._normalize_symbols([symbol])[0]
        entry_ms = int(entry_fact.get("source_timestamp_ms") or 0)
        result_at = due_at if due_at.tzinfo is not None else due_at.replace(tzinfo=UTC)
        result_at = result_at.astimezone(UTC)
        result_open = result_at.replace(second=0, microsecond=0)
        entry_open = (
            datetime.fromtimestamp(entry_ms / 1000.0, tz=UTC).replace(second=0, microsecond=0)
            if entry_ms > 0
            else result_open - timedelta(minutes=max(int(horizon_minutes or 0), 1))
        )
        expected = max(int((result_open - entry_open).total_seconds() // 60) + 1, 1)
        if (
            entry_open > result_open
            or expected > 300
            or result_open + timedelta(minutes=1) > datetime.now(UTC)
        ):
            return {}

        async def load_cached() -> list[dict[str, Any]]:
            async with get_session_ctx() as session:
                result = await session.execute(
                    select(Kline)
                    .where(
                        Kline.symbol == normalized,
                        Kline.timeframe == "1m",
                        Kline.open_time >= entry_open,
                        Kline.open_time <= result_open,
                    )
                    .order_by(Kline.open_time.asc())
                )
                rows = list(result.scalars().all())
            return [
                {
                    "open_time": (
                        row.open_time.replace(tzinfo=UTC)
                        if row.open_time.tzinfo is None
                        else row.open_time.astimezone(UTC)
                    ),
                    "open": row.open,
                    "high": row.high,
                    "low": row.low,
                    "close": row.close,
                    "volume": row.volume,
                }
                for row in rows
            ]

        bars = await load_cached()
        fetched_bars: list[dict[str, Any]] = []
        if len(bars) != expected:
            limit = min(expected + 2, 300)
            rows: list[Any] = []
            try:
                rows = await self.rest_client.fetch_historical_ohlcv(
                    normalized,
                    limit=limit,
                    end_timestamp_ms=int(result_open.timestamp() * 1000),
                )
            except Exception as exc:
                logger.warning(
                    "historical shadow kline refresh failed",
                    symbol=normalized,
                    error=safe_error_text(exc),
                )
                rows = []
            if rows:
                # Old windows can be outside the rolling cache's retention.
                # Validate the exchange facts directly before any cache eviction.
                for row in rows:
                    try:
                        ts, open_, high, low, close, volume = row[:6]
                        values = [float(value) for value in (open_, high, low, close, volume)]
                        opened = datetime.fromtimestamp(float(ts) / 1000.0, tz=UTC)
                        if (
                            not entry_open <= opened <= result_open
                            or opened.second != 0
                            or opened.microsecond != 0
                            or not all(math.isfinite(value) for value in values)
                            or min(values[:4]) <= 0
                            or values[2] > min(values[0], values[3])
                            or values[1] < max(values[0], values[3])
                            or values[4] < 0
                        ):
                            continue
                        fetched_bars.append({
                            "open_time": opened,
                            "open": values[0],
                            "high": values[1],
                            "low": values[2],
                            "close": values[3],
                            "volume": values[4],
                        })
                    except (TypeError, ValueError, OverflowError):
                        continue
                bars.extend(fetched_bars)

        by_minute = {
            item["open_time"].replace(second=0, microsecond=0): item
            for item in bars
            if isinstance(item.get("open_time"), datetime)
        }
        window = [
            by_minute.get(entry_open + timedelta(minutes=offset))
            for offset in range(expected)
        ]
        if any(item is None for item in window):
            return {}
        complete_window = [dict(item) for item in window if item is not None]
        if fetched_bars:
            # Preserve fetched evidence without the rolling cache deleting this
            # old window before its canonical market_klines contract is built.
            async with self._kline_persist_gate():
                async with get_session_ctx() as session:
                    await MarketRepository(session).upsert_klines_bulk(
                        normalized,
                        "1m",
                        [
                            (
                                bar["open_time"],
                                {key: bar[key] for key in (
                                    "open", "high", "low", "close", "volume",
                                )},
                            )
                            for bar in complete_window
                        ],
                    )
        historical_entry = build_historical_market_fact(
            normalized,
            complete_window[0],
            role="entry",
        )
        historical_result = build_historical_market_fact(
            normalized,
            complete_window[-1],
            role="result",
        )
        contract = build_historical_market_contract(
            symbol=normalized,
            entry_fact=historical_entry,
            result_fact=historical_result,
            bars=complete_window,
            scheduled_label_at=due_at,
        )
        return {
            "result_fact": historical_result,
            "price_path": contract["price_path"],
            "market_fact_contract": contract,
            "training_market_fact_contract": compact_historical_market_contract(contract),
        }

    @staticmethod
    def _ticker_timestamp_from_raw(raw_ticker: dict[str, Any]) -> int:
        info = raw_ticker.get("info") if isinstance(raw_ticker, dict) else {}
        value = (
            raw_ticker.get("source_timestamp_ms")
            or raw_ticker.get("timestamp")
            or (info or {}).get("ts")
        )
        try:
            return int(value or 0)
        except (TypeError, ValueError):
            return 0

    def _ticker_snapshot_age_seconds(self, ticker: dict[str, Any]) -> float | None:
        timestamp = ticker.get("timestamp") if isinstance(ticker, dict) else None
        try:
            ts = float(timestamp or 0.0)
        except (TypeError, ValueError):
            return None
        if ts <= 0:
            return None
        if ts > 10_000_000_000:
            ts /= 1000.0
        return max(datetime.now(UTC).timestamp() - ts, 0.0)

    def _is_fresh_ticker_snapshot(self, ticker: dict[str, Any]) -> bool:
        price = self._safe_float(ticker.get("last_price"), 0.0)
        if price <= 0:
            return False
        age = self._ticker_snapshot_age_seconds(ticker)
        return age is not None and age <= TICKER_CACHE_MAX_AGE_SECONDS

    def _ticker_snapshot_consistency_issue(self, ticker: dict[str, Any]) -> str | None:
        if not ticker:
            return None
        last_price = self._safe_float(ticker.get("last_price"), 0.0)
        bid = self._safe_float(ticker.get("bid"), 0.0)
        ask = self._safe_float(ticker.get("ask"), 0.0)
        high_24h = self._safe_float(ticker.get("high_24h"), 0.0)
        low_24h = self._safe_float(ticker.get("low_24h"), 0.0)
        if bid > 0 and ask > 0:
            if bid > ask:
                return "crossed_bid_ask"
            # Last trade and top-of-book updates are not atomic. Ordinary quote
            # movement can leave the last trade outside the current spread.
        if last_price <= 0 or high_24h <= 0 or low_24h <= 0 or high_24h < low_24h:
            return None
        if low_24h <= last_price <= high_24h:
            return None
        return "last_price_outside_24h_range"

    @staticmethod
    def _websocket_authoritative_snapshot_is_ready(
        snapshot: dict[str, Any],
    ) -> bool:
        """Accept WS facts only when the executable contract is already sealed."""

        if str(snapshot.get("source") or "").lower() != "websocket":
            return False
        if not all(
            isinstance(snapshot.get(key), dict)
            for key in ("orderbook_fact", "mark_price_fact", "index_price_fact")
        ):
            return False
        bars = snapshot.get("native_consistency_bars_1m")
        if not isinstance(bars, list) or not bars:
            return False
        if market_source_consistency_reasons(
            snapshot.get("market_source_consistency")
        ):
            return False
        market_fact = snapshot.get("market_fact")
        quality = market_fact.get("quality") if isinstance(market_fact, dict) else None
        return isinstance(quality, dict) and quality.get("status") == "clean"

    def _start_kline_coverage_refresh(self) -> None:
        if self._kline_coverage_refresh_task and not self._kline_coverage_refresh_task.done():
            return
        self._kline_coverage_refresh_task = asyncio.create_task(self._kline_coverage_refresh_loop())

    async def _stop_kline_coverage_refresh(self) -> None:
        task = self._kline_coverage_refresh_task
        self._kline_coverage_refresh_task = None
        if task is None or task.done():
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return

    async def _kline_coverage_refresh_loop(self) -> None:
        await asyncio.sleep(max(float(KLINE_COVERAGE_INITIAL_DELAY_SECONDS), 0.0))
        while True:
            try:
                await self.refresh_kline_coverage_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("kline coverage refresh failed", error=safe_error_text(exc))
            await asyncio.sleep(max(float(KLINE_COVERAGE_REFRESH_INTERVAL_SECONDS), 5.0))

    async def refresh_kline_coverage_once(self) -> dict[str, Any]:
        symbols = self._kline_coverage_target_symbols()
        if not symbols:
            return {"refreshed_symbols": [], "timeframes": []}
        batch_size = max(int(KLINE_COVERAGE_REFRESH_BATCH_SIZE), 1)
        start = self._kline_coverage_index % len(symbols)
        batch = [symbols[(start + offset) % len(symbols)] for offset in range(batch_size)]
        self._kline_coverage_index = (start + batch_size) % len(symbols)
        tasks = [
            self._fetch_and_persist_klines(symbol, timeframe, limit)
            for symbol in batch
            for timeframe, limit in KLINE_PERSIST_TIMEFRAME_LIMITS.items()
        ]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        return {
            "refreshed_symbols": batch,
            "timeframes": list(KLINE_PERSIST_TIMEFRAME_LIMITS),
        }

    def _kline_coverage_target_symbols(self) -> list[str]:
        configured = self._normalize_symbols(self._kline_coverage_symbols or [])
        subscribed = self._normalize_symbols(
            list(getattr(self.ws_client, "_subscribe_symbols", []) or [])
        )
        fallback = self._normalize_symbols(settings.symbols)
        merged = list(dict.fromkeys([*configured, *subscribed, *fallback]))
        target_limit = max(
            int(KLINE_COVERAGE_REFRESH_SYMBOL_CAP),
            len(configured),
            len(subscribed),
            1,
        )
        return merged[:target_limit]

    async def _get_feature_indicator_snapshot(
        self,
        symbol: str,
        *,
        block_on_remote: bool = True,
        allow_cached_build: bool = True,
        allow_background_refresh: bool = True,
        prioritize_build: bool = False,
    ) -> dict[str, Any]:
        getter = self._get_indicator_snapshot
        if prioritize_build:
            try:
                return await getter(
                    symbol,
                    block_on_remote=block_on_remote,
                    allow_cached_build=allow_cached_build,
                    allow_background_refresh=allow_background_refresh,
                    prioritize_build=True,
                )
            except TypeError as exc:
                if "prioritize_build" not in safe_error_text(exc):
                    raise
        try:
            return await getter(
                symbol,
                block_on_remote=block_on_remote,
                allow_cached_build=allow_cached_build,
                allow_background_refresh=allow_background_refresh,
            )
        except TypeError as exc:
            error_text = safe_error_text(exc)
            if "allow_background_refresh" in error_text:
                try:
                    return await getter(
                        symbol,
                        block_on_remote=block_on_remote,
                        allow_cached_build=allow_cached_build,
                    )
                except TypeError as nested_exc:
                    nested_text = safe_error_text(nested_exc)
                    if "allow_cached_build" in nested_text:
                        try:
                            return await getter(symbol, block_on_remote=block_on_remote)
                        except TypeError as final_exc:
                            if "block_on_remote" not in safe_error_text(final_exc):
                                raise
                            return await getter(symbol)
                    if "block_on_remote" not in nested_text:
                        raise
                    return await getter(symbol)
            if "allow_cached_build" in error_text:
                try:
                    return await getter(symbol, block_on_remote=block_on_remote)
                except TypeError as nested_exc:
                    if "block_on_remote" not in safe_error_text(nested_exc):
                        raise
                    return await getter(symbol)
            if "block_on_remote" not in error_text:
                raise
            return await getter(symbol)

    async def _get_feature_derivatives_snapshot(
        self,
        symbol: str,
        *,
        block_on_remote: bool = True,
        allow_background_refresh: bool = True,
        require_funding: bool = False,
    ) -> dict[str, Any]:
        getter = self._get_derivatives_snapshot
        try:
            return await getter(
                symbol,
                block_on_remote=block_on_remote,
                allow_background_refresh=allow_background_refresh,
                require_funding=require_funding,
            )
        except TypeError as exc:
            error_text = safe_error_text(exc)
            if "require_funding" in error_text:
                try:
                    return await getter(
                        symbol,
                        block_on_remote=block_on_remote,
                        allow_background_refresh=allow_background_refresh,
                    )
                except TypeError as nested_exc:
                    nested_text = safe_error_text(nested_exc)
                    if "allow_background_refresh" in nested_text:
                        try:
                            return await getter(symbol, block_on_remote=block_on_remote)
                        except TypeError as final_exc:
                            if "block_on_remote" not in safe_error_text(final_exc):
                                raise
                            return await getter(symbol)
                    if "block_on_remote" not in nested_text:
                        raise
                    return await getter(symbol)
            if "allow_background_refresh" in error_text:
                return await getter(symbol, block_on_remote=block_on_remote)
            if "block_on_remote" not in error_text:
                raise
            return await getter(symbol)

    async def _get_indicator_snapshot(
        self,
        symbol: str,
        *,
        block_on_remote: bool = True,
        allow_cached_build: bool = True,
        allow_background_refresh: bool = True,
        prioritize_build: bool = False,
    ) -> dict[str, Any]:
        normalized = self._normalize_symbols([symbol])[0]
        cache = self._indicator_snapshot_cache_map()
        cached = cache.get(normalized)
        cached_data = cached.get("data") if isinstance(cached, dict) else None
        cached_delivery_observed = self._has_observed_technical_inputs(cached_data)
        if self._is_fresh_indicator_cache(cached) and cached_delivery_observed:
            if allow_background_refresh:
                self._schedule_kline_background_refresh(normalized)
            return deepcopy(cached_data)
        if isinstance(cached, dict) and not block_on_remote and not cached_delivery_observed:
            if allow_background_refresh:
                self._schedule_indicator_snapshot_refresh(normalized)
            return self._unavailable_indicator_snapshot(
                "indicator_cached_source_delivery_unobserved",
                refresh_in_background=bool(allow_background_refresh),
                background_refresh_deferred=not allow_background_refresh,
            )
        if isinstance(cached, dict) and not block_on_remote and cached_delivery_observed:
            if allow_background_refresh:
                self._schedule_indicator_snapshot_refresh(normalized)
            data = deepcopy(cached_data or {})
            if data:
                data["indicator_snapshot_stale"] = True
                data["indicator_snapshot_refresh_in_background"] = bool(
                    allow_background_refresh
                )
                return data

        tasks = self._indicator_snapshot_task_map()
        existing_task = tasks.get(normalized)
        if existing_task and not existing_task.done():
            if block_on_remote:
                result = await asyncio.shield(existing_task)
                return dict(result or {})
            return {
                "indicator_snapshot_available": False,
                "indicator_snapshot_quality": "unavailable",
                "indicator_snapshot_reason": "indicator_snapshot_build_in_progress",
                "indicator_snapshot_refresh_in_background": True,
            }

        if not block_on_remote:
            if allow_cached_build:
                async def build_cached_features() -> dict[str, Any]:
                    result = await self._indicator_features_from_cached_klines(normalized)
                    if not result and allow_background_refresh:
                        self._schedule_indicator_snapshot_refresh(normalized)
                    return result

                cached_build_task = asyncio.create_task(build_cached_features())
                local_build_timeout = NONBLOCKING_INDICATOR_CACHE_BUILD_TIMEOUT_SECONDS
                done, pending = await asyncio.wait(
                    {cached_build_task},
                    timeout=local_build_timeout,
                )
                if pending:
                    cached_build_task.add_done_callback(_consume_task_result)
                    if allow_background_refresh:
                        # The live nonblocking path must hand ownership to the
                        # remote refresh immediately; do not wait for the
                        # cached-read task to discover the same cache miss.
                        self._schedule_indicator_snapshot_refresh(normalized)
                    return self._unavailable_indicator_snapshot(
                        "indicator_cached_build_in_progress",
                        refresh_in_background=True,
                    )
                cached_features = next(iter(done)).result()
                if cached_features:
                    if self._has_observed_technical_inputs(cached_features):
                        self._store_indicator_snapshot_cache(normalized, cached_features)
                        if allow_background_refresh:
                            self._schedule_kline_background_refresh(normalized)
                        return cached_features
                    if allow_background_refresh:
                        self._schedule_indicator_snapshot_refresh(normalized)
                    return self._unavailable_indicator_snapshot(
                        "indicator_cached_source_delivery_unobserved",
                        refresh_in_background=bool(allow_background_refresh),
                        background_refresh_deferred=not allow_background_refresh,
                    )
            if allow_background_refresh:
                self._schedule_indicator_snapshot_refresh(normalized)
            return self._unavailable_indicator_snapshot(
                "indicator_snapshot_cache_miss",
                refresh_in_background=bool(allow_background_refresh),
                background_refresh_deferred=not allow_background_refresh,
            )

        if prioritize_build:
            task = asyncio.create_task(
                self._build_indicator_snapshot(normalized, priority=True)
            )
        else:
            task = asyncio.create_task(self._build_indicator_snapshot(normalized))
        tasks[normalized] = task

        def cleanup(_task: asyncio.Task, refresh_symbol: str = normalized) -> None:
            if tasks.get(refresh_symbol) is _task:
                tasks.pop(refresh_symbol, None)

        task.add_done_callback(cleanup)
        try:
            result = await asyncio.shield(task)
            return dict(result or {})
        finally:
            if task.done() and tasks.get(normalized) is task:
                tasks.pop(normalized, None)

    def _indicator_snapshot_cache_map(self) -> dict[str, dict[str, Any]]:
        cache = getattr(self, "_indicator_snapshot_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._indicator_snapshot_cache = cache
        return cache

    def _indicator_snapshot_task_map(self) -> dict[str, asyncio.Task]:
        tasks = getattr(self, "_indicator_snapshot_tasks", None)
        if not isinstance(tasks, dict):
            tasks = {}
            self._indicator_snapshot_tasks = tasks
        return tasks

    def _indicator_cached_read_task_map(self) -> dict[str, asyncio.Task]:
        tasks = getattr(self, "_indicator_cached_read_tasks", None)
        if not isinstance(tasks, dict):
            tasks = {}
            self._indicator_cached_read_tasks = tasks
        return tasks

    def _indicator_cached_read_gate(self) -> asyncio.Semaphore:
        gate = getattr(self, "_indicator_cached_read_semaphore", None)
        if not isinstance(gate, asyncio.Semaphore):
            gate = asyncio.Semaphore(INDICATOR_CACHED_READ_CONCURRENCY)
            self._indicator_cached_read_semaphore = gate
        return gate

    def _indicator_compute_gate(self) -> asyncio.Semaphore:
        gate = getattr(self, "_indicator_compute_semaphore", None)
        if not isinstance(gate, asyncio.Semaphore):
            gate = asyncio.Semaphore(INDICATOR_COMPUTE_CONCURRENCY)
            self._indicator_compute_semaphore = gate
        return gate

    def _indicator_compute_task_set(self) -> set[asyncio.Task]:
        tasks = getattr(self, "_indicator_compute_tasks", None)
        if not isinstance(tasks, set):
            tasks = set()
            self._indicator_compute_tasks = tasks
        return tasks

    async def _compute_indicator_features_off_loop(
        self,
        klines_by_timeframe: dict[str, list],
    ) -> dict[str, Any]:
        gate = self._indicator_compute_gate()
        await gate.acquire()
        task = asyncio.create_task(
            asyncio.to_thread(
                self._indicator_features_from_timeframes,
                klines_by_timeframe,
            )
        )
        tasks = self._indicator_compute_task_set()
        tasks.add(task)

        def release_when_finished(finished: asyncio.Task) -> None:
            tasks.discard(finished)
            gate.release()
            _consume_task_result(finished)

        task.add_done_callback(release_when_finished)
        return await asyncio.shield(task)

    async def _stop_indicator_cached_reads(self) -> None:
        tasks = list(self._indicator_cached_read_task_map().values())
        if tasks:
            await asyncio.gather(
                *(asyncio.shield(task) for task in tasks),
                return_exceptions=True,
            )
        self._indicator_cached_read_task_map().clear()

    async def _stop_indicator_computations(self) -> None:
        tasks = list(self._indicator_compute_task_set())
        if tasks:
            await asyncio.gather(
                *(asyncio.shield(task) for task in tasks),
                return_exceptions=True,
            )
        self._indicator_compute_task_set().clear()

    def _indicator_remote_refresh_gate(self) -> asyncio.Semaphore:
        gate = getattr(self, "_indicator_remote_refresh_semaphore", None)
        if not isinstance(gate, asyncio.Semaphore):
            gate = asyncio.Semaphore(max(1, int(INDICATOR_REMOTE_REFRESH_CONCURRENCY)))
            self._indicator_remote_refresh_semaphore = gate
        return gate

    def _indicator_snapshot_build_gate(self) -> _PriorityBuildGate:
        gate = getattr(self, "_indicator_snapshot_priority_gate", None)
        if not isinstance(gate, _PriorityBuildGate):
            gate = _PriorityBuildGate(INDICATOR_SNAPSHOT_BUILD_CONCURRENCY)
            self._indicator_snapshot_priority_gate = gate
        return gate

    def _native_market_snapshot_gate(self) -> _PriorityBuildGate:
        gate = getattr(self, "_native_market_snapshot_priority_gate", None)
        if not isinstance(gate, _PriorityBuildGate):
            gate = _PriorityBuildGate(NATIVE_MARKET_REMOTE_CONCURRENCY)
            self._native_market_snapshot_priority_gate = gate
        return gate

    @staticmethod
    def _unavailable_indicator_snapshot(
        reason: str,
        *,
        refresh_in_background: bool = False,
        background_refresh_deferred: bool = False,
    ) -> dict[str, Any]:
        return {
            "indicator_snapshot_available": False,
            "indicator_snapshot_quality": "unavailable",
            "indicator_snapshot_reason": str(reason or "indicator_snapshot_unavailable"),
            "indicator_snapshot_refresh_in_background": bool(refresh_in_background),
            "indicator_snapshot_background_refresh_deferred": bool(
                background_refresh_deferred
            ),
        }

    def _kline_fetch_task_map(self) -> dict[tuple[str, str], asyncio.Task]:
        tasks = getattr(self, "_kline_fetch_tasks", None)
        if not isinstance(tasks, dict):
            tasks = {}
            self._kline_fetch_tasks = tasks
        return tasks

    def _kline_persist_gate(self) -> asyncio.Semaphore:
        gate = getattr(self, "_kline_persist_semaphore", None)
        if isinstance(gate, asyncio.Semaphore):
            return gate
        gate = asyncio.Semaphore(KLINE_PERSIST_CONCURRENCY)
        self._kline_persist_semaphore = gate
        return gate

    def _kline_persist_task_map(self) -> dict[tuple[str, str], asyncio.Task]:
        tasks = getattr(self, "_kline_persist_tasks", None)
        if not isinstance(tasks, dict):
            tasks = {}
            self._kline_persist_tasks = tasks
        return tasks

    def _schedule_kline_persistence(
        self,
        symbol: str,
        timeframe: str,
        klines: list,
    ) -> None:
        if not klines:
            return
        normalized = self._normalize_symbols([symbol])[0]
        key = (normalized, timeframe)
        tasks = self._kline_persist_task_map()
        existing = tasks.get(key)
        if existing and not existing.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self._persist_klines(normalized, timeframe, klines))
        tasks[key] = task

        def cleanup(_task: asyncio.Task, persist_key: tuple[str, str] = key) -> None:
            if tasks.get(persist_key) is _task:
                tasks.pop(persist_key, None)

        task.add_done_callback(cleanup)

    async def _stop_kline_persistence(self) -> None:
        tasks = list(self._kline_persist_task_map().values())
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._kline_persist_task_map().clear()

    def _kline_refresh_schedule_map(self) -> dict[tuple[str, str], datetime]:
        scheduled = getattr(self, "_kline_refresh_scheduled_at", None)
        if not isinstance(scheduled, dict):
            scheduled = {}
            self._kline_refresh_scheduled_at = scheduled
        return scheduled

    def _kline_background_refresh_task_map(self) -> dict[tuple[str, str], asyncio.Task]:
        tasks = getattr(self, "_kline_background_refresh_tasks", None)
        if not isinstance(tasks, dict):
            tasks = {}
            self._kline_background_refresh_tasks = tasks
        return tasks

    def _derivatives_refresh_task_map(self) -> dict[str, asyncio.Task]:
        tasks = getattr(self, "_derivatives_refresh_tasks", None)
        if not isinstance(tasks, dict):
            tasks = {}
            self._derivatives_refresh_tasks = tasks
        return tasks

    def _derivatives_priority_refresh_task_map(self) -> dict[str, asyncio.Task]:
        tasks = getattr(self, "_derivatives_priority_refresh_tasks", None)
        if not isinstance(tasks, dict):
            tasks = {}
            self._derivatives_priority_refresh_tasks = tasks
        return tasks

    def _is_fresh_indicator_cache(self, cached: Any) -> bool:
        if not isinstance(cached, dict):
            return False
        updated_at = cached.get("updated_at")
        if not isinstance(updated_at, datetime):
            return False
        return (
            datetime.now(UTC) - updated_at
        ).total_seconds() <= INDICATOR_SNAPSHOT_CACHE_TTL_SECONDS

    @staticmethod
    def _has_observed_technical_inputs(features: Any) -> bool:
        if not isinstance(features, dict):
            return False
        evidence = features.get("technical_availability")
        if (
            not isinstance(evidence, dict)
            or evidence.get("version") != COMPONENT_AVAILABILITY_VERSION
            or evidence.get("source_delivery_observed") is not True
            or not evidence.get("input_fingerprint")
        ):
            return False
        available_at = availability_timestamp(evidence.get("available_at"))
        timeframes = [
            value for value in str(evidence.get("timeframes") or "").split(",") if value
        ]
        if available_at is None or not timeframes:
            return False
        for timeframe in timeframes:
            receipt = availability_timestamp(evidence.get(f"{timeframe}_received_at"))
            closed = availability_timestamp(evidence.get(f"{timeframe}_closed_at"))
            fingerprint = evidence.get(f"{timeframe}_input_fingerprint")
            if (
                receipt is None
                or closed is None
                or closed > receipt
                or receipt > available_at
                or not isinstance(fingerprint, str)
                or not fingerprint
            ):
                return False
        return True

    def _store_indicator_snapshot_cache(self, symbol: str, data: dict[str, Any]) -> None:
        if not data:
            return
        normalized = self._normalize_symbols([symbol])[0]
        self._indicator_snapshot_cache_map()[normalized] = {
            "updated_at": datetime.now(UTC),
            "data": deepcopy(data),
        }

    def _schedule_kline_background_refresh(self, symbol: str) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        normalized = self._normalize_symbols([symbol])[0]
        scheduled = self._kline_refresh_schedule_map()
        background_tasks = self._kline_background_refresh_task_map()
        now = datetime.now(UTC)
        for timeframe, limit in KLINE_PERSIST_TIMEFRAME_LIMITS.items():
            key = (normalized, timeframe)
            existing = background_tasks.get(key)
            if existing and not existing.done():
                continue
            last_scheduled = scheduled.get(key)
            if (
                last_scheduled
                and (now - last_scheduled).total_seconds()
                < KLINE_BACKGROUND_REFRESH_MIN_INTERVAL_SECONDS
            ):
                continue
            scheduled[key] = now
            task = loop.create_task(
                self._refresh_klines_in_background(normalized, timeframe, limit)
            )
            background_tasks[key] = task

            def cleanup(_task: asyncio.Task, refresh_key: tuple[str, str] = key) -> None:
                if background_tasks.get(refresh_key) is _task:
                    background_tasks.pop(refresh_key, None)

            task.add_done_callback(cleanup)

    def _schedule_indicator_snapshot_refresh(self, symbol: str) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        normalized = self._normalize_symbols([symbol])[0]
        tasks = self._indicator_snapshot_task_map()
        existing = tasks.get(normalized)
        if existing and not existing.done():
            return
        task = loop.create_task(self._build_indicator_snapshot(normalized))
        tasks[normalized] = task

        def cleanup(_task: asyncio.Task, refresh_symbol: str = normalized) -> None:
            if tasks.get(refresh_symbol) is _task:
                tasks.pop(refresh_symbol, None)

        task.add_done_callback(cleanup)

    async def _refresh_klines_in_background(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
    ) -> None:
        try:
            await self._fetch_and_persist_klines_uncached(symbol, timeframe, limit)
        except Exception as exc:
            logger.debug(
                "background kline refresh failed",
                symbol=symbol,
                timeframe=timeframe,
                error=safe_error_text(exc),
            )

    async def _build_indicator_snapshot(
        self,
        symbol: str,
        *,
        priority: bool = False,
    ) -> dict[str, Any]:
        gate = self._indicator_snapshot_build_gate()
        await gate.acquire(priority=priority)
        try:
            return await self._build_indicator_snapshot_uncached(
                symbol,
                priority=priority,
            )
        finally:
            gate.release()

    async def _build_indicator_snapshot_uncached(
        self,
        symbol: str,
        *,
        priority: bool = False,
    ) -> dict[str, Any]:
        try:
            cached_features = await self._indicator_features_from_cached_klines(symbol)
            cached_delivery_observed = self._has_observed_technical_inputs(cached_features)
            if cached_features and cached_delivery_observed:
                self._store_indicator_snapshot_cache(symbol, cached_features)
                self._schedule_kline_background_refresh(symbol)
                return cached_features
            if cached_features:
                logger.debug(
                    "cached indicator evidence unobserved; refreshing from exchange",
                    symbol=symbol,
                )

            gate = self._indicator_remote_refresh_gate()
            async with gate:
                kline_results = await asyncio.gather(
                    *(
                        self._fetch_indicator_klines(
                            symbol,
                            timeframe,
                            limit,
                            priority=priority,
                        )
                        for timeframe, limit in KLINE_PERSIST_TIMEFRAME_LIMITS.items()
                    ),
                    return_exceptions=True,
                )
            klines_by_timeframe = {
                timeframe: rows
                for item in kline_results
                if isinstance(item, tuple)
                for timeframe, rows in (item,)
                if rows
            }
            features = await self._compute_indicator_features_off_loop(
                klines_by_timeframe
            )
            if not features:
                return {}
            if not self._has_observed_technical_inputs(features):
                return self._unavailable_indicator_snapshot(
                    "indicator_source_delivery_unobserved"
                )
            self._store_indicator_snapshot_cache(symbol, features)
            return features
        except Exception as e:
            logger.debug("failed to compute indicators", symbol=symbol, error=safe_error_text(e))
            return {}

    async def _get_feature_ticker_snapshot(
        self,
        symbol: str,
        *,
        block_on_remote: bool = True,
        require_authoritative_snapshot: bool = False,
    ) -> dict[str, Any]:
        getter = self._get_ticker_snapshot
        try:
            if require_authoritative_snapshot:
                return await getter(
                    symbol,
                    block_on_remote=block_on_remote,
                    require_authoritative_snapshot=True,
                )
            return await getter(symbol, block_on_remote=block_on_remote)
        except TypeError as exc:
            error_text = safe_error_text(exc)
            if "require_authoritative_snapshot" in error_text:
                try:
                    return await getter(symbol, block_on_remote=block_on_remote)
                except TypeError as nested_exc:
                    if "block_on_remote" not in safe_error_text(nested_exc):
                        raise
                    return await getter(symbol)
            if "block_on_remote" not in error_text:
                raise
            return await getter(symbol)

    async def _indicator_features_from_cached_klines(self, symbol: str) -> dict[str, Any]:
        normalized = self._normalize_symbols([symbol])[0]
        tasks = self._indicator_cached_read_task_map()
        existing = tasks.get(normalized)
        if existing is not None:
            result = await asyncio.shield(existing)
            return dict(result or {})

        if bool(getattr(self, "_stopping", False)):
            return {}

        for completed_symbol, completed_task in list(tasks.items()):
            if completed_task.done() and tasks.get(completed_symbol) is completed_task:
                tasks.pop(completed_symbol, None)
        if len(tasks) >= INDICATOR_CACHED_READ_TASK_LIMIT:
            logger.debug(
                "cached indicator read task limit reached",
                symbol=normalized,
                task_limit=INDICATOR_CACHED_READ_TASK_LIMIT,
            )
            return {}

        task = asyncio.create_task(
            self._build_indicator_features_from_cached_klines(normalized)
        )
        tasks[normalized] = task

        def cleanup(_task: asyncio.Task, read_symbol: str = normalized) -> None:
            if tasks.get(read_symbol) is _task:
                tasks.pop(read_symbol, None)
            if not _task.cancelled():
                _task.exception()

        task.add_done_callback(cleanup)
        result = await asyncio.shield(task)
        return dict(result or {})

    async def _build_indicator_features_from_cached_klines(
        self,
        symbol: str,
    ) -> dict[str, Any]:
        async with self._indicator_cached_read_gate():
            cached_klines_by_timeframe = (
                await self._load_recent_cached_klines_for_timeframes(
                    symbol,
                    KLINE_PERSIST_TIMEFRAME_LIMITS,
                )
            )
        features = await self._compute_indicator_features_off_loop(
            cached_klines_by_timeframe
        )
        if features:
            self._store_indicator_snapshot_cache(symbol, features)
        return features

    def _indicator_features_from_timeframes(
        self,
        klines_by_timeframe: dict[str, list],
    ) -> dict[str, Any]:
        if not klines_by_timeframe:
            return {}

        trend_timeframe, trend_features, trend_df = self._select_indicator_features(
            klines_by_timeframe,
            TREND_FEATURE_TIMEFRAME_PRIORITY,
        )
        short_timeframe, short_features, short_df = self._select_indicator_features(
            klines_by_timeframe,
            SHORT_RETURN_FEATURE_TIMEFRAME_PRIORITY,
        )
        if not trend_features and not short_features:
            return {}

        features: dict[str, Any] = dict(trend_features or short_features)
        if short_features:
            for key in SHORT_RETURN_FEATURE_KEYS:
                if key in short_features:
                    features[key] = short_features[key]
            for key in ("close", "volume"):
                if key in short_features:
                    features[key] = short_features[key]
            if "volume_ratio" in short_features:
                features["entry_activity_volume_ratio"] = short_features["volume_ratio"]
                features["entry_activity_volume_timeframe"] = short_timeframe
            features["short_returns_timeframe"] = short_timeframe
        if trend_features:
            features["technical_indicator_timeframe"] = trend_timeframe
            features["volume_ratio_timeframe"] = trend_timeframe
        elif short_features:
            features["volume_ratio_timeframe"] = short_timeframe
        features["indicator_snapshot_available"] = True
        features["indicator_snapshot_quality"] = "full"
        features["indicator_snapshot_reason"] = "recent_complete_klines"
        sequence_df = short_df if not short_df.empty else trend_df
        sequence_timeframe = short_timeframe or trend_timeframe
        features.update(self._kline_sequence_snapshot(sequence_df, sequence_timeframe))
        anomaly_df = trend_df if not trend_df.empty else short_df
        features.update(self._kline_anomaly_snapshot(anomaly_df))
        used_timeframes = {
            timeframe: frame
            for timeframe, frame in (
                (trend_timeframe, trend_df),
                (short_timeframe, short_df),
            )
            if timeframe and not frame.empty
        }
        features["technical_availability"] = self._technical_input_availability(
            klines_by_timeframe,
            used_timeframes,
        )
        return features

    @staticmethod
    def _technical_input_availability(
        klines_by_timeframe: dict[str, list],
        used_timeframes: dict[str, pd.DataFrame],
    ) -> dict[str, Any]:
        available_at = datetime.now(UTC)
        evidence: dict[str, Any] = {
            "version": COMPONENT_AVAILABILITY_VERSION,
            "available_at": available_at.isoformat(),
            "timeframes": ",".join(sorted(used_timeframes)),
            "source_delivery_observed": bool(used_timeframes),
        }
        input_fingerprints = {}
        for timeframe, frame in sorted(used_timeframes.items()):
            rows = klines_by_timeframe.get(timeframe)
            receipt = availability_timestamp(getattr(rows, "received_at", None))
            seconds = TIMEFRAME_SECONDS.get(timeframe)
            closed_at = (
                (frame["timestamp"].iloc[-1] + pd.Timedelta(seconds=seconds)).to_pydatetime()
                if seconds
                else None
            )
            input_rows = [
                [int(row[0].timestamp() * 1000), *[float(value) for value in row[1:]]]
                for row in frame[
                    ["timestamp", "open", "high", "low", "close", "volume"]
                ].itertuples(index=False, name=None)
            ]
            try:
                fingerprint = availability_fingerprint(input_rows)
            except (TypeError, ValueError):
                fingerprint = ""
            input_fingerprints[timeframe] = fingerprint
            evidence[f"{timeframe}_received_at"] = receipt.isoformat() if receipt else None
            evidence[f"{timeframe}_closed_at"] = closed_at.isoformat() if closed_at else None
            evidence[f"{timeframe}_input_fingerprint"] = fingerprint
            evidence[f"{timeframe}_row_count"] = len(input_rows)
            if (
                not isinstance(rows, ObservedKlines)
                or receipt is None
                or closed_at is None
                or closed_at > receipt
                or receipt > available_at
                or not fingerprint
            ):
                evidence["source_delivery_observed"] = False
        evidence["input_fingerprint"] = (
            availability_fingerprint(input_fingerprints)
            if input_fingerprints and all(input_fingerprints.values())
            else ""
        )
        return evidence

    def _kline_sequence_snapshot(self, df: pd.DataFrame, timeframe: str) -> dict[str, Any]:
        if df.empty:
            return {}
        close_sequence = self._numeric_sequence_from_series(
            df.get("close"),
            limit=KLINE_FEATURE_SEQUENCE_LIMIT,
        )
        if not close_sequence:
            return {}
        volume_sequence = self._numeric_sequence_from_series(
            df.get("volume"),
            limit=KLINE_FEATURE_SEQUENCE_LIMIT,
        )
        return {
            "close_sequence": close_sequence,
            "volume_sequence": volume_sequence,
            "sequence_timeframe": timeframe,
            "sequence_length": len(close_sequence),
        }

    @staticmethod
    def _numeric_sequence_from_series(value: Any, *, limit: int) -> list[float]:
        if value is None:
            return []
        try:
            raw_values = list(value.tail(limit))
        except AttributeError:
            try:
                raw_values = list(value)[-limit:]
            except TypeError:
                return []
        out: list[float] = []
        for item in raw_values:
            try:
                number = float(item)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                out.append(number)
        return out

    def _select_indicator_features(
        self,
        klines_by_timeframe: dict[str, list],
        priority: tuple[str, ...],
    ) -> tuple[str, dict[str, Any], pd.DataFrame]:
        for timeframe in priority:
            klines = klines_by_timeframe.get(timeframe) or []
            features, df = self._features_from_klines(klines, timeframe)
            if features:
                return timeframe, features, df
        return "", {}, pd.DataFrame()

    def _features_from_klines(
        self,
        klines: list,
        timeframe: str = "",
    ) -> tuple[dict[str, Any], pd.DataFrame]:
        if len(klines) < MIN_INDICATOR_ROWS:
            return {}, pd.DataFrame()
        df = pd.DataFrame(
            klines,
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df = df.dropna(subset=["timestamp", "close"]).drop_duplicates("timestamp")
        df = df.sort_values("timestamp").tail(max(len(klines), MIN_INDICATOR_ROWS))
        df = self._drop_incomplete_latest_kline(
            df,
            timeframe,
            observed_at=availability_timestamp(getattr(klines, "received_at", None)),
        )
        if len(df) < MIN_INDICATOR_ROWS:
            return {}, df
        computed = compute_all_indicators(df)
        return extract_latest_features(computed), computed

    @staticmethod
    def _drop_incomplete_latest_kline(
        df: pd.DataFrame,
        timeframe: str,
        *,
        observed_at: datetime | None = None,
    ) -> pd.DataFrame:
        seconds = TIMEFRAME_SECONDS.get(str(timeframe or ""))
        if not seconds or df.empty:
            return df
        cutoff = pd.Timestamp(observed_at or datetime.now(UTC))
        return df[df["timestamp"] + pd.Timedelta(seconds=seconds) <= cutoff].copy()

    async def _fetch_and_persist_klines(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
    ) -> tuple[str, list]:
        """Fetch one timeframe and persist it for local model training."""
        normalized = self._normalize_symbols([symbol])[0]
        key = (normalized, timeframe)
        tasks = self._kline_fetch_task_map()
        existing_task = tasks.get(key)
        if existing_task and not existing_task.done():
            rows = await existing_task
            return timeframe, rows if isinstance(rows, list) else []

        task = asyncio.create_task(
            self._fetch_and_persist_klines_uncached(normalized, timeframe, limit)
        )
        tasks[key] = task
        try:
            rows = await task
            return timeframe, rows if isinstance(rows, list) else []
        finally:
            if tasks.get(key) is task:
                tasks.pop(key, None)

    async def _fetch_and_persist_klines_uncached(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
    ) -> list:
        return await self._fetch_remote_klines_with_cache(
            symbol,
            timeframe,
            limit,
            persist_before_return=True,
        )

    async def _fetch_indicator_klines(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
        *,
        priority: bool = False,
    ) -> tuple[str, list]:
        rows = await self._fetch_remote_klines_with_cache(
            symbol,
            timeframe,
            limit,
            persist_before_return=False,
            priority=priority,
        )
        return timeframe, rows

    async def _fetch_remote_klines_with_cache(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
        *,
        persist_before_return: bool,
        priority: bool = False,
    ) -> list:
        try:
            timeout = max(float(KLINE_REMOTE_FETCH_TIMEOUT_SECONDS), 0.5)
            fetcher = self.rest_client.fetch_ohlcv
            try:
                request = fetcher(
                    symbol,
                    timeframe=timeframe,
                    limit=limit,
                    priority=priority,
                )
            except TypeError as exc:
                if "priority" not in safe_error_text(exc):
                    raise
                request = fetcher(
                    symbol,
                    timeframe=timeframe,
                    limit=limit,
                )
            klines = await asyncio.wait_for(
                request,
                timeout=timeout,
            )
            if klines:
                self._remember_observed_klines(symbol, timeframe, klines)
                if persist_before_return:
                    await self._persist_klines(symbol, timeframe, klines)
                else:
                    self._schedule_kline_persistence(symbol, timeframe, klines)
                return klines
            cached = await self._load_recent_cached_klines(symbol, timeframe, limit)
            return cached
        except Exception as exc:
            logger.debug(
                "failed to fetch kline timeframe",
                symbol=symbol,
                timeframe=timeframe,
                error=safe_error_text(exc),
            )
            cached = await self._load_recent_cached_klines(symbol, timeframe, limit)
            return cached

    async def _load_recent_cached_klines(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
    ) -> list[list[float]]:
        grouped = await self._load_recent_cached_klines_for_timeframes(
            symbol,
            {timeframe: limit},
        )
        rows = grouped.get(timeframe) or []
        return (
            ObservedKlines(deepcopy(list(rows)), received_at=rows.received_at)
            if isinstance(rows, ObservedKlines)
            else list(rows)
        )

    def _remember_observed_klines(self, symbol: str, timeframe: str, rows: list) -> None:
        if not isinstance(rows, ObservedKlines):
            return
        if availability_timestamp(rows.received_at) is None:
            return
        cache = getattr(self, "_observed_klines_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._observed_klines_cache = cache
        key = (self._normalize_symbols([symbol])[0], timeframe)
        cache.pop(key, None)
        cache[key] = ObservedKlines(
            deepcopy(list(rows)[-OBSERVED_KLINE_CACHE_MAX_ROWS:]),
            received_at=deepcopy(rows.received_at),
        )
        while len(cache) > OBSERVED_KLINE_CACHE_MAX_KEYS:
            cache.pop(next(iter(cache)))

    def _recent_observed_klines(
        self,
        symbol: str,
        timeframe_limits: dict[str, int],
    ) -> dict[str, list]:
        cache = getattr(self, "_observed_klines_cache", None)
        if not isinstance(cache, dict):
            return {}
        now = datetime.now(UTC)
        grouped = {}
        for timeframe, limit in timeframe_limits.items():
            key = (symbol, timeframe)
            rows = cache.get(key)
            if not isinstance(rows, ObservedKlines) or not rows:
                continue
            receipt = availability_timestamp(rows.received_at)
            latest_open = availability_timestamp(rows[-1][0])
            max_age_seconds = max(
                TIMEFRAME_SECONDS.get(timeframe, 60) * KLINE_CACHE_MAX_AGE_MULTIPLIER,
                KLINE_CACHE_MIN_MAX_AGE_SECONDS,
            )
            if (
                receipt is None
                or latest_open is None
                or receipt > now
                or (now - receipt).total_seconds() > max_age_seconds
                or (now - latest_open).total_seconds() > max_age_seconds
            ):
                cache.pop(key, None)
                continue
            grouped[timeframe] = ObservedKlines(
                deepcopy(list(rows)[-max(int(limit), 1):]),
                received_at=deepcopy(rows.received_at),
            )
        return grouped

    async def _load_recent_cached_klines_for_timeframes(
        self,
        symbol: str,
        timeframe_limits: dict[str, int],
    ) -> dict[str, list[list[float]]]:
        normalized = self._normalize_symbols([symbol])[0]
        grouped = self._recent_observed_klines(normalized, timeframe_limits)
        missing_limits = {
            timeframe: limit
            for timeframe, limit in timeframe_limits.items()
            if timeframe not in grouped
        }
        if not missing_limits:
            return grouped
        try:
            async with get_session_ctx() as session:
                repo = MarketRepository(session)
                grouped_rows = await repo.get_klines_for_timeframes(
                    normalized,
                    missing_limits,
                )
            now = datetime.now(UTC)
            for timeframe, rows in grouped_rows.items():
                if not rows:
                    continue
                latest = rows[-1].open_time
                if latest.tzinfo is None:
                    latest = latest.replace(tzinfo=UTC)
                max_age_seconds = max(
                    TIMEFRAME_SECONDS.get(timeframe, 60) * KLINE_CACHE_MAX_AGE_MULTIPLIER,
                    KLINE_CACHE_MIN_MAX_AGE_SECONDS,
                )
                if (now - latest).total_seconds() > max_age_seconds:
                    continue
                grouped[timeframe] = [
                    [
                        row.open_time.timestamp() * 1000.0,
                        row.open,
                        row.high,
                        row.low,
                        row.close,
                        row.volume,
                    ]
                    for row in rows
                ]
            return grouped
        except Exception as exc:
            logger.debug(
                "load cached kline timeframes failed",
                symbol=symbol,
                timeframes=list(timeframe_limits),
                error=safe_error_text(exc),
            )
            return grouped

    def _kline_anomaly_snapshot(self, df: pd.DataFrame) -> dict[str, float]:
        """Detect repeat extreme wicks that can make stop losses fill far away."""
        try:
            if df.empty:
                return {}
            now = pd.Timestamp.now(tz="UTC")
            lookback_start = now - pd.Timedelta(hours=ABNORMAL_WICK_LOOKBACK_HOURS)
            recent = df[df["timestamp"] >= lookback_start].copy()
            if recent.empty:
                recent = df.tail(int(ABNORMAL_WICK_LOOKBACK_HOURS)).copy()
            max_body_top = recent[["open", "close"]].max(axis=1).astype(float).clip(lower=1e-12)
            min_body_bottom = recent[["open", "close"]].min(axis=1).astype(float).clip(lower=1e-12)
            high = recent["high"].astype(float)
            low = recent["low"].astype(float).clip(lower=1e-12)
            upper_ratio = high / max_body_top
            lower_ratio = min_body_bottom / low
            max_ratio = pd.concat([upper_ratio, lower_ratio], axis=1).max(axis=1)
            abnormal = recent[max_ratio >= ABNORMAL_WICK_MIN_RATIO]
            if abnormal.empty:
                return {
                    "abnormal_wick_count_72h": 0,
                    "abnormal_wick_max_pct": 0.0,
                    "abnormal_wick_recent_hours": 9999.0,
                }
            abnormal_ratios = max_ratio.loc[abnormal.index]
            latest_ts = abnormal["timestamp"].max()
            recent_hours = (
                (now - latest_ts).total_seconds() / 3600.0 if latest_ts is not None else 9999.0
            )
            if not math.isfinite(recent_hours):
                recent_hours = 9999.0
            return {
                "abnormal_wick_count_72h": int(len(abnormal)),
                "abnormal_wick_max_pct": round(
                    max(float(abnormal_ratios.max() - 1.0), 0.0) * 100.0, 6
                ),
                "abnormal_wick_recent_hours": round(max(recent_hours, 0.0), 4),
            }
        except Exception as exc:
            logger.debug(
                "failed to compute kline anomaly snapshot",
                error=safe_error_text(exc),
            )
            return {}

    async def _persist_klines(self, symbol: str, timeframe: str, klines: list) -> None:
        # Kline persistence is cache maintenance.  It must never fan out enough
        # long transactions to consume the trading and reconciliation connection pool.
        async with self._kline_persist_gate():
            try:
                async with get_session_ctx() as session:
                    repo = MarketRepository(session)
                    normalized = self._normalize_symbols([symbol])[0]
                    rows_to_persist: list[tuple[datetime, dict[str, float]]] = []
                    for row in klines[-300:]:
                        try:
                            ts, open_, high, low, close, volume = row[:6]
                            open_time = datetime.fromtimestamp(float(ts) / 1000.0, tz=UTC)
                            rows_to_persist.append(
                                (
                                    open_time,
                                    {
                                    "open": self._safe_float(open_),
                                    "high": self._safe_float(high),
                                    "low": self._safe_float(low),
                                    "close": self._safe_float(close),
                                    "volume": self._safe_float(volume),
                                    },
                                )
                            )
                        except Exception as exc:
                            logger.debug(
                                "skip invalid kline row",
                                symbol=normalized,
                                timeframe=timeframe,
                                error=safe_error_text(exc),
                            )
                            continue
                    await repo.upsert_klines_bulk(normalized, timeframe, rows_to_persist)
                    await repo.clean_old_klines(normalized, timeframe, keep=2000)
            except Exception as exc:
                logger.debug("persist klines failed", symbol=symbol, error=safe_error_text(exc))

    async def _get_derivatives_snapshot(
        self,
        symbol: str,
        *,
        block_on_remote: bool = True,
        allow_background_refresh: bool = True,
        require_funding: bool = False,
    ) -> dict[str, Any]:
        now = datetime.now(UTC)
        normalized = self._normalize_symbols([symbol])[0]
        cache = getattr(self, "_derivatives_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._derivatives_cache = cache
        cached = cache.get(normalized)
        failed_cache = getattr(self, "_derivatives_failed_at", None)
        if not isinstance(failed_cache, dict):
            failed_cache = {}
            self._derivatives_failed_at = failed_cache
        failed_at = failed_cache.get(normalized)
        cached_data = dict((cached or {}).get("data") or {})
        if (
            block_on_remote
            and failed_at is not None
            and (now - failed_at).total_seconds() < DERIVATIVES_FAILURE_CACHE_SECONDS
            and not (require_funding and not self._derivatives_funding_ready(cached_data))
        ):
            data = dict((cached or {}).get("data") or {})
            if data:
                data["derivatives_snapshot_stale"] = True
                data["derivatives_refresh_suppressed"] = True
            return data
        cached_has_required_facts = self._derivatives_cache_has_required_facts(
            cached_data
        )
        cached_funding_ready = self._derivatives_funding_ready(cached_data)
        if require_funding and cached_funding_ready:
            # Broad scans refresh executable facts and preserve funding. Their
            # cache write must not extend the lifetime of that older receipt.
            funding_received_at = availability_timestamp(
                cached_data.get("funding_rate_received_at")
            )
            funding_age_seconds = (
                (now - funding_received_at).total_seconds()
                if funding_received_at is not None
                else None
            )
            cached_funding_ready = bool(
                funding_age_seconds is not None
                and 0.0 <= funding_age_seconds < self._derivatives_update_interval
            )
        if cached:
            updated_at = cached.get("updated_at")
            cache_age_seconds = (
                (now - updated_at).total_seconds()
                if isinstance(updated_at, datetime)
                else None
            )
            if (
                isinstance(updated_at, datetime)
                and cache_age_seconds is not None
                and cache_age_seconds < self._derivatives_update_interval
                and cached_has_required_facts
                and (not require_funding or cached_funding_ready)
            ):
                return cached_data
            if (
                not block_on_remote
                and not cached_has_required_facts
                and cache_age_seconds is not None
                and -1.0 <= cache_age_seconds < DERIVATIVES_FAILURE_CACHE_SECONDS
            ):
                data = cached_data
                if data:
                    data["derivatives_snapshot_stale"] = True
                    data["derivatives_required_data_available"] = False
                    data["derivatives_refresh_suppressed"] = True
                    data["derivatives_refresh_retry_after_seconds"] = round(
                        max(DERIVATIVES_FAILURE_CACHE_SECONDS - cache_age_seconds, 0.0),
                        3,
                    )
                return data
            if (
                isinstance(updated_at, datetime)
                and cache_age_seconds is not None
                and cache_age_seconds <= DERIVATIVES_STALE_MAX_AGE_SECONDS
                and not block_on_remote
            ):
                if allow_background_refresh:
                    self._schedule_derivatives_background_refresh(
                        normalized, require_funding=require_funding,
                    )
                data = cached_data
                if data:
                    data["derivatives_snapshot_stale"] = True
                    data["derivatives_refresh_in_background"] = True
                return data
            if not block_on_remote:
                if allow_background_refresh:
                    self._schedule_derivatives_background_refresh(
                        normalized, require_funding=require_funding,
                    )
                data = cached_data
                if data:
                    data["derivatives_snapshot_stale"] = True
                    data["derivatives_refresh_in_background"] = True
                    if not cached_has_required_facts:
                        data["derivatives_required_data_available"] = False
                    return data

        tasks = self._derivatives_refresh_task_map()
        priority_tasks = self._derivatives_priority_refresh_task_map()
        existing_task = priority_tasks.get(normalized)
        task_map = priority_tasks
        if existing_task is None or existing_task.done():
            existing_task = tasks.get(normalized)
            task_map = tasks
        if existing_task and not existing_task.done():
            if block_on_remote and task_map is priority_tasks:
                try:
                    result = await asyncio.wait_for(
                        asyncio.shield(existing_task),
                        timeout=DERIVATIVES_REFRESH_TIMEOUT_SECONDS,
                    )
                    result = dict(result or {})
                    if not require_funding or self._derivatives_funding_ready(result):
                        return result
                    # A background refresh may have completed the executable
                    # routes while its optional funding request is still
                    # warming the route cache.  Let this required caller run
                    # one explicit funding-aware refresh instead of accepting
                    # that partial result as an analysis snapshot.
                    if task_map.get(normalized) is existing_task:
                        task_map.pop(normalized, None)
                except TimeoutError:
                    if cached_data:
                        cached_data["derivatives_snapshot_stale"] = True
                        if not cached_has_required_facts:
                            cached_data["derivatives_required_data_available"] = False
                    cached_data["derivatives_refresh_in_background"] = True
                    cached_data["derivatives_refresh_timeout"] = True
                    return cached_data
            elif not block_on_remote:
                return {"derivatives_refresh_in_background": True}
        if not block_on_remote:
            if allow_background_refresh:
                self._schedule_derivatives_background_refresh(
                    normalized, require_funding=require_funding,
                )
                return {"derivatives_refresh_in_background": True}
            return {}
        # Market scans only need executable facts. Funding is fetched for a
        # final candidate only when that caller explicitly requires it;
        # open interest remains optional and off the entry-critical path.
        required_only = True

        async def refresh() -> dict[str, Any]:
            refresh_fn = self._refresh_derivatives_snapshot
            refresh_kwargs: dict[str, Any] = {
                "required_only": required_only,
                "require_funding": require_funding,
                "priority": True,
            }
            for _attempt in range(3):
                try:
                    return await refresh_fn(normalized, **refresh_kwargs)
                except TypeError as exc:
                    error_text = safe_error_text(exc)
                    unsupported = next(
                        (
                            key
                            for key in ("require_funding", "priority", "required_only")
                            if key in error_text
                        ),
                        None,
                    )
                    if unsupported is None:
                        raise
                    refresh_kwargs.pop(unsupported)
            return await refresh_fn(normalized)

        task = asyncio.create_task(refresh())
        tasks = priority_tasks
        tasks[normalized] = task

        def cleanup(finished: asyncio.Task[dict[str, Any]]) -> None:
            if tasks.get(normalized) is finished:
                tasks.pop(normalized, None)
            _consume_task_result(finished)

        task.add_done_callback(cleanup)
        try:
            result = await asyncio.wait_for(
                asyncio.shield(task),
                timeout=DERIVATIVES_REFRESH_TIMEOUT_SECONDS,
            )
            return dict(result or {})
        except TimeoutError:
            if cached_data:
                cached_data["derivatives_snapshot_stale"] = True
                if not cached_has_required_facts:
                    cached_data["derivatives_required_data_available"] = False
            cached_data["derivatives_refresh_in_background"] = True
            cached_data["derivatives_refresh_timeout"] = True
            return cached_data
        except Exception:
            failed_cache[normalized] = datetime.now(UTC)
            return {}

    @staticmethod
    def _derivatives_funding_ready(data: dict[str, Any]) -> bool:
        """Return whether a snapshot has all fields required for projection."""

        if not isinstance(data, dict) or data.get("funding_data_available") is not True:
            return False
        if data.get("funding_rate") is None:
            return False
        try:
            if float(data.get("funding_interval_minutes") or 0.0) <= 0.0:
                return False
        except (TypeError, ValueError):
            return False
        # Legacy snapshots only carry next_funding_time. A recent receipt
        # cannot make the quoted rate valid past its first settlement.
        next_funding = data.get("next_funding_time")
        settlement = availability_timestamp(data.get("funding_time") or next_funding)
        return bool(
            next_funding
            and settlement is not None
            and settlement > datetime.now(UTC)
            and data.get("funding_rate_observed_at")
        )

    def _derivatives_cache_has_required_facts(self, data: dict[str, Any]) -> bool:
        """Return whether a derivatives snapshot can be reused for execution.

        Funding and open interest are optional enrichments. The reusable cache,
        however, must contain an executable order book and a current mark-price
        fact; a timestamp-only or partial snapshot must not masquerade as fresh.
        """

        if not isinstance(data, dict) or not data:
            return False
        if data.get("derivatives_required_data_available") is not True:
            return False
        if not bool(data.get("orderbook_data_available")):
            return False
        if self._safe_float(data.get("orderbook_bid_depth"), 0.0) <= 0:
            return False
        if self._safe_float(data.get("orderbook_ask_depth"), 0.0) <= 0:
            return False
        if data.get("reference_prices_data_available") is not True:
            return False

        def observed_fact_is_complete(fact: Any, *, expected_kind: str) -> bool:
            if not isinstance(fact, dict):
                return False
            if self._safe_float(fact.get("price"), 0.0) <= 0 and expected_kind != "orderbook":
                return False
            if expected_kind == "orderbook" and (
                self._safe_float(fact.get("bid"), 0.0) <= 0
                or self._safe_float(fact.get("ask"), 0.0) <= 0
            ):
                return False
            try:
                source_ms = int(fact.get("source_timestamp_ms") or 0)
            except (TypeError, ValueError):
                return False
            if source_ms <= 0:
                return False
            received = availability_timestamp(fact.get("received_at"))
            source = availability_timestamp(source_ms)
            return received is not None and source is not None and source <= received

        if not observed_fact_is_complete(data.get("orderbook_fact"), expected_kind="orderbook"):
            return False
        for fact_key in ("mark_price_fact", "index_price_fact"):
            if not observed_fact_is_complete(data.get(fact_key), expected_kind="reference"):
                return False
        return True

    def _schedule_derivatives_background_refresh(
        self, symbol: str, *, require_funding: bool = False,
    ) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        normalized = self._normalize_symbols([symbol])[0]
        tasks = self._derivatives_refresh_task_map()
        priority_tasks = self._derivatives_priority_refresh_task_map()
        priority_task = priority_tasks.get(normalized)
        if priority_task and not priority_task.done():
            return
        existing_task = tasks.get(normalized)
        if existing_task and not existing_task.done():
            return
        task = loop.create_task(
            self._refresh_derivatives_snapshot_in_background(
                normalized, require_funding=require_funding,
            )
        )
        tasks[normalized] = task

        def cleanup(_task: asyncio.Task) -> None:
            if tasks.get(normalized) is _task:
                tasks.pop(normalized, None)

        task.add_done_callback(cleanup)

    def _derivatives_background_refresh_gate(self) -> asyncio.Semaphore:
        gate = getattr(self, "_derivatives_background_refresh_semaphore", None)
        if not isinstance(gate, asyncio.Semaphore):
            gate = asyncio.Semaphore(DERIVATIVES_BACKGROUND_REFRESH_CONCURRENCY)
            self._derivatives_background_refresh_semaphore = gate
        return gate

    async def _refresh_derivatives_snapshot_in_background(
        self,
        symbol: str,
        *,
        require_funding: bool = False,
    ) -> dict[str, Any]:
        async with self._derivatives_background_refresh_gate():
            refresh_fn = self._refresh_derivatives_snapshot
            # Position reviews also need a current funding receipt, without
            # blocking exits or expanding optional requests to broad scans.
            refresh_kwargs = {"required_only": True, "require_funding": require_funding}
            for _attempt in range(2):
                try:
                    return await refresh_fn(symbol, **refresh_kwargs)
                except TypeError as exc:
                    error_text = safe_error_text(exc)
                    unsupported = next(
                        (key for key in ("require_funding", "required_only") if key in error_text),
                        None,
                    )
                    if unsupported is None:
                        raise
                    refresh_kwargs.pop(unsupported)
            return await refresh_fn(symbol)

    async def _refresh_derivatives_snapshot(
        self,
        symbol: str,
        *,
        required_only: bool = False,
        require_funding: bool = False,
        priority: bool = False,
    ) -> dict[str, Any]:
        normalized = self._normalize_symbols([symbol])[0]
        contract_spec: dict[str, Any] | None = None
        tasks = self._derivatives_refresh_task_map()
        priority_tasks = self._derivatives_priority_refresh_task_map()
        failed_cache = getattr(self, "_derivatives_failed_at", None)
        if not isinstance(failed_cache, dict):
            failed_cache = {}
            self._derivatives_failed_at = failed_cache
        cached_data = dict(
            (self._derivatives_cache.get(normalized) or {}).get("data") or {}
        )
        current_task = asyncio.current_task()
        task_map = priority_tasks if priority else tasks
        existing_task = task_map.get(normalized)
        if existing_task and existing_task is not current_task and not existing_task.done():
            result = await existing_task
            return dict(result or {})
        try:
            contract_spec = await self._get_instrument_spec(
                normalized,
                block_on_remote=True,
            )
            if require_funding and not contract_spec:
                # Final entry analysis must bind the order book and reference
                # prices to one native OKX contract.  Do not turn a missing
                # specification into a zero-depth snapshot and let the caller
                # mistake it for ordinary illiquidity.
                data = {
                    "derivatives_route_status": {
                        "completed": [],
                        "failed": ["contract_spec"],
                        "timed_out": [],
                    },
                    "derivatives_required_routes": [
                        "contract_spec",
                        "orderbook",
                        "reference_prices",
                        "funding",
                    ],
                    "derivatives_required_data_available": False,
                    "derivatives_funding_required": True,
                    "derivatives_funding_data_available": False,
                    "derivatives_snapshot_partial": True,
                    "derivatives_unavailable_reason": "contract_spec_unavailable",
                }
                logger.warning(
                    "OKX native contract specification unavailable; blocking final derivatives snapshot",
                    symbol=normalized,
                )
                failed_cache[normalized] = datetime.now(UTC)
                return data
            fetcher = self.rest_client.fetch_derivatives_snapshot
            fetch_kwargs: dict[str, Any] = {
                "contract_spec": contract_spec,
                "required_only": required_only,
                "require_funding": require_funding,
                "priority": bool(priority or required_only or require_funding),
                "native_market_facts": self._cached_native_derivatives_facts(
                    normalized,
                    contract_spec,
                ),
            }
            for _attempt in range(4):
                try:
                    fetch_call = fetcher(normalized, **fetch_kwargs)
                    break
                except TypeError as exc:
                    error_text = safe_error_text(exc)
                    unsupported = next(
                        (
                            key
                            for key in (
                                "native_market_facts",
                                "require_funding",
                                "priority",
                                "required_only",
                            )
                            if key in error_text
                        ),
                        None,
                    )
                    if unsupported is None:
                        raise
                    fetch_kwargs.pop(unsupported, None)
            else:
                fetch_call = fetcher(normalized, contract_spec=contract_spec)
            data = await asyncio.wait_for(
                fetch_call,
                timeout=max(float(DERIVATIVES_PROVIDER_TIMEOUT_SECONDS), 0.5),
            )
            failed_cache.pop(normalized, None)
        except Exception as e:
            logger.debug(
                "failed to fetch derivatives snapshot",
                symbol=normalized,
                error=safe_error_text(e),
            )
            data = {}
            failed_cache[normalized] = datetime.now(UTC)

        required_routes = {"orderbook", "reference_prices"}
        if require_funding:
            required_routes.add("funding")
        route_status = data.get("derivatives_route_status")
        route_status = route_status if isinstance(route_status, dict) else {}
        completed_routes = {
            str(route)
            for route in (route_status.get("completed") or [])
        }
        # A WebSocket fact can arrive while the bounded REST/reference wait is
        # in flight. Re-read only the identity-bound native cache before
        # persisting a partial snapshot, so a late real receipt can complete
        # this decision without inventing or reusing historical prices.
        if (
            isinstance(contract_spec, dict)
            and not required_routes.issubset(completed_routes)
        ):
            late_native_facts = self._cached_native_derivatives_facts(
                normalized,
                contract_spec,
            )
            data = _merge_late_native_derivatives_facts(
                data,
                late_native_facts,
                required_routes=required_routes,
            )

        # Preserve the last known optional enrichments when the critical path
        # deliberately fetched only orderbook/reference facts.  They remain
        # visible to analysis with their existing provenance, while the fresh
        # executable facts are never overwritten by stale cache data.
        if required_only and isinstance(cached_data, dict):
            for key in (
                "funding_rate",
                "funding_data_available",
                "funding_interval_minutes",
                "funding_time",
                "next_funding_time",
                "funding_rate_observed_at",
                "funding_rate_received_at",
                "open_interest_contracts",
                "open_interest_value",
                "open_interest_value_unit",
                "open_interest_observed_at",
                "open_interest_received_at",
            ):
                if key not in data and key in cached_data:
                    data[key] = cached_data[key]

        self._derivatives_cache[normalized] = {
            "updated_at": datetime.now(UTC),
            "data": dict(data or {}),
            "required_facts_available": self._derivatives_cache_has_required_facts(
                dict(data or {})
            ),
        }
        return dict(data or {})

    async def get_all_feature_vectors(self) -> dict[str, FeatureVector]:
        """Get FeatureVectors for all configured symbols."""
        tasks = [self.get_feature_vector(s) for s in settings.symbols]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        fvs = {}
        for symbol, result in zip(settings.symbols, results, strict=False):
            if isinstance(result, FeatureVector):
                fvs[symbol] = result
            else:
                logger.error(
                    "feature vector build failed",
                    symbol=symbol,
                    error=safe_error_text(result),
                )
        return fvs

    async def get_available_symbols(self) -> list[dict[str, Any]]:
        """Return all available USDT trading pairs from OKX."""
        cached = self._available_symbols_cache_if_usable()
        if cached:
            return cached
        stale_cached = self._available_symbols_cache_if_any()
        if stale_cached:
            self._schedule_available_symbols_refresh()
            return stale_cached
        return await self._refresh_available_symbols_cache()

    def _available_symbols_cache_if_usable(self) -> list[dict[str, Any]]:
        cached = getattr(self, "_available_symbols_cache", None)
        updated_at = getattr(self, "_available_symbols_cache_updated_at", None)
        if not cached or not isinstance(updated_at, datetime):
            return []
        age_seconds = (datetime.now(UTC) - updated_at).total_seconds()
        if age_seconds > AVAILABLE_SYMBOLS_CACHE_TTL_SECONDS:
            return []
        return [dict(item) for item in cached if isinstance(item, dict)]

    async def _refresh_available_symbols_cache(self) -> list[dict[str, Any]]:
        existing = getattr(self, "_available_symbols_refresh_task", None)
        current_task = asyncio.current_task()
        if existing is not None and existing is not current_task and not existing.done():
            result = await existing
            return [dict(item) for item in result if isinstance(item, dict)]

        task = asyncio.create_task(self.rest_client.get_available_symbols())
        self._available_symbols_refresh_task = task
        try:
            symbols = await task
            normalized = [dict(item) for item in symbols if isinstance(item, dict)]
            # The symbol discovery call already loaded authoritative OKX
            # instruments into the REST adapter. Index those in-memory rows
            # here; issuing one REST request per symbol during startup would
            # recreate the burst that starved the executable quote routes.
            exchange = getattr(self.rest_client, "_exchange", None)
            markets = getattr(exchange, "markets", {}) if exchange is not None else {}
            for market in markets.values() if isinstance(markets, dict) else []:
                if not isinstance(market, dict):
                    continue
                info = market.get("info")
                symbol_value = str(market.get("symbol") or "")
                inst_id = str(market.get("id") or "").strip().upper()
                if not isinstance(info, dict) or not symbol_value or not inst_id.endswith("-SWAP"):
                    continue
                if self._instrument_spec_is_complete(symbol_value, info):
                    self._instrument_spec_cache[
                        self._normalize_symbols([symbol_value])[0]
                    ] = {
                        key: info.get(key)
                        for key in (
                            "instId", "instType", "uly", "instFamily", "ctType",
                            "ctVal", "ctMult", "ctValCcy", "settleCcy", "lotSz",
                            "minSz", "tickSz", "state", "instCategory", "category",
                            "openType",
                        )
                    } | {"source": "okx_public_instruments_cache"}
            if normalized:
                self._available_symbols_cache = normalized
                self._available_symbols_cache_updated_at = datetime.now(UTC)
            return normalized or self._available_symbols_cache_if_any()
        finally:
            if getattr(self, "_available_symbols_refresh_task", None) is task:
                self._available_symbols_refresh_task = None

    def _available_symbols_cache_if_any(self) -> list[dict[str, Any]]:
        cached = getattr(self, "_available_symbols_cache", None)
        if not cached:
            return []
        return [dict(item) for item in cached if isinstance(item, dict)]

    def _schedule_available_symbols_refresh(self) -> None:
        existing = getattr(self, "_available_symbols_refresh_task", None)
        if existing is not None and not existing.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._available_symbols_refresh_task = loop.create_task(
            self._refresh_available_symbols_cache()
        )

    def get_market_state(self) -> dict[str, Any]:
        """Get a snapshot of current market state for the dashboard."""
        return {
            "tickers": {
                sym: {
                    "price": d.get("last_price", 0),
                    "change_24h": d.get("change_24h_pct", 0),
                    "volume_24h": d.get("volume_24h", 0),
                    "volume_24h_contracts": d.get("volume_24h_contracts", 0),
                    "volume_24h_base": d.get("volume_24h_base", 0),
                    "volume_24h_quote": d.get("volume_24h_quote", 0),
                    "notional_24h_usdt": d.get("notional_24h_usdt", 0),
                    "volume_24h_source": d.get("volume_24h_source", ""),
                    "bid": d.get("bid", 0),
                    "ask": d.get("ask", 0),
                }
                for sym, d in self.ws_client.latest_tickers.items()
            },
            "ws_stats": self.ws_client.get_stats(),
            "native_derivatives_cache_diagnostics": (
                self._native_derivatives_cache_diagnostics_snapshot()
            ),
        }
