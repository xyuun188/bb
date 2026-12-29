"""
OKX live/demo executor via the official python-okx SDK adapter.
Sends real orders to OKX exchange (demo or production based on settings).
Includes retry logic, rate limiting, and error handling.
"""

from __future__ import annotations

import asyncio
import re
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, InvalidOperation
from math import isclose, isfinite
from typing import Any

import httpx
import structlog

from ai_brain.base_model import Action, DecisionOutput
from config.settings import settings
from core.entry_protection import entry_protection_prices
from core.exceptions import (
    ExchangeAPIError,
    OrderPlacementError,
    RateLimitError,
)
from core.market_facts import build_market_fact, build_market_source_consistency
from core.okx_instrument_filter import supported_usdt_swap_instruments
from core.safe_output import safe_error_text
from core.symbols import (
    normalize_trading_symbol,
    okx_inst_id_from_symbol,
    symbol_from_okx_market,
    symbol_from_okx_payload,
)
from core.trading_mode import mode_manager
from executor.base_executor import AbstractExecutor, ExecutionResult, OrderStatus
from services.entry_post_only import (
    FILL_FULL,
    classify_passive_fill,
    measured_post_only_fill_probability,
    plan_entry_post_only,
    post_only_execution_fact,
)
from services.entry_price_guard import paper_entry_execution_price_limit
from services.entry_profit_risk_sizing import (
    reconcile_profit_risk_sizing,
    select_okx_leverage_tier,
    stop_gap_stressed_loss_fraction,
    training_return_budget_resize,
    uplift_profit_risk_sizing_to_exchange_minimum,
)
from services.exchange_position_state import parse_exchange_position_snapshot
from services.normal_paper_trade import normal_paper_order_identity_reasons
from services.okx_balance_snapshot import finite_balance_value
from services.okx_entry_environment_compatibility import (
    assess_okx_entry_environment_compatibility,
    entry_instrument_unavailable_cache_ttl,
)
from services.okx_error_classifier import is_okx_temporary_service_error
from services.okx_native_facts import OkxNativeFactsClient
from services.okx_perpetual_sdk import OkxPerpetualSdkExchange
from services.profit_lock_execution import (
    FAST_PROFIT_LOCK_TRIGGER,
    PROFIT_LOCK_LIQUIDITY_BLOCKER,
    fast_profit_lock_eligible,
    profit_lock_execution_required,
    profit_lock_limit,
)

logger = structlog.get_logger(__name__)

OKX_REST_URL = "https://{hostname}"
OKX_HOSTNAME = "www.okx.com"
MAX_RETRIES = 3
RETRY_DELAY = 1.0  # seconds
RATE_LIMIT_TOKENS = 10  # max requests per second
RATE_LIMIT_PERIOD = 1.0
# Bounded in-process history of favourable entry fills used to measure the
# passive (maker) share actually achieved at the touch.
POST_ONLY_OBSERVATION_LIMIT = 200
OKX_REST_CALL_TIMEOUT = 10.0
OKX_TIME_DIFFERENCE_SYNC_TIMEOUT = 3.0
OKX_PRIVATE_API_CIRCUIT_BASE_SECONDS = 5.0
OKX_PRIVATE_API_CIRCUIT_MAX_SECONDS = 30.0
OKX_PRIVATE_API_CIRCUIT_PROBE_STALE_SECONDS = 30.0
EXIT_ORDER_REPLACE_AFTER_SECONDS = 20.0
PROFIT_LOCK_BOOK_MAX_AGE_MS = 2000
PROFIT_LOCK_BOOK_CLOCK_SKEW_MS = 100
PROFIT_LOCK_BOOK_TIMEOUT_SECONDS = 2.0
OKX_CONTRACT_DELIVERY_LOCK_SECONDS = 3600.0
OKX_EXIT_INSTRUMENT_REJECTION_COOLDOWN_SECONDS = 900.0
OKX_ENTRY_INSTRUMENT_AVAILABILITY_CACHE_SECONDS = 1800.0
OKX_ENTRY_INSTRUMENT_PROBE_FAILURE_CACHE_SECONDS = 30.0
OKX_ENTRY_ACCOUNT_CAPACITY_RECHECK_SECONDS = 60.0
OKX_ENTRY_ENVIRONMENT_COMPATIBILITY_CACHE_SECONDS = 60.0
OKX_STALE_PARTIAL_ENTRY_FORCE_CLOSE_SECONDS = 30.0
OKX_ENTRY_FILL_PRICE_ANOMALY_RATIO = 100.0
OKX_MAX_LEVERAGE_RECOVERY_ATTEMPTS = 7
OKX_EXIT_SINGLEFLIGHT_UNCONFIRMED_SECONDS = 120.0
OKX_EXIT_SINGLEFLIGHT_UNKNOWN_SECONDS = 180.0
OKX_EXIT_SINGLEFLIGHT_TEMPORARY_OUTAGE_SECONDS = 60.0
OKX_EXIT_SINGLEFLIGHT_COMPLETED_SECONDS = 30.0


class _PaperSubmitUnknown(Exception):
    """A training submission may have reached OKX; never retry it as a rejection."""

    def __init__(self, client_order_id: str) -> None:
        super().__init__("OKX training submission unconfirmed")
        self.client_order_id = client_order_id


class _PaperMarkRejected(Exception):
    def __init__(self, check: dict[str, Any]) -> None:
        super().__init__(check["reason"])
        self.check = check


@dataclass
class _PrivateApiCircuitState:
    """Process-local private API outage state for one trading mode."""

    failure_count: int = 0
    open_until: float = 0.0
    probe_in_flight: bool = False
    probe_started_at: float = 0.0


class TokenBucket:
    """Simple token bucket for rate limiting API requests."""

    def __init__(self, rate: float, burst: int) -> None:
        self.rate = rate
        self.burst = burst
        self.tokens = float(burst)
        self.last_update = time.monotonic()

    def consume(self, tokens: int = 1) -> bool:
        now = time.monotonic()
        self.tokens = min(self.burst, self.tokens + (now - self.last_update) * self.rate)
        self.last_update = now
        if self.tokens >= tokens:
            self.tokens -= tokens
            return True
        return False

    async def wait_for_token(self) -> None:
        # Token refill is time-based, so this wait intentionally sleeps until
        # enough time has passed for another token to become available.
        while not self.consume():  # noqa: ASYNC110
            await asyncio.sleep(1.0 / self.rate)


class OKXExecutor(AbstractExecutor):
    """Executes trades on OKX via the official python-okx SDK adapter.

    Paper and live modes use their explicitly isolated OKX credentials.
    In production mode, real orders are placed.
    """

    _private_api_circuit_states: dict[str, _PrivateApiCircuitState] = {}
    _private_api_circuit_states_lock = threading.Lock()

    def __init__(
        self,
        mode: str | None = None,
        *,
        load_markets_on_initialize: bool = True,
        close_http_after_call: bool = False,
    ) -> None:
        self._mode_override = mode  # "paper" or "live", overrides global mode
        self._exchange: Any = None
        self._rate_limiter = TokenBucket(RATE_LIMIT_TOKENS, RATE_LIMIT_TOKENS * 2)
        self._connected = False
        self._load_markets_on_initialize = load_markets_on_initialize
        self._close_http_after_call = bool(close_http_after_call)
        self._markets_loaded = False
        self._leverage_cache: dict[tuple[str, str], tuple[float, float]] = {}
        self._contract_delivery_locks: dict[str, tuple[float, str]] = {}
        self._exit_instrument_rejection_locks: dict[str, tuple[float, str]] = {}
        self._entry_instrument_availability_cache: dict[
            str, tuple[dict[str, Any], float, float]
        ] = {}
        self._entry_account_order_capacity_cache: dict[
            tuple[str, str], tuple[dict[str, Any], float]
        ] = {}
        self._exit_submission_locks: dict[tuple[str, str, str], asyncio.Lock] = {}
        self._exit_submission_states: dict[tuple[str, str, str], dict[str, Any]] = {}
        # Measured post-only entry outcomes.  The cost model credits maker fees
        # only by the observed passive fill share, so the executor keeps its own
        # bounded history instead of trusting a hand-set prior.
        self._post_only_entry_observations: list[dict[str, Any]] = []

    @property
    def executor_mode(self) -> str:
        return self._mode_override or mode_manager.mode.value

    @property
    def _private_api_circuit_key(self) -> str:
        mode = str(self.executor_mode or "unknown").strip().lower()
        return mode or "unknown"

    @classmethod
    def _private_api_circuit_state_for_mode(cls, mode: str) -> _PrivateApiCircuitState:
        key = str(mode or "unknown").strip().lower() or "unknown"
        state = cls._private_api_circuit_states.get(key)
        if state is None:
            state = _PrivateApiCircuitState()
            cls._private_api_circuit_states[key] = state
        return state

    @classmethod
    def reset_private_api_circuit_states(cls) -> None:
        """Clear process-local outage state (used by isolated test runs)."""

        with cls._private_api_circuit_states_lock:
            cls._private_api_circuit_states.clear()

    @property
    def _private_api_circuit_failure_count(self) -> int:
        with self._private_api_circuit_states_lock:
            return self._private_api_circuit_state_for_mode(self._private_api_circuit_key).failure_count

    @_private_api_circuit_failure_count.setter
    def _private_api_circuit_failure_count(self, value: int) -> None:
        with self._private_api_circuit_states_lock:
            self._private_api_circuit_state_for_mode(self._private_api_circuit_key).failure_count = int(value)

    @property
    def _private_api_circuit_open_until(self) -> float:
        with self._private_api_circuit_states_lock:
            return self._private_api_circuit_state_for_mode(self._private_api_circuit_key).open_until

    @_private_api_circuit_open_until.setter
    def _private_api_circuit_open_until(self, value: float) -> None:
        with self._private_api_circuit_states_lock:
            self._private_api_circuit_state_for_mode(self._private_api_circuit_key).open_until = float(value)

    @property
    def _private_api_circuit_probe_in_flight(self) -> bool:
        with self._private_api_circuit_states_lock:
            return self._private_api_circuit_state_for_mode(self._private_api_circuit_key).probe_in_flight

    @_private_api_circuit_probe_in_flight.setter
    def _private_api_circuit_probe_in_flight(self, value: bool) -> None:
        with self._private_api_circuit_states_lock:
            self._private_api_circuit_state_for_mode(self._private_api_circuit_key).probe_in_flight = bool(value)
            if not bool(value):
                self._private_api_circuit_state_for_mode(self._private_api_circuit_key).probe_started_at = 0.0

    async def initialize(self) -> None:
        mode = self.executor_mode
        is_demo = settings.is_okx_demo(mode)

        self._exchange = OkxPerpetualSdkExchange(
            mode,
            close_http_after_call=self._close_http_after_call,
        )
        self._ensure_rest_url()

        try:
            await self._sync_time_difference()
            if self._load_markets_on_initialize:
                await self._load_usdt_swap_markets()
            self._connected = True
            logger.info(
                "OKX executor initialized",
                mode=mode,
                demo=is_demo,
                markets=len(self._exchange.markets or {}),
                markets_loaded=self._markets_loaded,
            )
        except Exception:
            await self.shutdown()
            raise

    async def _sync_time_difference(self) -> None:
        if self._exchange is None:
            return
        loader = getattr(self._exchange, "load_time_difference", None)
        if not callable(loader):
            return
        try:
            self._ensure_rest_url()
            await asyncio.wait_for(
                loader(),
                timeout=OKX_TIME_DIFFERENCE_SYNC_TIMEOUT,
            )
        except Exception as exc:
            logger.warning(
                "OKX time difference sync failed",
                mode=self.executor_mode,
                error=safe_error_text(exc),
            )

    @staticmethod
    def _is_time_difference_error(error: Any) -> bool:
        text = safe_error_text(error).lower()
        return any(
            marker in text
            for marker in (
                "50102",
                "timestamp request expired",
                "invalid nonce",
                "time difference",
            )
        )

    def _ensure_rest_url(self) -> None:
        """Keep legacy URL guards harmless for the SDK-backed exchange adapter."""
        if self._exchange is None:
            return
        urls = getattr(self._exchange, "urls", None)
        if not isinstance(urls, dict):
            return
        for key in ("api", "test"):
            value = urls.get(key)
            if not isinstance(value, dict):
                urls[key] = {"rest": OKX_REST_URL}
            elif not value.get("rest"):
                value["rest"] = OKX_REST_URL
        if not getattr(self._exchange, "hostname", None):
            self._exchange.hostname = OKX_HOSTNAME

    def _is_broken_rest_url_error(self, exc: Exception) -> bool:
        message = safe_error_text(exc)
        return "unsupported operand type(s) for +: 'NoneType' and 'str'" in message or (
            "NoneType" in message and "+:" in message and "str" in message
        )

    async def _load_usdt_swap_markets(self) -> None:
        """Load only live linear USDT perpetual swaps.

        OKX demo public instruments can include test/preopen contracts with missing
        fields. The trading system only needs live USDT swaps, so filter the raw
        instrument list before building local market rules.
        """
        if self._exchange is None:
            raise ExchangeAPIError("OKX exchange is not initialized")

        self._ensure_rest_url()
        fetch_instruments = getattr(
            self._exchange,
            "executionGetPublicInstruments",
            self._exchange.publicGetPublicInstruments,
        )
        response = await fetch_instruments({"instType": "SWAP"})
        instruments = response.get("data", []) if isinstance(response, dict) else []
        public_response = (
            await self._exchange.publicGetPublicInstruments({"instType": "SWAP"})
            if hasattr(self._exchange, "executionGetPublicInstruments")
            else response
        )
        public_instruments = (
            public_response.get("data", []) if isinstance(public_response, dict) else []
        )
        filtered = supported_usdt_swap_instruments(
            instruments, public_instruments=public_instruments,
        )
        markets = self._exchange.parse_markets(filtered)
        self._apply_okx_instrument_contract_rules(markets, filtered)
        self._exchange.set_markets(markets)
        if not self._exchange.markets:
            raise ExchangeAPIError("No OKX USDT swap markets loaded")
        self._markets_loaded = True

    def _apply_okx_instrument_contract_rules(
        self,
        markets: Any,
        instruments: list[Any],
    ) -> None:
        """Preserve OKX raw contract rules after local market parsing.

        Some OKX swap instruments, notably BTC/ETH, have ``ctVal`` below 1.
        If the parsed market loses that raw value, the executor can mistake
        contracts for base quantity and poison order/position reconciliation.
        """

        raw_by_inst_id = {
            str(item.get("instId") or "").strip().upper(): item
            for item in instruments
            if isinstance(item, dict) and str(item.get("instId") or "").strip()
        }
        if isinstance(markets, dict):
            iterable = markets.values()
        elif isinstance(markets, list):
            iterable = markets
        else:
            return
        for market in iterable:
            if not isinstance(market, dict):
                continue
            info = market.get("info") if isinstance(market.get("info"), dict) else {}
            inst_id = str(info.get("instId") or market.get("id") or "").strip().upper()
            raw = raw_by_inst_id.get(inst_id)
            if not raw:
                continue
            market["info"] = {**info, **raw}
            contract_size = self._safe_float(raw.get("ctVal"), 0.0)
            if contract_size > 0:
                market["contractSize"] = contract_size
                market["info"]["ctVal"] = raw.get("ctVal")
            min_size = self._safe_float(raw.get("minSz"), 0.0)
            lot_size = self._safe_float(raw.get("lotSz"), 0.0)
            max_market_size = self._safe_float(raw.get("maxMktSz"), 0.0)
            limits = dict(market.get("limits") or {})
            amount_limits = dict(limits.get("amount") or {})
            if min_size > 0:
                amount_limits["min"] = min_size
            if max_market_size > 0:
                amount_limits["max"] = max_market_size
            if amount_limits:
                limits["amount"] = amount_limits
                market["limits"] = limits
            precision = dict(market.get("precision") or {})
            if lot_size > 0:
                precision["amount"] = lot_size
                market["precision"] = precision

    async def _ensure_markets_loaded(self) -> None:
        """Load OKX swap contract rules before market/order/position operations."""
        ccxt = await self._get_ccxt()
        if self._markets_loaded and getattr(ccxt, "markets", None):
            return
        # The SDK-backed adapter exposes both legacy public and execution
        # transports, but lightweight adapters may expose only the execution
        # transport.  Treat either callable as sufficient for lazy loading;
        # otherwise a fresh executor incorrectly marks an empty market table
        # as loaded and every new symbol fails with "market is not loaded".
        if not any(
            callable(getattr(ccxt, name, None))
            for name in ("executionGetPublicInstruments", "publicGetPublicInstruments")
        ):
            self._markets_loaded = True
            return
        await self._load_usdt_swap_markets()

    def _is_missing_market_symbol_error(self, error: Any) -> bool:
        text = str(error or "").lower()
        return any(
            marker in text
            for marker in (
                "does not have market symbol",
                "bad symbol",
                "market is not loaded",
                "market not loaded",
            )
        )

    def _position_matches_symbol(self, position: dict[str, Any], symbol: str) -> bool:
        info = position.get("info") or {}
        requested = normalize_trading_symbol(symbol)
        actual = normalize_trading_symbol(info.get("instId") or position.get("symbol"))
        return bool(requested and actual and requested == actual)

    def _native_facts_client(self) -> OkxNativeFactsClient:
        return OkxNativeFactsClient(self)

    def _synthetic_exit_market_from_position(
        self,
        position: dict[str, Any],
        okx_symbol: str,
    ) -> dict[str, Any] | None:
        """Build minimal market rules from an existing position for native full-close."""

        from services.exchange_position_state import parse_exchange_position_snapshot

        info = position.get("info") or {}
        inst_id = str(info.get("instId") or position.get("symbol") or okx_symbol or "").strip()
        if not inst_id:
            return None
        snapshot = parse_exchange_position_snapshot(
            position,
            symbol_normalizer=normalize_trading_symbol,
        )
        if not snapshot:
            return None
        contract_size = self._safe_float(snapshot.get("contract_size"), 0.0)
        if contract_size <= 0:
            return None
        min_size = self._safe_float(info.get("minSz") or info.get("lotSz"), 0.0)
        if min_size <= 0:
            return None
        max_market_size = self._safe_float(info.get("maxMktSz"), 0.0)
        market_info = {
            **info,
            "instId": inst_id,
            "ctVal": str(contract_size),
            "minSz": str(min_size),
            "lotSz": str(min_size),
        }
        if max_market_size > 0:
            market_info["maxMktSz"] = str(max_market_size)
        return {
            "id": inst_id,
            "symbol": str(position.get("symbol") or inst_id),
            "type": "swap",
            "swap": True,
            "linear": True,
            "contract": True,
            "contractSize": contract_size,
            "precision": {"amount": min_size},
            "limits": {"amount": {"min": min_size, "max": max_market_size or None}},
            "info": market_info,
            "synthetic_from_position": True,
        }

    async def _market_from_existing_position(
        self,
        app_symbol: str | None,
        okx_symbol: str,
    ) -> dict[str, Any] | None:
        if not app_symbol:
            return None
        positions = await self.get_positions_strict(app_symbol)
        for position in positions or []:
            market = self._synthetic_exit_market_from_position(position, okx_symbol)
            if market:
                return market
        return None

    async def _market_for_symbol(
        self,
        okx_symbol: str,
        *,
        app_symbol: str | None = None,
    ) -> dict[str, Any]:
        """Return a market, reloading OKX instruments when a new swap is missing."""
        ccxt = await self._get_ccxt()
        await self._ensure_markets_loaded()
        try:
            return ccxt.market(okx_symbol)
        except Exception as exc:
            error_text = safe_error_text(exc).lower()
            if not self._is_missing_market_symbol_error(error_text):
                raise
            logger.warning(
                "OKX market missing from cache; reloading instruments",
                symbol=okx_symbol,
                error=safe_error_text(exc),
            )
            self._markets_loaded = False
            await self._load_usdt_swap_markets()
            try:
                return ccxt.market(okx_symbol)
            except Exception as retry_exc:
                retry_error = safe_error_text(retry_exc)
                if not self._is_missing_market_symbol_error(retry_error):
                    raise
                market = await self._market_from_existing_position(app_symbol, okx_symbol)
                if market:
                    logger.warning(
                        "using existing OKX position snapshot as synthetic exit market",
                        symbol=okx_symbol,
                        app_symbol=app_symbol,
                    )
                    return market
                raise

    async def reinitialize(self) -> None:
        """Close and re-create exchange with current settings."""
        if self._exchange:
            try:
                await self._exchange.close()
            except Exception as exc:
                logger.debug(
                    "OKX exchange close failed during reinitialize",
                    error=safe_error_text(exc),
                )
        self._exchange = None
        self._connected = False
        self._markets_loaded = False
        self._entry_account_order_capacity_cache.clear()
        await self.initialize()

    async def _with_retry(
        self,
        fn,
        *args,
        _expected_error_codes: set[str] | frozenset[str] | None = None,
        _max_attempts: int | None = None,
        _training_guard: tuple[Any, str, str, dict[str, Any]] | None = None,
        **kwargs,
    ):
        """Execute an API call with retry + rate limit handling."""
        last_error = None
        method_name = getattr(fn, "__name__", "")
        private_api_call = self._is_private_api_method(method_name)
        circuit_probe = self._enter_private_api_circuit(
            method_name,
            tracked=private_api_call,
        )
        attempts = max(1, min(int(_max_attempts or MAX_RETRIES), MAX_RETRIES))
        expected_error_codes = {
            str(code).strip() for code in (_expected_error_codes or set()) if str(code).strip()
        }
        for attempt in range(attempts):
            if attempt > 0 and private_api_call and not circuit_probe:
                self._enter_private_api_circuit(
                    method_name,
                    tracked=True,
                )
            try:
                await self._rate_limiter.wait_for_token()
                self._ensure_rest_url()
                if _training_guard is not None:
                    # The token wait and backoff may outlive an earlier quote.
                    await self._verify_training_mark(*_training_guard)
                result = await asyncio.wait_for(
                    fn(*args, **kwargs),
                    timeout=OKX_REST_CALL_TIMEOUT,
                )
                if private_api_call:
                    self._record_private_api_available()
                return result
            except _PaperMarkRejected:
                if circuit_probe:
                    self._private_api_circuit_probe_in_flight = False
                raise
            except TimeoutError as e:
                if _training_guard is not None:
                    if circuit_probe:
                        self._private_api_circuit_probe_in_flight = False
                    # A lost acknowledgement is not a rejected order. Recover by
                    # client ID instead of submitting another training order.
                    raise ExchangeAPIError("OKX create_order timed out") from e
                logger.warning(
                    "OKX REST call timed out",
                    method=method_name,
                    attempt=attempt,
                    timeout=OKX_REST_CALL_TIMEOUT,
                )
                if attempt < attempts - 1:
                    await asyncio.sleep(RETRY_DELAY * (2**attempt))
                    last_error = e
                    continue
                if private_api_call:
                    # Timeouts are exchange outages too. Open the shared
                    # private circuit so concurrent account reads fail fast
                    # during the recovery window instead of all waiting on
                    # another full socket timeout.
                    self._open_private_api_circuit(
                        method_name=method_name,
                        error_code="timeout",
                    )
                if circuit_probe:
                    self._private_api_circuit_probe_in_flight = False
                raise ExchangeAPIError(
                    f"OKX REST call timed out after {OKX_REST_CALL_TIMEOUT:.0f}s: {method_name}"
                ) from e
            except ExchangeAPIError as e:
                message = safe_error_text(e)
                error_code = self._exchange_error_code(e, message)
                if _training_guard is not None and error_code == "50004":
                    # OKX explicitly leaves the execution result unknown on 50004.
                    if circuit_probe:
                        self._private_api_circuit_probe_in_flight = False
                    raise
                if self._is_time_difference_error(message) and attempt < attempts - 1:
                    logger.warning(
                        "OKX SDK time drift detected; resyncing and retrying",
                        method=method_name,
                        attempt=attempt,
                        error=message,
                    )
                    try:
                        await self._sync_time_difference()
                    except Exception:
                        if circuit_probe:
                            self._private_api_circuit_probe_in_flight = False
                        raise
                    await asyncio.sleep(RETRY_DELAY * (2**attempt))
                    last_error = e
                    continue
                if self._is_rate_limit_error(message) and attempt < attempts - 1:
                    logger.warning("OKX SDK rate limited", method=method_name, attempt=attempt)
                    await asyncio.sleep(RETRY_DELAY * (2**attempt))
                    last_error = e
                    continue
                if self._is_transient_system_error(message) and attempt < attempts - 1:
                    logger.info(
                        "OKX SDK temporary system error; retrying",
                        method=method_name,
                        attempt=attempt,
                        error=message,
                    )
                    await asyncio.sleep(RETRY_DELAY * (2**attempt))
                    last_error = e
                    continue
                if error_code in expected_error_codes:
                    if private_api_call:
                        self._record_private_api_available()
                    logger.debug(
                        "OKX SDK expected capability rejection",
                        method=method_name,
                        error_code=error_code,
                    )
                elif self._is_transient_system_error(message):
                    if private_api_call:
                        self._open_private_api_circuit(
                            method_name=method_name,
                            error_code=error_code,
                        )
                    logger.info(
                        "OKX SDK temporary system error exhausted retry budget",
                        error=message,
                    )
                elif self._is_instrument_capability_rejection(error_code, message):
                    if private_api_call:
                        self._record_private_api_available()
                    logger.info(
                        "OKX SDK instrument capability rejection",
                        method=method_name,
                        error_code=error_code,
                    )
                else:
                    if private_api_call:
                        self._record_private_api_available()
                    logger.error("OKX SDK exchange error", error=message)
                raise ExchangeAPIError(
                    message,
                    code=error_code or getattr(e, "code", None),
                    payload=getattr(e, "payload", None),
                ) from e
            except Exception as e:
                if self._is_broken_rest_url_error(e) and attempt < attempts - 1:
                    logger.warning(
                        "OKX executor REST URL state invalid; reinitializing SDK client",
                        method=method_name,
                        attempt=attempt,
                        error=safe_error_text(e),
                    )
                    try:
                        await self.reinitialize()
                    except Exception:
                        if circuit_probe:
                            self._private_api_circuit_probe_in_flight = False
                        raise
                    if method_name and self._exchange is not None:
                        fn = getattr(self._exchange, method_name, fn)
                    await asyncio.sleep(RETRY_DELAY * (2**attempt))
                    last_error = e
                    continue
                message = safe_error_text(e)
                if self._is_rate_limit_error(message) and attempt < attempts - 1:
                    logger.warning("OKX SDK call rate limited", method=method_name, attempt=attempt)
                    await asyncio.sleep(RETRY_DELAY * (2**attempt))
                    last_error = e
                    continue
                if _training_guard is not None and (
                    isinstance(e, (httpx.TransportError, ConnectionError))
                    or self._is_network_retryable_error(message)
                ):
                    if circuit_probe:
                        self._private_api_circuit_probe_in_flight = False
                    raise ExchangeAPIError("OKX create_order transport interrupted") from e
                if self._is_network_retryable_error(message) and attempt < attempts - 1:
                    logger.warning(
                        "OKX SDK network error; retrying",
                        method=method_name,
                        attempt=attempt,
                        error=message,
                    )
                    await asyncio.sleep(RETRY_DELAY * (2**attempt))
                    last_error = e
                    continue
                if circuit_probe:
                    self._private_api_circuit_probe_in_flight = False
                raise

        if circuit_probe:
            self._private_api_circuit_probe_in_flight = False
        raise RateLimitError(f"Max retries exceeded: {safe_error_text(last_error)}")

    @staticmethod
    def _is_private_api_method(method_name: str) -> bool:
        """Keep account outages from suppressing independent public market data."""

        normalized = str(method_name or "").strip().lower()
        if normalized.startswith("private"):
            return True
        return normalized in {
            "cancel_order",
            "create_order",
            "fetch_balance",
            "fetch_leverage",
            "fetch_max_order_size",
            "fetch_my_trades",
            "fetch_open_orders",
            "fetch_order",
            "fetch_orders",
            "fetch_positions",
            "set_leverage",
        }

    def _enter_private_api_circuit(self, method_name: str, *, tracked: bool) -> bool:
        """Fail fast during an OKX private outage and elect one recovery probe."""

        if not tracked:
            return False
        now = time.monotonic()
        with self._private_api_circuit_states_lock:
            circuit = self._private_api_circuit_state_for_mode(self._private_api_circuit_key)
            if now < circuit.open_until:
                message = (
                    "OKX API error [50001]: private service circuit open; "
                    f"retry after {circuit.open_until - now:.1f}s ({method_name})"
                )
            elif circuit.open_until <= 0:
                return False
            elif circuit.probe_in_flight:
                if (
                    circuit.probe_started_at > 0
                    and now - circuit.probe_started_at
                    > OKX_PRIVATE_API_CIRCUIT_PROBE_STALE_SECONDS
                ):
                    logger.warning(
                        "OKX private API circuit probe stale; reclaiming probe ownership",
                        mode=self.executor_mode,
                        method=method_name,
                    )
                    circuit.probe_started_at = now
                    return True
                message = (
                    "OKX API error [50001]: private service recovery probe in progress; "
                    f"retry later ({method_name})"
                )
            else:
                circuit.probe_in_flight = True
                circuit.probe_started_at = now
                return True
        raise ExchangeAPIError(message, code="50001")

    def _open_private_api_circuit(
        self,
        *,
        method_name: str,
        error_code: str | None,
    ) -> None:
        with self._private_api_circuit_states_lock:
            circuit = self._private_api_circuit_state_for_mode(self._private_api_circuit_key)
            circuit.failure_count += 1
            exponent = min(circuit.failure_count - 1, 8)
            cooldown = min(
                OKX_PRIVATE_API_CIRCUIT_BASE_SECONDS * (2**exponent),
                OKX_PRIVATE_API_CIRCUIT_MAX_SECONDS,
            )
            circuit.open_until = time.monotonic() + cooldown
            circuit.probe_in_flight = False
            circuit.probe_started_at = 0.0
            failure_count = circuit.failure_count
        logger.warning(
            "OKX private API temporary-service circuit opened",
            mode=self.executor_mode,
            method=method_name,
            error_code=error_code or "50001",
            cooldown_seconds=cooldown,
            failure_count=failure_count,
        )

    def _record_private_api_available(self) -> None:
        with self._private_api_circuit_states_lock:
            circuit = self._private_api_circuit_state_for_mode(self._private_api_circuit_key)
            recovered = bool(circuit.open_until > 0 or circuit.failure_count > 0)
            circuit.failure_count = 0
            circuit.open_until = 0.0
            circuit.probe_in_flight = False
            circuit.probe_started_at = 0.0
        if recovered:
            logger.info(
                "OKX private API temporary-service circuit recovered",
                mode=self.executor_mode,
            )

    def private_api_circuit_status(self) -> dict[str, Any]:
        """Expose shared outage state so optional background work can defer."""

        now = time.monotonic()
        with self._private_api_circuit_states_lock:
            circuit = self._private_api_circuit_state_for_mode(self._private_api_circuit_key)
            retry_after_seconds = max(circuit.open_until - now, 0.0)
            if retry_after_seconds > 0:
                state = "open"
            elif circuit.probe_in_flight:
                state = "half_open_probe_in_flight"
            elif circuit.open_until > 0:
                state = "half_open_ready"
            else:
                state = "closed"
            failure_count = circuit.failure_count
        return {
            "state": state,
            "background_calls_allowed": state in {"closed", "half_open_ready"},
            "retry_after_seconds": round(retry_after_seconds, 3),
            "failure_count": int(failure_count),
        }

    @staticmethod
    def _exchange_error_code(exc: BaseException, message: str = "") -> str:
        code = str(getattr(exc, "code", "") or "").strip()
        if code:
            return code
        match = re.search(r"\[(\d{5})\]", str(message or ""))
        return match.group(1) if match else ""

    @staticmethod
    def _is_instrument_capability_rejection(error_code: str | None, message: str) -> bool:
        code = str(error_code or "").strip()
        text = str(message or "").lower()
        return code in {"51001", "52000"} or any(
            marker in text
            for marker in (
                "instrument id doesn't exist",
                "instrument id, instrument id code",
                "no market data available",
            )
        )

    @staticmethod
    def _is_rate_limit_error(message: Any) -> bool:
        text = str(message or "").lower()
        return "rate limit" in text or "too many requests" in text or "50011" in text

    @staticmethod
    def _is_network_retryable_error(message: Any) -> bool:
        text = str(message or "").lower()
        return any(
            marker in text
            for marker in (
                "timeout",
                "timed out",
                "connection",
                "network",
                "temporarily unavailable",
                "remote protocol error",
            )
        )

    @staticmethod
    def _is_transient_system_error(message: Any) -> bool:
        text = str(message or "").lower()
        return bool(
            is_okx_temporary_service_error(message)
            or "50026" in text
            or "system error. try again later" in text
        )

    async def place_order(
        self,
        decision: DecisionOutput,
        account_id: str | None = None,
        override_balance: float | None = None,
    ) -> ExecutionResult:
        if not decision.is_exit:
            return await self._place_order_once(
                decision,
                account_id=account_id,
                override_balance=override_balance,
            )

        key = self._exit_submission_key(decision)
        lock = self._exit_submission_locks.setdefault(key, asyncio.Lock())
        async with lock:
            active = self._exit_submission_states.get(key) or {}
            retry_after = self._safe_float(active.get("retry_after_monotonic"), 0.0)
            now = time.monotonic()
            if retry_after > now:
                return self._exit_singleflight_wait_result(
                    decision,
                    state=active,
                    retry_after_seconds=retry_after - now,
                )
            self._exit_submission_states.pop(key, None)

            try:
                result = await self._place_order_once(
                    decision,
                    account_id=account_id,
                    override_balance=override_balance,
                )
            except asyncio.CancelledError:
                self._set_exit_submission_state(
                    key,
                    state="submitted_result_unknown",
                    delay_seconds=OKX_EXIT_SINGLEFLIGHT_UNKNOWN_SECONDS,
                )
                raise
            except Exception as exc:
                if is_okx_temporary_service_error(safe_error_text(exc)):
                    self._set_exit_submission_state(
                        key,
                        state="exchange_temporarily_unavailable",
                        delay_seconds=OKX_EXIT_SINGLEFLIGHT_TEMPORARY_OUTAGE_SECONDS,
                    )
                raise

            self._remember_exit_submission_result(key, result)
            return result

    async def _place_order_once(
        self,
        decision: DecisionOutput,
        account_id: str | None = None,
        override_balance: float | None = None,
    ) -> ExecutionResult:
        rejection = self._reject_shadow_entry(decision)
        if rejection is not None:
            return rejection
        if not self._connected:
            await self.initialize()
        await self._ensure_markets_loaded()

        if decision.is_hold:
            return ExecutionResult(
                order_id="hold",
                symbol=decision.symbol,
                side="hold",
                order_type="market",
                quantity=0,
                price=0,
                status=OrderStatus.REJECTED,
                raw_response={"error": "AI 选择观望，未提交 OKX 订单"},
            )

        ccxt = await self._get_ccxt()

        side = "buy"
        okx_symbol = self._to_swap_symbol(decision.symbol)
        contract_size = 0.0
        order_quantity = 0.0
        base_quantity = 0.0
        okx_order_rules: dict[str, Any] = {}
        params: dict[str, Any] = {}
        leverage_check: dict[str, Any] | None = None
        protection_submit_requested_at: datetime | None = None
        protection_submission: dict[str, Any] = {}
        attached_protection_recovery: dict[str, Any] = {}
        post_only_fact: dict[str, Any] = {}
        entry_submit_started = False
        raw = decision.raw_response if isinstance(decision.raw_response, dict) else {}
        fast_profit_lock = decision.is_exit and raw.get("fast_risk_trigger") == FAST_PROFIT_LOCK_TRIGGER
        guarded_profit_lock = decision.is_exit and profit_lock_execution_required(raw)
        preserve_pending_exit = guarded_profit_lock and self.executor_mode == "paper"
        if fast_profit_lock and (
            self.executor_mode != "paper" or not fast_profit_lock_eligible(raw)
        ):
            return ExecutionResult(
                order_id="profit_lock_deferred", symbol=decision.symbol,
                side="sell" if decision.action == Action.CLOSE_LONG else "buy",
                order_type="limit", quantity=0.0, price=0.0,
                status=OrderStatus.REJECTED,
                raw_response={
                    "execution_blocker": "fast_profit_lock_requires_paper_fee_after_profit",
                    "system_pre_submit_rejection": True,
                    "error": "Fast profit-lock evidence is no longer valid; no order submitted.",
                },
            )

        try:
            okx_symbol = await self._resolve_swap_symbol(decision.symbol)
            # Map action to OKX order side.
            if decision.action == Action.LONG:
                side = "buy"
            elif decision.action == Action.SHORT:
                side = "sell"
            elif decision.action == Action.CLOSE_LONG:
                side = "sell"
            elif decision.action == Action.CLOSE_SHORT:
                side = "buy"
            else:
                side = "buy"

            # Get balance for position sizing — use override for per-model allocation
            balance = 0.0
            position_value = 0.0
            if decision.is_entry:
                if override_balance is not None and override_balance > 0:
                    balance = override_balance
                else:
                    balance = await self.get_balance()
                sizing = (
                    decision.raw_response.get("profit_risk_sizing")
                    if isinstance(decision.raw_response, dict)
                    else {}
                )
                sizing = sizing if isinstance(sizing, dict) else {}
                position_value = max(
                    self._safe_float(sizing.get("final_notional_usdt"), 0.0),
                    0.0,
                )

            exit_position_snapshot: list[dict[str, Any]] | None = None

            # Use OKX-native instId ticker for quantity calculation. If ticker is
            # unavailable, entries fail closed; exits can still use position marks.
            ticker: dict[str, Any] = {}
            try:
                ticker = await self._fetch_native_ticker(decision.symbol)
            except Exception as exc:
                if not decision.is_exit:
                    error_text = safe_error_text(exc)
                    logger.warning(
                        "OKX native ticker unavailable for entry; rejecting before submit",
                        symbol=decision.symbol,
                        okx_symbol=okx_symbol,
                        error=error_text,
                    )
                    return ExecutionResult(
                        order_id="ticker_unavailable",
                        symbol=decision.symbol,
                        side=side,
                        order_type="market",
                        quantity=0,
                        price=0,
                        status=OrderStatus.REJECTED,
                        raw_response={
                            "error": "OKX 原生行情不可用，系统已在提交前拦截，未向 OKX 发送开仓订单。",
                            "execution_blocker": "okx_native_ticker_unavailable",
                            "system_pre_submit_rejection": True,
                            "okx_rejection": False,
                            "okx_symbol": okx_symbol,
                            "raw_error": error_text,
                        },
                    )
                logger.warning(
                    "OKX native ticker unavailable for exit; using position snapshot price",
                    symbol=decision.symbol,
                    okx_symbol=okx_symbol,
                    error=safe_error_text(exc),
                )
            price = self._safe_float(ticker.get("last"), 0.0)
            market = await self._market_for_symbol(okx_symbol, app_symbol=decision.symbol)
            if price <= 0 and decision.is_exit:
                target_price_side = "long" if decision.action == Action.CLOSE_LONG else "short"
                exit_position_snapshot = await self.get_positions_strict(decision.symbol)
                for position in exit_position_snapshot:
                    if position.get("side") != target_price_side:
                        continue
                    info = position.get("info") or {}
                    price = (
                        self._safe_float(position.get("markPrice"), 0.0)
                        or self._safe_float(info.get("markPx"), 0.0)
                        or self._safe_float(position.get("lastPrice"), 0.0)
                        or self._safe_float(info.get("last"), 0.0)
                        or self._safe_float(position.get("entryPrice"), 0.0)
                        or self._safe_float(info.get("avgPx"), 0.0)
                    )
                    if price > 0:
                        break
            contract_size = self._contract_size(market)
            order_quantity = 0.0
            base_quantity = 0.0
            order_resize_note = None
            market_order_size_adjustment = None
            target_side = None
            position_side = None
            pre_exit_contracts = 0.0
            requested_exit_contracts = 0.0
            requested_exit_fraction = 1.0
            exit_order_replace_note = None
            cancelled_close: ExecutionResult | None = None

            if decision.is_entry:
                order_quantity, base_quantity = self._entry_order_amount(
                    ccxt,
                    market,
                    position_value,
                    price,
                    balance,
                    decision.suggested_leverage,
                    reference_price=price,
                    authorized_fill_ceiling_usdt=self._sizing_fill_ceiling(decision),
                )
                okx_order_rules = self._entry_order_rule_snapshot(
                    market,
                    price=price,
                    balance=balance,
                    leverage=decision.suggested_leverage,
                    planned_notional_usdt=position_value,
                    final_contracts=order_quantity,
                    authorized_fill_ceiling_usdt=self._sizing_fill_ceiling(decision),
                )
            else:
                okx_order_rules = {}

            if order_quantity <= 0 and decision.is_entry and position_value <= 0:
                min_notional = self._minimum_order_notional(market, price)
                affordable_notional = balance * max(float(decision.suggested_leverage or 1.0), 1.0)
                return ExecutionResult(
                    order_id="rejected",
                    symbol=decision.symbol,
                    side=side,
                    order_type="market",
                    quantity=0,
                    price=price,
                    status=OrderStatus.REJECTED,
                    raw_response={
                        "error": (
                            "该交易对的 OKX 最小下单张数超过当前可用余额或风险预算，"
                            "系统已在提交前拦截，未向 OKX 发送无效订单。"
                        ),
                        "execution_blocker": "system_pre_submit_order_rule",
                        "system_pre_submit_rejection": True,
                        "okx_rejection": False,
                        "okx_symbol": okx_symbol,
                        "contract_size": contract_size,
                        "okx_order_rules": okx_order_rules,
                        "okx_min_order_notional_usdt": round(min_notional, 8),
                        "affordable_notional_usdt": round(affordable_notional, 8),
                        "planned_order_notional_usdt": round(position_value, 8),
                    },
                )

            if decision.is_entry:
                existing_entry = await self._find_active_entry_order(ccxt, okx_symbol, side)
                if existing_entry:
                    existing_entry = await self._finalize_partial_entry_order(
                        ccxt,
                        existing_entry,
                        okx_symbol,
                    )
                    info = existing_entry.get("info") or {}
                    order_id = str(existing_entry.get("id") or info.get("ordId") or "")
                    filled_contracts = self._safe_float(
                        existing_entry.get("filled") or info.get("accFillSz"),
                        0.0,
                    )
                    amount_contracts = self._safe_float(
                        existing_entry.get("amount") or info.get("sz"),
                        order_quantity,
                    )
                    remaining_contracts = max(amount_contracts - filled_contracts, 0.0)
                    status = self._order_status_from_ccxt(
                        existing_entry.get("status") or info.get("state")
                    )
                    if filled_contracts > 0 and status in {OrderStatus.OPEN, OrderStatus.PENDING}:
                        status = OrderStatus.PARTIAL
                    execution_price = float(
                        existing_entry.get("average") or existing_entry.get("price") or price or 0
                    )
                    return ExecutionResult(
                        order_id=order_id or "entry_tracking",
                        symbol=decision.symbol,
                        side=side,
                        order_type="market",
                        quantity=filled_contracts * contract_size if filled_contracts > 0 else 0.0,
                        price=execution_price,
                        status=status,
                        fee=self._order_fee_cost(existing_entry),
                        exchange_order_id=order_id or None,
                        timestamp=datetime.now(UTC),
                        raw_response={
                            **existing_entry,
                            "entry_tracking": True,
                            "existing_entry_order": True,
                            "entry_recovery_only": filled_contracts > 0,
                            "do_not_persist_order": True,
                            "message": (
                                "OKX 已有同方向开仓委托正在挂单或追单，系统不会重复提交新的开仓单；"
                                "成交后会由 OKX 仓位同步写入本地持仓。"
                            ),
                            "request_params": {"tdMode": "cross"},
                            "okx_symbol": okx_symbol,
                            "contract_size": contract_size,
                            "order_contracts": amount_contracts,
                            "filled_contracts": filled_contracts,
                            "remaining_contracts": remaining_contracts,
                            "planned_order_contracts": order_quantity,
                            "planned_base_quantity": base_quantity,
                            "okx_order_rules": okx_order_rules,
                        },
                    )

            # For closing positions, get the actual position size
            if decision.is_exit:
                positions = exit_position_snapshot or await self.get_positions_strict(
                    decision.symbol
                )
                exit_position_snapshot = positions
                target_side = "long" if decision.action == Action.CLOSE_LONG else "short"
                matching = [
                    p
                    for p in positions
                    if self._position_matches_exit_side(
                        p,
                        target_side,
                        decision_symbol=decision.symbol,
                    )
                ]
                if matching:
                    pre_exit_contracts = self._position_contracts(matching[0])
                    manual_close = bool(
                        isinstance(decision.raw_response, dict)
                        and decision.raw_response.get("manual_close")
                    )
                    min_exit_fraction = 1e-9 if manual_close else 0.05
                    requested_exit_fraction = min(
                        max(float(decision.position_size_pct or 1.0), min_exit_fraction),
                        1.0,
                    )
                    order_quantity = pre_exit_contracts * requested_exit_fraction
                    amount_min = self._amount_min(market)
                    order_quantity = self._normalize_order_contracts(
                        ccxt, market, order_quantity, amount_min
                    )
                    if amount_min > 0 and order_quantity > pre_exit_contracts:
                        order_quantity = pre_exit_contracts
                    if order_quantity <= 0:
                        return ExecutionResult(
                            order_id="rejected",
                            symbol=decision.symbol,
                            side=side,
                            order_type="market",
                            quantity=0,
                            price=price,
                            status=OrderStatus.REJECTED,
                            raw_response={"error": "平仓数量低于 OKX 最小合约数量，未提交订单。"},
                        )
                    requested_exit_contracts = min(order_quantity, pre_exit_contracts)
                    base_quantity = order_quantity * contract_size
                    position_side = self._okx_position_side(matching[0], target_side)
                else:
                    diagnostics = self._exit_position_mismatch_diagnostics(
                        positions,
                        decision_symbol=decision.symbol,
                        okx_symbol=okx_symbol,
                        target_side=target_side,
                        exit_side=side,
                        source="pre_submit_position_lookup",
                    )
                    return ExecutionResult(
                        order_id="no_position",
                        symbol=decision.symbol,
                        side=side,
                        order_type="market",
                        quantity=0,
                        price=price,
                        status=OrderStatus.REJECTED,
                        raw_response={
                            "okx_exit_position_mismatch": diagnostics,
                            "error": "OKX 当前没有对应方向的可平仓位，本轮未提交平仓订单。",
                        },
                    )

                existing_exit = await self._find_active_exit_order(ccxt, okx_symbol, side)
                if not existing_exit and self.executor_mode == "paper":
                    raw = decision.raw_response if isinstance(decision.raw_response, dict) else {}
                    pending_id = str(raw.get("pending_native_close_order_id") or "")
                    if pending_id:
                        cancelled_close = await self._confirmed_native_close_cancellation(
                            ccxt=ccxt,
                            order_id=pending_id,
                            symbol=decision.symbol,
                            side=side,
                            position_side=position_side,
                            price=price,
                            remaining_contracts=pre_exit_contracts,
                        )
                        if cancelled_close is None:
                            return ExecutionResult(
                                order_id=pending_id, exchange_order_id=pending_id,
                                symbol=decision.symbol, side=side, order_type="market",
                                quantity=0.0, price=price, status=OrderStatus.OPEN,
                                raw_response={
                                    "exit_tracking": True,
                                    "do_not_persist_order": True,
                                    "message": "原平仓单的终态或成交数量仍待确认，本轮未提交新单。",
                                },
                            )
                if existing_exit:
                    info = existing_exit.get("info") or {}
                    order_id = str(existing_exit.get("id") or info.get("ordId") or "")
                    filled_contracts = self._safe_float(
                        existing_exit.get("filled") or info.get("accFillSz"),
                        0.0,
                    )
                    amount_contracts = self._safe_float(
                        existing_exit.get("amount") or info.get("sz"),
                        order_quantity,
                    )
                    remaining_contracts = max(amount_contracts - filled_contracts, 0.0)
                    order_status = self._order_status_from_ccxt(
                        existing_exit.get("status") or info.get("state")
                    )
                    if filled_contracts > 0 and order_status in {
                        OrderStatus.OPEN,
                        OrderStatus.PENDING,
                    }:
                        order_status = OrderStatus.PARTIAL
                    execution_price = float(
                        existing_exit.get("average") or existing_exit.get("price") or price or 0
                    )
                    order_age = self._order_age_seconds(existing_exit)
                    market_exit_order = (
                        str(info.get("ordType") or existing_exit.get("type") or "").lower()
                        == "market"
                    )
                    stale_market_exit = (
                        market_exit_order
                        and order_age >= EXIT_ORDER_REPLACE_AFTER_SECONDS
                    )
                    exit_liquidity: dict[str, Any] = {}
                    if stale_market_exit:
                        exit_liquidity = await self._pending_exit_liquidity(decision.symbol, side)
                    liquidity_blocked = exit_liquidity.get("blocked") is True
                    executable_liquidity_confirmed = (
                        exit_liquidity.get("blocked") is False
                        and exit_liquidity.get("source") == "okx_execution_market"
                    )
                    if (
                        not (fast_profit_lock or preserve_pending_exit)
                        and order_id and order_age >= EXIT_ORDER_REPLACE_AFTER_SECONDS
                        and (
                            not stale_market_exit
                            or executable_liquidity_confirmed
                        )
                    ):
                        cancel_result = await self._cancel_stale_exit_order(
                            ccxt,
                            existing_exit,
                            okx_symbol,
                            order_id,
                            order_age,
                        )
                        if cancel_result.get("cancel_success") and market_exit_order:
                            await asyncio.sleep(0.5)
                            confirmed_cancellation = await self._verified_exit_cancellation(
                                ccxt=ccxt,
                                order_id=order_id,
                                symbol=decision.symbol,
                                side=side,
                                position_side=position_side,
                                expected_filled_contracts=filled_contracts,
                            )
                            if confirmed_cancellation is None or await self._find_active_exit_order(
                                ccxt, okx_symbol, side,
                            ):
                                cancel_result = {
                                    "cancel_success": False,
                                    "cancel_error": "OKX exit cancellation or remaining orders not confirmed",
                                }
                        if not cancel_result.get("cancel_success"):
                            return ExecutionResult(
                                order_id=order_id or "exit_tracking",
                                symbol=decision.symbol,
                                side=side,
                                order_type="market",
                                quantity=0.0,
                                price=execution_price,
                                status=order_status,
                                fee=self._order_fee_cost(existing_exit),
                                exchange_order_id=order_id or None,
                                timestamp=datetime.now(UTC),
                                raw_response={
                                    **existing_exit,
                                    "exit_tracking": True,
                                    "existing_exit_order": True,
                                    "exit_replace_attempted": True,
                                    "exit_replace_after_seconds": EXIT_ORDER_REPLACE_AFTER_SECONDS,
                                    "exit_order_age_seconds": order_age,
                                    "cancel_success": False,
                                    "cancel_error": cancel_result.get("cancel_error"),
                                    "message": (
                                        f"OKX 已有平仓委托挂单约 {order_age:.0f} 秒仍未完成，"
                                        "系统尝试撤单重提，但 OKX 未确认撤单成功。为避免重复平仓，本轮不再提交第二张平仓单；"
                                        "下一轮会继续检查该委托和仓位状态。"
                                    ),
                                    "request_params": {"tdMode": "cross", "reduceOnly": True},
                                    "okx_symbol": okx_symbol,
                                    "contract_size": contract_size,
                                    "order_contracts": amount_contracts,
                                    "filled_contracts": filled_contracts,
                                    "remaining_contracts": remaining_contracts,
                                    "position_contracts_before": pre_exit_contracts,
                                    "position_contracts_after": pre_exit_contracts,
                                },
                            )

                        if not market_exit_order:
                            await asyncio.sleep(0.5)
                        positions = await self.get_positions_strict(decision.symbol)
                        matching = [
                            p
                            for p in positions
                            if self._position_matches_exit_side(
                                p,
                                target_side,
                                decision_symbol=decision.symbol,
                            )
                        ]
                        if not matching:
                            return ExecutionResult(
                                order_id=order_id,
                                symbol=decision.symbol,
                                side=side,
                                order_type="market",
                                quantity=filled_contracts * contract_size,
                                price=execution_price,
                                status=OrderStatus.FILLED,
                                fee=self._order_fee_cost(existing_exit),
                                exchange_order_id=order_id,
                                timestamp=datetime.now(UTC),
                                raw_response={
                                    **existing_exit,
                                    "exit_tracking": True,
                                    "exit_replace_attempted": True,
                                    "cancel_success": True,
                                    "message": "OKX 原平仓委托已撤销或成交，当前已没有对应方向仓位；本地等待同步确认即可。",
                                    "okx_symbol": okx_symbol,
                                    "contract_size": contract_size,
                                    "filled_contracts": filled_contracts,
                                    "position_contracts_before": pre_exit_contracts,
                                    "position_contracts_after": 0.0,
                                    "remaining_contracts": 0.0,
                                },
                            )

                        pre_exit_contracts = self._position_contracts(matching[0])
                        position_side = self._okx_position_side(matching[0], target_side)
                        leftover_contracts = max(amount_contracts - filled_contracts, 0.0)
                        if requested_exit_fraction >= 0.999:
                            order_quantity = pre_exit_contracts
                        elif leftover_contracts > 0:
                            order_quantity = min(pre_exit_contracts, leftover_contracts)
                        else:
                            order_quantity = pre_exit_contracts * requested_exit_fraction
                        order_quantity = self._normalize_order_contracts(
                            ccxt, market, order_quantity, amount_min
                        )
                        if amount_min > 0 and order_quantity > pre_exit_contracts:
                            order_quantity = pre_exit_contracts
                        if order_quantity <= 0:
                            return ExecutionResult(
                                order_id=order_id,
                                symbol=decision.symbol,
                                side=side,
                                order_type="market",
                                quantity=0.0,
                                price=execution_price,
                                status=OrderStatus.REJECTED,
                                fee=self._order_fee_cost(existing_exit),
                                exchange_order_id=order_id,
                                timestamp=datetime.now(UTC),
                                raw_response={
                                    **existing_exit,
                                    "exit_tracking": True,
                                    "exit_replace_attempted": True,
                                    "cancel_success": True,
                                    "error": "OKX 原平仓委托已撤销，但刷新后剩余可平数量低于最小下单数量，本轮未重新提交。",
                                    "okx_symbol": okx_symbol,
                                    "contract_size": contract_size,
                                    "filled_contracts": filled_contracts,
                                    "remaining_contracts": pre_exit_contracts,
                                },
                            )
                        base_quantity = order_quantity * contract_size
                        requested_exit_contracts = min(order_quantity, pre_exit_contracts)
                        exit_order_replace_note = (
                            f"OKX 原平仓委托 {order_id} 已挂单约 {order_age:.0f} 秒仍未完成，"
                            "系统已先撤掉旧委托，并按最新剩余仓位重新提交 reduce-only 市价平仓。"
                        )
                    else:
                        wait_seconds = max(EXIT_ORDER_REPLACE_AFTER_SECONDS - order_age, 0.0)
                        wait_note = (
                            f"OKX 已有平仓订单正在追单或部分成交，已等待约 {order_age:.0f} 秒；"
                            f"约 {wait_seconds:.0f} 秒后，将重新核对委托和剩余仓位。"
                        )
                        if preserve_pending_exit:
                            wait_note = "OKX 已有平仓委托，盈利减仓不会撤销或替换该委托。"
                        if liquidity_blocked:
                            wait_note = (
                                "OKX 执行盘在允许价格范围内暂无对手盘，市价平仓尚未成交。"
                                "系统保留原 reduce-only 委托并继续检查行情和成交，"
                                "不再反复撤销同一笔未成交委托。"
                            )
                        elif stale_market_exit and not executable_liquidity_confirmed:
                            wait_note = "OKX 执行盘口或价格限制数据暂不可用，继续追踪原只减仓委托。"
                        return ExecutionResult(
                            order_id=order_id or "exit_tracking",
                            symbol=decision.symbol,
                            side=side,
                            order_type="market",
                            quantity=0.0,
                            price=execution_price,
                            status=order_status,
                            fee=self._order_fee_cost(existing_exit),
                            exchange_order_id=order_id or None,
                            timestamp=datetime.now(UTC),
                            raw_response={
                                **existing_exit,
                                "exit_tracking": True,
                                "existing_exit_order": True,
                                "exit_liquidity": exit_liquidity,
                                "execution_blocker": (
                                    "okx_exit_price_limit_liquidity"
                                    if liquidity_blocked
                                    else "okx_exit_execution_quote_unavailable"
                                    if stale_market_exit and not executable_liquidity_confirmed
                                    else None
                                ),
                                "exit_replace_after_seconds": EXIT_ORDER_REPLACE_AFTER_SECONDS,
                                "exit_order_age_seconds": order_age,
                                "message": wait_note,
                                "request_params": {"tdMode": "cross", "reduceOnly": True},
                                "okx_symbol": okx_symbol,
                                "contract_size": contract_size,
                                "order_contracts": amount_contracts,
                                "filled_contracts": filled_contracts,
                                "remaining_contracts": remaining_contracts,
                                "position_contracts_before": pre_exit_contracts,
                                "position_contracts_after": pre_exit_contracts,
                            },
                        )
            params: dict[str, Any] = {"tdMode": "cross"}
            if decision.is_entry:
                raw = decision.raw_response if isinstance(decision.raw_response, dict) else {}
                identity = (
                    raw.get("normal_paper_order_identity")
                    if isinstance(raw.get("normal_paper_order_identity"), dict)
                    else {}
                )
                identity_reasons = normal_paper_order_identity_reasons(
                    identity,
                    decision_id=identity.get("decision_id"),
                    contract=raw.get("normal_paper_trade"),
                )
                client_order_id = str(identity.get("client_order_id") or "").strip()
                if not identity_reasons and client_order_id:
                    params["clOrdId"] = client_order_id
                quantity_leverage = self._safe_float(decision.suggested_leverage, 1.0)
                leverage_check = await self._set_leverage_if_needed(decision)
                if not leverage_check.get("ok"):
                    return ExecutionResult(
                        order_id="rejected",
                        symbol=decision.symbol,
                        side=side,
                        order_type="market",
                        quantity=0,
                        price=price,
                        status=OrderStatus.REJECTED,
                        raw_response={
                            "error": leverage_check.get("error")
                            or "OKX 杠杆设置失败，本次未开仓。",
                            "leverage_check": leverage_check,
                            "okx_symbol": okx_symbol,
                            "contract_size": contract_size,
                            "planned_order_contracts": order_quantity,
                            "planned_base_quantity": base_quantity,
                            "okx_order_rules": okx_order_rules,
                        },
                    )
                actual_leverage = self._safe_float(
                    leverage_check.get("actual_leverage")
                    or leverage_check.get("target_leverage")
                    or decision.suggested_leverage,
                    decision.suggested_leverage,
                )
                if actual_leverage > 0 and abs(actual_leverage - quantity_leverage) > 1e-9:
                    decision.suggested_leverage = actual_leverage
                    sizing = (
                        decision.raw_response.get("profit_risk_sizing")
                        if isinstance(decision.raw_response, dict)
                        else {}
                    )
                    sizing = sizing if isinstance(sizing, dict) else {}
                    position_value = max(
                        self._safe_float(sizing.get("final_notional_usdt"), 0.0),
                        0.0,
                    )
                    order_quantity, base_quantity = self._entry_order_amount(
                        ccxt,
                        market,
                        position_value,
                        price,
                        balance,
                        decision.suggested_leverage,
                        reference_price=price,
                        authorized_fill_ceiling_usdt=self._sizing_fill_ceiling(decision),
                    )
                    okx_order_rules = self._entry_order_rule_snapshot(
                        market,
                        price=price,
                        balance=balance,
                        leverage=decision.suggested_leverage,
                        planned_notional_usdt=position_value,
                        final_contracts=order_quantity,
                        authorized_fill_ceiling_usdt=self._sizing_fill_ceiling(decision),
                    )
                    if order_quantity <= 0:
                        return ExecutionResult(
                            order_id="rejected",
                            symbol=decision.symbol,
                            side=side,
                            order_type="market",
                            quantity=0,
                            price=price,
                            status=OrderStatus.REJECTED,
                            raw_response={
                                "error": (
                                    "杠杆按 OKX 上限回退后，该交易对最小下单张数仍超过当前可用余额或风险预算，"
                                    "系统已在提交前拦截，未向 OKX 发送无效订单。"
                                ),
                                "execution_blocker": "system_pre_submit_order_rule",
                                "system_pre_submit_rejection": True,
                                "okx_rejection": False,
                                "leverage_check": leverage_check,
                                "okx_symbol": okx_symbol,
                                "contract_size": contract_size,
                                "planned_order_contracts": order_quantity,
                                "planned_base_quantity": base_quantity,
                                "okx_min_order_notional_usdt": round(
                                    self._safe_float(
                                        okx_order_rules.get("min_notional_usdt"),
                                        0.0,
                                    ),
                                    8,
                                ),
                                "affordable_notional_usdt": round(
                                    self._safe_float(
                                        okx_order_rules.get("affordable_notional_usdt"),
                                        0.0,
                                    ),
                                    8,
                                ),
                                "planned_order_notional_usdt": round(
                                    max(base_quantity, 0.0) * max(price, 0.0),
                                    8,
                                ),
                                "okx_order_rules": okx_order_rules,
                            },
                        )
                previous_price = price
                try:
                    submit_ticker, submit_price_limit, entry_exit_liquidity = await asyncio.gather(
                        self._fetch_native_ticker(decision.symbol),
                        self._fetch_native_price_limit(decision.symbol),
                        self._pending_exit_liquidity(
                            decision.symbol, "sell" if side == "buy" else "buy"
                        ),
                    )
                    analysis_submit_price = self._safe_float(submit_ticker.get("last"), 0.0)
                    submit_quote_source = "okx_native_ticker_immediately_before_submit"
                    execution_bid = self._safe_float(entry_exit_liquidity.get("best_bid"))
                    execution_ask = self._safe_float(entry_exit_liquidity.get("best_ask"))
                    if 0 < execution_bid <= execution_ask:
                        # Protection and size must share the venue that will fill
                        # this entry; a public/demo basis can distort both exits.
                        submit_ticker = {
                            **submit_ticker,
                            "last": execution_ask if side == "buy" else execution_bid,
                            "bid": execution_bid,
                            "ask": execution_ask,
                            "timestamp": entry_exit_liquidity["quote_timestamp_ms"],
                        }
                        submit_price_limit = entry_exit_liquidity["price_limits"]
                        submit_quote_source = "okx_execution_order_book_immediately_before_submit"
                    elif isinstance(ccxt, OkxPerpetualSdkExchange):
                        raise ExchangeAPIError("OKX fresh execution order book or price limits unavailable")
                except Exception as exc:
                    error_text = safe_error_text(exc)
                    logger.warning(
                        "OKX native execution quote unavailable immediately before entry submit",
                        symbol=decision.symbol,
                        okx_symbol=okx_symbol,
                        error=error_text,
                    )
                    return ExecutionResult(
                        order_id="ticker_unavailable",
                        symbol=decision.symbol,
                        side=side,
                        order_type="market",
                        quantity=0,
                        price=previous_price,
                        status=OrderStatus.REJECTED,
                        raw_response={
                            "error": (
                                "OKX 提交前最新行情不可用，系统已在本地拒绝开仓，"
                                "未发送主订单或保护单。"
                            ),
                            "execution_blocker": "okx_pre_submit_execution_quote_unavailable",
                            "system_pre_submit_rejection": True,
                            "okx_rejection": False,
                            "okx_symbol": okx_symbol,
                            "raw_error": error_text,
                        },
                    )
                price = self._safe_float(submit_ticker.get("last"), 0.0)
                ticker = {**submit_ticker, **submit_price_limit}
                okx_order_rules["entry_exit_liquidity"] = entry_exit_liquidity
                if entry_exit_liquidity.get("blocked") is True:
                    return ExecutionResult(
                        order_id="entry_exit_liquidity_blocked",
                        symbol=decision.symbol,
                        side=side,
                        order_type="market",
                        quantity=0.0,
                        price=price,
                        status=OrderStatus.REJECTED,
                        raw_response={
                            "error": (
                                "OKX 执行盘口的反向平仓报价已超出交易所限价，"
                                "本次开仓已在提交前拦截，避免进入无法及时退出的仓位。"
                            ),
                            "execution_blocker": "okx_entry_exit_price_limit_liquidity",
                            "system_pre_submit_rejection": True,
                            "okx_rejection": False,
                            "okx_symbol": okx_symbol,
                            "entry_exit_liquidity": entry_exit_liquidity,
                            "okx_order_rules": okx_order_rules,
                        },
                    )
                sizing = (
                    decision.raw_response.get("profit_risk_sizing")
                    if isinstance(decision.raw_response, dict)
                    else {}
                )
                sizing = sizing if isinstance(sizing, dict) else {}
                risk_facts_provenance = sizing.get("exchange_risk_facts_provenance")
                risk_facts_provenance = (
                    risk_facts_provenance
                    if isinstance(risk_facts_provenance, dict)
                    else {}
                )
                instrument_recheck_required = bool(
                    risk_facts_provenance.get("entry_instrument_recheck_required")
                    or sizing.get("entry_instrument_recheck_required")
                )
                if instrument_recheck_required:
                    try:
                        final_instrument_probe = await self.entry_instrument_availability(
                            decision.symbol,
                            okx_symbol=okx_symbol,
                            force=True,
                        )
                    except Exception as exc:
                        final_instrument_probe = {
                            "available": None,
                            "reason": "okx_pre_submit_entry_instrument_recheck_failed",
                            "error": safe_error_text(exc, limit=220),
                        }
                    okx_order_rules["entry_instrument_recheck"] = final_instrument_probe
                    if final_instrument_probe.get("available") is not True:
                        return ExecutionResult(
                            order_id="entry_instrument_recheck_failed",
                            symbol=decision.symbol,
                            side=side,
                            order_type="market",
                            quantity=0.0,
                            price=price,
                            status=OrderStatus.REJECTED,
                            raw_response={
                                "error": (
                                    "OKX 开仓合约在最终提交前未能完成账户环境复核，"
                                    "本次不发送订单，下一轮重新获取事实。"
                                ),
                                "execution_blocker": (
                                    "okx_pre_submit_entry_instrument_recheck"
                                ),
                                "system_pre_submit_rejection": True,
                                "okx_rejection": False,
                                "okx_symbol": okx_symbol,
                                "entry_instrument_recheck_required": True,
                                "entry_instrument_recheck": final_instrument_probe,
                                "okx_order_rules": okx_order_rules,
                            },
                        )
                fill_risk_price = self._entry_market_fill_risk_price(
                    side=side,
                    reference_price=price,
                    price_limit=submit_price_limit,
                )
                stop_loss_px, take_profit_px = self._attached_sl_tp_prices(
                    decision, price, ticker=ticker
                )
                protection = self._format_attached_sl_tp_prices(
                    ccxt, okx_symbol, decision, stop_loss_px, take_profit_px, price
                )
                if not protection.get("ok"):
                    return ExecutionResult(
                        order_id="rejected",
                        symbol=decision.symbol,
                        side=side,
                        order_type="market",
                        quantity=0,
                        price=price,
                        status=OrderStatus.REJECTED,
                        raw_response=protection,
                    )
                def bind_entry_limit(risk_limit: float | None = None) -> ExecutionResult | None:
                    execution_price_guard = paper_entry_execution_price_limit(
                        decision, self.executor_mode,
                        latest_price=price,
                        tick_size=self._market_info_float(market, "tickSz", "price_tick"),
                        protection=protection,
                        price_limit=submit_price_limit,
                        risk_limit=risk_limit,
                    )
                    if execution_price_guard is not None or risk_limit is not None:
                        if not execution_price_guard or execution_price_guard.get("eligible") is not True:
                            return ExecutionResult(
                                order_id="entry_return_budget_consumed", symbol=decision.symbol,
                                side=side, order_type="limit", quantity=0.0, price=price,
                                status=OrderStatus.REJECTED,
                                raw_response={
                                    "execution_blocker": "entry_execution_return_budget",
                                    "system_pre_submit_rejection": True,
                                    "okx_rejection": False,
                                    "entry_execution_price_check": execution_price_guard,
                                    "error": "最终执行报价不满足收益预算或止盈止损价格关系，或价格证据不完整，未提交订单。",
                                },
                            )
                        if (
                            self.executor_mode == "paper"
                            and sizing.get("execution_scope") == "paper_only"
                            and sizing.get("paper_training_entry_mode") is True
                        ):
                            execution_price_guard["verify_training_mark"] = True
                        params["entry_execution_price_check"] = execution_price_guard
                    return None

                rejection = bind_entry_limit()
                if rejection is None:
                    bounded_entry_limit = params.get("entry_execution_price_check", {}).get(
                        "limit_price"
                    )
                else:
                    # Only the size-dependent edge may be reconsidered. This is a
                    # stop-risk bound, NOT an order price or a submission permit.
                    failed_quote = rejection.raw_response.get("entry_execution_price_check") or {}
                    cost = sizing.get("execution_cost") or {}
                    if not (
                        self.executor_mode == "paper"
                        and sizing.get("execution_scope") == "paper_only"
                        and sizing.get("paper_training_entry_mode") is True
                        and sizing.get("training_quote_fingerprint")
                        and isinstance(cost, dict)
                        and cost.get("order_size_complete") is True
                        and cost.get("order_side") == ("long" if side == "buy" else "short")
                        and failed_quote.get("reason") == "paper_execution_quote_consumed_return_budget"
                    ):
                        return rejection
                    # Reserve only the nearest executable tick. The mandatory
                    # final check below intersects it with the repriced edge;
                    # an unchanged or insufficient quote will still be rejected.
                    tick = Decimal(str(self._market_info_float(market, "tickSz", "price_tick")))
                    if not tick.is_finite() or tick <= 0 or price <= 0:
                        return rejection
                    ticks = (Decimal(str(price)) / tick).to_integral_value(
                        rounding=ROUND_CEILING if side == "buy" else ROUND_FLOOR,
                    )
                    bounded_entry_limit = float(ticks * tick)
                    if bounded_entry_limit <= 0:
                        return rejection
                # The final bind (including 51004 retries) cannot widen this buy
                # limit. A sell limit is a floor, so retain the exchange ceiling.
                if (
                    side == "buy"
                    and self.executor_mode == "paper"
                    and sizing.get("execution_scope") == "paper_only"
                    and sizing.get("paper_training_entry_mode") is True
                    and sizing.get("training_quote_fingerprint")
                    and bounded_entry_limit is not None
                    and 0 < price <= bounded_entry_limit < fill_risk_price
                ):
                    fill_risk_price = bounded_entry_limit
                protection_risk = self._entry_protection_risk(
                    decision=decision,
                    side=side,
                    reference_price=price,
                    price_limit=submit_price_limit,
                    stop_loss_price=self._safe_float(protection["stop_loss_price"]),
                    planned_notional_usdt=position_value,
                    bounded_entry_limit=bounded_entry_limit,
                )
                position_value = protection_risk["maximum_notional_usdt"]
                minimum_contracts = self._amount_min(market)
                minimum_price = max(price, fill_risk_price, 0.0)
                minimum_notional = (
                    minimum_contracts * contract_size * minimum_price
                    if minimum_contracts > 0 and contract_size > 0 and minimum_price > 0
                    else 0.0
                )
                minimum_refresh = uplift_profit_risk_sizing_to_exchange_minimum(
                    decision,
                    minimum_notional_usdt=minimum_notional,
                    available_margin_usdt=balance,
                    leverage=decision.suggested_leverage,
                    source="okx_pre_submit_current_minimum",
                    execution_facts={
                        "okx_symbol": okx_symbol,
                        "price": price,
                        "fill_risk_price": fill_risk_price,
                        "contract_size": contract_size,
                        "minimum_contracts": minimum_contracts,
                        "protection_risk": protection_risk,
                    },
                )
                if minimum_refresh.get("eligible") and minimum_refresh.get("changed"):
                    protection_risk = self._entry_protection_risk(
                        decision=decision,
                        side=side,
                        reference_price=price,
                        price_limit=submit_price_limit,
                        stop_loss_price=self._safe_float(protection["stop_loss_price"]),
                        planned_notional_usdt=self._safe_float(
                            minimum_refresh["sizing"].get("final_notional_usdt"), 0.0,
                        ),
                        bounded_entry_limit=bounded_entry_limit,
                    )
                    position_value = protection_risk["maximum_notional_usdt"]
                protection_reconciliation = reconcile_profit_risk_sizing(
                    decision,
                    final_notional_usdt=position_value,
                    final_leverage=decision.suggested_leverage,
                    source="okx_pre_submit_protection_risk",
                    execution_facts={
                        "okx_symbol": okx_symbol,
                        "price": price,
                        "fill_risk_price": fill_risk_price,
                        "protection_risk": protection_risk,
                        "okx_order_rules": {"min_notional_usdt": minimum_notional},
                    },
                )
                if protection_reconciliation.get("eligible") is not True:
                    return ExecutionResult(
                        order_id="risk_contract_rejected",
                        symbol=decision.symbol,
                        side=side,
                        order_type="market",
                        quantity=0.0,
                        price=price,
                        status=OrderStatus.REJECTED,
                        raw_response={
                            "error": (
                                "当前保护止损和价格带下，最小合约不能满足已批准的风险预算；"
                                "风险合同已更新，系统未提交订单。"
                            ),
                            "execution_blocker": "execution_protection_risk_refresh",
                            "system_pre_submit_rejection": True,
                            "okx_rejection": False,
                            "protection_reconciliation": protection_reconciliation,
                            "okx_symbol": okx_symbol,
                            "okx_order_rules": okx_order_rules,
                        },
                    )
                if minimum_refresh.get("eligible") is not True:
                    return ExecutionResult(
                        order_id="risk_contract_rejected",
                        symbol=decision.symbol,
                        side=side,
                        order_type="market",
                        quantity=0.0,
                        price=price,
                        status=OrderStatus.REJECTED,
                        raw_response={
                            "error": (
                                "当前 OKX 最小下单名义金额已高于旧排队计划，"
                                "且不能在现有风险预算内合法补齐；系统未提交订单。"
                            ),
                            "execution_blocker": "execution_minimum_contract_refresh",
                            "system_pre_submit_rejection": True,
                            "okx_rejection": False,
                            "minimum_refresh": minimum_refresh,
                            "okx_symbol": okx_symbol,
                            "okx_order_rules": okx_order_rules,
                        },
                    )
                order_quantity, base_quantity = self._entry_order_amount(
                    ccxt,
                    market,
                    position_value,
                    fill_risk_price,
                    balance,
                    decision.suggested_leverage,
                    reference_price=price,
                    authorized_fill_ceiling_usdt=self._sizing_fill_ceiling(decision),
                )
                okx_order_rules = self._entry_order_rule_snapshot(
                    market,
                    price=price,
                    balance=balance,
                    leverage=decision.suggested_leverage,
                    planned_notional_usdt=position_value,
                    final_contracts=order_quantity,
                    fill_risk_price=fill_risk_price,
                    authorized_fill_ceiling_usdt=self._sizing_fill_ceiling(decision),
                )
                okx_order_rules["entry_exit_liquidity"] = entry_exit_liquidity
                okx_order_rules["pre_submit_price_refresh"] = {
                    "source": submit_quote_source,
                    "previous_price": round(previous_price, 12),
                    "analysis_ticker_price": analysis_submit_price,
                    "refreshed_price": round(price, 12),
                    "source_timestamp_ms": int(submit_ticker.get("timestamp") or 0),
                    "price_limit_timestamp_ms": int(
                        submit_price_limit.get("price_limit_timestamp_ms") or 0
                    ),
                    "buy_price_limit": self._safe_float(
                        submit_price_limit.get("buy_price_limit"),
                        0.0,
                    ),
                    "sell_price_limit": self._safe_float(
                        submit_price_limit.get("sell_price_limit"),
                        0.0,
                    ),
                    "refreshed_at": datetime.now(UTC).isoformat(),
                }
                if order_quantity <= 0:
                    return ExecutionResult(
                        order_id="rejected",
                        symbol=decision.symbol,
                        side=side,
                        order_type="market",
                        quantity=0,
                        price=price,
                        status=OrderStatus.REJECTED,
                        raw_response={
                            "error": (
                                "提交前价格刷新后，最小下单张数超过当前余额或风险预算；"
                                "系统未向 OKX 发送订单。"
                            ),
                            "execution_blocker": "system_pre_submit_order_rule",
                            "system_pre_submit_rejection": True,
                            "okx_rejection": False,
                            "okx_symbol": okx_symbol,
                            "contract_size": contract_size,
                            "planned_order_contracts": order_quantity,
                            "planned_base_quantity": base_quantity,
                            "okx_min_order_notional_usdt": round(
                                self._safe_float(
                                    okx_order_rules.get("min_notional_usdt"),
                                    0.0,
                                ),
                                8,
                            ),
                            "affordable_notional_usdt": round(
                                self._safe_float(
                                    okx_order_rules.get("affordable_notional_usdt"),
                                    0.0,
                                ),
                                8,
                            ),
                            "planned_order_notional_usdt": round(
                                max(base_quantity, 0.0) * max(price, 0.0),
                                8,
                            ),
                            "okx_order_rules": okx_order_rules,
                        },
                    )
                account_capacity = await self._fetch_account_order_capacity(
                    ccxt,
                    okx_symbol,
                    side=side,
                    force=True,
                )
                okx_order_rules["account_order_capacity"] = account_capacity
                capacity_verified = account_capacity.get("verified") is True
                account_max = self._safe_float(
                    account_capacity.get("direction_max_contracts"), 0.0
                )
                if not capacity_verified or account_max <= 0:
                    okx_order_rules["pre_submit_valid"] = False
                    direction_label = "\u505a\u591a" if side == "buy" else "\u505a\u7a7a"
                    return self._entry_market_order_size_rejection_result(
                        decision=decision,
                        side=side,
                        price=price,
                        okx_symbol=okx_symbol,
                        contract_size=contract_size,
                        order_quantity=order_quantity,
                        base_quantity=base_quantity,
                        okx_order_rules=okx_order_rules,
                        blocker=(
                            "okx_pre_submit_account_direction_capacity_zero"
                            if capacity_verified
                            else "okx_pre_submit_account_order_capacity_unavailable"
                        ),
                        error=(
                            f"OKX \u8d26\u6237\u5f53\u524d {decision.symbol} {direction_label}"
                            "\u6700\u5927\u53ef\u5f00\u6570\u91cf\u4e3a 0 \u5f20\uff0c"
                            "\u672a\u63d0\u4ea4\u8ba2\u5355\uff1b\u7cfb\u7edf\u5c06\u81ea\u52a8\u590d\u67e5\u989d\u5ea6\u3002"
                            if capacity_verified
                            else "OKX \u8d26\u6237\u65b9\u5411\u53ef\u5f00\u989d\u5ea6\u6821\u9a8c\u5931\u8d25\uff0c"
                            "\u672a\u63d0\u4ea4\u8ba2\u5355\uff0c\u7b49\u5f85\u6743\u5a01\u989d\u5ea6\u6062\u590d\u3002"
                        ),
                    )
                market_size_adjustment = self._entry_market_order_size_adjustment(
                    decision=decision,
                    side=side,
                    price=price,
                    okx_symbol=okx_symbol,
                    contract_size=contract_size,
                    order_quantity=order_quantity,
                    base_quantity=base_quantity,
                    okx_order_rules=okx_order_rules,
                )
                if isinstance(market_size_adjustment, ExecutionResult):
                    return market_size_adjustment
                if market_size_adjustment is not None:
                    order_quantity = market_size_adjustment["adjusted_order_contracts"]
                    base_quantity = market_size_adjustment["adjusted_base_quantity"]
                    market_order_size_adjustment = market_size_adjustment
                    okx_order_rules = dict(okx_order_rules)
                    okx_order_rules["final_contracts"] = round(order_quantity, 12)
                    okx_order_rules["final_base_quantity"] = round(base_quantity, 12)
                    okx_order_rules["final_notional_usdt"] = round(
                        order_quantity * contract_size * max(price, 0.0),
                        8,
                    )
                    okx_order_rules["maximum_fill_notional_usdt"] = round(
                        order_quantity * contract_size * max(fill_risk_price, 0.0),
                        8,
                    )
                    okx_order_rules["market_order_within_max_size"] = True
                    okx_order_rules["pre_submit_valid"] = True
                    okx_order_rules["market_order_size_adjustment"] = market_size_adjustment
                    order_resize_note = (
                        f"OKX 当前方向可提交上限为 {market_size_adjustment['effective_max_contracts']:g} 张，"
                        f"系统已把原计划 {market_size_adjustment['original_planned_order_contracts']:g} 张"
                        f"缩到 {order_quantity:g} 张后提交。"
                    )
                # Only a failed training return budget can reach here with a
                # rejection. Never relax the account, size or protection caps.
                if rejection is not None and self.executor_mode == "paper":
                    resize = training_return_budget_resize(
                        decision,
                        maximum_contracts=order_quantity,
                        minimum_contracts=minimum_contracts,
                        contract_step=self._amount_step(market),
                        notional_per_contract=contract_size * price,
                        limit_price=bounded_entry_limit,
                    )
                    if resize is not None:
                        order_quantity = resize["selected_contracts"]
                        base_quantity = order_quantity * contract_size
                        okx_order_rules.update(
                            self._entry_order_rule_snapshot(
                                market,
                                price=price,
                                balance=balance,
                                leverage=decision.suggested_leverage,
                                planned_notional_usdt=position_value,
                                final_contracts=order_quantity,
                                fill_risk_price=fill_risk_price,
                                authorized_fill_ceiling_usdt=self._sizing_fill_ceiling(decision),
                            )
                        )
                        okx_order_rules["training_return_budget_resize"] = resize
                        order_resize_note = (
                            f"模拟训练按费后收益预算从 {resize['original_contracts']:g} 张"
                            f"缩至 {order_quantity:g} 张，按新数量复核后提交。"
                        )
                okx_order_rules["account_order_within_max_size"] = (
                    order_quantity <= account_max
                )
                reconciled_contract = reconcile_profit_risk_sizing(
                    decision,
                    final_notional_usdt=order_quantity * contract_size * max(price, 0.0),
                    final_leverage=decision.suggested_leverage,
                    source="okx_pre_submit_order_shape",
                    execution_facts={
                        "okx_symbol": okx_symbol,
                        "price": price,
                        "contract_size": contract_size,
                        "order_contracts": order_quantity,
                        "base_quantity": base_quantity,
                        "okx_order_rules": okx_order_rules,
                        "leverage_check": leverage_check,
                        "protection_risk": protection_risk,
                    },
                )
                if reconciled_contract.get("eligible") is not True:
                    return ExecutionResult(
                        order_id="risk_contract_rejected",
                        symbol=decision.symbol,
                        side=side,
                        order_type="market",
                        quantity=0.0,
                        price=price,
                        status=OrderStatus.REJECTED,
                        raw_response={
                            "error": (
                                "The final OKX order shape does not match the authoritative "
                                "risk contract; no order was submitted."
                            ),
                            "execution_blocker": "execution_risk_contract_reconciliation",
                            "system_pre_submit_rejection": True,
                            "okx_rejection": False,
                            "reconciliation_reasons": reconciled_contract.get("reasons"),
                            "okx_order_rules": okx_order_rules,
                        },
                    )
                # Shrinking can change the fee-after edge. Never expand the
                # price range already used for the protective stop calculation.
                if bounded_entry_limit is not None:
                    rejection = bind_entry_limit(bounded_entry_limit)
                    if rejection is not None:
                        return rejection
                final_balance_snapshot = await self.get_balance_snapshot()
                final_available_margin = max(
                    self._safe_float(final_balance_snapshot.get("free"), 0.0),
                    0.0,
                )
                final_balance_error = str(final_balance_snapshot.get("error") or "").strip()
                required_margin = max(
                    self._safe_float(
                        okx_order_rules.get("maximum_fill_notional_usdt"),
                        okx_order_rules.get("final_notional_usdt"),
                    )
                    / max(self._safe_float(decision.suggested_leverage, 1.0), 1.0),
                    0.0,
                )
                okx_order_rules["final_balance_recheck"] = {
                    "available_margin_usdt": round(final_available_margin, 8),
                    "required_margin_usdt": round(required_margin, 8),
                    "checked_immediately_before_submit": True,
                    "source": "okx_native_account_balance",
                }
                if (
                    final_balance_error
                    or final_available_margin <= 0
                    or required_margin <= 0
                    or required_margin > final_available_margin + 1e-8
                ):
                    return ExecutionResult(
                        order_id="insufficient_margin",
                        symbol=decision.symbol,
                        side=side,
                        order_type="market",
                        quantity=0.0,
                        price=price,
                        status=OrderStatus.REJECTED,
                        raw_response={
                            "error": (
                                "OKX 提交前最新可用保证金不足或不可用，系统已保留模型观点，"
                                "但未发送开仓订单。"
                            ),
                            "execution_blocker": "okx_pre_submit_available_margin",
                            "system_pre_submit_rejection": True,
                            "okx_rejection": False,
                            "available_margin_usdt": round(final_available_margin, 8),
                            "required_margin_usdt": round(required_margin, 8),
                            "balance_error": final_balance_error or None,
                            "okx_order_rules": okx_order_rules,
                        },
                    )
                params["attachAlgoOrds"] = [
                    {
                        "tpTriggerPx": protection["take_profit_price"],
                        "tpOrdPx": "-1",
                        "tpTriggerPxType": "last",
                        "slTriggerPx": protection["stop_loss_price"],
                        "slOrdPx": "-1",
                        "slTriggerPxType": "last",
                    }
                ]
            elif decision.is_exit:
                if position_side:
                    params["positionSide"] = position_side
                params["reduceOnly"] = True
                raw = decision.raw_response if isinstance(decision.raw_response, dict) else {}
                if guarded_profit_lock:
                    policy = raw["dynamic_exit_policy"]
                    try:
                        fee = await self.fetch_account_fee_snapshot()
                        profit_price_limit = await self._fetch_native_price_limit(
                            decision.symbol, execution_market=True,
                        )
                        fee_rate = self._safe_float(fee.get("taker_fee_rate"), -1.0)
                        entry_price = self._safe_float(
                            matching[0].get("entryPrice")
                            or (matching[0].get("info") or {}).get("avgPx"),
                            0.0,
                        )
                        guard = profit_lock_limit(
                            side=side,
                            entry_price=entry_price,
                            quantity=pre_exit_contracts * contract_size,
                            entry_fee_usdt=self._safe_float(
                                policy.get("entry_fee_usdt", policy.get("fee_buffer_usdt")),
                                -1.0,
                            ),
                            exit_fee_rate=fee_rate,
                            tick_size=self._market_info_float(market, "tickSz", "price_tick"),
                            adverse_funding_usdt=(
                                max(-self._safe_float(policy.get("settled_funding_fee")), 0.0)
                                if policy.get("funding_fee_included") is True else 0.0
                            ),
                            price_limit=profit_price_limit,
                        )
                    except Exception as exc:
                        guard = {
                            "eligible": False,
                            "reason": "profit_lock_execution_economics_unavailable",
                            "error": safe_error_text(exc, limit=180),
                        }
                    raw["profit_lock_execution"] = guard
                    decision.raw_response = raw
                    if guard.get("eligible") is not True:
                        return ExecutionResult(
                            order_id="profit_lock_deferred", symbol=decision.symbol,
                            side=side, order_type="limit", quantity=0.0, price=price,
                            status=OrderStatus.REJECTED,
                            raw_response={
                                "execution_blocker": "profit_lock_execution_economics",
                                "system_pre_submit_rejection": True,
                                "profit_lock_execution": guard,
                                "error": "盈利减仓的成交成本无法确认，保留仓位并继续复评。",
                            },
                        )
                    params["profit_lock_execution"] = guard
                if cancelled_close is not None and not guarded_profit_lock:
                    exit_liquidity = await self._pending_exit_liquidity(decision.symbol, side)
                    cancelled_close.raw_response["exit_liquidity"] = exit_liquidity
                    if (
                        exit_liquidity.get("blocked") is not False
                        or exit_liquidity.get("source") != "okx_execution_market"
                    ):
                        cancelled_close.raw_response["execution_blocker"] = (
                            "okx_exit_price_limit_liquidity"
                            if exit_liquidity.get("blocked") is True
                            else "okx_exit_execution_quote_unavailable"
                        )
                        return cancelled_close
                    fresh_positions = await self.get_positions_strict(decision.symbol)
                    fresh_matches = [
                        position for position in fresh_positions
                        if self._position_matches_exit_side(
                            position, target_side, decision_symbol=decision.symbol,
                        )
                    ]
                    if (
                        len(fresh_matches) != 1
                        or self._position_contracts(fresh_matches[0]) != pre_exit_contracts
                        or self._okx_position_side(fresh_matches[0], target_side) != position_side
                        or await self._find_active_exit_order(ccxt, okx_symbol, side)
                    ):
                        return cancelled_close
                    order_quantity = self._clamp_exit_chunk_contracts(
                        ccxt, market, min(order_quantity, requested_exit_contracts, pre_exit_contracts),
                    )
                    if order_quantity <= 0 or order_quantity < self._amount_min(market):
                        return cancelled_close
                    params["native_close_recovery_order"] = True
                    exit_position_snapshot = fresh_positions
                    exit_order_replace_note = (
                        f"OKX 已确认原平仓单 {cancelled_close.exchange_order_id} 撤销且零成交，"
                        "按最新同向持仓尝试只减仓平仓。"
                    )
                if (
                    requested_exit_fraction >= 0.999
                    and not guarded_profit_lock
                    and cancelled_close is None
                ):
                    full_close_result = await self._place_okx_native_full_close(
                        ccxt=ccxt,
                        decision=decision,
                        okx_symbol=okx_symbol,
                        market=market,
                        side=side,
                        params=params,
                        price=price,
                        contract_size=contract_size,
                        pre_exit_contracts=pre_exit_contracts,
                        target_side=target_side,
                        position_side=position_side,
                        requested_exit_fraction=requested_exit_fraction,
                        requested_exit_contracts=requested_exit_contracts,
                        exit_order_replace_note=exit_order_replace_note,
                    )
                    if full_close_result is not None:
                        return full_close_result
                    # Some OKX/CCXT clients do not expose the native
                    # close-position endpoint. Reuse the native reduce-only
                    # path before falling back to CCXT so delivery/instrument
                    # rejections are handled once and do not become duplicate
                    # submissions.
                    native_reduce_result = await self._place_okx_native_reduce_market_order(
                        ccxt=ccxt,
                        decision=decision,
                        okx_symbol=okx_symbol,
                        side=side,
                        market=market,
                        params=params,
                        price=price,
                        contract_size=contract_size,
                        pre_exit_contracts=pre_exit_contracts,
                        target_side=target_side,
                        position_side=position_side,
                        position_snapshot=exit_position_snapshot or [],
                        requested_exit_fraction=requested_exit_fraction,
                        requested_exit_contracts=requested_exit_contracts,
                        order_quantity=order_quantity,
                        exit_order_replace_note=exit_order_replace_note,
                    )
                    if native_reduce_result is not None:
                        return native_reduce_result
                else:
                    native_reduce_result = await self._place_okx_native_reduce_market_order(
                        ccxt=ccxt,
                        decision=decision,
                        okx_symbol=okx_symbol,
                        market=market,
                        side=side,
                        params=params,
                        price=price,
                        contract_size=contract_size,
                        pre_exit_contracts=pre_exit_contracts,
                        target_side=target_side,
                        position_side=position_side,
                        position_snapshot=exit_position_snapshot or [],
                        requested_exit_fraction=requested_exit_fraction,
                        requested_exit_contracts=requested_exit_contracts,
                        order_quantity=order_quantity,
                        exit_order_replace_note=exit_order_replace_note,
                    )
                    if native_reduce_result is not None:
                        return native_reduce_result
                    if cancelled_close is not None and not guarded_profit_lock:
                        return cancelled_close
                if guarded_profit_lock:
                    return ExecutionResult(
                        order_id="profit_lock_deferred", symbol=decision.symbol,
                        side=side, order_type="limit", quantity=0.0, price=price,
                        status=OrderStatus.REJECTED,
                        raw_response={
                            "execution_blocker": "profit_lock_ioc_unavailable",
                            "system_pre_submit_rejection": True,
                            "profit_lock_execution": params["profit_lock_execution"],
                            "error": "限价盈利减仓暂不可用，保留仓位并继续复评。",
                        },
                    )
                split_exit_result = await self._place_split_exit_market_orders(
                    ccxt=ccxt,
                    decision=decision,
                    okx_symbol=okx_symbol,
                    side=side,
                    market=market,
                    params=params,
                    price=price,
                    contract_size=contract_size,
                    pre_exit_contracts=pre_exit_contracts,
                    target_side=target_side,
                    requested_exit_fraction=requested_exit_fraction,
                    requested_exit_contracts=requested_exit_contracts,
                    order_quantity=order_quantity,
                    exit_order_replace_note=exit_order_replace_note,
                )
                if split_exit_result is not None:
                    return split_exit_result

            # Place the market order
            logger.info(
                "placing order",
                symbol=decision.symbol,
                okx_symbol=okx_symbol,
                side=side,
                quantity=order_quantity,
                base_quantity=base_quantity,
                contract_size=contract_size,
                action=decision.action.value,
                position_side=position_side,
                mode=self.executor_mode,
                requested_leverage=decision.suggested_leverage,
            )

            try:
                if decision.is_entry and params.get("attachAlgoOrds"):
                    protection_submit_requested_at = datetime.now(UTC)
                if decision.is_entry:
                    entry_submit_started = True
                    order, post_only_fact = await self._place_entry_with_post_only(
                        ccxt,
                        okx_symbol=okx_symbol,
                        side=side,
                        quantity=order_quantity,
                        params=params,
                        market=market,
                        ticker=ticker,
                    )
                    if params.get("entry_execution_price_check"):
                        post_only_fact.update({
                            "entry_execution_style": (
                                "post_only_with_ioc_fallback"
                                if post_only_fact.get("post_only_attempted") else "ioc"
                            ),
                            "fallback_order_type": "ioc",
                            "entry_execution_price_check": params["entry_execution_price_check"],
                        })
                    self._record_post_only_observation(post_only_fact)
                else:
                    order = await self._create_order_with_client_recovery(
                        ccxt,
                        okx_symbol,
                        side,
                        order_quantity,
                        params,
                    )
            except ExchangeAPIError as e:
                if decision.is_entry:
                    error_text = safe_error_text(e)
                    if self._exchange_error_code(e, error_text) == "51008":
                        okx_order_rules["account_order_capacity_after_rejection"] = (
                            await self._fetch_account_order_capacity(
                                ccxt, okx_symbol, side=side, force=True,
                            )
                        )
                    attached_rejection_code = self._retryable_attached_protection_rejection_code(
                        e,
                        decision=decision,
                        params=params,
                        reference_price=price,
                    )
                    if attached_rejection_code:
                        rejected_params = {
                            **params,
                            "attachAlgoOrds": [
                                dict(row)
                                for row in (params.get("attachAlgoOrds") or [])
                                if isinstance(row, dict)
                            ],
                        }
                        params = {
                            key: value for key, value in params.items() if key != "attachAlgoOrds"
                        }
                        attached_protection_recovery = {
                            "version": "2026-08-06.okx-attached-protection-recovery.v2",
                            "trigger": "okx_attached_protection_false_rejection",
                            "okx_error_code": attached_rejection_code,
                            "original_error": error_text,
                            "original_request_params": rejected_params,
                            "retry_request_params": dict(params),
                            "standalone_protection_required": True,
                        }
                        logger.warning(
                            "retrying entry after OKX rejected valid attached protection",
                            symbol=decision.symbol,
                            okx_symbol=okx_symbol,
                            action=decision.action.value,
                            error_code=attached_rejection_code,
                        )
                        try:
                            order = await self._create_order_with_client_recovery(
                                ccxt,
                                okx_symbol,
                                side,
                                order_quantity,
                                params,
                            )
                        except ExchangeAPIError as retry_error:
                            result = self._entry_exchange_rejection_result(
                                decision=decision,
                                side=side,
                                price=price,
                                exchange_error=retry_error,
                                okx_symbol=okx_symbol,
                                contract_size=contract_size,
                                order_quantity=order_quantity,
                                base_quantity=base_quantity,
                                okx_order_rules=okx_order_rules,
                                request_params=params,
                                leverage_check=leverage_check,
                            )
                            result.raw_response["attached_protection_recovery"] = {
                                **attached_protection_recovery,
                                "retry_error": safe_error_text(retry_error),
                            }
                            return result
                        capped_quantity = None
                    else:
                        capped_quantity = self._capped_quantity_from_position_limit_error(
                            error_text,
                            ccxt,
                            market,
                            order_quantity,
                        )
                    if capped_quantity and capped_quantity < order_quantity:
                        order_resize_note = (
                            f"OKX 当前杠杆下最大允许 {capped_quantity:g} 张，"
                            f"系统已将原计划 {order_quantity:g} 张自动缩小后重试。"
                        )
                        logger.warning(
                            "entry order size capped by OKX position limit",
                            symbol=decision.symbol,
                            okx_symbol=okx_symbol,
                            original_quantity=order_quantity,
                            capped_quantity=capped_quantity,
                            error=error_text,
                        )
                        order_quantity = capped_quantity
                        base_quantity = order_quantity * contract_size
                        retry_contract = reconcile_profit_risk_sizing(
                            decision,
                            final_notional_usdt=(order_quantity * contract_size * max(price, 0.0)),
                            final_leverage=decision.suggested_leverage,
                            source="okx_51004_position_limit_retry",
                            execution_facts={
                                "okx_symbol": okx_symbol,
                                "price": price,
                                "contract_size": contract_size,
                                "order_contracts": order_quantity,
                                "original_error": error_text,
                            },
                        )
                        if retry_contract.get("eligible") is not True:
                            return self._entry_exchange_rejection_result(
                                decision=decision,
                                side=side,
                                price=price,
                                exchange_error=(
                                    "OKX retry quantity failed authoritative risk reconciliation"
                                ),
                                okx_symbol=okx_symbol,
                                contract_size=contract_size,
                                order_quantity=order_quantity,
                                base_quantity=base_quantity,
                                okx_order_rules=okx_order_rules,
                                request_params=params,
                                leverage_check=leverage_check,
                            )
                        # Shrinking can change the fee-after edge. Never expand the
                        # price range already used for the protective stop calculation.
                        if bounded_entry_limit is not None:
                            rejection = bind_entry_limit(bounded_entry_limit)
                            if rejection is not None:
                                return rejection
                        protection_submit_requested_at = datetime.now(UTC)
                        order = await self._create_order_with_client_recovery(
                            ccxt,
                            okx_symbol,
                            side,
                            order_quantity,
                            params,
                        )
                    elif not attached_rejection_code:
                        return self._entry_exchange_rejection_result(
                            decision=decision,
                            side=side,
                            price=price,
                            exchange_error=e,
                            okx_symbol=okx_symbol,
                            contract_size=contract_size,
                            order_quantity=order_quantity,
                            base_quantity=base_quantity,
                            okx_order_rules=okx_order_rules,
                            request_params=params,
                            leverage_check=leverage_check,
                        )
                else:
                    raise
            protection_submission = self._protection_submission_fact(
                params=params,
                order=order,
                requested_at=protection_submit_requested_at,
                acknowledged_at=datetime.now(UTC),
            )
            order = await self._confirm_market_order(ccxt, order, okx_symbol)
            if decision.is_entry:
                order = await self._finalize_partial_entry_order(
                    ccxt, order, okx_symbol, allow_unfilled=True,
                )
                finalization = order.get("entry_partial_fill_finalization")
                passive_leg = order.get("post_only_passive_order")
                passive_leg = passive_leg if isinstance(passive_leg, dict) else {}
                passive_filled = self._safe_float(passive_leg.get("filled"), 0.0)
                if passive_filled > 0 and not isinstance(finalization, dict):
                    # A partial maker fill followed by a market remainder
                    # leaves the maker portion uncovered by the attached
                    # protection on the fallback order. Cover it explicitly.
                    passive_protection = await self._ensure_partial_entry_protection(
                        decision=decision,
                        params=params,
                        filled_contracts=passive_filled,
                    )
                    order = {
                        **order,
                        "post_only_passive_protection": passive_protection,
                    }
                recovered_filled_contracts = self._safe_float(order.get("filled"), 0.0)
                if isinstance(finalization, dict):
                    recovered_filled_contracts = max(
                        recovered_filled_contracts,
                        self._safe_float(finalization.get("filled_contracts"), 0.0),
                    )
                if attached_protection_recovery and recovered_filled_contracts > 0:
                    original_params = attached_protection_recovery.get("original_request_params")
                    original_params = original_params if isinstance(original_params, dict) else {}
                    standalone_protection = await self._ensure_partial_entry_protection(
                        decision=decision,
                        params=original_params,
                        filled_contracts=recovered_filled_contracts,
                    )
                    attached_protection_recovery = {
                        **attached_protection_recovery,
                        "standalone_protection": standalone_protection,
                    }
                    protection_submission = self._standalone_protection_submission_fact(
                        recovery=attached_protection_recovery,
                        requested_at=protection_submit_requested_at,
                        acknowledged_at=datetime.now(UTC),
                    )
                    order = {
                        **order,
                        "entry_attached_protection_recovery": attached_protection_recovery,
                    }
                elif (
                    isinstance(finalization, dict)
                    and self._safe_float(finalization.get("filled_contracts"), 0.0) > 0
                ):
                    partial_protection = await self._ensure_partial_entry_protection(
                        decision=decision,
                        params=params,
                        filled_contracts=self._safe_float(
                            finalization.get("filled_contracts"),
                            0.0,
                        ),
                    )
                    order = {
                        **order,
                        "entry_partial_fill_protection": partial_protection,
                    }
                elif attached_protection_recovery:
                    order = {
                        **order,
                        "entry_attached_protection_recovery": attached_protection_recovery,
                    }
            result_symbol = self._execution_result_symbol(order, decision.symbol)
            filled_contracts = self._safe_float(order.get("filled"), 0.0)
            execution_price = float(order.get("average") or order.get("price") or price or 0)
            status = self._order_status_from_ccxt(
                order.get("status") or (order.get("info") or {}).get("state")
            )
            if decision.is_entry and filled_contracts > 0:
                integrity = self._entry_fill_integrity(
                    order=order,
                    okx_symbol=okx_symbol,
                    reference_price=price,
                    execution_price=execution_price,
                )
                if not integrity["ok"]:
                    logger.error(
                        "OKX entry fill quarantined after price or instrument identity anomaly",
                        symbol=decision.symbol,
                        okx_symbol=okx_symbol,
                        order_id=order.get("id"),
                        integrity=integrity,
                    )
                    order = {
                        **order,
                        "execution_integrity_blocked": True,
                        "execution_integrity": integrity,
                    }
                    status = OrderStatus.PENDING
            if decision.is_entry and status == OrderStatus.FILLED and filled_contracts <= 0:
                info = order.get("info") or {}
                order_id = str(order.get("id") or info.get("ordId") or "").strip()
                logger.warning(
                    "entry order reported filled without a filled quantity; tracking until OKX position sync confirms it",
                    order_id=order_id,
                    symbol=okx_symbol,
                    requested_contracts=order_quantity,
                    order_status=status.value,
                )
                return ExecutionResult(
                    order_id=order_id or "entry_fill_quantity_missing",
                    symbol=result_symbol,
                    side=side,
                    order_type="market",
                    quantity=0.0,
                    price=execution_price,
                    status=OrderStatus.PENDING,
                    fee=self._order_fee_cost(order),
                    exchange_order_id=order_id or None,
                    timestamp=datetime.now(UTC),
                    raw_response={
                        **order,
                        "entry_tracking": True,
                        "fill_quantity_missing": True,
                        "message": (
                            "OKX 订单状态显示已完成，但没有返回大于 0 的真实成交数量；"
                            "系统不会用下单数量冒充成交数量，也不会先创建本地持仓，"
                            "等待下一轮 OKX 订单/仓位同步确认。"
                        ),
                        "request_params": params,
                        "decision_symbol": decision.symbol,
                        "canonical_exchange_symbol": result_symbol,
                        "okx_symbol": okx_symbol,
                        "contract_size": contract_size,
                        "order_contracts": order_quantity,
                        "filled_contracts": filled_contracts,
                        "planned_base_quantity": base_quantity,
                        "okx_order_rules": okx_order_rules,
                        "order_status": status.value,
                        **(
                            {"protection_submission": protection_submission}
                            if protection_submission
                            else {}
                        ),
                    },
                )
            filled_base_quantity = filled_contracts * contract_size
            if decision.is_entry and filled_contracts > 0 and not order.get("execution_integrity_blocked"):
                reconcile_profit_risk_sizing(
                    decision,
                    final_notional_usdt=(
                        filled_contracts * contract_size * max(execution_price, 0.0)
                    ),
                    final_leverage=decision.suggested_leverage,
                    source="okx_confirmed_entry_fill",
                    execution_facts={
                        "okx_symbol": okx_symbol,
                        "execution_price": execution_price,
                        "contract_size": contract_size,
                        "filled_contracts": filled_contracts,
                        "order_id": order.get("id") or (order.get("info") or {}).get("ordId"),
                    },
                )

            if decision.is_exit and target_side:
                after_contracts = pre_exit_contracts
                for _ in range(5):
                    await asyncio.sleep(1.0)
                    try:
                        refreshed = await self._fetch_native_order_detail(
                            ccxt,
                            order.get("id"),
                            okx_symbol,
                        )
                        if refreshed:
                            order = {**order, **refreshed}
                            status = self._order_status_from_ccxt(
                                order.get("status") or (order.get("info") or {}).get("state")
                            )
                            filled_contracts = max(
                                filled_contracts,
                                self._safe_float(order.get("filled"), 0.0),
                            )
                            execution_price = float(
                                order.get("average")
                                or order.get("price")
                                or execution_price
                                or price
                                or 0
                            )
                    except Exception as e:
                        logger.warning(
                            "exit order refresh failed",
                            order_id=order.get("id"),
                            symbol=okx_symbol,
                            error=safe_error_text(e),
                        )

                    try:
                        after_contracts = await self._position_contracts_for_side(
                            decision.symbol,
                            target_side,
                        )
                    except Exception as e:
                        error_text = safe_error_text(e)
                        logger.warning(
                            "exit position refresh failed after order submit",
                            order_id=order.get("id"),
                            symbol=okx_symbol,
                            side=target_side,
                            error=error_text,
                        )
                        order_id = str(order.get("id") or "").strip()
                        return ExecutionResult(
                            order_id=order_id or "exit_position_snapshot_unknown",
                            symbol=decision.symbol,
                            side=side,
                            order_type="market",
                            quantity=0.0,
                            price=execution_price,
                            status=(
                                OrderStatus.PARTIAL if filled_contracts > 0 else OrderStatus.PENDING
                            ),
                            fee=self._order_fee_cost(order),
                            exchange_order_id=order_id or None,
                            timestamp=datetime.now(UTC),
                            raw_response={
                                **order,
                                "exit_tracking": True,
                                "position_snapshot_unknown": True,
                                "position_snapshot_error": error_text,
                                "message": (
                                    "OKX 平仓订单已提交，但系统暂时无法刷新 OKX 剩余仓位；"
                                    "本地不估算剩余仓位为 0，等待下一轮同步确认成交和持仓状态。"
                                ),
                                "exit_order_replace_note": exit_order_replace_note,
                                "request_params": params,
                                "okx_symbol": okx_symbol,
                                "contract_size": contract_size,
                                "order_contracts": order_quantity,
                                "order_status": status.value,
                                "filled_contracts": filled_contracts,
                                "position_contracts_before": pre_exit_contracts,
                                "position_contracts_after": None,
                                "remaining_contracts": None,
                            },
                        )
                    if pre_exit_contracts - after_contracts > max(pre_exit_contracts * 0.001, 1e-8):
                        break
                    if status in {OrderStatus.CANCELLED, OrderStatus.REJECTED}:
                        break

                closed_contracts = max(pre_exit_contracts - after_contracts, 0.0)
                tolerance = max(pre_exit_contracts * 0.001, 1e-8)
                if closed_contracts <= tolerance:
                    order_id = str(order.get("id") or "").strip()
                    active_tracking_status = status in {
                        OrderStatus.OPEN,
                        OrderStatus.PENDING,
                        OrderStatus.PARTIAL,
                    }
                    if order_id and active_tracking_status:
                        return ExecutionResult(
                            order_id=order_id,
                            symbol=result_symbol,
                            side=side,
                            order_type="market",
                            quantity=0.0,
                            price=execution_price,
                            status=(
                                OrderStatus.PARTIAL
                                if filled_contracts > tolerance
                                else OrderStatus.OPEN
                            ),
                            fee=self._order_fee_cost(order),
                            exchange_order_id=order_id,
                            timestamp=datetime.now(UTC),
                            raw_response={
                                **order,
                                "exit_tracking": True,
                                "message": (
                                    f"{exit_order_replace_note} 新平仓单仍在追单或等待成交；系统会继续同步。"
                                    if exit_order_replace_note
                                    else "OKX 平仓订单已提交，但仍在追单或等待成交；系统会继续同步，不会重复提交平仓单。"
                                ),
                                "exit_order_replace_note": exit_order_replace_note,
                                "request_params": params,
                                "decision_symbol": decision.symbol,
                                "canonical_exchange_symbol": result_symbol,
                                "okx_symbol": okx_symbol,
                                "contract_size": contract_size,
                                "order_contracts": order_quantity,
                                "order_status": status.value,
                                "filled_contracts": filled_contracts,
                                "position_contracts_before": pre_exit_contracts,
                                "position_contracts_after": after_contracts,
                                "remaining_contracts": max(after_contracts, 0.0),
                            },
                        )
                    return ExecutionResult(
                        order_id=order_id or "exit_not_confirmed",
                        symbol=result_symbol,
                        side=side,
                        order_type="market",
                        quantity=0,
                        price=execution_price,
                        status=OrderStatus.REJECTED,
                        fee=(
                            order.get("fee", {}).get("cost", 0)
                            if isinstance(order.get("fee"), dict)
                            else 0
                        ),
                        exchange_order_id=order_id or None,
                        timestamp=datetime.now(UTC),
                        raw_response={
                            **order,
                            "error": (
                                "OKX 未完成这笔平仓单，成交数量为 0 或仓位没有减少；"
                                "本地不会把这笔仓位记为已平仓。"
                            ),
                            "request_params": params,
                            "decision_symbol": decision.symbol,
                            "canonical_exchange_symbol": result_symbol,
                            "okx_symbol": okx_symbol,
                            "contract_size": contract_size,
                            "order_contracts": order_quantity,
                            "order_status": status.value,
                            "filled_contracts": filled_contracts,
                            "position_contracts_before": pre_exit_contracts,
                            "position_contracts_after": after_contracts,
                            "cancel_attempted": False,
                            "cancel_success": False,
                            "cancel_error": None,
                        },
                    )

                exchange_reported_filled_contracts = filled_contracts
                position_delta_only = not isclose(
                    exchange_reported_filled_contracts,
                    closed_contracts,
                    rel_tol=0.001,
                    abs_tol=tolerance,
                )
                if position_delta_only:
                    order = {
                        **order,
                        "requires_okx_fill_backfill": True,
                        "fill_confirmation_basis": "okx_position_delta_pending_order_fill",
                        "exchange_reported_filled_contracts": exchange_reported_filled_contracts,
                    }
                filled_contracts = closed_contracts
                filled_base_quantity = filled_contracts * contract_size
                requested_filled = (
                    requested_exit_contracts <= 0
                    or closed_contracts + tolerance >= requested_exit_contracts
                )
                status = (
                    OrderStatus.PARTIAL
                    if position_delta_only
                    else OrderStatus.FILLED
                    if requested_filled
                    else OrderStatus.PARTIAL
                )

            final_order_id = str(
                order.get("id")
                or (order.get("info") or {}).get("ordId")
                or (order.get("info") or {}).get("clOrdId")
                or ""
            ).strip()
            return ExecutionResult(
                order_id=final_order_id,
                symbol=result_symbol,
                side=side,
                order_type=(
                    "limit" if decision.is_entry and params.get("entry_execution_price_check")
                    else "market"
                ),
                quantity=(
                    filled_base_quantity
                    if filled_base_quantity > 0
                    else (base_quantity if status == OrderStatus.FILLED else 0.0)
                ),
                price=execution_price,
                status=status,
                fee=(
                    order.get("fee", {}).get("cost", 0) if isinstance(order.get("fee"), dict) else 0
                ),
                exchange_order_id=final_order_id or None,
                timestamp=datetime.now(UTC),
                raw_response={
                    **order,
                    "request_params": params,
                    "decision_symbol": decision.symbol,
                    "canonical_exchange_symbol": result_symbol,
                    "okx_symbol": okx_symbol,
                    "contract_size": contract_size,
                    "order_contracts": order_quantity,
                    "filled_contracts": filled_contracts,
                    "okx_order_rules": okx_order_rules,
                    "base_quantity": (
                        filled_base_quantity
                        if filled_base_quantity > 0
                        else (base_quantity if status == OrderStatus.FILLED else 0.0)
                    ),
                    "order_resize_note": order_resize_note,
                    **(
                        {"protection_submission": protection_submission}
                        if protection_submission
                        else {}
                    ),
                    **(
                        {"market_order_size_adjustment": market_order_size_adjustment}
                        if market_order_size_adjustment is not None
                        else {}
                    ),
                    "exit_order_replace_note": exit_order_replace_note,
                    **(
                        {
                            "entry_tracking": True,
                            "message": (
                                "OKX 开仓订单已提交，但仍在挂单或追单，尚未确认成交；"
                                "本地不会先创建持仓，成交后会由 OKX 仓位同步补回。"
                            ),
                        }
                        if decision.is_entry
                        and not order.get("entry_residual_terminal")
                        and status
                        in {
                            OrderStatus.OPEN,
                            OrderStatus.PENDING,
                            OrderStatus.PARTIAL,
                        }
                        else {}
                    ),
                    **({"leverage_check": leverage_check} if decision.is_entry else {}),
                    **(
                        {"post_only_entry": post_only_fact}
                        if decision.is_entry and post_only_fact
                        else {}
                    ),
                    **(
                        {
                            "exit_tracking": True,
                            "position_contracts_before": pre_exit_contracts,
                            "position_contracts_after": after_contracts,
                            "requested_exit_fraction": requested_exit_fraction,
                            "requested_exit_contracts": requested_exit_contracts,
                            "remaining_contracts": max(after_contracts, 0.0),
                            "message": (
                                f"{exit_order_replace_note} OKX 平仓已全部成交。"
                                if exit_order_replace_note
                                and status == OrderStatus.FILLED
                                and requested_exit_fraction >= 0.999
                                else (
                                    f"{exit_order_replace_note} OKX 已按计划减仓 {requested_exit_fraction:.0%}，剩余仓位继续同步追踪。"
                                    if exit_order_replace_note and status == OrderStatus.FILLED
                                    else (
                                        (
                                            "OKX 平仓已全部成交。"
                                            if requested_exit_fraction >= 0.999
                                            else f"OKX 已按计划减仓 {requested_exit_fraction:.0%}，剩余仓位继续同步追踪。"
                                        )
                                        if status == OrderStatus.FILLED
                                        else "OKX 平仓已部分成交，剩余仓位继续同步追踪。"
                                    )
                                )
                            ),
                        }
                        if decision.is_exit
                        else {}
                    ),
                },
            )

        except _PaperSubmitUnknown as exc:
            return ExecutionResult(
                order_id=exc.client_order_id or "paper_training_submit_unknown",
                symbol=decision.symbol,
                side=side,
                order_type="limit",
                quantity=0.0,
                price=price,
                status=OrderStatus.PENDING,
                raw_response={
                    "entry_tracking": True,
                    "execution_transport_unknown": True,
                    "okx_rejection": False,
                    "okx_symbol": okx_symbol,
                    "request_params": {**params, "clOrdId": exc.client_order_id},
                    "message": "模拟训练委托回执未确认，未重复提交，等待 OKX 订单和持仓同步。",
                },
            )
        except _PaperMarkRejected as exc:
            return ExecutionResult(
                order_id="paper_training_mark_guard",
                symbol=decision.symbol,
                side=side,
                order_type="limit",
                quantity=0.0,
                price=price,
                status=OrderStatus.REJECTED,
                raw_response={
                    "execution_blocker": "paper_training_mark_guard",
                    "system_pre_submit_rejection": True,
                    "okx_rejection": False,
                    "entry_mark_check": exc.check,
                    "error": "模拟盘执行标记价无法核实或已触及止损，本次不再提交开仓委托。",
                },
            )
        except asyncio.CancelledError:
            if decision.is_entry and entry_submit_started:
                cleanup_params = (
                    attached_protection_recovery.get(
                        "original_request_params",
                    )
                    or params
                )
                await self._cancel_interrupted_entry_orders(
                    ccxt,
                    decision,
                    okx_symbol,
                    cleanup_params,
                )
            raise
        except ExchangeAPIError as e:
            error_text = safe_error_text(e)
            if decision.is_exit and self._is_no_position_error(error_text):
                diagnostics = self._exit_position_mismatch_diagnostics(
                    exit_position_snapshot or [],
                    decision_symbol=decision.symbol,
                    okx_symbol=okx_symbol,
                    target_side=target_side or "",
                    exit_side=side,
                    source="exchange_no_position_rejection",
                )
                return ExecutionResult(
                    order_id="no_position",
                    symbol=decision.symbol,
                    side=side,
                    order_type="market",
                    quantity=0,
                    price=0,
                    status=OrderStatus.REJECTED,
                    raw_response={
                        "error": "OKX 提示当前没有对应方向的可平仓位，可能已被 OKX 止盈/止损、手动平仓或刚刚同步延迟；本轮未重复提交。",
                        "okx_exit_position_mismatch": diagnostics,
                        "raw_error": error_text,
                    },
                )
            if decision.is_entry:
                return self._entry_exchange_rejection_result(
                    decision=decision,
                    side=side,
                    price=0.0,
                    exchange_error=e,
                    okx_symbol=okx_symbol,
                    contract_size=contract_size,
                    order_quantity=order_quantity,
                    base_quantity=base_quantity,
                    okx_order_rules=okx_order_rules,
                    request_params=params,
                    leverage_check=leverage_check,
                )
            raise
        except RateLimitError:
            raise
        except Exception as e:
            error_text = safe_error_text(e)
            logger.error("order placement failed", error=error_text)
            raise OrderPlacementError(f"Failed to place order: {error_text}") from e

    async def _cancel_interrupted_entry_orders(
        self, ccxt: Any, decision: DecisionOutput, symbol: str,
        params: dict[str, Any],
    ) -> None:
        client_id = str(params.get("clOrdId") or "").strip()
        if not client_id or not decision.is_entry:
            return
        identities = [client_id]
        if getattr(settings, "okx_entry_post_only_enabled", False):
            identities.append(f"{client_id[:31]}P")
        report: dict[str, Any] = {"source": "cancelled_entry_exact_client_identity", "orders": []}

        async def cleanup() -> None:
            inst_id = okx_inst_id_from_symbol(symbol)
            for identity in identities:
                item: dict[str, Any] = {"client_order_id": identity}
                report["orders"].append(item)
                try:
                    response = await self._with_retry(
                        ccxt.privateGetTradeOrder,
                        {"instId": inst_id, "clOrdId": identity},
                    )
                    rows = response.get("data") if isinstance(response, dict) else None
                    row = rows[0] if isinstance(rows, list) and rows else {}
                    if not (
                        isinstance(row, dict)
                        and str(response.get("code", "0")) == "0"
                        and row.get("clOrdId") == identity
                        and row.get("instId") == inst_id
                        and str(row.get("ordId") or "").strip()
                    ):
                        item["status"] = "order_identity_unconfirmed"
                        continue
                    order = self._native_order_detail_to_execution_order(row, symbol=symbol)
                    finalized = await self._finalize_partial_entry_order(
                        ccxt, order, symbol, allow_unfilled=True,
                    )
                    item.update(
                        order_id=str(row["ordId"]),
                        status=finalized.get("status"),
                        finalization=finalized.get("entry_partial_fill_finalization"),
                    )
                    filled = self._safe_float(finalized.get("filled"))
                    finalization = finalized.get("entry_partial_fill_finalization") or {}
                    if filled > 0 and finalization.get("terminal") is True:
                        item["protection"] = await self._ensure_partial_entry_protection(
                            decision=decision, params=params, filled_contracts=filled,
                        )
                except Exception as exc:
                    item.update(status="cleanup_unconfirmed", error=safe_error_text(exc))

        try:
            await asyncio.wait_for(cleanup(), timeout=OKX_REST_CALL_TIMEOUT * 2)
        except TimeoutError:
            report["error"] = "entry_cancellation_cleanup_timeout"
        raw = dict(decision.raw_response or {})
        raw["entry_interruption_cleanup"] = report
        decision.raw_response = raw
        logger.warning("interrupted entry exchange cleanup completed", symbol=symbol, cleanup=report)

    def _exit_submission_key(self, decision: DecisionOutput) -> tuple[str, str, str]:
        target_side = "long" if decision.action == Action.CLOSE_LONG else "short"
        return (
            self.executor_mode,
            normalize_trading_symbol(decision.symbol),
            target_side,
        )

    def _set_exit_submission_state(
        self,
        key: tuple[str, str, str],
        *,
        state: str,
        delay_seconds: float,
        result: ExecutionResult | None = None,
    ) -> None:
        self._exit_submission_states[key] = {
            "state": state,
            "retry_after_monotonic": time.monotonic() + max(float(delay_seconds), 0.0),
            "price": self._safe_float(getattr(result, "price", 0.0), 0.0),
            "order_id": str(getattr(result, "exchange_order_id", "") or "").strip() or None,
        }

    def _remember_exit_submission_result(
        self,
        key: tuple[str, str, str],
        result: ExecutionResult,
    ) -> None:
        raw = result.raw_response if isinstance(result.raw_response, dict) else {}
        rendered = " ".join(
            str(value or "")
            for value in (raw.get("error"), raw.get("raw_error"), raw, result.order_id)
        )
        if is_okx_temporary_service_error(rendered):
            self._set_exit_submission_state(
                key,
                state="exchange_temporarily_unavailable",
                delay_seconds=OKX_EXIT_SINGLEFLIGHT_TEMPORARY_OUTAGE_SECONDS,
                result=result,
            )
            return
        if raw.get("execution_transport_unknown"):
            self._set_exit_submission_state(
                key,
                state="submitted_result_unknown",
                delay_seconds=OKX_EXIT_SINGLEFLIGHT_UNKNOWN_SECONDS,
                result=result,
            )
            return
        if result.status in {OrderStatus.OPEN, OrderStatus.PENDING}:
            self._set_exit_submission_state(
                key,
                state="submitted_unconfirmed",
                delay_seconds=OKX_EXIT_SINGLEFLIGHT_UNCONFIRMED_SECONDS,
                result=result,
            )
            return
        if result.status in {OrderStatus.FILLED, OrderStatus.PARTIAL} and result.quantity > 0:
            self._set_exit_submission_state(
                key,
                state="exchange_progress_confirmed",
                delay_seconds=OKX_EXIT_SINGLEFLIGHT_COMPLETED_SECONDS,
                result=result,
            )

    def _exit_singleflight_wait_result(
        self,
        decision: DecisionOutput,
        *,
        state: dict[str, Any],
        retry_after_seconds: float,
    ) -> ExecutionResult:
        return ExecutionResult(
            order_id="exit_singleflight_wait",
            symbol=decision.symbol,
            side="sell" if decision.action == Action.CLOSE_LONG else "buy",
            order_type="market",
            quantity=0.0,
            price=self._safe_float(state.get("price"), 0.0),
            status=OrderStatus.OPEN,
            exchange_order_id=str(state.get("order_id") or "").strip() or None,
            timestamp=datetime.now(UTC),
            raw_response={
                "exit_tracking": True,
                "exit_singleflight_wait": True,
                "do_not_persist_order": True,
                "singleflight_state": str(state.get("state") or "waiting"),
                "retry_after_seconds": round(max(retry_after_seconds, 0.0), 3),
                "message": (
                    "A previous exit submission for this position is still awaiting "
                    "exchange confirmation. No duplicate exit was submitted."
                ),
            },
        )

    def _retryable_attached_protection_rejection_code(
        self,
        error: BaseException,
        *,
        decision: DecisionOutput,
        params: dict[str, Any],
        reference_price: float,
    ) -> str | None:
        """Identify an OKX false rejection of locally valid attached protection."""

        code = str(getattr(error, "code", "") or "").strip()
        if not code:
            match = re.search(r"\b(51050|51051|51052|51053)\b", str(error or ""))
            code = match.group(1) if match else ""
        expected_codes = {
            Action.LONG: {"51050", "51051"},
            Action.SHORT: {"51052", "51053"},
        }
        if code not in expected_codes.get(decision.action, set()):
            return None

        requested = params.get("attachAlgoOrds")
        row = requested[0] if isinstance(requested, list) and requested else {}
        row = row if isinstance(row, dict) else {}
        take_profit = self._safe_float(row.get("tpTriggerPx"), 0.0)
        stop_loss = self._safe_float(row.get("slTriggerPx"), 0.0)
        reference = self._safe_float(reference_price, 0.0)
        if decision.action == Action.LONG:
            valid = 0 < stop_loss < reference < take_profit
        else:
            valid = 0 < take_profit < reference < stop_loss
        return code if valid else None

    @staticmethod
    def _standalone_protection_submission_fact(
        *,
        recovery: dict[str, Any],
        requested_at: datetime | None,
        acknowledged_at: datetime,
    ) -> dict[str, Any]:
        standalone = recovery.get("standalone_protection")
        standalone = standalone if isinstance(standalone, dict) else {}
        confirmed = standalone.get("verified") is True
        algo_id = str(standalone.get("created_algo_id") or "").strip()
        original_params = recovery.get("original_request_params")
        original_params = original_params if isinstance(original_params, dict) else {}
        requested = original_params.get("attachAlgoOrds")
        requested = requested if isinstance(requested, list) else []
        return {
            "version": "2026-08-05.okx-standalone-protection-submission.v1",
            "source_authority": "local_submit_plus_okx_create_order_response",
            "submission_path": "standalone_oco_after_attached_protection_rejection",
            "client_submit_requested_at": (
                requested_at.isoformat() if requested_at is not None else None
            ),
            "exchange_acknowledged_at": acknowledged_at.isoformat(),
            "exchange_confirmation_recorded": confirmed,
            "exchange_confirmed_at": acknowledged_at.isoformat() if confirmed else None,
            "state": "confirmed" if confirmed else "submitted_unconfirmed",
            "requested_attach_algo_orders": [
                dict(row) for row in requested if isinstance(row, dict)
            ],
            "response_attach_algo_orders": ([{"algoId": algo_id}] if algo_id else []),
            "algo_ids": [algo_id] if algo_id else [],
            "okx_error_code": recovery.get("okx_error_code"),
        }

    @staticmethod
    def _protection_submission_fact(
        *,
        params: dict[str, Any],
        order: dict[str, Any],
        requested_at: datetime | None,
        acknowledged_at: datetime,
    ) -> dict[str, Any]:
        requested = params.get("attachAlgoOrds")
        if not isinstance(requested, list) or not requested:
            return {}
        info = order.get("info") if isinstance(order.get("info"), dict) else {}
        response_rows = order.get("attachAlgoOrds") or info.get("attachAlgoOrds") or []
        response_rows = [dict(row) for row in response_rows if isinstance(row, dict)]
        algo_ids = [
            str(row.get("attachAlgoId") or row.get("algoId") or "").strip()
            for row in response_rows
            if str(row.get("attachAlgoId") or row.get("algoId") or "").strip()
        ]
        confirmed = bool(algo_ids)
        return {
            "version": "2026-07-15.okx-protection-submission.v1",
            "source_authority": "local_submit_plus_okx_create_order_response",
            "client_submit_requested_at": (
                requested_at.isoformat() if requested_at is not None else None
            ),
            "exchange_acknowledged_at": acknowledged_at.isoformat(),
            "exchange_confirmation_recorded": confirmed,
            "exchange_confirmed_at": acknowledged_at.isoformat() if confirmed else None,
            "state": "confirmed" if confirmed else "submitted_unconfirmed",
            "requested_attach_algo_orders": [
                dict(row) for row in requested if isinstance(row, dict)
            ],
            "response_attach_algo_orders": response_rows,
            "algo_ids": algo_ids,
        }

    async def _place_okx_native_full_close(
        self,
        *,
        ccxt,
        decision: DecisionOutput,
        okx_symbol: str,
        market: dict[str, Any],
        side: str,
        params: dict[str, Any],
        price: float,
        contract_size: float,
        pre_exit_contracts: float,
        target_side: str,
        position_side: str | None,
        requested_exit_fraction: float,
        requested_exit_contracts: float,
        exit_order_replace_note: str | None,
    ) -> ExecutionResult | None:
        if requested_exit_fraction < 0.999 or requested_exit_contracts < pre_exit_contracts * 0.999:
            return None
        close_position = getattr(ccxt, "privatePostTradeClosePosition", None)
        if not callable(close_position):
            return None

        request_params = {
            "instId": self._native_inst_id_for_market(market, okx_symbol),
            "mgnMode": str(params.get("tdMode") or params.get("marginMode") or "cross"),
            "autoCxl": params.get("autoCxl", True),
        }
        if position_side and position_side != "net":
            request_params["posSide"] = target_side
        locked = self._exit_instrument_rejection_reason(str(request_params["instId"]))
        if locked is not None:
            reason, lock_hit = locked
            return self._exit_instrument_rejected_result(
                decision=decision,
                side=side,
                price=price,
                request_params=request_params,
                params=params,
                okx_symbol=okx_symbol,
                reason=reason,
                lock_hit=lock_hit,
            )

        submitted_at_ms = int(time.time() * 1000)
        try:
            response = await self._with_retry(close_position, request_params)
        except ExchangeAPIError as exc:
            error_text = safe_error_text(exc)
            if is_okx_temporary_service_error(error_text):
                raise
            if self._exchange_error_code(exc, error_text) == "51001":
                # Some OKX accounts reject only the close-position endpoint
                # while accepting a reduce-only market order. Let the caller
                # make that one native reduce-only attempt; that path turns a
                # second 51001 into a terminal result and never falls through
                # to a duplicate CCXT order.
                # Remember the rejection before returning so concurrent exit
                # decisions cannot keep submitting the same invalid instrument.
                self._remember_exit_instrument_rejection(
                    str(request_params["instId"]),
                    error_text,
                )
                logger.warning(
                    "OKX native full close rejected; trying one native reduce-only close",
                    symbol=okx_symbol,
                    side=target_side,
                    request_params=request_params,
                    error=error_text,
                )
                return None
            logger.warning(
                "OKX native full close failed; will use reduce-only market orders",
                symbol=okx_symbol,
                side=target_side,
                request_params=request_params,
                error=error_text,
            )
            return None

        after_contracts = pre_exit_contracts
        snapshot_error: str | None = None
        tolerance = max(pre_exit_contracts * 0.001, 1e-8)
        for _ in range(8):
            await asyncio.sleep(0.75)
            try:
                after_contracts = await self._position_contracts_for_side(
                    decision.symbol,
                    target_side,
                )
            except Exception as exc:
                snapshot_error = safe_error_text(exc)
                logger.warning(
                    "OKX native full close position refresh failed",
                    symbol=okx_symbol,
                    side=target_side,
                    error=snapshot_error,
                )
                break
            if after_contracts <= tolerance:
                break

        closed_contracts = max(pre_exit_contracts - after_contracts, 0.0)
        data = response.get("data") if isinstance(response, dict) else None
        first_item = data[0] if isinstance(data, list) and data else {}
        if not isinstance(first_item, dict):
            first_item = {}
        order_id = str(first_item.get("ordId") or "").strip()
        client_order_id = str(first_item.get("clOrdId") or "").strip()
        response_code = str(response.get("code") if isinstance(response, dict) else "")
        s_code = str(first_item.get("sCode") or "")
        success_code = response_code == "0" and s_code in {"", "0"}
        raw_response = {
            **(response if isinstance(response, dict) else {"response": response}),
            "exit_tracking": True,
            "okx_native_close_position": True,
            "exit_order_replace_note": exit_order_replace_note,
            "request_params": request_params,
            "fallback_market_order_params": params,
            "okx_symbol": okx_symbol,
            "contract_size": contract_size,
            "position_contracts_before": pre_exit_contracts,
            "position_contracts_after": after_contracts,
            "requested_exit_fraction": requested_exit_fraction,
            "requested_exit_contracts": requested_exit_contracts,
            "remaining_contracts": max(after_contracts, 0.0),
            "snapshot_error": snapshot_error,
            "filled_contracts": closed_contracts,
            "base_quantity": closed_contracts * contract_size,
        }
        fill_confirmation = None
        if closed_contracts > tolerance:
            fill_confirmation = await self._native_full_close_fill_confirmation(
                ccxt=ccxt,
                inst_id=str(request_params["instId"]),
                side=side,
                submitted_at_ms=submitted_at_ms,
                expected_contracts=closed_contracts,
                contract_size=contract_size,
            )
            if fill_confirmation:
                order_id = str(fill_confirmation.get("order_id") or order_id or "").strip()
                price = self._safe_float(fill_confirmation.get("price"), price)
                raw_response["native_close_fill"] = {
                    "source": fill_confirmation.get("source"),
                    "order_id": order_id or None,
                    "price": price,
                    "fee": self._safe_float(fill_confirmation.get("fee"), 0.0),
                    "pnl": self._safe_float(fill_confirmation.get("pnl"), 0.0),
                    "contracts": self._safe_float(fill_confirmation.get("contracts"), 0.0),
                    "quantity": self._safe_float(fill_confirmation.get("quantity"), 0.0),
                    "timestamp_ms": fill_confirmation.get("timestamp_ms"),
                    "timestamp": (
                        fill_confirmation["timestamp"].isoformat()
                        if fill_confirmation.get("timestamp") is not None
                        else None
                    ),
                    "order_info": fill_confirmation.get("order_info") or {},
                }
        if not success_code and closed_contracts <= tolerance:
            logger.warning(
                "OKX native full close returned failure; will use reduce-only market orders",
                symbol=okx_symbol,
                side=target_side,
                response=safe_error_text(response, limit=300),
            )
            return None
        if closed_contracts <= tolerance:
            # close-position may acknowledge without an ordId. Recover the
            # actual pending order so later cycles can track the same request.
            try:
                pending = await self._find_active_exit_order(ccxt, okx_symbol, side)
                info = (pending or {}).get("info") or {}
                created_ms = self._safe_float((pending or {}).get("timestamp") or info.get("cTime"))
                if pending and created_ms >= submitted_at_ms - 1000:
                    order_id = str(pending.get("id") or info.get("ordId") or order_id)
                    raw_response["native_close_pending_order"] = pending
            except Exception as exc:
                raw_response["pending_order_lookup_error"] = safe_error_text(exc, limit=180)
            if self.executor_mode == "paper" and not raw_response.get("native_close_pending_order"):
                cancelled_close = await self._confirmed_native_close_cancellation(
                    ccxt=ccxt,
                    order_id=order_id,
                    symbol=decision.symbol,
                    side=side,
                    position_side=position_side,
                    price=price,
                    remaining_contracts=after_contracts,
                )
                if cancelled_close is not None:
                    cancelled_close.raw_response = {**raw_response, **cancelled_close.raw_response}
                    return cancelled_close
            exit_liquidity = await self._pending_exit_liquidity(decision.symbol, side)
            raw_response["exit_liquidity"] = exit_liquidity
            if exit_liquidity.get("blocked") is True:
                raw_response["execution_blocker"] = "okx_exit_price_limit_liquidity"
                raw_response["message"] = (
                    "OKX 执行盘在允许价格范围内暂无对手盘，平仓委托仍未成交；"
                    "继续追踪原委托和实际剩余仓位。"
                )
            return ExecutionResult(
                order_id=order_id or client_order_id or "okx_native_full_close_not_confirmed",
                symbol=decision.symbol,
                side=side,
                order_type="market",
                quantity=0.0,
                price=price,
                status=OrderStatus.OPEN,
                exchange_order_id=order_id or None,
                timestamp=datetime.now(UTC),
                raw_response={
                    **raw_response,
                    "error": snapshot_error or raw_response.get("message")
                    or "OKX native full close was submitted but position is not flat yet.",
                },
            )
        if not order_id:
            return ExecutionResult(
                order_id=client_order_id or "okx_native_full_close_fill_pending",
                symbol=decision.symbol,
                side=side,
                order_type="market",
                quantity=closed_contracts * contract_size,
                price=price,
                status=OrderStatus.PARTIAL,
                fee=0.0,
                pnl=0.0,
                exchange_order_id=None,
                timestamp=datetime.now(UTC),
                raw_response={
                    **raw_response,
                    "requires_okx_fill_backfill": True,
                    "error": (
                        "OKX native full close flattened the exchange position, but OKX "
                        "fills-history did not expose the real ordId yet. Local ledger "
                        "will wait for authoritative OKX fill sync instead of closing with "
                        "a synthetic order id."
                    ),
                },
            )

        return ExecutionResult(
            order_id=order_id or client_order_id or "okx_native_full_close",
            symbol=decision.symbol,
            side=side,
            order_type="market",
            quantity=closed_contracts * contract_size,
            price=price,
            status=OrderStatus.FILLED if after_contracts <= tolerance else OrderStatus.PARTIAL,
            fee=self._safe_float(
                (fill_confirmation or {}).get("fee"),
                0.0,
            ),
            pnl=self._safe_float(
                (fill_confirmation or {}).get("pnl"),
                0.0,
            ),
            exchange_order_id=order_id or None,
            timestamp=(fill_confirmation or {}).get("timestamp") or datetime.now(UTC),
            raw_response=raw_response,
        )

    async def _confirmed_native_close_cancellation(
        self,
        *,
        ccxt: Any,
        order_id: str,
        symbol: str,
        side: str,
        position_side: str | None,
        price: float,
        remaining_contracts: float,
    ) -> ExecutionResult | None:
        if remaining_contracts <= 0:
            return None
        row = await self._verified_exit_cancellation(
            ccxt=ccxt,
            order_id=order_id,
            symbol=symbol,
            side=side,
            position_side=position_side,
            expected_filled_contracts=0.0,
        )
        if row is None:
            return None
        return ExecutionResult(
            order_id=order_id,
            exchange_order_id=order_id,
            symbol=symbol,
            side=side,
            order_type="market",
            quantity=0.0,
            price=price,
            status=OrderStatus.CANCELLED,
            timestamp=datetime.now(UTC),
            raw_response={
                "exit_tracking": True,
                "native_close_cancelled_no_fill": True,
                "info": row,
                "remaining_contracts": remaining_contracts,
                "error": "OKX 已确认原平仓单撤单且零成交，剩余仓位等待重新复核。",
            },
        )

    async def _verified_exit_cancellation(
        self,
        *,
        ccxt: Any,
        order_id: str,
        symbol: str,
        side: str,
        position_side: str | None,
        expected_filled_contracts: float,
    ) -> dict[str, Any] | None:
        if not order_id:
            return None
        try:
            detail = await asyncio.wait_for(
                self._fetch_native_order_detail(ccxt, order_id, symbol),
                timeout=2.0,
            )
        except Exception as exc:
            logger.debug(
                "OKX exit cancellation detail unavailable",
                symbol=symbol,
                error=safe_error_text(exc, limit=180),
            )
            return None
        row = (detail or {}).get("info") or {}
        if (
            row.get("ordId") != order_id
            or row.get("instId") != okx_inst_id_from_symbol(symbol)
            or row.get("side") != side
            or str(row.get("posSide") or "") not in {"", position_side}
            or str(row.get("reduceOnly")).lower() != "true"
            or row.get("state") not in {"canceled", "cancelled"}
            or self._safe_float(row.get("accFillSz"), -1.0) != expected_filled_contracts
        ):
            return None
        return row

    async def _native_full_close_fill_confirmation(
        self,
        *,
        ccxt,
        inst_id: str,
        side: str,
        submitted_at_ms: int,
        expected_contracts: float,
        contract_size: float,
    ) -> dict[str, Any] | None:
        fetch_fills = getattr(ccxt, "privateGetTradeFillsHistory", None)
        if not callable(fetch_fills) or expected_contracts <= 0 or contract_size <= 0:
            return None

        try:
            response = await self._with_retry(
                fetch_fills,
                {
                    "instType": "SWAP",
                    "instId": inst_id,
                    "limit": "100",
                },
            )
        except Exception as exc:
            logger.warning(
                "OKX native full close instrument fill lookup failed; trying account-wide history",
                inst_id=inst_id,
                side=side,
                error=safe_error_text(exc),
            )
            try:
                response = await self._with_retry(
                    fetch_fills,
                    {
                        "instType": "SWAP",
                        "limit": "100",
                    },
                )
            except Exception as fallback_exc:
                logger.warning(
                    "OKX native full close fill confirmation failed",
                    inst_id=inst_id,
                    side=side,
                    error=safe_error_text(fallback_exc),
                )
                return None

        rows = response.get("data", []) if isinstance(response, dict) else []
        min_timestamp = max(int(submitted_at_ms or 0) - 30_000, 0)
        groups: dict[str, dict[str, Any]] = {}
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            row_inst_id = str(row.get("instId") or "").strip()
            if (
                row_inst_id
                and row_inst_id != inst_id
                and not row_inst_id.startswith(f"{inst_id}-OFF")
            ):
                continue
            if str(row.get("side") or "").lower() != str(side or "").lower():
                continue
            timestamp_ms = self._safe_float(row.get("ts") or row.get("fillTime"), 0.0)
            if timestamp_ms > 0 and timestamp_ms < min_timestamp:
                continue
            contracts = self._safe_float(row.get("fillSz") or row.get("sz"), 0.0)
            price = self._safe_float(row.get("fillPx") or row.get("price"), 0.0)
            order_id = str(row.get("ordId") or "").strip()
            if contracts <= 0 or price <= 0 or not order_id:
                continue
            group = groups.setdefault(
                order_id,
                {
                    "order_id": order_id,
                    "contracts": 0.0,
                    "price_value": 0.0,
                    "fee": 0.0,
                    "pnl": 0.0,
                    "timestamp_ms": timestamp_ms,
                    "order_info": row,
                    "source": "okx_fills_history_after_native_close",
                },
            )
            group["contracts"] += contracts
            group["price_value"] += price * contracts
            group["fee"] += abs(self._safe_float(row.get("fee"), 0.0))
            group["pnl"] += self._safe_float(row.get("fillPnl") or row.get("pnl"), 0.0)
            if timestamp_ms >= self._safe_float(group.get("timestamp_ms"), 0.0):
                group["timestamp_ms"] = timestamp_ms
                group["order_info"] = row

        candidates = []
        for group in groups.values():
            contracts = self._safe_float(group.get("contracts"), 0.0)
            if contracts <= 0:
                continue
            timestamp_ms = self._safe_float(group.get("timestamp_ms"), 0.0)
            candidates.append(
                {
                    **group,
                    "price": self._safe_float(group.get("price_value"), 0.0) / contracts,
                    "quantity": contracts * contract_size,
                    "timestamp": (
                        datetime.fromtimestamp(timestamp_ms / 1000.0, UTC)
                        if timestamp_ms > 0
                        else None
                    ),
                }
            )
        if not candidates:
            return None
        tolerance = max(abs(expected_contracts) * 0.05, 1e-8)
        return sorted(
            candidates,
            key=lambda item: (
                abs(self._safe_float(item.get("contracts"), 0.0) - expected_contracts) > tolerance,
                abs(self._safe_float(item.get("contracts"), 0.0) - expected_contracts),
                -self._safe_float(item.get("timestamp_ms"), 0.0),
            ),
        )[0]

    async def _place_split_exit_market_orders(
        self,
        *,
        ccxt,
        decision: DecisionOutput,
        okx_symbol: str,
        side: str,
        market: dict[str, Any],
        params: dict[str, Any],
        price: float,
        contract_size: float,
        pre_exit_contracts: float,
        target_side: str,
        requested_exit_fraction: float,
        requested_exit_contracts: float,
        order_quantity: float,
        exit_order_replace_note: str | None,
    ) -> ExecutionResult | None:
        chunks = self._exit_market_order_slices(ccxt, market, order_quantity)
        if not chunks:
            return None

        max_market_contracts = self._amount_market_max(market)
        tolerance = max(pre_exit_contracts * 0.001, 1e-8)
        chunk_results: list[dict[str, Any]] = []
        order_ids: list[str] = []
        total_fee = 0.0
        weighted_price_total = 0.0
        weighted_contracts = 0.0
        last_order: dict[str, Any] = {}
        last_status = OrderStatus.PENDING
        after_contracts = pre_exit_contracts
        split_error: str | None = None

        for index, planned_contracts in enumerate(chunks, start=1):
            closed_so_far = max(pre_exit_contracts - after_contracts, 0.0)
            remaining_request = max(requested_exit_contracts - closed_so_far, 0.0)
            if after_contracts <= tolerance or remaining_request <= tolerance:
                break

            chunk_contracts = min(planned_contracts, remaining_request, after_contracts)
            chunk_contracts = self._clamp_exit_chunk_contracts(ccxt, market, chunk_contracts)
            if chunk_contracts <= 0:
                break

            before_chunk_contracts = after_contracts
            try:
                order = await self._with_retry(
                    ccxt.create_order,
                    okx_symbol,
                    "market",
                    side,
                    chunk_contracts,
                    None,
                    params,
                )
                order = await self._confirm_market_order(ccxt, order, okx_symbol)
            except ExchangeAPIError as exc:
                split_error = safe_error_text(exc)
                logger.warning(
                    "split exit market order rejected by OKX",
                    symbol=okx_symbol,
                    chunk_index=index,
                    chunk_contracts=chunk_contracts,
                    error=split_error,
                )
                break

            last_order = order
            last_status = self._order_status_from_ccxt(
                order.get("status") or (order.get("info") or {}).get("state")
            )
            order_id = str(order.get("id") or (order.get("info") or {}).get("ordId") or "")
            if order_id:
                order_ids.append(order_id)
            total_fee += self._order_fee_cost(order)
            order_price = self._safe_float(order.get("average") or order.get("price"), price)

            for _ in range(5):
                await asyncio.sleep(0.5)
                try:
                    after_contracts = await self._position_contracts_for_side(
                        decision.symbol,
                        target_side,
                    )
                except Exception as exc:
                    split_error = safe_error_text(exc)
                    logger.warning(
                        "split exit position refresh failed",
                        symbol=okx_symbol,
                        chunk_index=index,
                        error=split_error,
                    )
                    break
                if before_chunk_contracts - after_contracts > tolerance:
                    break
                if last_status in {OrderStatus.CANCELLED, OrderStatus.REJECTED}:
                    break

            chunk_closed = max(before_chunk_contracts - after_contracts, 0.0)
            if chunk_closed > tolerance and order_price > 0:
                weighted_price_total += order_price * chunk_closed
                weighted_contracts += chunk_closed
            chunk_results.append(
                {
                    "index": index,
                    "order_id": order_id or None,
                    "requested_contracts": chunk_contracts,
                    "status": last_status.value,
                    "fee": self._order_fee_cost(order),
                    "price": order_price,
                    "position_contracts_before": before_chunk_contracts,
                    "position_contracts_after": after_contracts,
                    "closed_contracts": chunk_closed,
                }
            )

            if chunk_closed <= tolerance:
                break

        closed_contracts = max(pre_exit_contracts - after_contracts, 0.0)
        execution_price = (
            weighted_price_total / weighted_contracts if weighted_contracts > 0 else price
        )
        raw_response = {
            **last_order,
            "exit_tracking": True,
            "split_exit_order": True,
            "split_reason": "okx_market_order_max_contracts",
            "split_error": split_error,
            "exit_order_replace_note": exit_order_replace_note,
            "request_params": params,
            "okx_symbol": okx_symbol,
            "contract_size": contract_size,
            "order_contracts": order_quantity,
            "amount_max_market_contracts": max_market_contracts,
            "split_chunks": chunk_results,
            "position_contracts_before": pre_exit_contracts,
            "position_contracts_after": after_contracts,
            "requested_exit_fraction": requested_exit_fraction,
            "requested_exit_contracts": requested_exit_contracts,
            "remaining_contracts": max(after_contracts, 0.0),
            "message": (
                "OKX limits this symbol's single market close size, so the reduce-only "
                "close was submitted as several market orders within maxMktSz."
            ),
        }

        if closed_contracts <= tolerance:
            return ExecutionResult(
                order_id=",".join(order_ids) or "split_exit_not_confirmed",
                symbol=decision.symbol,
                side=side,
                order_type="market",
                quantity=0.0,
                price=execution_price,
                status=(
                    OrderStatus.REJECTED
                    if split_error or last_status == OrderStatus.REJECTED
                    else OrderStatus.OPEN
                ),
                fee=total_fee,
                exchange_order_id=",".join(order_ids) or None,
                timestamp=datetime.now(UTC),
                raw_response={
                    **raw_response,
                    "error": split_error
                    or "Split exit orders did not reduce the OKX position yet.",
                },
            )

        requested_filled = (
            requested_exit_contracts <= 0
            or closed_contracts + tolerance >= requested_exit_contracts
        )
        return ExecutionResult(
            order_id=",".join(order_ids) or "split_exit",
            symbol=decision.symbol,
            side=side,
            order_type="market",
            quantity=closed_contracts * contract_size,
            price=execution_price,
            status=OrderStatus.FILLED if requested_filled else OrderStatus.PARTIAL,
            fee=total_fee,
            exchange_order_id=",".join(order_ids) or None,
            timestamp=datetime.now(UTC),
            raw_response={
                **raw_response,
                "filled_contracts": closed_contracts,
                "base_quantity": closed_contracts * contract_size,
            },
        )

    async def _place_okx_native_reduce_market_order(
        self,
        *,
        ccxt,
        decision: DecisionOutput,
        okx_symbol: str,
        market: dict[str, Any],
        side: str,
        params: dict[str, Any],
        price: float,
        contract_size: float,
        pre_exit_contracts: float,
        target_side: str,
        position_side: str | None,
        position_snapshot: list[dict[str, Any]] | None,
        requested_exit_fraction: float,
        requested_exit_contracts: float,
        order_quantity: float,
        exit_order_replace_note: str | None,
    ) -> ExecutionResult | None:
        market_info = market.get("info") if isinstance(market.get("info"), dict) else {}
        native_required = bool(
            market.get("synthetic_from_position")
            or str(okx_symbol).upper().endswith("-SWAP")
            or str(market.get("type") or "").lower() == "swap"
            or str(market.get("instType") or "").upper() == "SWAP"
            or str(market_info.get("instType") or "").upper() == "SWAP"
            or str(market_info.get("instId") or "").upper().endswith("-SWAP")
            or str(market.get("id") or "").upper().endswith("-SWAP")
        )
        if not native_required:
            return None
        place_order = getattr(ccxt, "privatePostTradeOrder", None)
        if not callable(place_order):
            return None

        # A position-relative tolerance can exceed an entire exchange fill.
        tolerance = max(self._amount_step(market) * 1e-6, 1e-8)
        contracts = min(
            max(self._safe_float(order_quantity, 0.0), 0.0),
            max(self._safe_float(requested_exit_contracts, 0.0), 0.0),
            max(pre_exit_contracts, 0.0),
        )
        if contracts <= tolerance:
            return None

        inst_id = self._native_inst_id_for_market(market, okx_symbol)
        request_params = {
            "instId": inst_id,
            "tdMode": str(params.get("tdMode") or params.get("marginMode") or "cross"),
            "side": side,
            "ordType": "market",
            "sz": self._format_okx_number(contracts),
            "reduceOnly": "true",
        }
        profit_guard = params.get("profit_lock_execution")
        if isinstance(profit_guard, dict) and profit_guard.get("eligible") is True:
            request_params["ordType"] = "ioc"
            request_params["px"] = self._format_okx_number(profit_guard["limit_price"])
        execution_order_type = "limit" if request_params["ordType"] == "ioc" else "market"
        recovery_order = params.get("native_close_recovery_order") is True
        if position_side and position_side != "net":
            request_params["posSide"] = target_side

        locked = self._exit_instrument_rejection_reason(inst_id)
        if locked is not None:
            reason, lock_hit = locked
            return self._exit_instrument_rejected_result(
                decision=decision,
                side=side,
                price=price,
                request_params=request_params,
                params=params,
                okx_symbol=okx_symbol,
                reason=reason,
                lock_hit=lock_hit,
            )

        lock_reason = self._contract_delivery_lock_reason(inst_id)
        if lock_reason:
            return self._contract_delivery_rejected_result(
                decision=decision,
                side=side,
                price=price,
                request_params=request_params,
                params=params,
                okx_symbol=okx_symbol,
                reason=lock_reason,
                lock_hit=True,
            )

        if execution_order_type == "limit" and self.executor_mode == "paper":
            deferred = await self._check_paper_profit_lock_book(
                ccxt, decision, side, price, contracts, profit_guard,
            )
            if deferred is not None:
                return deferred

        submission_error: ExchangeAPIError | None = None
        try:
            response = await self._with_retry(
                place_order,
                request_params,
                _max_attempts=1 if recovery_order or isinstance(profit_guard, dict) else None,
            )
        except ExchangeAPIError as exc:
            submission_error = exc
            error_text = safe_error_text(exc)
            if (
                isinstance(profit_guard, dict)
                and profit_guard.get("eligible") is True
                and self._exchange_error_code(exc, error_text) == "51006"
            ):
                # An explicit rejection permits one retry, only at a new price
                # from the execution venue and still inside the fee-after floor.
                try:
                    refreshed_limits = await self._fetch_native_price_limit(
                        decision.symbol,
                        execution_market=True,
                    )
                    refreshed_guard = profit_lock_limit(
                        side=side,
                        entry_price=self._safe_float(profit_guard.get("entry_price"), 0.0),
                        quantity=self._safe_float(profit_guard.get("quantity"), 0.0),
                        entry_fee_usdt=self._safe_float(
                            profit_guard.get("entry_fee_usdt"),
                            -1.0,
                        ),
                        exit_fee_rate=self._safe_float(
                            profit_guard.get("exit_fee_rate"),
                            -1.0,
                        ),
                        tick_size=self._market_info_float(
                            market,
                            "tickSz",
                            "price_tick",
                        ),
                        adverse_funding_usdt=self._safe_float(
                            profit_guard.get("adverse_funding_usdt"),
                            0.0,
                        ),
                        price_limit=refreshed_limits,
                    )
                    if (
                        refreshed_limits.get("price_limit_source_endpoint")
                        == "executionGetPublicPriceLimit"
                        and refreshed_guard.get("eligible") is True
                        and refreshed_guard["limit_price"] != profit_guard["limit_price"]
                    ):
                        refreshed_guard["reprice_after_51006"] = True
                        refreshed_guard["previous_limit_price"] = profit_guard.get(
                            "limit_price"
                        )
                        if self.executor_mode == "paper":
                            deferred = await self._check_paper_profit_lock_book(
                                ccxt, decision, side, price, contracts, refreshed_guard,
                            )
                            if deferred is not None:
                                profit_guard["blocked_51006_retry_book"] = refreshed_guard[
                                    "execution_book_check"
                                ]
                        else:
                            deferred = None
                        if deferred is None:
                            profit_guard = refreshed_guard
                            params["profit_lock_execution"] = refreshed_guard
                            decision.raw_response["profit_lock_execution"] = refreshed_guard
                            request_params["px"] = self._format_okx_number(
                                refreshed_guard["limit_price"]
                            )
                            response = await self._with_retry(
                                place_order,
                                request_params,
                                _max_attempts=1,
                            )
                            submission_error = None
                except ExchangeAPIError as retry_error:
                    submission_error = retry_error
                except Exception as refresh_error:
                    logger.warning(
                        "OKX profit-lock price-limit refresh failed after 51006",
                        symbol=okx_symbol,
                        error=safe_error_text(refresh_error, limit=180),
                    )

        if submission_error is not None:
            exc = submission_error
            error_text = safe_error_text(exc)
            if (recovery_order or execution_order_type == "limit") and (
                isinstance(exc.__cause__, TimeoutError)
                or self._is_network_retryable_error(error_text)
            ):
                return ExecutionResult(
                    order_id="native_close_recovery_unknown" if recovery_order else "profit_lock_result_unknown",
                    symbol=decision.symbol, side=side, order_type=execution_order_type,
                    quantity=0.0, price=price,
                    status=OrderStatus.PENDING,
                    raw_response={
                        "execution_transport_unknown": True,
                        "do_not_persist_order": True,
                        "error": error_text,
                    },
                )
            if self._exchange_error_code(exc, error_text) == "51001":
                self._remember_exit_instrument_rejection(inst_id, error_text)
                logger.warning(
                    "OKX native reduce-only close rejected by instrument capability; "
                    "suppressing duplicate unified split-close retry",
                    symbol=okx_symbol,
                    side=target_side,
                    request_params=request_params,
                    error=error_text,
                )
                return self._exit_instrument_rejected_result(
                    decision=decision,
                    side=side,
                    price=price,
                    request_params=request_params,
                    params=params,
                    okx_symbol=okx_symbol,
                    reason=error_text,
                    lock_hit=False,
                )
            if self._is_no_position_error(error_text):
                diagnostics = self._exit_position_mismatch_diagnostics(
                    position_snapshot or [],
                    decision_symbol=decision.symbol,
                    okx_symbol=okx_symbol,
                    target_side=target_side,
                    exit_side=side,
                    source="native_reduce_no_position_rejection",
                )
                return ExecutionResult(
                    order_id="no_position",
                    symbol=decision.symbol,
                    side=side,
                    order_type=execution_order_type,
                    quantity=0.0,
                    price=price,
                    status=OrderStatus.REJECTED,
                    timestamp=datetime.now(UTC),
                    raw_response={
                        "error": error_text,
                        "okx_native_reduce_market_order": execution_order_type == "market",
                        "okx_exit_position_mismatch": diagnostics,
                        "request_params": request_params,
                        "fallback_market_order_params": params,
                        "okx_symbol": okx_symbol,
                        "do_not_persist_order": True,
                    },
                )
            if self._is_contract_delivery_error(error_text):
                self._remember_contract_delivery_lock(inst_id, error_text)
                return self._contract_delivery_rejected_result(
                    decision=decision,
                    side=side,
                    price=price,
                    request_params=request_params,
                    params=params,
                    okx_symbol=okx_symbol,
                    reason=error_text,
                    lock_hit=False,
                )
            logger.warning(
                "OKX native reduce-only market order failed",
                symbol=okx_symbol,
                side=target_side,
                error=error_text,
            )
            return ExecutionResult(
                order_id="native_reduce_rejected",
                symbol=decision.symbol,
                side=side,
                order_type=execution_order_type,
                quantity=0.0,
                price=price,
                status=OrderStatus.REJECTED,
                timestamp=datetime.now(UTC),
                raw_response={
                    "error": error_text,
                    "okx_native_reduce_market_order": execution_order_type == "market",
                    "request_params": request_params,
                    "fallback_market_order_params": params,
                    "okx_symbol": okx_symbol,
                    "do_not_persist_order": True,
                },
            )

        after_contracts = pre_exit_contracts
        snapshot_error: str | None = None
        for _ in range(8):
            await asyncio.sleep(0.75)
            try:
                after_contracts = await self._position_contracts_for_side(
                    decision.symbol,
                    target_side,
                )
            except Exception as exc:
                snapshot_error = safe_error_text(exc)
                logger.warning(
                    "OKX native reduce-only position refresh failed",
                    symbol=okx_symbol,
                    side=target_side,
                    error=snapshot_error,
                )
                break
            if pre_exit_contracts - after_contracts > tolerance:
                break

        position_delta_contracts = max(pre_exit_contracts - after_contracts, 0.0)
        data = response.get("data") if isinstance(response, dict) else None
        first_item = data[0] if isinstance(data, list) and data else {}
        if not isinstance(first_item, dict):
            first_item = {}
        order_id = str(first_item.get("ordId") or first_item.get("clOrdId") or "").strip()
        submitted_order_id = order_id
        response_code = str(response.get("code") if isinstance(response, dict) else "")
        s_code = str(first_item.get("sCode") or "")
        success_code = response_code in {"", "0"} and s_code in {"", "0"}
        native_order_detail: dict[str, Any] | None = None
        order_detail_error: str | None = None
        order_detail_identity_error: str | None = None
        if order_id and success_code:
            native_fetch = getattr(ccxt, "privateGetTradeOrder", None)
            if callable(native_fetch):
                order_id_field = "ordId" if first_item.get("ordId") else "clOrdId"
                query = {"instId": inst_id, order_id_field: order_id}
                for attempt in range(2 if execution_order_type == "limit" else 1):
                    if attempt:
                        await asyncio.sleep(0.35)
                    try:
                        detail_response = await self._with_retry(native_fetch, query)
                        detail_rows = (
                            detail_response.get("data") if isinstance(detail_response, dict) else None
                        )
                        detail_row = detail_rows[0] if isinstance(detail_rows, list) and detail_rows else None
                        if not isinstance(detail_row, dict):
                            continue
                        detail_order_id = str(detail_row.get("ordId") or "").strip()
                        detail_client_order_id = str(detail_row.get("clOrdId") or "").strip()
                        detail_inst_id = str(detail_row.get("instId") or "").strip().upper()
                        detail_side = str(detail_row.get("side") or "").strip().lower()
                        detail_pos_side = str(detail_row.get("posSide") or "").strip().lower()
                        if (
                            str(detail_row.get(order_id_field) or "").strip() == query[order_id_field]
                            and detail_order_id
                            and detail_inst_id == inst_id
                            and detail_side == side
                            and detail_pos_side in {"", request_params.get("posSide", "net")}
                            and str(detail_response.get("code", "0")) == "0"
                        ):
                            if native_order_detail is not None and detail_order_id != order_id:
                                break
                            native_order_detail = self._native_order_detail_to_execution_order(
                                detail_row,
                                symbol=okx_symbol,
                            )
                            order_detail_error = order_detail_identity_error = None
                            order_id = detail_order_id
                            if self._safe_float(native_order_detail.get("filled"), 0.0) > 0:
                                break
                        else:
                            order_detail_identity_error = (
                                "OKX order detail identity did not match the submitted "
                                f"order: submitted={order_id!r}, detail_ord_id={detail_order_id!r}, "
                                f"detail_cl_ord_id={detail_client_order_id!r}, "
                                f"detail_inst_id={detail_inst_id!r}, detail_side={detail_side!r}, "
                                f"detail_pos_side={detail_pos_side!r}."
                            )
                    except Exception as exc:
                        order_detail_error = safe_error_text(exc)

        submit_ack_filled_contracts = self._safe_float(
            first_item.get("accFillSz") or first_item.get("fillSz"),
            0.0,
        )
        if native_order_detail is not None:
            reported_filled_contracts = self._safe_float(
                native_order_detail.get("filled"),
                0.0,
            )
            order_status = self._order_status_from_ccxt(
                str(native_order_detail.get("status") or "")
            )
        else:
            # A submit acknowledgement is not a final fill fact.  Even when
            # OKX includes an accumulated size in that acknowledgement, only
            # an identity-checked order detail may authorize the quantity
            # returned from this execution path.
            reported_filled_contracts = 0.0
            order_status = OrderStatus.OPEN
        order_scoped_fill = min(
            max(reported_filled_contracts, 0.0),
            contracts,
            pre_exit_contracts,
        )
        position_delta_unattributed = (
            position_delta_contracts > tolerance and order_scoped_fill <= 0
        )
        raw_response = {
            **(response if isinstance(response, dict) else {"response": response}),
            "exit_tracking": True,
            "okx_native_reduce_market_order": execution_order_type == "market",
            "native_close_recovery_order": recovery_order,
            "exit_order_replace_note": exit_order_replace_note,
            "profit_lock_execution": profit_guard,
            "request_params": request_params,
            "fallback_market_order_params": params,
            "okx_symbol": okx_symbol,
            "canonical_exchange_symbol": normalize_trading_symbol(request_params["instId"]),
            "contract_size": contract_size,
            "order_contracts": contracts,
            "position_contracts_before": pre_exit_contracts,
            "position_contracts_after": after_contracts,
            "requested_exit_fraction": requested_exit_fraction,
            "requested_exit_contracts": requested_exit_contracts,
            "remaining_contracts": max(after_contracts, 0.0),
            "snapshot_error": snapshot_error,
            "submitted_order_id": submitted_order_id,
            "order_detail_error": order_detail_error,
            "order_detail_identity_error": order_detail_identity_error,
            "order_detail": native_order_detail,
            "order_detail_confirmed": native_order_detail is not None,
            "submit_ack_filled_contracts": submit_ack_filled_contracts,
            "position_delta_contracts": position_delta_contracts,
            "position_delta_unattributed": position_delta_unattributed,
            "exchange_reported_filled_contracts": reported_filled_contracts,
            "filled_contracts": order_scoped_fill,
            "base_quantity": order_scoped_fill * contract_size,
        }
        if not success_code:
            return ExecutionResult(
                order_id=order_id or "native_reduce_rejected",
                symbol=decision.symbol,
                side=side,
                order_type=execution_order_type,
                quantity=0.0,
                price=price,
                status=OrderStatus.REJECTED,
                exchange_order_id=order_id or None,
                timestamp=datetime.now(UTC),
                raw_response={**raw_response, "do_not_persist_order": True},
            )
        if order_scoped_fill <= 0:
            if (
                recovery_order and order_status == OrderStatus.CANCELLED
                and not position_delta_unattributed
                and native_order_detail is not None
                and str(native_order_detail["info"].get("reduceOnly")).lower() == "true"
                and self._safe_float(native_order_detail["info"].get("accFillSz"), -1.0) == 0.0
            ):
                return ExecutionResult(
                    order_id=order_id, exchange_order_id=order_id, symbol=decision.symbol,
                    side=side, order_type="market", quantity=0.0, price=price,
                    status=OrderStatus.CANCELLED, timestamp=datetime.now(UTC),
                    raw_response={**raw_response, "native_close_cancelled_no_fill": True},
                )
            if (
                isinstance(profit_guard, dict)
                and native_order_detail is not None
                and order_status in {OrderStatus.CANCELLED, OrderStatus.REJECTED}
                and not position_delta_unattributed
            ):
                return ExecutionResult(
                    order_id=order_id, symbol=decision.symbol, side=side,
                    order_type="limit", quantity=0.0, price=price,
                    status=order_status, exchange_order_id=order_id,
                    timestamp=datetime.now(UTC),
                    raw_response={
                        **raw_response,
                        "profit_lock_ioc_unfilled": (
                            order_status == OrderStatus.CANCELLED
                            and self._safe_float(
                                native_order_detail["info"].get("accFillSz"), -1.0
                            ) == 0.0
                            and reported_filled_contracts == 0.0
                        ),
                        "message": "盈利限价未成交，剩余委托已撤销，保留仓位继续复评。",
                    },
                )
            if not order_id:
                return ExecutionResult(
                    order_id="native_reduce_unconfirmed",
                    symbol=decision.symbol,
                    side=side,
                    order_type=execution_order_type,
                    quantity=0.0,
                    price=price,
                    status=OrderStatus.PENDING,
                    timestamp=datetime.now(UTC),
                    raw_response={
                        **raw_response,
                        "message": (
                            "OKX 接受了 reduce-only 平仓请求，但没有返回可关联的订单号；"
                            "账户持仓净变化不能归属到本单，等待交易所事实同步。"
                        ),
                    },
                )
            if position_delta_unattributed:
                raw_response.update(
                    {
                        "requires_okx_fill_backfill": True,
                        "fill_confirmation_basis": "okx_position_delta_pending_order_fill",
                        "filled_contracts": position_delta_contracts,
                        "base_quantity": position_delta_contracts * contract_size,
                    }
                )
            return ExecutionResult(
                order_id=order_id,
                symbol=decision.symbol,
                side=side,
                order_type=execution_order_type,
                quantity=(
                    position_delta_contracts * contract_size
                    if position_delta_unattributed
                    else 0.0
                ),
                price=price,
                status=(OrderStatus.PARTIAL if position_delta_unattributed else OrderStatus.OPEN),
                exchange_order_id=order_id,
                timestamp=datetime.now(UTC),
                raw_response={
                    **raw_response,
                    "message": (
                        "OKX 仓位已减少，但本单成交数量尚未得到订单级确认；"
                        "该进度仅用于避免重复平仓，盈亏与止盈锁账本等待成交回填。"
                        if position_delta_unattributed
                        else (
                            "OKX 原生 reduce-only 订单尚无成交记录；"
                            "继续等待订单同步，不重复提交平仓。"
                        )
                    ),
                },
            )

        requested_filled = (
            requested_exit_contracts <= 0
            or order_scoped_fill + tolerance >= requested_exit_contracts
        )
        native_info = (
            native_order_detail.get("info")
            if isinstance(native_order_detail, dict)
            else None
        )
        native_info = native_info if isinstance(native_info, dict) else {}
        if native_order_detail is not None:
            raw_response["info"] = dict(native_info)
            raw_response["id"] = order_id
            raw_response["source"] = "okx_order_detail"
            raw_response["fill_confirmation_basis"] = "okx_order_detail"
            raw_response["order_detail_confirmed"] = True
            raw_response["execution_result_confirmed"] = False
            raw_response["fills_history_confirmed"] = False
        final_price = (
            self._safe_float(native_order_detail.get("average"), 0.0)
            if native_order_detail is not None
            else 0.0
        ) or self._safe_float(first_item.get("avgPx"), 0.0) or price
        final_fee = (
            self._order_fee_cost(native_order_detail)
            if native_order_detail is not None
            else abs(self._safe_float(native_info.get("fee"), 0.0))
        )
        if order_status not in {OrderStatus.FILLED, OrderStatus.PARTIAL}:
            order_status = OrderStatus.FILLED if requested_filled else OrderStatus.PARTIAL
        return ExecutionResult(
            order_id=order_id or "native_reduce_market",
            symbol=decision.symbol,
            side=side,
            order_type=execution_order_type,
            quantity=order_scoped_fill * contract_size,
            price=final_price,
            status=(
                OrderStatus.FILLED
                if requested_filled and order_status == OrderStatus.FILLED
                else OrderStatus.PARTIAL
            ),
            fee=final_fee,
            exchange_order_id=order_id or None,
            timestamp=datetime.now(UTC),
            raw_response=raw_response,
        )

    def _confirmed_guarded_partial(self, order: dict) -> bool:
        # This proof covers only the maker leg. Its cancelled residual must
        # not overwrite a confirmed fill while a separate IOC is unresolved.
        proof = order.get("entry_partial_fill_finalization")
        return bool(
            self.executor_mode == "paper"
            and (order.get("entry_mark_check") or order.get("entry_fallback_unknown"))
            and order.get("entry_residual_terminal") is True
            and isinstance(proof, dict)
            and proof.get("terminal") is True
            and proof.get("order_id")
            and proof["order_id"] == order.get("id")
            and self._safe_float(order.get("filled")) > 0
            and proof.get("filled_contracts") == order.get("filled")
        )

    async def _confirm_market_order(self, ccxt, order: dict, symbol: str) -> dict:
        """Fetch the final OKX-native order state after market order submission."""
        if self._confirmed_guarded_partial(order):
            return order
        info = order.get("info") if isinstance(order.get("info"), dict) else {}
        order_id = order.get("id") or info.get("ordId") or info.get("clOrdId")
        if not order_id:
            return order

        await asyncio.sleep(0.5)
        try:
            confirmed = await self._fetch_native_order_detail(ccxt, order_id, symbol)
            if confirmed:
                return {**order, **confirmed}
        except Exception as e:
            logger.warning(
                "OKX native order confirmation failed; keeping initial order status",
                order_id=order_id,
                symbol=symbol,
                error=safe_error_text(e),
            )
            if str(order.get("status") or "").lower() in {
                "closed",
                "filled",
                "partially_filled",
                "partial",
            }:
                return {
                    **order,
                    "status": "open",
                    "filled": 0.0,
                    "okx_native_order_detail_unavailable": True,
                }
        return order

    async def _finalize_partial_entry_order(
        self,
        ccxt: Any,
        order: dict[str, Any],
        symbol: str,
        *,
        allow_unfilled: bool = False,
    ) -> dict[str, Any]:
        """Cancel an active entry residual and prove the partial fill is terminal."""
        if self._confirmed_guarded_partial(order):
            return order

        info = order.get("info") if isinstance(order.get("info"), dict) else {}
        order_id = str(order.get("id") or info.get("ordId") or "").strip()
        status = self._order_status_from_ccxt(order.get("status") or info.get("state"))
        filled_contracts = self._safe_float(
            order.get("filled") or info.get("accFillSz"),
            0.0,
        )
        if (
            not order_id
            or (filled_contracts <= 0 and not allow_unfilled)
            or status not in {OrderStatus.OPEN, OrderStatus.PENDING, OrderStatus.PARTIAL}
        ):
            return order

        cancel_error = ""
        cancel_pending_settlement = False
        cancel_response: dict[str, Any] | None = None
        try:
            cancel_response = await self._cancel_order_native(ccxt, order_id, symbol)
        except Exception as exc:
            cancel_error = safe_error_text(exc, limit=180)
            cancel_pending_settlement = self._is_order_pending_settlement_error(cancel_error)
            log_method = logger.info if cancel_pending_settlement else logger.warning
            log_method(
                (
                    "partial entry residual cancellation is pending settlement"
                    if cancel_pending_settlement
                    else "partial entry residual cancellation failed"
                ),
                order_id=order_id,
                symbol=symbol,
                filled_contracts=filled_contracts,
                error=cancel_error,
            )

        refreshed = dict(order)
        terminal_status = status
        if cancel_response is not None:
            for attempt in range(4):
                if attempt:
                    await asyncio.sleep(0.35 * attempt)
                try:
                    detail = await self._fetch_native_order_detail(ccxt, order_id, symbol)
                except Exception as exc:
                    cancel_error = cancel_error or safe_error_text(exc, limit=180)
                    continue
                if not detail:
                    continue
                refreshed = {**refreshed, **detail}
                refreshed["info"] = {
                    **info,
                    **(refreshed.get("info") if isinstance(refreshed.get("info"), dict) else {}),
                }
                detail_info = (
                    refreshed.get("info") if isinstance(refreshed.get("info"), dict) else {}
                )
                terminal_status = self._order_status_from_ccxt(
                    refreshed.get("status") or detail_info.get("state")
                )
                filled_contracts = max(
                    filled_contracts,
                    self._safe_float(
                        refreshed.get("filled") or detail_info.get("accFillSz"),
                        0.0,
                    ),
                )
                if terminal_status in {
                    OrderStatus.CANCELLED,
                    OrderStatus.FILLED,
                    OrderStatus.REJECTED,
                }:
                    break

        terminal = bool(
            cancel_response is not None
            and terminal_status in {OrderStatus.CANCELLED, OrderStatus.FILLED, OrderStatus.REJECTED}
        )
        amount_contracts = self._safe_float(
            refreshed.get("amount")
            or (refreshed.get("info") or {}).get("sz")
            or order.get("amount")
            or info.get("sz"),
            filled_contracts,
        )
        finalization = {
            "version": "2026-07-29.partial-entry-terminalization.v1",
            "order_id": order_id,
            "cancel_attempted": True,
            "cancel_acknowledged": cancel_response is not None,
            "cancel_error": cancel_error or None,
            "cancel_pending_settlement": cancel_pending_settlement,
            "exchange_terminal_status": terminal_status.value,
            "terminal": terminal,
            "filled_contracts": filled_contracts,
            "cancelled_residual_contracts": (
                max(amount_contracts - filled_contracts, 0.0) if terminal else None
            ),
        }
        if terminal and filled_contracts > 0:
            refreshed = {
                **refreshed,
                "status": "partially_filled",
                "filled": filled_contracts,
                "entry_residual_terminal": True,
                "remaining_contracts": 0.0,
            }
        return {
            **refreshed,
            "entry_partial_fill_finalization": finalization,
        }

    async def _ensure_partial_entry_protection(
        self,
        *,
        decision: DecisionOutput,
        params: dict[str, Any],
        filled_contracts: float,
    ) -> dict[str, Any]:
        """Cover a terminal partial entry with the exact submitted dynamic OCO prices."""

        requested = params.get("attachAlgoOrds")
        requested_row = requested[0] if isinstance(requested, list) and requested else {}
        requested_row = requested_row if isinstance(requested_row, dict) else {}
        stop_loss_price = self._safe_float(requested_row.get("slTriggerPx"), 0.0)
        take_profit_price = self._safe_float(requested_row.get("tpTriggerPx"), 0.0)
        report: dict[str, Any] = {
            "version": "2026-07-29.partial-entry-protection.v1",
            "verified": False,
            "created": False,
            "stop_loss_price": stop_loss_price or None,
            "take_profit_price": take_profit_price or None,
        }
        if filled_contracts <= 0 or stop_loss_price <= 0 or take_profit_price <= 0:
            report["error"] = "submitted_dynamic_protection_prices_incomplete"
            return report

        target_side = "long" if decision.action == Action.LONG else "short"
        try:
            positions: list[dict[str, Any]] = []
            for attempt in range(4):
                if attempt:
                    await asyncio.sleep(0.4 * attempt)
                positions = [
                    position
                    for position in await self.get_positions_strict(decision.symbol)
                    if str(
                        position.get("side") or (position.get("info") or {}).get("posSide") or ""
                    ).lower()
                    == target_side
                ]
                if positions:
                    break
            if not positions:
                report["error"] = "exchange_position_not_visible_after_partial_fill"
                return report

            desired_contracts = sum(self._position_contracts(position) for position in positions)
            report["position_contracts"] = desired_contracts
            if desired_contracts <= 0:
                report["error"] = "exchange_position_contracts_missing"
                return report

            protection_orders: list[dict[str, Any]] = []
            for attempt in range(3):
                if attempt:
                    await asyncio.sleep(0.5 * attempt)
                protection_orders = [
                    order
                    for order in await self.get_position_protection_orders(decision.symbol)
                    if str(order.get("position_side") or "").lower() == target_side
                ]
                covered_contracts = sum(
                    self._safe_float(order.get("contracts"), 0.0) for order in protection_orders
                )
                if covered_contracts > 0:
                    break
            covered_contracts = sum(
                self._safe_float(order.get("contracts"), 0.0) for order in protection_orders
            )
            tolerance = max(desired_contracts * 1e-9, 1e-8)
            uncovered_contracts = max(desired_contracts - covered_contracts, 0.0)
            report["covered_contracts_before"] = covered_contracts
            if uncovered_contracts <= tolerance:
                report["verified"] = abs(covered_contracts - desired_contracts) <= tolerance
                report["status"] = "already_covered"
                return report

            position_info = (
                positions[0].get("info") if isinstance(positions[0].get("info"), dict) else {}
            )
            response = await self.create_position_protection_order(
                inst_id=okx_inst_id_from_symbol(decision.symbol),
                position_side=target_side,
                okx_position_side=str(position_info.get("posSide") or "net").lower(),
                contracts=uncovered_contracts,
                stop_loss_price=stop_loss_price,
                take_profit_price=take_profit_price,
            )
            report["created"] = True
            rows = response.get("data") if isinstance(response, dict) else None
            first = rows[0] if isinstance(rows, list) and rows else {}
            report["created_algo_id"] = (
                str(first.get("algoId") or "") if isinstance(first, dict) else ""
            )

            await asyncio.sleep(0.5)
            after_orders = [
                order
                for order in await self.get_position_protection_orders(decision.symbol)
                if str(order.get("position_side") or "").lower() == target_side
            ]
            covered_after = sum(
                self._safe_float(order.get("contracts"), 0.0) for order in after_orders
            )
            report["covered_contracts_after"] = covered_after
            report["verified"] = abs(covered_after - desired_contracts) <= tolerance
            report["status"] = (
                "created_and_verified" if report["verified"] else "verification_failed"
            )
            return report
        except Exception as exc:
            report["error"] = safe_error_text(exc, limit=180)
            return report

    async def _fetch_native_order_detail(
        self,
        ccxt: Any,
        order_id: Any,
        symbol: str,
    ) -> dict[str, Any] | None:
        """Read one order through OKX native instId/ordId instead of CCXT symbol aliases."""

        native_fetch = getattr(ccxt, "privateGetTradeOrder", None)
        if not callable(native_fetch):
            raise ExchangeAPIError("OKX native order detail API is unavailable")
        ord_id = str(order_id or "").strip()
        inst_id = okx_inst_id_from_symbol(symbol)
        if not ord_id or not inst_id:
            raise ExchangeAPIError(
                f"Cannot fetch OKX native order detail: instId={inst_id!r}, ordId={ord_id!r}"
            )
        response = await self._with_retry(
            native_fetch,
            {
                "instId": inst_id,
                "ordId": ord_id,
            },
        )
        rows = response.get("data") if isinstance(response, dict) else None
        row = rows[0] if isinstance(rows, list) and rows else {}
        if not isinstance(row, dict):
            return None
        return self._native_order_detail_to_execution_order(row, symbol=symbol)

    async def _verify_training_mark(
        self,
        ccxt: Any,
        symbol: str,
        side: str,
        guard: dict[str, Any],
    ) -> None:
        # Demo unrealized PnL can breach the stop even when the book looks safe.
        inst_id = okx_inst_id_from_symbol(symbol)
        stop = self._safe_float(guard.get("stop_loss_price"))
        check = {
            "source": "executionGetPublicMarkPrice",
            "inst_id": inst_id,
            "side": side,
            "stop_loss_price": stop,
            "reason": "mark_unverified",
        }
        guard["entry_mark_check"] = check
        try:
            response = await asyncio.wait_for(
                ccxt.executionGetPublicMarkPrice({"instId": inst_id}),
                timeout=2.0,
            )
        except Exception as exc:
            raise _PaperMarkRejected(check) from exc
        rows = response.get("data") if isinstance(response, dict) else None
        if (
            not isinstance(rows, list)
            or len(rows) != 1
            or not isinstance(rows[0], dict)
            or str(response.get("code")) != "0"
            or rows[0].get("instId") != inst_id
        ):
            raise _PaperMarkRejected(check)
        mark = self._safe_float(rows[0].get("markPx"))
        stamp = self._safe_float(rows[0].get("ts"))
        if not (
            isfinite(mark)
            and mark > 0
            and isfinite(stop)
            and stop > 0
            and -100 <= time.time() * 1000 - stamp <= 10_000
        ):
            raise _PaperMarkRejected(check)
        check.update(mark_price=mark, timestamp_ms=int(stamp))
        if mark <= stop if side == "buy" else mark >= stop:
            check["reason"] = "mark_at_or_beyond_stop"
            raise _PaperMarkRejected(check)
        check["reason"] = "mark_inside_stop"

    async def _create_order_with_client_recovery(
        self,
        ccxt: Any,
        symbol: str,
        side: str,
        quantity: float,
        params: dict[str, Any],
        *,
        order_type: str = "market",
        price: float | None = None,
    ) -> dict[str, Any]:
        """Submit once logically and recover an ambiguous OKX response by ``clOrdId``."""

        params = dict(params)
        entry_guard = params.pop("entry_execution_price_check", None)
        if entry_guard is not None:
            limit = self._safe_float(entry_guard.get("limit_price"))
            if (
                entry_guard.get("eligible") is not True
                or entry_guard.get("side") != str(side).lower()
                or limit <= 0.0
            ):
                raise OrderPlacementError("Entry execution return limit is invalid")
            if order_type == "post_only":
                if price is None or (price > limit if side == "buy" else price < limit):
                    raise OrderPlacementError("Passive entry exceeds its approved return limit")
            elif order_type == "market":
                # Every fallback and recovery retry retains the original cap.
                # IOC cancels unfilled size instead of chasing a consumed edge.
                order_type, price = "ioc", limit
            else:
                raise OrderPlacementError("Unsupported bounded entry order type")
            if entry_guard.get("protection_compatible") is not None:
                stop = self._safe_float(entry_guard.get("stop_loss_price"))
                target = self._safe_float(entry_guard.get("take_profit_price"))
                if (
                    entry_guard.get("protection_compatible") is not True
                    or price is None
                    or not (stop < price < target if side == "buy" else target < price < stop)
                ):
                    raise OrderPlacementError(
                        "Entry order price conflicts with attached protection"
                    )
        verify_mark = self.executor_mode == "paper" and (entry_guard or {}).get(
            "verify_training_mark"
        )

        async def submit():
            options = {"_training_guard": (ccxt, symbol, side, entry_guard)} if verify_mark else {}
            return await self._with_retry(
                ccxt.create_order, symbol, order_type, side, quantity, price, params, **options
            )

        try:
            return await submit()
        except ExchangeAPIError as submit_error:
            # CCXT can lose a newly listed swap from its local market cache
            # between sizing and submission. This is a local client state
            # failure, not an OKX order rejection; refresh the swap markets
            # once and retry the same logical request before classifying it as
            # an exchange failure. No second retry is attempted after the
            # refresh, so a remote order cannot be duplicated by this repair.
            if self._is_missing_market_symbol_error(safe_error_text(submit_error)):
                logger.warning(
                    "OKX client market cache missing at submit; refreshing once",
                    symbol=symbol,
                    error=safe_error_text(submit_error),
                )
                try:
                    self._markets_loaded = False
                    await self._load_usdt_swap_markets()
                    return await submit()
                except _PaperMarkRejected:
                    raise
                except Exception as refresh_error:
                    if verify_mark and isinstance(refresh_error, ExchangeAPIError):
                        submit_error = refresh_error
                    logger.warning(
                        "OKX client market cache refresh did not recover submit",
                        symbol=symbol,
                        error=safe_error_text(refresh_error),
                    )
            client_order_id = str(params.get("clOrdId") or "").strip()
            native_fetch = getattr(ccxt, "privateGetTradeOrder", None)
            inst_id = okx_inst_id_from_symbol(symbol)
            message = safe_error_text(submit_error)
            unknown = verify_mark and (
                self._exchange_error_code(submit_error, message) == "50004"
                or isinstance(submit_error.__cause__, (TimeoutError, httpx.TransportError, ConnectionError))
                or self._is_network_retryable_error(message)
                or message == "OKX create_order transport interrupted"
            )
            if not client_order_id or not callable(native_fetch) or not inst_id:
                if unknown:
                    raise _PaperSubmitUnknown(client_order_id) from submit_error
                raise submit_error

            for attempt in range(3):
                if attempt:
                    await asyncio.sleep(0.35 * attempt)
                try:
                    response = await self._with_retry(
                        native_fetch,
                        {
                            "instId": inst_id,
                            "clOrdId": client_order_id,
                        },
                    )
                except Exception as recovery_error:
                    logger.debug(
                        "OKX client order recovery query not ready",
                        symbol=symbol,
                        client_order_id=client_order_id,
                        attempt=attempt + 1,
                        error=safe_error_text(recovery_error),
                    )
                    continue
                rows = response.get("data") if isinstance(response, dict) else None
                row = rows[0] if isinstance(rows, list) and rows else {}
                if not isinstance(row, dict):
                    continue
                if verify_mark:
                    state = str(row.get("state") or "").strip().lower()
                    filled = self._safe_float(row.get("accFillSz"), -1.0)
                    valid_fill = (
                        (state == "filled" and isclose(filled, quantity, rel_tol=1e-12))
                        or (state == "live" and filled == 0)
                        or (state == "partially_filled" and 0 < filled < quantity)
                        or (state in {"canceled", "mmp_canceled"} and 0 <= filled < quantity)
                    )
                    if (
                        not row
                        or len(rows) != 1
                        or str(response.get("code")) != "0"
                        or row.get("instId") != inst_id
                        or not isclose(self._safe_float(row.get("sz")), quantity, rel_tol=1e-12)
                        or not valid_fill
                    ):
                        continue
                if str(row.get("clOrdId") or "").strip() != client_order_id:
                    continue
                if str(row.get("side") or "").strip().lower() != str(side).lower():
                    continue
                if not str(row.get("ordId") or "").strip():
                    continue
                logger.warning(
                    "ambiguous OKX submit recovered by client order identity",
                    symbol=symbol,
                    side=side,
                    client_order_id=client_order_id,
                    order_id=str(row.get("ordId") or ""),
                    original_error=safe_error_text(submit_error),
                )
                return self._native_order_detail_to_execution_order(row, symbol=symbol)
            if unknown:
                raise _PaperSubmitUnknown(client_order_id) from submit_error
            raise submit_error

    def _passive_limit_price(
        self,
        ccxt: Any,
        okx_symbol: str,
        *,
        side: str,
        price: float,
        market: dict[str, Any] | None = None,
    ) -> float:
        """Align a passive touch price without crossing the spread.

        A buy joins the bid and must round down; a sell joins the ask and must
        round up.  Crossing here would either be rejected by OKX (post only)
        or silently pay taker fees.
        """

        value = self._safe_float(price, 0.0)
        if value <= 0.0:
            return 0.0
        rounding = ROUND_FLOOR if str(side).lower() in {"buy", "long"} else ROUND_CEILING
        tick = (
            self._market_info_float(market or {}, "tickSz", "price_tick")
            if isinstance(market, dict)
            else 0.0
        )
        if tick > 0.0:
            units = Decimal(str(value)) / Decimal(str(tick))
            return float(units.to_integral_value(rounding=rounding) * Decimal(str(tick)))
        try:
            text = str(ccxt.price_to_precision(okx_symbol, value))
        except Exception as exc:
            logger.debug(
                "OKX passive price precision failed",
                symbol=okx_symbol,
                price=value,
                error=safe_error_text(exc),
            )
            return value
        try:
            parsed = Decimal(text)
        except (InvalidOperation, ValueError):
            return value
        # ccxt rounds to the nearest tick; the caller re-checks the resulting
        # price against the touch so a rounded-up buy cannot cross the ask.
        return float(parsed) if parsed > 0 else value

    async def _place_entry_with_post_only(
        self,
        ccxt: Any,
        *,
        okx_symbol: str,
        side: str,
        quantity: float,
        params: dict[str, Any],
        market: dict[str, Any] | None,
        ticker: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Rest a post-only entry, then market-fill the unfilled remainder."""

        timeout_seconds = getattr(settings, "okx_entry_post_only_timeout_seconds", 6.0)
        poll_seconds = max(
            self._safe_float(
                getattr(settings, "okx_entry_post_only_poll_seconds", 0.5),
                0.5,
            ),
            0.1,
        )
        plan = plan_entry_post_only(
            enabled=getattr(settings, "okx_entry_post_only_enabled", False),
            side=side,
            bid=ticker.get("bid"),
            ask=ticker.get("ask"),
            timeout_seconds=timeout_seconds,
        )
        if not plan.get("eligible"):
            order = await self._create_order_with_client_recovery(
                ccxt,
                okx_symbol,
                side,
                quantity,
                params,
            )
            return order, post_only_execution_fact(plan=plan, outcome="not_attempted")

        # Analysis uses public quotes; demo orders can have different price
        # bands. Apply the execution account's bands only to the passive leg.
        execution_price_limit: dict[str, Any] = {}
        fetch_execution_limit = getattr(ccxt, "executionGetPublicPriceLimit", None)
        if callable(fetch_execution_limit):
            try:
                response = await self._with_retry(
                    fetch_execution_limit,
                    {"instId": okx_inst_id_from_symbol(okx_symbol)},
                )
                rows = response.get("data") if isinstance(response, dict) else None
                row = rows[0] if isinstance(rows, list) and rows else {}
                row = row if isinstance(row, dict) else {}
                buy_limit = self._safe_float(row.get("buyLmt"), 0.0)
                sell_limit = self._safe_float(row.get("sellLmt"), 0.0)
                if buy_limit <= 0 or sell_limit <= 0:
                    raise ExchangeAPIError("OKX execution price limit has no positive bounds")
                execution_price_limit = {
                    "buy_price_limit": buy_limit,
                    "sell_price_limit": sell_limit,
                    "timestamp_ms": row.get("ts"),
                    "source": "okx_execution_public_price_limit",
                }
            except Exception as exc:
                logger.warning(
                    "OKX passive entry price bands unavailable; using market fallback",
                    symbol=okx_symbol,
                    error=safe_error_text(exc),
                )
                order = await self._create_order_with_client_recovery(
                    ccxt, okx_symbol, side, quantity, params,
                )
                return order, post_only_execution_fact(
                    plan={**plan, "eligible": False, "reason": "post_only_price_limit_unavailable"},
                    outcome="not_attempted",
                )
        planned_price = self._safe_float(plan.get("price"), 0.0)
        if execution_price_limit:
            planned_price = (
                min(planned_price, execution_price_limit["buy_price_limit"])
                if str(side).lower() in {"buy", "long"}
                else max(planned_price, execution_price_limit["sell_price_limit"])
            )
        entry_guard = params.get("entry_execution_price_check") or {}
        return_limit = self._safe_float(entry_guard.get("limit_price"))
        if return_limit > 0.0:
            planned_price = (
                min(planned_price, return_limit) if side == "buy"
                else max(planned_price, return_limit)
            )
        passive_price = self._passive_limit_price(
            ccxt,
            okx_symbol,
            side=side,
            price=planned_price,
            market=market,
        )
        best_bid = self._safe_float(ticker.get("bid"), 0.0)
        best_ask = self._safe_float(ticker.get("ask"), 0.0)
        crossing = bool(
            best_bid > 0
            and best_ask > 0
            and (
                (str(side).lower() in {"buy", "long"} and passive_price >= best_ask)
                or (str(side).lower() in {"sell", "short"} and passive_price <= best_bid)
            )
        )
        protection_conflict = False
        if entry_guard.get("protection_compatible") is True:
            stop = self._safe_float(entry_guard.get("stop_loss_price"))
            target = self._safe_float(entry_guard.get("take_profit_price"))
            protection_conflict = not (
                stop < passive_price < target if side == "buy" else target < passive_price < stop
            )
        if passive_price <= 0 or crossing or protection_conflict:
            order = await self._create_order_with_client_recovery(
                ccxt,
                okx_symbol,
                side,
                quantity,
                params,
            )
            return order, post_only_execution_fact(
                plan={
                    **plan, "eligible": False,
                    "reason": (
                        "post_only_price_outside_protection" if protection_conflict
                        else "post_only_price_would_cross"
                    ),
                },
                outcome="not_attempted",
            )
        plan = {**plan, "price": passive_price, "execution_price_limit": execution_price_limit}

        passive_params = dict(params)
        client_order_id = str(passive_params.get("clOrdId") or "").strip()
        if client_order_id:
            # The market fallback must keep the canonical decision id, so the
            # passive leg gets its own unique client id.
            passive_params["clOrdId"] = f"{client_order_id[:31]}P"
        try:
            passive_order = await self._create_order_with_client_recovery(
                ccxt,
                okx_symbol,
                side,
                quantity,
                passive_params,
                order_type="post_only",
                price=passive_price,
            )
        except ExchangeAPIError as exc:
            error_text = safe_error_text(exc)
            rejection_code = self._exchange_error_code(exc, error_text)
            if rejection_code in {"51006", "51016"} or "post only" in error_text.lower():
                logger.info(
                    "OKX rejected passive entry price; using market fallback",
                    symbol=okx_symbol,
                    side=side,
                    error=error_text,
                )
                order = await self._create_order_with_client_recovery(
                    ccxt,
                    okx_symbol,
                    side,
                    quantity,
                    params,
                )
                return order, post_only_execution_fact(
                    plan=plan,
                    outcome="rejected",
                    fallback_reason=f"post_only_rejected_{rejection_code or 'unknown'}",
                    taker_fill_contracts=quantity,
                )
            raise

        deadline = time.monotonic() + self._safe_float(plan.get("timeout_seconds"), 6.0)
        order_id = str(passive_order.get("id") or "").strip()
        passive_finalization: dict[str, Any] | None = None
        # The submit response carries the attached-protection acknowledgement;
        # the native detail row does not. Preserve it across every poll so the
        # protection fact is not lost when the passive leg fills.
        initial_info = (
            dict(passive_order.get("info"))
            if isinstance(passive_order.get("info"), dict)
            else {}
        )
        while time.monotonic() < deadline:
            await asyncio.sleep(poll_seconds)
            if not order_id:
                break
            try:
                detail = await self._fetch_native_order_detail(ccxt, order_id, okx_symbol)
            except Exception as exc:
                logger.debug(
                    "post-only entry poll failed",
                    symbol=okx_symbol,
                    order_id=order_id,
                    error=safe_error_text(exc),
                )
                continue
            if detail:
                # OKX can report a smaller cumulative fill on a later poll;
                # the fill size for one order is monotonic, so never let a
                # stale detail shrink it.
                filled_before = self._safe_float(passive_order.get("filled"), 0.0)
                passive_order = {**passive_order, **detail}
                passive_order["filled"] = max(
                    filled_before,
                    self._safe_float(detail.get("filled"), 0.0),
                )
                merged_info = (
                    dict(passive_order.get("info"))
                    if isinstance(passive_order.get("info"), dict)
                    else {}
                )
                for key, value in initial_info.items():
                    merged_info.setdefault(key, value)
                passive_order["info"] = merged_info
            filled = self._safe_float(passive_order.get("filled"), 0.0)
            if classify_passive_fill(
                filled_contracts=filled, requested_contracts=quantity
            ) == FILL_FULL:
                return passive_order, post_only_execution_fact(
                    plan=plan,
                    outcome="filled",
                    maker_fill_contracts=filled,
                    post_only_order_id=order_id,
                )
            status = self._order_status_from_ccxt(
                passive_order.get("status")
                or (passive_order.get("info") or {}).get("state")
            )
            if status in {OrderStatus.CANCELLED, OrderStatus.REJECTED}:
                break

        filled = self._safe_float(passive_order.get("filled"), 0.0)
        filled = min(max(filled, 0.0), quantity)
        remaining = max(quantity - filled, 0.0)
        fallback_reason = "post_only_timeout"
        if remaining <= max(quantity * 1e-9, 1e-12):
            return passive_order, post_only_execution_fact(
                plan=plan,
                outcome="filled",
                maker_fill_contracts=filled,
                post_only_order_id=order_id,
            )
        if not order_id:
            raise OrderPlacementError(
                "post-only entry has no order identity; cannot prove cancellation before fallback"
            )
        if order_id:
            try:
                passive_status = self._order_status_from_ccxt(
                    passive_order.get("status")
                    or (passive_order.get("info") or {}).get("state")
                )
                if passive_status not in {OrderStatus.CANCELLED, OrderStatus.REJECTED}:
                    passive_order = await self._finalize_partial_entry_order(
                        ccxt,
                        passive_order,
                        okx_symbol,
                        allow_unfilled=True,
                    )
                    passive_finalization = passive_order.get(
                        "entry_partial_fill_finalization"
                    )
                    if not isinstance(passive_finalization, dict) or (
                        passive_finalization.get("terminal") is not True
                    ):
                        raise OrderPlacementError(
                            "passive order terminal state is not confirmed"
                        )
                else:
                    passive_finalization = {
                        "order_id": order_id,
                        "terminal": True,
                        "exchange_terminal_status": passive_status.value,
                        "filled_contracts": filled,
                    }
                fallback_reason = (
                    "post_only_partial_timeout" if filled > 0 else "post_only_timeout"
                )
            except Exception as exc:
                # Without a terminal passive order a market fallback could
                # double-fill the entry.  Surface the error instead.
                raise OrderPlacementError(
                    "post-only entry could not be cancelled before market fallback: "
                    + safe_error_text(exc, limit=160)
                ) from exc
            refreshed_filled = self._safe_float(passive_order.get("filled"), filled)
            filled = min(max(max(filled, refreshed_filled), 0.0), quantity)
            remaining = max(quantity - filled, 0.0)
            fallback_reason = (
                "post_only_partial_timeout" if filled > 0 else "post_only_timeout"
            )
            if remaining <= max(quantity * 1e-9, 1e-12):
                return {**passive_order, "status": "filled"}, post_only_execution_fact(
                    plan=plan,
                    outcome="filled_after_cancel",
                    maker_fill_contracts=filled,
                    post_only_order_id=order_id,
                )

        try:
            market_order = await self._create_order_with_client_recovery(
                ccxt,
                okx_symbol,
                side,
                remaining,
                params,
            )
        except (_PaperMarkRejected, _PaperSubmitUnknown) as exc:
            if filled <= 0.0:
                raise
            if isinstance(exc, _PaperSubmitUnknown):
                fallback_reason = "paper_training_fallback_unknown"
                passive_order["entry_fallback_unknown"] = {
                    "client_order_id": exc.client_order_id,
                    "contracts": remaining,
                }
            else:
                fallback_reason = "paper_training_mark_guard"
                passive_order["entry_mark_check"] = exc.check
            return {
                **passive_order,
                "status": "partially_filled",
                "filled": filled,
                "entry_residual_terminal": True,
                "remaining_contracts": 0.0,
                "entry_partial_fill_finalization": {
                    **passive_finalization,
                    "filled_contracts": filled,
                },
            }, post_only_execution_fact(
                plan=plan,
                outcome="partial_fill",
                maker_fill_contracts=filled,
                post_only_order_id=order_id,
                fallback_reason=fallback_reason,
            )
        # The submit response only acknowledges the market leg; confirm the
        # real fill before reporting a total, exactly as the plain market path
        # does. Reporting the requested size instead would fake a fill.
        try:
            market_order = await self._confirm_market_order(ccxt, market_order, okx_symbol)
        except Exception as exc:
            logger.warning(
                "post-only market fallback confirmation failed",
                symbol=okx_symbol,
                order_id=market_order.get("id"),
                error=safe_error_text(exc),
            )
        market_filled = self._safe_float(market_order.get("filled"), 0.0)
        total_filled = min(filled + max(market_filled, 0.0), quantity)
        passive_avg = self._safe_float(
            passive_order.get("average") or passive_order.get("price"),
            0.0,
        )
        market_avg = self._safe_float(
            market_order.get("average") or market_order.get("price"),
            0.0,
        )
        weighted_avg = (
            (
                (filled * passive_avg if passive_avg > 0 else 0.0)
                + (market_filled * market_avg if market_avg > 0 else 0.0)
            )
            / (filled + market_filled)
            if (filled + market_filled) > 0
            else market_avg
        )
        passive_fee = self._safe_float(
            (passive_order.get("fee") or {}).get("cost")
            if isinstance(passive_order.get("fee"), dict)
            else 0.0,
            0.0,
        )
        market_fee = self._safe_float(
            (market_order.get("fee") or {}).get("cost")
            if isinstance(market_order.get("fee"), dict)
            else 0.0,
            0.0,
        )
        merged = {
            **market_order,
            # Report the full entry size, not just the fallback leg, so the
            # caller's fill accounting sees the real order shape.
            "amount": quantity,
            "filled": total_filled,
            "average": weighted_avg,
            "fee": {"cost": passive_fee + market_fee},
            "post_only_maker_fill_contracts": filled,
            "post_only_taker_fill_contracts": max(market_filled, 0.0),
            # Keep the passive leg's terminal proof so the caller can attach
            # standalone protection for the maker portion as well.
            "post_only_passive_order": {
                "id": order_id or None,
                "filled": filled,
                "average": passive_avg or None,
                "entry_partial_fill_finalization": passive_finalization,
            },
        }
        if total_filled + max(quantity * 1e-9, 1e-12) >= quantity:
            merged["status"] = "filled"
        else:
            merged["status"] = str(
                market_order.get("status") or merged.get("status") or "open"
            )
        return merged, post_only_execution_fact(
            plan=plan,
            outcome="partial_then_market_fallback" if filled > 0 else "market_fallback",
            fallback_reason=fallback_reason,
            maker_fill_contracts=filled,
            taker_fill_contracts=max(market_filled, 0.0),
            post_only_order_id=order_id,
        )

    def _native_order_detail_to_execution_order(
        self,
        row: dict[str, Any],
        *,
        symbol: str,
    ) -> dict[str, Any]:
        inst_id = str(row.get("instId") or okx_inst_id_from_symbol(symbol) or "").strip()
        ord_id = str(row.get("ordId") or row.get("clOrdId") or "").strip()
        side = str(row.get("side") or "").lower()
        order_type = str(row.get("ordType") or "").lower() or "market"
        state = str(row.get("state") or "").lower()
        avg_px = self._safe_float(row.get("avgPx"), 0.0)
        px = self._safe_float(row.get("px"), 0.0)
        fee = abs(self._safe_float(row.get("fee"), 0.0))
        return {
            "id": ord_id,
            "symbol": inst_id or symbol,
            "side": side,
            "type": order_type,
            "status": state,
            "amount": self._safe_float(row.get("sz"), 0.0),
            "filled": self._safe_float(row.get("accFillSz") or row.get("fillSz"), 0.0),
            "price": px or avg_px,
            "average": avg_px or px,
            "fee": {"cost": fee} if fee else {},
            "info": dict(row),
            "okx_native_order_detail": True,
            "canonical_exchange_symbol": normalize_trading_symbol(inst_id or symbol),
        }

    def _order_status_from_ccxt(self, status: str | None) -> OrderStatus:
        status_map = {
            "closed": OrderStatus.FILLED,
            "filled": OrderStatus.FILLED,
            "open": OrderStatus.OPEN,
            "pending": OrderStatus.PENDING,
            "partially_filled": OrderStatus.PARTIAL,
            "partial": OrderStatus.PARTIAL,
            "canceled": OrderStatus.CANCELLED,
            "cancelled": OrderStatus.CANCELLED,
            "rejected": OrderStatus.REJECTED,
        }
        return status_map.get(str(status or "").lower(), OrderStatus.OPEN)

    def _contract_size(self, market: dict[str, Any]) -> float:
        info_value = self._market_info_float(
            market,
            "ctVal",
            "contractSize",
            "contract_size",
        )
        market_value = self._safe_float(market.get("contractSize"), 0.0)
        if info_value > 0 and (
            market_value <= 0
            or abs(info_value - market_value) > max(info_value, market_value) * 1e-12
        ):
            return info_value
        if market_value > 0:
            return market_value
        return info_value if info_value > 0 else 1.0

    def _native_inst_id_for_market(self, market: dict[str, Any], okx_symbol: str) -> str:
        info = market.get("info") if isinstance(market.get("info"), dict) else {}
        for candidate in (
            info.get("instId"),
            market.get("id"),
        ):
            value = str(candidate or "").strip()
            # CCXT can expose the application symbol as ``id``/``instId`` for
            # synthetic position markets.  Native OKX endpoints reject that
            # form with 51001, so only accept an already-native identifier.
            if value and "/" not in value and ":" not in value:
                return value.upper()
        native = okx_inst_id_from_symbol(okx_symbol)
        if native:
            return native
        return str(okx_symbol or "").replace("/", "-").replace(":USDT", "-SWAP").upper()

    async def _fetch_native_ticker(
        self, symbol: str, *, execution_market: bool = False,
    ) -> dict[str, Any]:
        """Fetch OKX public ticker by native instId for execution sizing."""

        inst_id = okx_inst_id_from_symbol(symbol)
        if not inst_id:
            raise ExchangeAPIError(f"Cannot resolve OKX instId for ticker: {symbol}")
        ccxt = await self._get_ccxt()
        # Public market facts are identical for live execution and are the
        # authoritative analysis source for paper execution. OKX demo does not
        # expose every otherwise tradable SWAP through its single-instrument
        # ticker route, so using the demo public transport here creates false
        # 51001 rejections after the batch compatibility probe has succeeded.
        fetch_ticker = getattr(
            ccxt,
            "executionGetMarketTicker" if execution_market else "publicGetMarketTicker",
            None,
        )
        if not callable(fetch_ticker):
            fetch_ticker = getattr(
                ccxt,
                "publicGetMarketTicker" if execution_market else "executionGetMarketTicker",
                None,
            )
        if not callable(fetch_ticker):
            raise ExchangeAPIError("OKX native market ticker API is unavailable")
        response = await self._with_retry(fetch_ticker, {"instId": inst_id})
        received_at = datetime.now(UTC).isoformat()
        rows = response.get("data") if isinstance(response, dict) else None
        row = rows[0] if isinstance(rows, list) and rows else {}
        if not isinstance(row, dict):
            row = {}
        last = self._safe_float(row.get("last") or row.get("lastPx"), 0.0)
        if last <= 0:
            raise ExchangeAPIError(f"OKX native ticker has no positive last price: {inst_id}")
        return {
            "symbol": normalize_trading_symbol(inst_id),
            "id": inst_id,
            "last": last,
            "bid": self._safe_float(row.get("bidPx"), 0.0),
            "ask": self._safe_float(row.get("askPx"), 0.0),
            "timestamp": int(self._safe_float(row.get("ts"), 0.0)),
            "received_at": received_at,
            "info": dict(row),
        }

    async def _fetch_native_price_limit(
        self, symbol: str, *, execution_market: bool = False,
    ) -> dict[str, Any]:
        """Fetch OKX market-order price bounds used by attached TP validation."""

        inst_id = okx_inst_id_from_symbol(symbol)
        if not inst_id:
            raise ExchangeAPIError(f"Cannot resolve OKX instId for price limit: {symbol}")
        ccxt = await self._get_ccxt()
        endpoint = "executionGetPublicPriceLimit" if execution_market else "publicGetPublicPriceLimit"
        fetch_price_limit = getattr(ccxt, endpoint, None)
        if not callable(fetch_price_limit):
            endpoint = "publicGetPublicPriceLimit" if execution_market else "executionGetPublicPriceLimit"
            fetch_price_limit = getattr(ccxt, endpoint, None)
        if not callable(fetch_price_limit):
            if isinstance(ccxt, OkxPerpetualSdkExchange):
                raise ExchangeAPIError("OKX SDK price-limit API is unavailable")
            # Lightweight test doubles and older adapters may not expose this
            # generated endpoint. The production OKX adapter must expose it.
            return {}
        response = await self._with_retry(fetch_price_limit, {"instId": inst_id})
        rows = response.get("data") if isinstance(response, dict) else None
        row = rows[0] if isinstance(rows, list) and rows else {}
        if not isinstance(row, dict):
            row = {}
        buy_limit = self._safe_float(row.get("buyLmt"), 0.0)
        sell_limit = self._safe_float(row.get("sellLmt"), 0.0)
        if buy_limit <= 0 or sell_limit <= 0:
            raise ExchangeAPIError(f"OKX native price limit has no positive bounds: {inst_id}")
        return {
            "buy_price_limit": buy_limit,
            "sell_price_limit": sell_limit,
            "price_limit_timestamp_ms": int(self._safe_float(row.get("ts"), 0.0)),
            "price_limit_info": dict(row),
            "price_limit_source_endpoint": endpoint,
        }

    async def _check_paper_profit_lock_book(
        self,
        ccxt: Any,
        decision: DecisionOutput,
        side: str,
        price: float,
        contracts: float,
        guard: dict[str, Any],
    ) -> ExecutionResult | None:
        """Check the opposing simulated book at the exact IOC price."""
        limit = guard["limit_price"]
        evidence: dict[str, Any] = {
            "source": "okx_execution_order_book",
            "limit_price": limit,
            "requested_contracts": contracts,
            "reason": "execution_book_unavailable",
        }
        fetch_book = getattr(ccxt, "executionFetchOrderBook", None)
        if callable(fetch_book):
            try:
                async with asyncio.timeout(PROFIT_LOCK_BOOK_TIMEOUT_SECONDS):
                    book = await self._with_retry(
                        fetch_book, self._to_swap_symbol(decision.symbol), _max_attempts=1,
                    )
                if isinstance(book, dict):
                    timestamp = self._safe_float(book.get("timestamp"))
                    age = time.time() * 1000 - timestamp
                    if isfinite(timestamp):
                        evidence["quote_timestamp_ms"] = timestamp
                    if -PROFIT_LOCK_BOOK_CLOCK_SKEW_MS <= age <= PROFIT_LOCK_BOOK_MAX_AGE_MS:
                        levels = []
                        for level in book.get("asks" if side == "buy" else "bids") or []:
                            if isinstance(level, (tuple, list)) and len(level) >= 2:
                                quote, size = map(self._safe_float, level[:2])
                                if all(isfinite(value) and value > 0 for value in (quote, size)):
                                    levels.append((quote, size))
                        depth = sum(
                            size for quote, size in levels
                            if (quote <= limit if side == "buy" else quote >= limit)
                        )
                        evidence.update({
                            "opposing_quote": (
                                (min if side == "buy" else max)(quote for quote, _ in levels)
                                if levels else None
                            ),
                            "executable_contracts": depth,
                            "reason": "crosses_limit" if depth > 0 else "no_quote_at_profit_limit",
                        })
                    else:
                        evidence["reason"] = "execution_book_stale"
            except Exception as exc:
                evidence["error"] = safe_error_text(exc, limit=180)
        guard["execution_book_check"] = evidence
        if evidence["reason"] == "crosses_limit":
            return None
        reason = (
            "OKX 模拟盘暂无满足费后止盈限价的对手盘，将重新评估。"
            if evidence["reason"] == "no_quote_at_profit_limit"
            else "OKX 模拟盘盘口暂不可用，盈利减仓将重新评估。"
        )
        return ExecutionResult(
            order_id="profit_lock_deferred", symbol=decision.symbol,
            side=side, order_type="limit", quantity=0.0, price=price,
            status=OrderStatus.REJECTED,
            raw_response={
                "execution_blocker": PROFIT_LOCK_LIQUIDITY_BLOCKER,
                "system_pre_submit_rejection": True,
                "okx_rejection": False,
                "do_not_persist_order": True,
                "profit_lock_execution": guard,
                "error": reason,
            },
        )

    async def _pending_exit_liquidity(self, symbol: str, side: str) -> dict[str, Any]:
        """Check market-close liquidity using only fresh execution-venue facts."""
        try:
            ccxt = await self._get_ccxt()
            fetch_book = getattr(ccxt, "executionFetchOrderBook", None)
            if not callable(fetch_book):
                return {}
            book, limits = await asyncio.gather(
                self._with_retry(fetch_book, self._to_swap_symbol(symbol)),
                self._fetch_native_price_limit(symbol, execution_market=True),
            )
            if limits.get("price_limit_source_endpoint") != "executionGetPublicPriceLimit":
                return {}
            if (limits.get("price_limit_info") or {}).get("enabled") in (False, "false"):
                return {}
            bound = self._safe_float(limits.get("buy_price_limit" if side == "buy" else "sell_price_limit"))
            if not isfinite(bound) or bound <= 0:
                return {}
            now_ms = time.time() * 1000
            for stamp in (book.get("timestamp"), limits.get("price_limit_timestamp_ms")):
                if not 0 <= now_ms - self._safe_float(stamp) <= 10000:
                    return {}

            def side_prices(levels: list[Any]) -> list[float]:
                prices = []
                for level in levels:
                    if not isinstance(level, (list, tuple)) or len(level) < 2:
                        continue
                    price, size = self._safe_float(level[0]), self._safe_float(level[1])
                    if isfinite(price) and price > 0 and isfinite(size) and size > 0:
                        prices.append(price)
                return prices

            if not isinstance(book.get("bids"), list) or not isinstance(book.get("asks"), list):
                return {}
            bids, asks = side_prices(book["bids"]), side_prices(book["asks"])
            opposing_levels = book["asks"] if side == "buy" else book["bids"]
            prices = asks if side == "buy" else bids
            if opposing_levels and not prices:
                return {}
            quote = (min(prices) if side == "buy" else max(prices)) if prices else None
            if quote is None:
                reason = "execution_book_has_no_opposing_orders"
            elif (quote > bound if side == "buy" else quote < bound):
                reason = "no_quote_inside_execution_price_limit"
            else:
                reason = "quote_inside_execution_price_limit"
            return {
                "blocked": reason != "quote_inside_execution_price_limit",
                "reason": reason,
                "side": side,
                "opposing_quote": quote,
                "best_bid": max(bids) if bids else 0.0,
                "best_ask": min(asks) if asks else 0.0,
                "allowed_price_bound": bound,
                "price_limits": limits,
                "quote_timestamp_ms": book.get("timestamp"),
                "price_limit_timestamp_ms": limits.get("price_limit_timestamp_ms"),
                "source": "okx_execution_market",
                "quote_source": "okx_execution_order_book",
                "checked_at": datetime.now(UTC).isoformat(),
            }
        except Exception as exc:
            logger.warning("pending exit liquidity check unavailable", symbol=symbol, error=safe_error_text(exc, limit=180))
            return {}

    @staticmethod
    def _format_okx_number(value: float) -> str:
        try:
            decimal_value = Decimal(str(value))
        except (InvalidOperation, ValueError):
            return str(value)
        formatted = format(decimal_value.normalize(), "f")
        if "." in formatted:
            formatted = formatted.rstrip("0").rstrip(".")
        return formatted or "0"

    def _safe_float(self, value: Any, default: float = 0.0) -> float:
        try:
            if value is None:
                return default
            return float(value)
        except (TypeError, ValueError):
            return default

    def _exit_position_mismatch_diagnostics(
        self,
        positions: list[dict[str, Any]] | None,
        *,
        decision_symbol: str,
        okx_symbol: str,
        target_side: str,
        exit_side: str,
        source: str,
    ) -> dict[str, Any]:
        expected_symbol = normalize_trading_symbol(decision_symbol)
        expected_inst_id = okx_inst_id_from_symbol(decision_symbol)
        rows = [
            self._exit_position_candidate_diagnostic(
                position,
                expected_symbol=expected_symbol,
                target_side=target_side,
            )
            for position in positions or []
            if isinstance(position, dict)
        ]
        matching_contracts = [
            self._safe_float(row.get("contracts"), 0.0)
            for row in rows
            if row.get("matches_expected_symbol")
            and row.get("matches_target_side")
            and self._safe_float(row.get("contracts"), 0.0) > 0
        ]
        nonzero_same_symbol_sides = sorted(
            {
                str(row.get("side") or "")
                for row in rows
                if row.get("matches_expected_symbol")
                and self._safe_float(row.get("contracts"), 0.0) > 0
            }
        )
        return {
            "source": source,
            "decision_symbol": decision_symbol,
            "normalized_decision_symbol": expected_symbol,
            "expected_okx_inst_id": expected_inst_id,
            "okx_symbol": okx_symbol,
            "target_position_side": target_side,
            "exit_order_side": exit_side,
            "positions_returned": len(rows),
            "matching_position_count": len(matching_contracts),
            "matching_contracts_total": round(sum(matching_contracts), 12),
            "nonzero_same_symbol_sides": nonzero_same_symbol_sides,
            "candidates": rows[:20],
            "candidate_limit_applied": len(rows) > 20,
        }

    def _exit_position_candidate_diagnostic(
        self,
        position: dict[str, Any],
        *,
        expected_symbol: str,
        target_side: str,
    ) -> dict[str, Any]:
        info = position.get("info") if isinstance(position.get("info"), dict) else {}
        snapshot = parse_exchange_position_snapshot(
            position,
            symbol_normalizer=normalize_trading_symbol,
        )
        symbol = normalize_trading_symbol(
            (snapshot or {}).get("symbol") or info.get("instId") or position.get("symbol") or ""
        )
        raw_symbol = str(
            (snapshot or {}).get("raw_symbol") or info.get("instId") or position.get("symbol") or ""
        ).strip()
        side = str(
            (snapshot or {}).get("side") or position.get("side") or info.get("posSide") or ""
        ).lower()
        contracts = abs(
            self._safe_float((snapshot or {}).get("contracts"), 0.0)
            or self._position_contracts(position)
        )
        quantity = abs(self._safe_float((snapshot or {}).get("quantity"), 0.0))
        contract_size = abs(
            self._safe_float((snapshot or {}).get("contract_size"), 0.0)
            or self._safe_float(position.get("contractSize"), 0.0)
        )
        matches_symbol = bool(symbol and expected_symbol and symbol == expected_symbol)
        matches_side = bool(side and target_side and side == target_side)
        reasons: list[str] = []
        if not matches_symbol:
            reasons.append("symbol_mismatch")
        if not matches_side:
            reasons.append("side_mismatch")
        if contracts <= 0 and quantity <= 0:
            reasons.append("zero_contracts")
        if not reasons:
            reasons.append("matches")
        return {
            "raw_symbol": raw_symbol,
            "symbol": symbol,
            "expected_symbol": expected_symbol,
            "matches_expected_symbol": matches_symbol,
            "side": side,
            "target_side": target_side,
            "matches_target_side": matches_side,
            "contracts": contracts,
            "quantity": quantity,
            "contract_size": contract_size,
            "entry_price": self._safe_float((snapshot or {}).get("entry_price"), 0.0),
            "mark_price": self._safe_float((snapshot or {}).get("mark_price"), 0.0),
            "upl": self._safe_float((snapshot or {}).get("upl"), 0.0),
            "reason": ",".join(reasons),
        }

    def _is_contract_delivery_error(self, message: Any) -> bool:
        text = str(message or "").lower()
        return "51028" in text or "contract under delivery" in text

    def _exit_instrument_rejection_reason(self, inst_id: str) -> tuple[str, bool] | None:
        key = str(inst_id or "").strip().upper()
        item = self._exit_instrument_rejection_locks.get(key)
        if not key or item is None:
            return None
        locked_at, reason = item
        if time.monotonic() - locked_at > OKX_EXIT_INSTRUMENT_REJECTION_COOLDOWN_SECONDS:
            self._exit_instrument_rejection_locks.pop(key, None)
            return None
        return reason, True

    def _remember_exit_instrument_rejection(self, inst_id: str, reason: str) -> None:
        key = str(inst_id or "").strip().upper()
        if key:
            self._exit_instrument_rejection_locks[key] = (time.monotonic(), reason)

    def _exit_instrument_rejected_result(
        self,
        *,
        decision: DecisionOutput,
        side: str,
        price: float,
        request_params: dict[str, Any],
        params: dict[str, Any],
        okx_symbol: str,
        reason: str,
        lock_hit: bool,
    ) -> ExecutionResult:
        return ExecutionResult(
            order_id="okx_exit_instrument_rejected",
            symbol=decision.symbol,
            side=side,
            order_type="market",
            quantity=0.0,
            price=price,
            status=OrderStatus.REJECTED,
            timestamp=datetime.now(UTC),
            raw_response={
                "error": reason,
                "okx_native_reduce_market_order": True,
                "okx_exit_instrument_rejected": True,
                "okx_exit_instrument_rejection_cooldown": True,
                "okx_exit_instrument_rejection_lock_hit": lock_hit,
                "do_not_retry_unified_close": True,
                "request_params": request_params,
                "fallback_market_order_params": params,
                "okx_symbol": okx_symbol,
                "do_not_persist_order": True,
            },
        )

    def _contract_delivery_lock_reason(self, inst_id: str) -> str | None:
        key = str(inst_id or "").strip().upper()
        if not key:
            return None
        item = self._contract_delivery_locks.get(key)
        if item is None:
            return None
        locked_at, reason = item
        if time.monotonic() - locked_at > OKX_CONTRACT_DELIVERY_LOCK_SECONDS:
            self._contract_delivery_locks.pop(key, None)
            return None
        return reason

    def _remember_contract_delivery_lock(self, inst_id: str, reason: str) -> None:
        key = str(inst_id or "").strip().upper()
        if not key:
            return
        self._contract_delivery_locks[key] = (time.monotonic(), reason)

    def _contract_delivery_rejected_result(
        self,
        *,
        decision: DecisionOutput,
        side: str,
        price: float,
        request_params: dict[str, Any],
        params: dict[str, Any],
        okx_symbol: str,
        reason: str,
        lock_hit: bool,
    ) -> ExecutionResult:
        return ExecutionResult(
            order_id="contract_delivery_paused",
            symbol=decision.symbol,
            side=side,
            order_type="market",
            quantity=0.0,
            price=price,
            status=OrderStatus.REJECTED,
            timestamp=datetime.now(UTC),
            raw_response={
                "error": reason,
                "okx_contract_delivery_cooldown": True,
                "okx_contract_delivery_lock_hit": lock_hit,
                "okx_native_reduce_market_order": True,
                "request_params": request_params,
                "fallback_market_order_params": params,
                "okx_symbol": okx_symbol,
                "do_not_persist_order": True,
            },
        )

    def _position_contracts(self, position: dict[str, Any]) -> float:
        info = position.get("info") or {}
        raw_size = (
            position.get("contracts")
            or position.get("size")
            or position.get("positionAmt")
            or info.get("pos")
            or info.get("qty")
            or 0
        )
        try:
            return abs(float(raw_size))
        except (TypeError, ValueError):
            return 0.0

    def _position_matches_exit_side(
        self,
        position: dict[str, Any],
        target_side: str,
        *,
        decision_symbol: str | None = None,
    ) -> bool:
        expected_symbol = normalize_trading_symbol(decision_symbol)
        snapshot = parse_exchange_position_snapshot(
            position,
            symbol_normalizer=normalize_trading_symbol,
        )
        if snapshot:
            if expected_symbol and snapshot.get("symbol") != expected_symbol:
                return False
            side = str(snapshot.get("side") or "").lower()
            contracts = self._safe_float(snapshot.get("contracts"), 0.0)
            quantity = self._safe_float(snapshot.get("quantity"), 0.0)
            return side == target_side and max(abs(contracts), abs(quantity)) > 0
        info = position.get("info") if isinstance(position.get("info"), dict) else {}
        if expected_symbol:
            symbol = normalize_trading_symbol(info.get("instId") or position.get("symbol"))
            if not symbol or symbol != expected_symbol:
                return False
        side = str(position.get("side") or info.get("posSide") or "").lower()
        return side == target_side and self._position_contracts(position) > 0

    def _okx_position_side(self, position: dict[str, Any], target_side: str) -> str:
        """Return the OKX position side to submit for a close order."""
        info = position.get("info") or {}
        raw_side = str(info.get("posSide") or "").lower().strip()
        if raw_side in {"long", "short", "net"}:
            return raw_side
        return target_side

    async def _position_contracts_for_side(self, symbol: str, side: str) -> float:
        positions = await self.get_positions_strict(symbol)
        for position in positions or []:
            if self._position_matches_exit_side(position, side, decision_symbol=symbol):
                return self._position_contracts(position)
        return 0.0

    async def _find_active_exit_order(self, ccxt, okx_symbol: str, side: str) -> dict | None:
        """Return an active reduce-only close order for the same symbol and side."""
        try:
            orders = await self.get_open_orders_strict(okx_symbol)
        except Exception as e:
            logger.warning(
                "fetch native open exit orders failed",
                symbol=okx_symbol,
                side=side,
                error=safe_error_text(e),
            )
            raise

        for order in orders or []:
            info = order.get("info") or {}
            order_side = str(order.get("side") or info.get("side") or "").lower()
            if order_side != side:
                continue

            reduce_only = order.get("reduceOnly")
            if reduce_only in (None, ""):
                reduce_only = info.get("reduceOnly")
            if str(reduce_only).lower() != "true":
                continue

            status = self._order_status_from_ccxt(order.get("status") or info.get("state"))
            if status in {OrderStatus.OPEN, OrderStatus.PENDING, OrderStatus.PARTIAL}:
                return order
        return None

    async def _find_active_entry_order(self, ccxt, okx_symbol: str, side: str) -> dict | None:
        """Return an active non-reduce-only entry order for the same symbol/side."""
        try:
            orders = await self.get_open_orders_strict(okx_symbol)
        except Exception as e:
            logger.warning(
                "fetch native open entry orders failed",
                symbol=okx_symbol,
                side=side,
                error=safe_error_text(e),
            )
            raise

        for order in orders or []:
            info = order.get("info") or {}
            order_side = str(order.get("side") or info.get("side") or "").lower()
            if order_side != side:
                continue

            reduce_only = order.get("reduceOnly")
            if reduce_only in (None, ""):
                reduce_only = info.get("reduceOnly")
            if str(reduce_only).lower() == "true":
                continue

            ord_type = str(info.get("ordType") or order.get("type") or "").lower()
            if ord_type in {"oco", "conditional", "trigger"}:
                continue

            status = self._order_status_from_ccxt(order.get("status") or info.get("state"))
            if status in {OrderStatus.OPEN, OrderStatus.PENDING, OrderStatus.PARTIAL}:
                return order
        return None

    def _order_age_seconds(self, order: dict[str, Any]) -> float:
        """Best-effort age for an OKX order from CCXT normalized/raw timestamps."""
        info = order.get("info") or {}
        raw_ts = (
            order.get("timestamp")
            or info.get("cTime")
            or info.get("uTime")
            or info.get("createdTime")
            or info.get("created_at")
        )
        try:
            ts = self._safe_float(raw_ts, 0.0)
            if ts <= 0:
                raise ValueError("missing timestamp")
            if ts > 1_000_000_000_000:
                ts = ts / 1000.0
            return max(time.time() - ts, 0.0)
        except Exception as exc:
            logger.debug(
                "failed to parse OKX order timestamp",
                raw_timestamp=raw_ts,
                error=safe_error_text(exc),
            )

        raw_dt = order.get("datetime") or info.get("datetime")
        if raw_dt:
            try:
                dt = datetime.fromisoformat(str(raw_dt).replace("Z", "+00:00"))
                return max((datetime.now(UTC) - dt.astimezone(UTC)).total_seconds(), 0.0)
            except Exception as exc:
                logger.debug(
                    "failed to parse OKX order datetime",
                    raw_datetime=raw_dt,
                    error=safe_error_text(exc),
                )
        return EXIT_ORDER_REPLACE_AFTER_SECONDS

    async def _cancel_stale_exit_order(
        self,
        ccxt,
        order: dict[str, Any],
        okx_symbol: str,
        order_id: str,
        order_age: float,
    ) -> dict[str, Any]:
        """Cancel a stale close order before submitting a fresher reduce-only close."""
        try:
            await self._cancel_order_native(ccxt, order_id, okx_symbol)
            logger.warning(
                "stale OKX exit order cancelled for replace",
                symbol=okx_symbol,
                order_id=order_id,
                age_seconds=order_age,
            )
            return {"cancel_success": True}
        except Exception as e:
            error_text = safe_error_text(e, limit=300)
            pending_settlement = self._is_order_pending_settlement_error(error_text)
            log_method = logger.info if pending_settlement else logger.warning
            log_method(
                (
                    "stale OKX exit order cancellation is pending settlement"
                    if pending_settlement
                    else "failed to cancel stale OKX exit order for replace"
                ),
                symbol=okx_symbol,
                order_id=order_id,
                age_seconds=order_age,
                error=error_text,
            )
            return {
                "cancel_success": False,
                "cancel_error": error_text,
                "cancel_pending_settlement": pending_settlement,
            }

    def _order_fee_cost(self, order: dict) -> float:
        fee = order.get("fee")
        if isinstance(fee, dict):
            return self._safe_float(fee.get("cost"), 0.0)
        info_fee = (order.get("info") or {}).get("fee")
        return abs(self._safe_float(info_fee, 0.0))

    def _is_no_position_error(self, message: str) -> bool:
        lowered = str(message or "").lower()
        return (
            "51169" in lowered
            or "don't have any positions in this direction" in lowered
            or "no matching position to close" in lowered
        )

    @staticmethod
    def _is_order_pending_settlement_error(message: str) -> bool:
        text = str(message or "").lower()
        return (
            "51410" in text or "already in canceling status" in text or "pending settlement" in text
        )

    def _entry_order_amount(
        self,
        ccxt,
        market: dict[str, Any],
        position_value: float,
        price: float,
        balance: float,
        leverage: float,
        *,
        reference_price: float | None = None,
        authorized_fill_ceiling_usdt: float | None = None,
    ) -> tuple[float, float]:
        """Return (contracts, base_quantity) for OKX swap orders.

        CCXT/OKX expects perpetual swap amounts in contracts, while the rest of
        the app tracks position quantity in base coin units for PnL display.
        """
        if price <= 0 or position_value <= 0:
            return 0.0, 0.0
        del balance, leverage

        contract_size = self._contract_size(market)
        planned_contracts = position_value / (price * contract_size)
        amount_min = self._amount_min(market)
        min_contracts = amount_min if amount_min > 0 else 0.0
        contracts = planned_contracts

        # Validate the minimum against the refreshed reference quote, while
        # sizing the quantity against the conservative fill-risk price. A
        # small price-band move must not turn one valid minimum contract into
        # zero contracts before submission.
        minimum_price = max(
            self._safe_float(reference_price, 0.0),
            0.0,
        ) or price
        minimum_notional = min_contracts * contract_size * minimum_price
        if min_contracts > 0 and position_value + 1e-8 < minimum_notional:
            return 0.0, 0.0

        # The sizing contract is expressed in executable exchange steps. A
        # downward precision round can silently turn a target such as 1.97
        # contracts into 1 contract even though two contracts are within the
        # signed fill ceiling. Round up when the next native step is covered;
        # otherwise keep the largest step that remains within that ceiling.
        step = self._amount_step(market)
        if step > 0:
            rounded_up = self._ceil_to_amount_step(contracts, market)
            fill_ceiling = max(
                self._safe_float(authorized_fill_ceiling_usdt, 0.0),
                position_value,
            )
            ceiling_contracts = fill_ceiling / (price * contract_size)
            if rounded_up * price * contract_size <= fill_ceiling + 1e-8:
                contracts = rounded_up
            else:
                contracts = min(
                    contracts,
                    self._floor_to_amount_step(ceiling_contracts, market),
                )
        try:
            precise_contracts = float(
                ccxt.amount_to_precision(market["symbol"], contracts)
            )
            contracts = precise_contracts
        except Exception as exc:
            logger.debug(
                "OKX amount precision failed for position size",
                symbol=market.get("symbol"),
                contracts=contracts,
                error=safe_error_text(exc),
            )
        contracts = self._normalize_order_contracts(ccxt, market, contracts, min_contracts)

        # A fill-drift reserve covers execution price uncertainty; it does not
        # authorize increasing the order's reference notional by one lot.
        reference_notional = contracts * contract_size * minimum_price
        if reference_notional > position_value + 1e-8:
            contracts = self._floor_to_amount_step(
                position_value / (contract_size * minimum_price), market,
            )
        if contracts <= 0 or (min_contracts > 0 and contracts + 1e-12 < min_contracts):
            return 0.0, 0.0
        return contracts, contracts * contract_size

    def _entry_market_fill_risk_price(
        self,
        *,
        side: str,
        reference_price: float,
        price_limit: dict[str, Any],
    ) -> float:
        """Bound notional at the upper price band for both entry directions."""

        price = max(self._safe_float(reference_price, 0.0), 0.0)
        if str(side or "").lower() not in {"buy", "sell"}:
            return price
        buy_limit = max(
            self._safe_float(price_limit.get("buy_price_limit"), 0.0),
            0.0,
        )
        return max(price, buy_limit)

    def _entry_protection_risk(
        self,
        *,
        decision: DecisionOutput,
        side: str,
        reference_price: float,
        price_limit: dict[str, Any],
        stop_loss_price: float,
        planned_notional_usdt: float,
        bounded_entry_limit: float | None = None,
    ) -> dict[str, Any]:
        """Keep widened native stops inside the already approved loss budget."""

        raw = decision.raw_response if isinstance(decision.raw_response, dict) else {}
        sizing = raw.get("profit_risk_sizing") or {}
        price = max(self._safe_float(reference_price), 0.0)
        upper = max(price, self._safe_float(price_limit.get("buy_price_limit")))
        lower_limit = self._safe_float(price_limit.get("sell_price_limit"))
        lower = min(price, lower_limit) if lower_limit > 0 else price
        venue_worst_entry = upper if side == "buy" else lower
        worst_entry = venue_worst_entry
        if bounded_entry_limit is not None:
            # Both the passive leg and its IOC fallback enforce this adverse bound.
            worst_entry = (
                min(worst_entry, bounded_entry_limit)
                if side == "buy" else max(worst_entry, bounded_entry_limit)
            )
        stop = max(self._safe_float(stop_loss_price), 0.0)
        declared_stress = self._safe_float(sizing.get("stressed_loss_fraction"))
        stop_ratio = stop / worst_entry if worst_entry > 0 else 0.0
        stop_is_same_scale = 0.5 <= stop_ratio <= 1.5
        stop_direction_valid = (
            stop < worst_entry if side == "buy" else stop > worst_entry
        )
        stop_distance = (
            abs(stop - worst_entry)
            if stop > 0 and worst_entry > 0 and stop_direction_valid
            else 0.0
        )
        stop_distance_fraction = stop_distance / worst_entry if worst_entry > 0 else 0.0
        components = sizing.get("stress_components") or {}
        stop_slippage_tail = max(
            self._safe_float(components.get("actual_stop_slippage_tail_fraction")), 0.0
        )
        stop_stress = stop_gap_stressed_loss_fraction(
            stop_distance_fraction=stop_distance_fraction,
            stop_slippage_fraction=stop_slippage_tail,
            stop_trigger_to_entry_price_ratio=stop_ratio,
        )
        stress = max(declared_stress, stop_stress)
        risk_budget = max(self._safe_float(sizing.get("risk_budget_usdt")), 0.0)
        reserve = max(
            self._safe_float(sizing.get("estimated_fill_drift_reserve_fraction")), 0.0
        )
        maximum = (
            min(planned_notional_usdt, risk_budget / (stress * (1.0 + reserve)))
            if risk_budget > 0 and stress > 0 and stop > 0 and worst_entry > 0
            else 0.0
        )
        return {
            "source": (
                "formatted_native_stop_and_bounded_entry_limit"
                if bounded_entry_limit is not None
                else "formatted_native_stop_and_pre_submit_price_band"
            ),
            "side": side,
            "stop_loss_price": stop,
            "worst_entry_price": worst_entry,
            "venue_worst_entry_price": venue_worst_entry,
            "bounded_entry_limit": bounded_entry_limit,
            "stop_price_same_scale": stop_is_same_scale,
            "stop_direction_valid": stop_direction_valid,
            "stop_distance_fraction": stop_distance_fraction,
            "stop_slippage_tail_fraction": stop_slippage_tail,
            "stop_gap_stressed_loss_fraction": stop_stress,
            "stressed_loss_fraction": stress,
            "risk_budget_usdt": risk_budget,
            "maximum_notional_usdt": max(maximum, 0.0),
            "original_notional_usdt": planned_notional_usdt,
        }

    def _entry_fill_integrity(
        self,
        *,
        order: dict[str, Any],
        okx_symbol: str,
        reference_price: float,
        execution_price: float,
    ) -> dict[str, Any]:
        """Reject a confirmed fill whose price or native instrument is impossible.

        A market order can be acknowledged while the demo account returns a
        stale or cross-instrument fill. Treating that response as a normal fill
        poisons the risk contract and creates a false position valuation.
        """

        reasons: list[str] = []
        reference = max(self._safe_float(reference_price), 0.0)
        execution = max(self._safe_float(execution_price), 0.0)
        if reference <= 0 or execution <= 0:
            reasons.append("execution_price_integrity_inputs_missing")
        elif max(execution / reference, reference / execution) > OKX_ENTRY_FILL_PRICE_ANOMALY_RATIO:
            reasons.append("execution_price_far_from_pre_submit_quote")

        info = order.get("info") if isinstance(order.get("info"), dict) else {}
        expected_inst_id = okx_inst_id_from_symbol(okx_symbol)
        actual_inst_id = str(info.get("instId") or order.get("instId") or "").strip().upper()
        if actual_inst_id and expected_inst_id and actual_inst_id != expected_inst_id:
            reasons.append("execution_instrument_mismatch")
        actual_uly = str(info.get("uly") or order.get("uly") or "").strip().upper()
        expected_uly = expected_inst_id[: -len("-SWAP")] if expected_inst_id.endswith("-SWAP") else ""
        if actual_uly and expected_uly and actual_uly != expected_uly:
            reasons.append("execution_underlying_mismatch")

        return {
            "ok": not reasons,
            "reasons": list(dict.fromkeys(reasons)),
            "reference_price": round(reference, 12),
            "execution_price": round(execution, 12),
            "price_ratio": round(max(execution / reference, reference / execution), 8)
            if reference > 0 and execution > 0
            else 0.0,
            "expected_inst_id": expected_inst_id,
            "actual_inst_id": actual_inst_id,
            "expected_uly": expected_uly,
            "actual_uly": actual_uly,
            "threshold_ratio": OKX_ENTRY_FILL_PRICE_ANOMALY_RATIO,
        }

    def _entry_order_rule_snapshot(
        self,
        market: dict[str, Any],
        *,
        price: float,
        balance: float,
        leverage: float,
        planned_notional_usdt: float,
        final_contracts: float,
        fill_risk_price: float | None = None,
        authorized_fill_ceiling_usdt: float | None = None,
    ) -> dict[str, Any]:
        contract_size = self._contract_size(market)
        amount_min = self._amount_min(market)
        amount_step = self._amount_step(market)
        amount_market_max = self._amount_market_max(market)
        sizing_price = max(float(fill_risk_price or price or 0.0), 0.0)
        planned_contracts = (
            planned_notional_usdt / (sizing_price * contract_size)
            if sizing_price > 0 and contract_size > 0 and planned_notional_usdt > 0
            else 0.0
        )
        min_notional = amount_min * contract_size * price if price > 0 else 0.0
        final_notional = max(final_contracts, 0.0) * contract_size * max(price, 0.0)
        maximum_fill_notional = max(final_contracts, 0.0) * contract_size * sizing_price
        fill_ceiling = max(
            self._safe_float(authorized_fill_ceiling_usdt, 0.0),
            max(planned_notional_usdt, 0.0),
        )
        effective_leverage = max(float(leverage or 1.0), 1.0)
        return {
            "okx_symbol": market.get("symbol"),
            "price": round(max(price, 0.0), 12),
            "fill_risk_price": round(sizing_price, 12),
            "fill_risk_price_source": (
                "okx_buy_price_limit"
                if sizing_price > max(price, 0.0) + 1e-12
                else "current_reference_price"
            ),
            "contract_size": round(contract_size, 12),
            "amount_min_contracts": round(amount_min, 12),
            "amount_step_contracts": round(amount_step, 12),
            "amount_max_market_contracts": round(amount_market_max, 12),
            "min_notional_usdt": round(min_notional, 8),
            "available_balance_usdt": round(max(balance, 0.0), 8),
            "leverage": round(effective_leverage, 6),
            "affordable_notional_usdt": round(max(balance, 0.0) * effective_leverage, 8),
            "planned_notional_usdt": round(max(planned_notional_usdt, 0.0), 8),
            "planned_contracts_raw": round(max(planned_contracts, 0.0), 12),
            "final_contracts": round(max(final_contracts, 0.0), 12),
            "final_base_quantity": round(max(final_contracts, 0.0) * contract_size, 12),
            "final_notional_usdt": round(final_notional, 8),
            "maximum_fill_notional_usdt": round(maximum_fill_notional, 8),
            "authorized_fill_ceiling_usdt": round(fill_ceiling, 8),
            "required_margin_usdt": round(final_notional / effective_leverage, 8),
            "planned_below_minimum_contracts": bool(
                amount_min > 0 and 0 < planned_contracts < amount_min
            ),
            "market_order_within_max_size": bool(
                amount_market_max <= 0 or final_contracts <= amount_market_max
            ),
            "pre_submit_valid": bool(
                final_contracts > 0
                and (amount_min <= 0 or final_contracts >= amount_min)
                and (amount_market_max <= 0 or final_contracts <= amount_market_max)
                and maximum_fill_notional <= fill_ceiling + 1e-8
            ),
        }

    def _sizing_fill_ceiling(self, decision: DecisionOutput) -> float:
        raw = decision.raw_response if isinstance(decision.raw_response, dict) else {}
        sizing = raw.get("profit_risk_sizing")
        if not isinstance(sizing, dict):
            return 0.0
        return max(
            self._safe_float(sizing.get("fill_notional_ceiling_usdt"), 0.0),
            0.0,
        )

    def _minimum_order_notional(self, market: dict[str, Any], price: float) -> float:
        min_contracts = self._amount_min(market)
        contract_size = self._contract_size(market)
        if min_contracts <= 0 or contract_size <= 0 or price <= 0:
            return 0.0
        return min_contracts * contract_size * price

    def _entry_exchange_rejection_result(
        self,
        *,
        decision: DecisionOutput,
        side: str,
        price: float,
        exchange_error: Exception | str,
        okx_symbol: str,
        contract_size: float,
        order_quantity: float,
        base_quantity: float,
        okx_order_rules: dict[str, Any],
        request_params: dict[str, Any],
        leverage_check: dict[str, Any] | None = None,
    ) -> ExecutionResult:
        """Return a structured rejected result when OKX still rejects an entry."""

        error_text = safe_error_text(exchange_error, limit=500)
        error_code = str(getattr(exchange_error, "code", "") or "") or None
        error_payload = getattr(exchange_error, "payload", None)
        margin_rejection = error_code == "51008"
        capacity = (
            okx_order_rules.get("account_order_capacity_after_rejection")
            or okx_order_rules.get("account_order_capacity")
            or {}
        )
        direction_unavailable = bool(
            margin_rejection
            and capacity.get("verified") is True
            and capacity.get("direction_max_contracts") == 0
        )
        margin_message = (
            "OKX 51008\uff1a\u8be5\u5408\u7ea6\u5f53\u524d\u65b9\u5411\u6700\u5927\u53ef\u5f00\u6570\u91cf\u4e3a 0 \u5f20\uff0c"
            "\u4ea4\u6613\u6240\u5df2\u62d2\u5355\uff0c\u672a\u6210\u4ea4\uff1b\u7cfb\u7edf\u5c06\u81ea\u52a8\u590d\u67e5\u989d\u5ea6\u3002"
            if direction_unavailable
            else "OKX 51008\uff1a\u4ea4\u6613\u6240\u62d2\u7edd\u4e86\u672c\u6b21\u4fdd\u8bc1\u91d1/\u65b9\u5411\u989d\u5ea6\u7533\u8bf7\uff0c"
            "\u8ba2\u5355\u672a\u6210\u4ea4\u3002\u8d26\u6237\u603b\u53ef\u7528\u4f59\u989d\u4e0d\u7b49\u4e8e\u8be5\u5408\u7ea6\u65b9\u5411\u7684\u53ef\u5f00\u989d\u5ea6\u3002"
        )

        return ExecutionResult(
            order_id="okx_rejected",
            symbol=decision.symbol,
            side=side,
            order_type="market",
            quantity=0.0,
            price=price,
            status=OrderStatus.REJECTED,
            raw_response={
                "error": margin_message if margin_rejection else (
                    "OKX 拒绝了开仓订单；系统已记录提交前规则快照、计划张数、"
                    "最终张数和交易所返回原因，供执行详情定位。"
                ),
                "raw_error": error_text,
                "okx_error_code": error_code,
                "okx_error_payload": (error_payload if isinstance(error_payload, dict) else None),
                "execution_blocker": (
                    "okx_account_direction_capacity_zero"
                    if direction_unavailable
                    else "okx_account_margin_or_capacity_rejection"
                    if margin_rejection
                    else "okx_exchange_rejection"
                ),
                "system_pre_submit_rejection": False,
                "okx_rejection": True,
                "okx_symbol": okx_symbol,
                "contract_size": contract_size,
                "planned_order_contracts": order_quantity,
                "planned_base_quantity": base_quantity,
                "okx_order_rules": okx_order_rules,
                "request_params": request_params,
                "leverage_check": dict(leverage_check or {}),
            },
        )

    def _entry_market_order_size_adjustment(
        self,
        *,
        decision: DecisionOutput,
        side: str,
        price: float,
        okx_symbol: str,
        contract_size: float,
        order_quantity: float,
        base_quantity: float,
        okx_order_rules: dict[str, Any],
    ) -> dict[str, Any] | ExecutionResult | None:
        max_market_contracts = self._safe_float(
            okx_order_rules.get("amount_max_market_contracts"), 0.0
        ) or self._amount_market_max(okx_order_rules)
        account_capacity = okx_order_rules.get("account_order_capacity") or {}
        account_max = self._safe_float(
            account_capacity.get("direction_max_contracts"), 0.0
        )
        limits = [value for value in (max_market_contracts, account_max) if value > 0]
        max_contracts = min(limits) if limits else 0.0
        if max_contracts <= 0 or order_quantity <= max_contracts:
            return None
        amount_step = self._safe_float(okx_order_rules.get("amount_step_contracts"), 0.0)
        adjusted_contracts = min(order_quantity, max_contracts)
        if amount_step > 0:
            step = Decimal(str(amount_step))
            adjusted_contracts = float(
                (Decimal(str(adjusted_contracts)) / step).to_integral_value(
                    rounding=ROUND_FLOOR
                ) * step
            )
        adjusted_base_quantity = adjusted_contracts * contract_size
        adjusted_notional = adjusted_base_quantity * max(price, 0.0)
        amount_min = self._safe_float(okx_order_rules.get("amount_min_contracts"), 0.0)
        min_notional = self._safe_float(okx_order_rules.get("min_notional_usdt"), 0.0)
        if adjusted_contracts <= 0 or (amount_min > 0 and adjusted_contracts + 1e-12 < amount_min):
            return self._entry_market_order_size_rejection_result(
                decision=decision,
                side=side,
                price=price,
                okx_symbol=okx_symbol,
                contract_size=contract_size,
                order_quantity=order_quantity,
                base_quantity=base_quantity,
                okx_order_rules=okx_order_rules,
                blocker="system_pre_submit_market_order_max_too_small_after_cap",
                error=(
                    "计划张数超过 OKX 单笔市价单或账户方向额度上限，按上限缩量后低于最小下单张数，"
                    "系统未提交无效订单。"
                ),
            )
        if min_notional > 0 and adjusted_notional + 1e-12 < min_notional:
            return self._entry_market_order_size_rejection_result(
                decision=decision,
                side=side,
                price=price,
                okx_symbol=okx_symbol,
                contract_size=contract_size,
                order_quantity=order_quantity,
                base_quantity=base_quantity,
                okx_order_rules=okx_order_rules,
                blocker="system_pre_submit_market_order_max_notional_below_min_after_cap",
                error=(
                    "计划张数超过 OKX 单笔市价单或账户方向额度上限，按上限缩量后的名义金额低于最小要求，"
                    "系统未提交无效订单。"
                ),
            )
        original_notional = base_quantity * max(price, 0.0)
        reduction_ratio = (
            max(0.0, 1.0 - (adjusted_notional / original_notional))
            if original_notional > 0
            else 0.0
        )
        return {
            "applied": True,
            "reason": (
                "okx_account_direction_max_size"
                if account_max > 0 and account_max == max_contracts
                else "okx_single_market_order_max_size"
            ),
            "original_planned_order_contracts": order_quantity,
            "original_planned_base_quantity": base_quantity,
            "original_planned_notional_usdt": round(original_notional, 8),
            "adjusted_order_contracts": adjusted_contracts,
            "adjusted_base_quantity": adjusted_base_quantity,
            "adjusted_notional_usdt": round(adjusted_notional, 8),
            "amount_max_market_contracts": max_market_contracts,
            "account_max_contracts": account_max,
            "effective_max_contracts": max_contracts,
            "risk_notional_reduction_ratio": round(reduction_ratio, 8),
            "okx_symbol": okx_symbol,
            "contract_size": contract_size,
        }

    def _entry_market_order_size_rejection_result(
        self,
        *,
        decision: DecisionOutput,
        side: str,
        price: float,
        okx_symbol: str,
        contract_size: float,
        order_quantity: float,
        base_quantity: float,
        okx_order_rules: dict[str, Any],
        blocker: str = "system_pre_submit_market_order_max",
        error: str | None = None,
    ) -> ExecutionResult:
        max_market_contracts = self._safe_float(
            okx_order_rules.get("amount_max_market_contracts"), 0.0
        ) or self._amount_market_max(okx_order_rules)
        return ExecutionResult(
            order_id="rejected",
            symbol=decision.symbol,
            side=side,
            order_type="market",
            quantity=0.0,
            price=price,
            status=OrderStatus.REJECTED,
            raw_response={
                "error": error
                or (
                    "计划市场单张数超过 OKX 单笔市价单上限，系统已在提交前拦截，"
                    "未向 OKX 发送必然被拒绝的订单。"
                ),
                "execution_blocker": blocker,
                "system_pre_submit_rejection": True,
                "okx_rejection": False,
                "okx_symbol": okx_symbol,
                "contract_size": contract_size,
                "planned_order_contracts": order_quantity,
                "planned_base_quantity": base_quantity,
                "amount_max_market_contracts": max_market_contracts,
                # Keep the rejection envelope identical to the direct
                # minimum-order guard so dashboard/audit consumers can
                # explain every pre-submit block from one contract.
                "okx_min_order_notional_usdt": round(
                    self._safe_float(okx_order_rules.get("min_notional_usdt"), 0.0),
                    8,
                ),
                "affordable_notional_usdt": round(
                    self._safe_float(
                        okx_order_rules.get("affordable_notional_usdt"),
                        0.0,
                    ),
                    8,
                ),
                "planned_order_notional_usdt": round(
                    max(base_quantity, 0.0) * max(price, 0.0),
                    8,
                ),
                "okx_order_rules": okx_order_rules,
            },
        )

    def _capped_quantity_from_position_limit_error(
        self,
        message: str,
        ccxt,
        market: dict[str, Any],
        current_quantity: float,
    ) -> float | None:
        """Parse OKX 51004 max-position errors and return a retry quantity."""
        text = str(message or "")
        if "51004" not in text and "maximum position amount" not in text.lower():
            return None
        match = re.search(r"more than\s+([\d,]+(?:\.\d+)?)\s*\(contracts\)", text, re.IGNORECASE)
        if not match:
            return None
        try:
            max_contracts = float(match.group(1).replace(",", ""))
        except (TypeError, ValueError):
            return None
        if max_contracts <= 0 or max_contracts >= current_quantity:
            return None

        capped = max_contracts
        try:
            capped = float(ccxt.amount_to_precision(market["symbol"], capped))
        except Exception as exc:
            logger.debug(
                "OKX amount precision failed for capped quantity",
                symbol=market.get("symbol"),
                capped=capped,
                error=safe_error_text(exc),
            )
        min_contracts = self._amount_min(market)
        if min_contracts > 0 and capped < min_contracts:
            return None
        return capped if capped > 0 else None

    def _amount_min(self, market: dict[str, Any]) -> float:
        values = [
            self._safe_float(((market.get("limits") or {}).get("amount") or {}).get("min"), 0.0),
            self._market_info_float(market, "minSz", "min_size", "minSize"),
            self._amount_step(market),
        ]
        return max((value for value in values if value > 0), default=0.0)

    def _amount_step(self, market: dict[str, Any]) -> float:
        info_step = self._market_info_float(market, "lotSz", "stepSize", "amount_step")
        if info_step > 0:
            return info_step
        precision_amount = self._safe_float((market.get("precision") or {}).get("amount"), 0.0)
        if 0 < precision_amount <= 1:
            return precision_amount
        return 0.0

    def _amount_market_max(self, market: dict[str, Any]) -> float:
        info_max = self._market_info_float(
            market,
            "maxMktSz",
            "maxMarketSz",
            "maxMarketSize",
            "max_market_size",
        )
        if info_max > 0:
            return info_max
        return self._safe_float(((market.get("limits") or {}).get("amount") or {}).get("max"), 0.0)

    def _market_info_float(self, market: dict[str, Any], *keys: str) -> float:
        info = market.get("info") or {}
        for key in keys:
            value = self._safe_float(info.get(key), 0.0)
            if value > 0:
                return value
        return 0.0

    def _normalize_order_contracts(
        self,
        ccxt,
        market: dict[str, Any],
        contracts: float,
        min_contracts: float | None = None,
    ) -> float:
        minimum = min_contracts if min_contracts is not None else self._amount_min(market)
        if contracts <= 0 and minimum <= 0:
            return 0.0
        target = max(float(contracts), float(minimum or 0.0))
        try:
            normalized = float(ccxt.amount_to_precision(market["symbol"], target))
        except Exception as exc:
            logger.debug(
                "OKX amount precision failed for normalized order size",
                symbol=market.get("symbol"),
                contracts=target,
                error=safe_error_text(exc),
            )
            normalized = target

        if normalized <= 0 or (minimum > 0 and normalized < minimum):
            normalized = self._ceil_to_amount_step(max(target, minimum), market)
        return normalized if normalized > 0 else 0.0

    def _exit_market_order_slices(
        self,
        ccxt,
        market: dict[str, Any],
        contracts: float,
    ) -> list[float]:
        max_contracts = self._amount_market_max(market)
        if contracts <= 0 or max_contracts <= 0 or contracts <= max_contracts:
            return []

        chunks: list[float] = []
        remaining = contracts
        minimum = self._amount_min(market)
        while remaining > 1e-12:
            chunk = min(remaining, max_contracts)
            chunk = self._clamp_exit_chunk_contracts(ccxt, market, chunk)
            if chunk <= 0:
                break
            if minimum > 0 and chunk < minimum:
                break
            chunks.append(chunk)
            remaining = max(remaining - chunk, 0.0)
            if len(chunks) > 100:
                logger.warning(
                    "split exit order exceeded chunk safety limit",
                    symbol=market.get("symbol"),
                    requested_contracts=contracts,
                    max_contracts=max_contracts,
                )
                break
        return chunks if len(chunks) > 1 else []

    def _clamp_exit_chunk_contracts(self, ccxt, market: dict[str, Any], contracts: float) -> float:
        if contracts <= 0:
            return 0.0
        max_contracts = self._amount_market_max(market)
        amount = min(contracts, max_contracts) if max_contracts > 0 else contracts
        try:
            amount = float(ccxt.amount_to_precision(market["symbol"], amount))
        except Exception as exc:
            logger.debug(
                "OKX amount precision failed for split exit chunk",
                symbol=market.get("symbol"),
                contracts=amount,
                error=safe_error_text(exc),
            )
        if max_contracts > 0 and amount > max_contracts:
            amount = max_contracts
        return amount if amount > 0 else 0.0

    def _ceil_to_amount_step(self, amount: float, market: dict[str, Any]) -> float:
        step = self._amount_step(market)
        if amount <= 0 or step <= 0:
            return amount
        try:
            amount_decimal = Decimal(str(amount))
            step_decimal = Decimal(str(step))
            units = (amount_decimal / step_decimal).to_integral_value(rounding=ROUND_CEILING)
            return float(units * step_decimal)
        except (InvalidOperation, ValueError, ZeroDivisionError):
            return amount

    def _floor_to_amount_step(self, amount: float, market: dict[str, Any]) -> float:
        step = self._amount_step(market)
        if amount <= 0 or step <= 0:
            return amount
        try:
            amount_decimal = Decimal(str(amount))
            step_decimal = Decimal(str(step))
            units = (amount_decimal / step_decimal).to_integral_value(
                rounding=ROUND_FLOOR
            )
            return float(units * step_decimal)
        except (InvalidOperation, ValueError, ZeroDivisionError):
            return amount

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        ccxt = await self._get_ccxt()
        try:
            await self._cancel_order_native(ccxt, order_id, symbol)
            return True
        except Exception as e:
            logger.error("cancel order failed", order_id=order_id, error=safe_error_text(e))
            return False

    async def finalize_active_partial_entries(self) -> list[dict[str, Any]]:
        """Cancel residual quantities for every authoritative active partial entry."""

        ccxt = await self._get_ccxt()
        recovered: list[dict[str, Any]] = []
        for order in await self.get_open_orders_strict(None):
            info = order.get("info") if isinstance(order.get("info"), dict) else {}
            reduce_only = order.get("reduceOnly")
            if reduce_only in (None, ""):
                reduce_only = info.get("reduceOnly")
            if str(reduce_only or "").lower() in {"true", "1"}:
                continue
            filled_contracts = self._safe_float(
                order.get("filled") or info.get("accFillSz"),
                0.0,
            )
            amount_contracts = self._safe_float(
                order.get("amount") or info.get("sz"),
                0.0,
            )
            if filled_contracts <= 0 or amount_contracts <= filled_contracts:
                continue
            symbol = str(info.get("instId") or order.get("symbol") or "").strip()
            finalized = await self._finalize_partial_entry_order(
                ccxt,
                order,
                symbol,
            )
            finalization = finalized.get("entry_partial_fill_finalization")
            if not isinstance(finalization, dict):
                continue
            forced_close: dict[str, Any] = {}
            if finalization.get("terminal") is not True:
                forced_close = await self._force_close_stale_partial_entry(
                    ccxt,
                    finalized,
                    symbol,
                )
            recovered_terminal = bool(
                finalization.get("terminal") is True or forced_close.get("recovered") is True
            )
            recovered.append(
                {
                    "order_id": finalization.get("order_id"),
                    "symbol": normalize_trading_symbol(symbol),
                    "side": str(order.get("side") or info.get("side") or "").lower(),
                    "terminal": recovered_terminal,
                    "filled_contracts": finalization.get("filled_contracts"),
                    "cancelled_residual_contracts": finalization.get(
                        "cancelled_residual_contracts"
                    ),
                    "cancel_error": finalization.get("cancel_error"),
                    "forced_close": forced_close or None,
                }
            )
        return recovered

    async def _force_close_stale_partial_entry(
        self,
        ccxt: Any,
        order: dict[str, Any],
        symbol: str,
    ) -> dict[str, Any]:
        """Flatten a stale partial market entry when OKX will not terminalize its residual."""

        info = order.get("info") if isinstance(order.get("info"), dict) else {}
        order_id = str(order.get("id") or info.get("ordId") or "").strip()
        order_age_seconds = self._order_age_seconds(order)
        report: dict[str, Any] = {
            "version": "2026-07-29.stale-partial-entry-force-close.v1",
            "order_id": order_id,
            "order_age_seconds": order_age_seconds,
            "force_close_after_seconds": OKX_STALE_PARTIAL_ENTRY_FORCE_CLOSE_SECONDS,
            "attempted": False,
            "acknowledged": False,
            "recovered": False,
        }
        if order_age_seconds < OKX_STALE_PARTIAL_ENTRY_FORCE_CLOSE_SECONDS:
            report["status"] = "waiting_for_cancel_terminalization"
            return report

        order_side = str(order.get("side") or info.get("side") or "").strip().lower()
        target_side = {"buy": "long", "sell": "short"}.get(order_side)
        inst_id = okx_inst_id_from_symbol(info.get("instId") or symbol)
        if not order_id or target_side is None or not inst_id:
            report["status"] = "entry_identity_incomplete"
            return report

        positions = [
            position
            for position in await self.get_positions_strict(symbol)
            if self._position_matches_exit_side(
                position,
                target_side,
                decision_symbol=symbol,
            )
        ]
        before_contracts = sum(self._position_contracts(position) for position in positions)
        report["position_side"] = target_side
        report["position_contracts_before"] = before_contracts
        if before_contracts <= 0:
            report["status"] = "position_already_flat"
            return report

        close_position = getattr(ccxt, "privatePostTradeClosePosition", None)
        if not callable(close_position):
            report["status"] = "native_close_position_unavailable"
            return report

        exit_side = "sell" if target_side == "long" else "buy"
        existing_exit = await self._find_active_exit_order(ccxt, inst_id, exit_side)
        if existing_exit:
            existing_info = (
                existing_exit.get("info") if isinstance(existing_exit.get("info"), dict) else {}
            )
            existing_exit_id = str(
                existing_exit.get("id") or existing_info.get("ordId") or ""
            ).strip()
            existing_exit_age = self._order_age_seconds(existing_exit)
            report["existing_exit_order_id"] = existing_exit_id
            report["existing_exit_order_age_seconds"] = existing_exit_age
            if existing_exit_age < EXIT_ORDER_REPLACE_AFTER_SECONDS:
                report["status"] = "existing_exit_order_tracking"
                return report
            cancel_result = await self._cancel_stale_exit_order(
                ccxt,
                existing_exit,
                inst_id,
                existing_exit_id,
                existing_exit_age,
            )
            report["existing_exit_cancel"] = cancel_result
            if cancel_result.get("cancel_success") is not True:
                report["status"] = (
                    "existing_exit_pending_settlement"
                    if cancel_result.get("cancel_pending_settlement") is True
                    else "existing_exit_cancel_failed"
                )
                return report
            await asyncio.sleep(0.5)
            before_contracts = await self._position_contracts_for_side(symbol, target_side)
            report["position_contracts_before_replacement"] = before_contracts
            if before_contracts <= 0:
                report["status"] = "position_flat_after_existing_exit_cancel"
                return report

        position_side = self._okx_position_side(positions[0], target_side)
        request_params: dict[str, Any] = {
            "instId": inst_id,
            "mgnMode": str(info.get("tdMode") or "cross"),
            "autoCxl": True,
        }
        if position_side and position_side != "net":
            request_params["posSide"] = target_side
        report["attempted"] = True
        report["request_params"] = request_params
        try:
            response = await self._with_retry(close_position, request_params)
        except Exception as exc:
            report["status"] = "native_close_position_failed"
            report["error"] = safe_error_text(exc, limit=180)
            return report
        report["acknowledged"] = True
        report["response"] = response

        after_contracts = before_contracts
        residual_active = True
        for attempt in range(8):
            if attempt:
                await asyncio.sleep(0.75)
            after_contracts = await self._position_contracts_for_side(symbol, target_side)
            open_orders = await self.get_open_orders_strict(symbol)
            residual_active = any(
                str(row.get("id") or (row.get("info") or {}).get("ordId") or "").strip() == order_id
                for row in open_orders
            )
            if after_contracts <= max(before_contracts * 0.001, 1e-8) and not residual_active:
                break
        report["position_contracts_after"] = after_contracts
        report["residual_order_active_after"] = residual_active
        report["recovered"] = bool(
            after_contracts <= max(before_contracts * 0.001, 1e-8) and not residual_active
        )
        report["status"] = (
            "flattened_and_cancelled" if report["recovered"] else "verification_failed"
        )
        return report

    async def _cancel_order_native(
        self,
        ccxt: Any,
        order_id: Any,
        symbol: str,
    ) -> dict[str, Any]:
        """Cancel an OKX order by native instId/ordId, not CCXT symbol aliases."""

        cancel = getattr(ccxt, "privatePostTradeCancelOrder", None)
        if not callable(cancel):
            raise ExchangeAPIError("OKX native cancel-order API is unavailable")
        inst_id = okx_inst_id_from_symbol(symbol)
        ord_id = str(order_id or "").strip()
        if not inst_id or not ord_id:
            raise ExchangeAPIError(
                f"Cannot cancel OKX native order: instId={inst_id!r}, ordId={ord_id!r}"
            )
        params = {"instId": inst_id, "ordId": ord_id}
        response = await self._with_retry(cancel, params)
        self._raise_if_native_cancel_failed(response, order_id=ord_id, symbol=inst_id)
        return response if isinstance(response, dict) else {"response": response}

    def _raise_if_native_cancel_failed(
        self,
        response: Any,
        *,
        order_id: str,
        symbol: str,
    ) -> None:
        payload = response if isinstance(response, dict) else {}
        rows = payload.get("data") if isinstance(payload.get("data"), list) else []
        first = rows[0] if rows and isinstance(rows[0], dict) else {}
        code = str(payload.get("code") or "")
        s_code = str(first.get("sCode") or "")
        if code in {"", "0"} and s_code in {"", "0"}:
            return
        message = (
            first.get("sMsg")
            or payload.get("msg")
            or f"OKX native cancel failed for {symbol} {order_id}"
        )
        raise ExchangeAPIError(str(message))

    def _leverage_cache_key(self, okx_symbol: str, params: dict[str, Any]) -> tuple[str, str]:
        return (okx_symbol, str(params.get("mgnMode") or params.get("tdMode") or "cross"))

    def _cache_leverage(self, okx_symbol: str, params: dict[str, Any], leverage: float) -> None:
        if leverage > 0:
            self._leverage_cache[self._leverage_cache_key(okx_symbol, params)] = (
                float(leverage),
                time.monotonic(),
            )

    async def _fetch_current_leverage(
        self,
        ccxt,
        okx_symbol: str,
        params: dict[str, Any],
        *,
        max_age_seconds: float = 45.0,
        force: bool = False,
    ) -> tuple[float, dict[str, Any] | None]:
        key = self._leverage_cache_key(okx_symbol, params)
        cached = self._leverage_cache.get(key)
        if not force and cached and time.monotonic() - cached[1] <= max_age_seconds:
            return cached[0], None
        response = await self._with_retry(ccxt.fetch_leverage, okx_symbol, params)
        actual = self._extract_verified_leverage(response)
        self._cache_leverage(okx_symbol, params, actual)
        return actual, response

    def _is_leverage_open_order_limit_error(self, error: Any) -> bool:
        text = str(error or "").lower()
        return (
            "59670" in text
            or "more than 5 open orders" in text
            or "cancel to reduce your orders to 5" in text
        )

    def _is_leverage_maximum_limit_error(self, error: Any) -> bool:
        text = str(error or "").lower()
        return "59102" in text or "leverage exceeds the maximum limit" in text

    async def _recover_account_accepted_leverage(
        self,
        ccxt: Any,
        okx_symbol: str,
        params: dict[str, Any],
        *,
        rejected_leverage: int,
        current_leverage: float,
    ) -> dict[str, Any]:
        """Find the highest account-accepted leverage below a rejected target."""

        target = max(int(rejected_leverage), 1)
        current = int(round(current_leverage or 0.0))
        best = current if 1 <= current < target else 0
        lower = max(best + 1, 1)
        upper = target - 1
        attempts: list[dict[str, Any]] = []
        last_response: dict[str, Any] | None = None

        while lower <= upper and len(attempts) < OKX_MAX_LEVERAGE_RECOVERY_ATTEMPTS:
            candidate = (lower + upper + 1) // 2
            try:
                response = await self._with_retry(
                    ccxt.set_leverage,
                    candidate,
                    okx_symbol,
                    params,
                    _expected_error_codes={"59102"},
                    _max_attempts=1,
                )
            except Exception as exc:
                error_text = safe_error_text(exc, limit=220)
                attempts.append(
                    {
                        "leverage": candidate,
                        "accepted": False,
                        "error": error_text,
                    }
                )
                if not self._is_leverage_maximum_limit_error(error_text):
                    return {
                        "ok": False,
                        "reason": "unexpected_error_during_account_leverage_recovery",
                        "rejected_leverage": target,
                        "actual_leverage": None,
                        "attempts": attempts,
                        "error": error_text,
                    }
                upper = candidate - 1
                continue

            best = candidate
            last_response = response if isinstance(response, dict) else {"response": response}
            attempts.append({"leverage": candidate, "accepted": True})
            lower = candidate + 1

        if best < 1:
            return {
                "ok": False,
                "reason": "no_account_accepted_leverage_found",
                "rejected_leverage": target,
                "actual_leverage": None,
                "attempts": attempts,
                "error": "OKX did not accept a lower leverage within the bounded recovery.",
            }

        try:
            actual, verify_response = await self._fetch_current_leverage(
                ccxt,
                okx_symbol,
                params,
                force=True,
            )
        except Exception as exc:
            return {
                "ok": False,
                "reason": "account_leverage_recovery_verification_failed",
                "rejected_leverage": target,
                "accepted_leverage": best,
                "actual_leverage": None,
                "attempts": attempts,
                "error": safe_error_text(exc, limit=220),
            }

        if int(round(actual or 0.0)) != best:
            return {
                "ok": False,
                "reason": "account_leverage_recovery_verification_mismatch",
                "rejected_leverage": target,
                "accepted_leverage": best,
                "actual_leverage": actual or None,
                "attempts": attempts,
                "verify_response": verify_response,
                "error": (
                    f"OKX accepted {best}x during recovery but reported "
                    f"{actual or 0:g}x afterwards."
                ),
            }

        return {
            "ok": True,
            "reason": "account_maximum_leverage_discovered_after_59102",
            "rejected_leverage": target,
            "accepted_leverage": best,
            "actual_leverage": actual,
            "attempts": attempts,
            "set_response": last_response
            or {"reused_verified_current_leverage": True, "lever": str(best)},
            "verify_response": verify_response,
        }

    def _is_safe_to_cancel_for_leverage_retry(self, order: dict[str, Any]) -> bool:
        info = order.get("info") or {}
        reduce_only = order.get("reduceOnly")
        if reduce_only in (None, ""):
            reduce_only = info.get("reduceOnly")
        if str(reduce_only).lower() == "true":
            return False
        algo_id = info.get("algoId") or info.get("algoClOrdId")
        if algo_id:
            return False
        filled = self._safe_float(order.get("filled") or info.get("accFillSz"), 0.0)
        if filled > 0:
            return False
        status = self._order_status_from_ccxt(order.get("status") or info.get("state"))
        return status in {OrderStatus.OPEN, OrderStatus.PENDING}

    async def _reduce_open_orders_for_leverage_retry(self, ccxt, okx_symbol: str) -> dict[str, Any]:
        """Cancel stale non-reduce-only entry orders only when OKX blocks leverage changes."""
        try:
            orders = await self.get_open_orders_strict(okx_symbol)
        except Exception as e:
            return {
                "checked": False,
                "cancelled": 0,
                "remaining": None,
                "error": safe_error_text(e, limit=220),
            }

        safe_orders = [
            order for order in orders or [] if self._is_safe_to_cancel_for_leverage_retry(order)
        ]
        safe_orders.sort(
            key=lambda order: self._safe_float(
                order.get("timestamp") or (order.get("info") or {}).get("cTime") or 0,
                0.0,
            )
        )
        cancel_count = max(len(orders or []) - 5, 0)
        cancelled = 0
        errors: list[str] = []
        for order in safe_orders[:cancel_count]:
            order_id = str(order.get("id") or (order.get("info") or {}).get("ordId") or "")
            if not order_id:
                continue
            try:
                await self._cancel_order_native(ccxt, order_id, okx_symbol)
                cancelled += 1
            except Exception as e:
                errors.append(safe_error_text(e, limit=160))

        remaining = max(len(orders or []) - cancelled, 0)
        return {
            "checked": True,
            "open_orders": len(orders or []),
            "safe_cancel_candidates": len(safe_orders),
            "cancelled": cancelled,
            "remaining": remaining,
            "errors": errors[:3],
        }

    async def _fetch_applicable_okx_leverage_tier(
        self,
        okx_symbol: str,
        decision: DecisionOutput,
    ) -> dict[str, Any]:
        """Refresh and select the OKX tier for the executable position."""

        tiers = await self._fetch_okx_leverage_tiers(okx_symbol)
        raw = decision.raw_response if isinstance(decision.raw_response, dict) else {}
        sizing = raw.get("profit_risk_sizing") if isinstance(raw, dict) else {}
        sizing = sizing if isinstance(sizing, dict) else {}
        original = sizing.get("leverage_tier_selection")
        original = original if isinstance(original, dict) else {}
        contract_spec = original.get("contract_spec")
        contract_spec = contract_spec if isinstance(contract_spec, dict) else {}
        snapshot = decision.feature_snapshot if isinstance(decision.feature_snapshot, dict) else {}
        selection = select_okx_leverage_tier(
            tiers,
            target_notional_usdt=self._safe_float(
                sizing.get("final_notional_usdt"),
                0.0,
            ),
            mark_price=self._safe_float(
                original.get("mark_price")
                or snapshot.get("current_price")
                or snapshot.get("close"),
                0.0,
            ),
            contract_spec=contract_spec,
            current_position_notional_usdt=self._safe_float(
                original.get("current_position_notional_usdt"),
                0.0,
            ),
            current_position_contracts=self._safe_float(
                original.get("current_position_contracts"),
                0.0,
            ),
        )
        if selection.get("production_eligible") is not True:
            return selection
        original_max = self._safe_float(original.get("max_leverage"), 0.0)
        if original and (original.get("production_eligible") is not True or original_max < 1):
            selection = dict(selection)
            selection.update(
                {
                    "production_eligible": False,
                    "reason": "authoritative_sizing_leverage_tier_missing",
                    "max_leverage": 0.0,
                }
            )
            return selection
        if original_max >= 1:
            selection = dict(selection)
            selection["max_leverage"] = min(
                self._safe_float(selection.get("max_leverage"), 0.0),
                original_max,
            )
            selection["sizing_tier_max_leverage"] = original_max
        return selection

    async def _fetch_okx_leverage_tiers(self, okx_symbol: str) -> list[dict[str, Any]]:
        """Return unmodified OKX tier bounds plus normalized max leverage."""

        ccxt = await self._get_ccxt()
        try:
            fetch_tiers = getattr(ccxt, "executionFetchMarketLeverageTiers", None)
            if not callable(fetch_tiers):
                fetch_tiers = ccxt.fetch_market_leverage_tiers
            tiers = await self._with_retry(fetch_tiers, okx_symbol)
            if not isinstance(tiers, list):
                return []
            return [
                {
                    **dict(tier),
                    "maxLeverage": self._safe_float(
                        tier.get("maxLeverage") or tier.get("max_leverage"),
                        0.0,
                    ),
                }
                for tier in tiers
                if isinstance(tier, dict)
            ]
        except Exception as e:
            logger.debug(
                "fetch leverage tiers failed",
                symbol=okx_symbol,
                error=safe_error_text(e),
            )
            return []

    def _extract_verified_leverage(self, leverage_response: dict[str, Any] | None) -> float:
        """Return the leverage reported by CCXT fetch_leverage."""
        if not isinstance(leverage_response, dict):
            return 0.0
        values = [
            self._safe_float(leverage_response.get("longLeverage"), 0.0),
            self._safe_float(leverage_response.get("shortLeverage"), 0.0),
        ]
        for value in values:
            if value > 0:
                return value
        for item in leverage_response.get("info") or []:
            if isinstance(item, dict):
                value = self._safe_float(item.get("lever"), 0.0)
                if value > 0:
                    return value
        return 0.0

    async def _set_leverage_if_needed(self, decision: DecisionOutput) -> dict[str, Any]:
        """Apply leverage with a fast happy path and one safe 59670 recovery attempt."""
        ccxt = await self._get_ccxt()
        okx_symbol = await self._resolve_swap_symbol(decision.symbol)
        params = {"mgnMode": "cross"}
        # OKX accepts integer leverage values.  Normalize conservatively so a
        # fractional model request can never become a higher-risk leverage
        # through nearest-integer rounding (for example, 1.5x -> 2x).
        requested_leverage = max(1, int(decision.suggested_leverage))
        tier_selection = await self._fetch_applicable_okx_leverage_tier(okx_symbol, decision)
        max_leverage = self._safe_float(tier_selection.get("max_leverage"), 0.0)
        if tier_selection.get("production_eligible") is not True or max_leverage < 1.0:
            return {
                "ok": False,
                "error": (
                    "OKX did not return an authoritative leverage tier for the executable "
                    "position; the entry was rejected before submission."
                ),
                "ai_requested_leverage": requested_leverage,
                "okx_max_leverage": None,
                "okx_leverage_tier_selection": tier_selection,
                "target_leverage": None,
                "actual_leverage": None,
                "set_response": None,
                "verify_response": None,
                "params": params,
            }
        leverage = int(
            max(
                1,
                min(
                    requested_leverage,
                    int(max_leverage or requested_leverage),
                ),
            )
        )
        decision.suggested_leverage = float(leverage)

        actual = 0.0
        verify_response: dict[str, Any] | None = None
        try:
            actual, verify_response = await self._fetch_current_leverage(ccxt, okx_symbol, params)
        except Exception as e:
            logger.debug(
                "fetch current leverage before set failed",
                symbol=okx_symbol,
                error=safe_error_text(e),
            )
        actual_rounded = int(round(actual or 0))
        if actual > 0 and actual_rounded == leverage:
            return {
                "ok": True,
                "skipped_set": True,
                "reason": "当前 OKX 杠杆已等于系统目标杠杆，无需重复设置。",
                "ai_requested_leverage": requested_leverage,
                "okx_max_leverage": max_leverage,
                "okx_leverage_tier_selection": tier_selection,
                "target_leverage": leverage,
                "actual_leverage": actual,
                "set_response": None,
                "verify_response": verify_response,
                "params": params,
            }

        # Cross-margin leverage belongs to the existing OKX position lifecycle.
        # An add-on entry must use that accepted leverage rather than trying to
        # mutate the instrument while the position is open.
        existing_position: dict[str, Any] | None = None
        target_side = "long" if decision.action == Action.LONG else "short"
        try:
            positions = await self.get_positions_strict(decision.symbol)
            for position in positions or []:
                if self._position_matches_exit_side(
                    position,
                    target_side,
                    decision_symbol=decision.symbol,
                ):
                    existing_position = position
                    break
        except Exception as e:
            logger.debug(
                "fetch existing position before leverage mutation failed",
                symbol=okx_symbol,
                side=target_side,
                error=safe_error_text(e),
            )
        if existing_position is not None:
            info = existing_position.get("info") or {}
            position_leverage = self._safe_float(
                existing_position.get("leverage") or info.get("lever") or info.get("leverage"),
                actual,
            )
            if position_leverage <= 0:
                return {
                    "ok": False,
                    "error": (
                        "OKX 已有同方向持仓，但当前持仓快照没有返回可确认的实际杠杆；"
                        "系统不会在未知杠杆下修改现有仓位或继续加仓。"
                    ),
                    "ai_requested_leverage": requested_leverage,
                    "okx_max_leverage": max_leverage,
                    "okx_leverage_tier_selection": tier_selection,
                    "target_leverage": leverage,
                    "actual_leverage": None,
                    "existing_position": True,
                    "existing_position_side": target_side,
                    "set_response": None,
                    "verify_response": verify_response,
                    "params": params,
                }
            if position_leverage > max_leverage + 1e-8:
                return {
                    "ok": False,
                    "error": (
                        f"OKX existing position leverage {position_leverage:g}x exceeds the "
                        f"current projected-position tier maximum {max_leverage:g}x; "
                        "the add-on entry was rejected."
                    ),
                    "ai_requested_leverage": requested_leverage,
                    "okx_max_leverage": max_leverage,
                    "okx_leverage_tier_selection": tier_selection,
                    "target_leverage": leverage,
                    "actual_leverage": position_leverage,
                    "existing_position": True,
                    "existing_position_side": target_side,
                    "set_response": None,
                    "verify_response": verify_response,
                    "params": params,
                }
            decision.suggested_leverage = float(position_leverage)
            self._cache_leverage(okx_symbol, params, position_leverage)
            return {
                "ok": True,
                "skipped_set": True,
                "reason": (
                    f"OKX 已有同方向持仓，系统沿用该仓位已接受的 "
                    f"{position_leverage:g}x 杠杆，不在加仓前修改杠杆。"
                ),
                "ai_requested_leverage": requested_leverage,
                "okx_max_leverage": max_leverage,
                "okx_leverage_tier_selection": tier_selection,
                "target_leverage": position_leverage,
                "actual_leverage": position_leverage,
                "existing_position": True,
                "existing_position_side": target_side,
                "set_response": None,
                "verify_response": verify_response,
                "params": params,
            }

        set_response: dict[str, Any] | None = None
        cleanup_result: dict[str, Any] | None = None
        leverage_limit_recovery: dict[str, Any] | None = None
        set_error: Exception | None = None
        try:
            set_response = await self._with_retry(ccxt.set_leverage, leverage, okx_symbol, params)
        except Exception as e:
            set_error = e
            set_error_text = safe_error_text(set_error, limit=220)
            if self._is_leverage_maximum_limit_error(set_error_text):
                leverage_limit_recovery = await self._recover_account_accepted_leverage(
                    ccxt,
                    okx_symbol,
                    params,
                    rejected_leverage=leverage,
                    current_leverage=actual,
                )
                if leverage_limit_recovery.get("ok") is True:
                    leverage = int(leverage_limit_recovery["accepted_leverage"])
                    actual = self._safe_float(
                        leverage_limit_recovery.get("actual_leverage"),
                        float(leverage),
                    )
                    verify_response = leverage_limit_recovery.get("verify_response")
                    set_response = leverage_limit_recovery.get("set_response")
                    set_error = None
                    set_error_text = ""
                    decision.suggested_leverage = float(leverage)
                    max_leverage = min(max_leverage, float(leverage))
                    logger.warning(
                        "OKX account leverage limit recovered after 59102",
                        symbol=decision.symbol,
                        okx_symbol=okx_symbol,
                        requested_leverage=requested_leverage,
                        rejected_leverage=leverage_limit_recovery.get("rejected_leverage"),
                        accepted_leverage=leverage,
                        attempts=len(leverage_limit_recovery.get("attempts") or []),
                    )
                else:
                    recovery_error = str(leverage_limit_recovery.get("error") or "").strip()
                    if recovery_error:
                        set_error_text = recovery_error
            elif self._is_leverage_open_order_limit_error(set_error_text):
                cleanup_result = await self._reduce_open_orders_for_leverage_retry(ccxt, okx_symbol)
                if int(cleanup_result.get("cancelled") or 0) > 0:
                    try:
                        set_response = await self._with_retry(
                            ccxt.set_leverage, leverage, okx_symbol, params
                        )
                        set_error = None
                        set_error_text = ""
                    except Exception as retry_error:
                        set_error = retry_error
                        set_error_text = safe_error_text(set_error, limit=220)
                if set_response is None:
                    try:
                        actual, verify_response = await self._fetch_current_leverage(
                            ccxt,
                            okx_symbol,
                            params,
                            force=True,
                        )
                    except Exception as current_error:
                        logger.debug(
                            "fetch current leverage after 59670 failed",
                            symbol=okx_symbol,
                            error=safe_error_text(current_error),
                        )
                    actual_rounded = int(round(actual or 0))
                    if actual > 0 and actual_rounded == leverage:
                        return {
                            "ok": True,
                            "skipped_set": True,
                            "reason": (
                                "OKX 因未成交委托限制本轮无法调整杠杆，"
                                "但当前杠杆已等于系统目标杠杆。"
                            ),
                            "ai_requested_leverage": requested_leverage,
                            "okx_max_leverage": max_leverage,
                            "okx_leverage_tier_selection": tier_selection,
                            "target_leverage": leverage,
                            "actual_leverage": actual,
                            "set_response": None,
                            "verify_response": verify_response,
                            "cleanup_result": cleanup_result,
                            "params": params,
                        }
                    if actual <= 0:
                        try:
                            positions = await self.get_positions_strict(decision.symbol)
                            for position in positions or []:
                                info = position.get("info") or {}
                                candidate = self._safe_float(
                                    position.get("leverage")
                                    or info.get("lever")
                                    or info.get("leverage"),
                                    0.0,
                                )
                                if candidate > 0:
                                    actual = candidate
                                    break
                        except Exception as position_error:
                            logger.debug(
                                "fetch position leverage after 59670 failed",
                                symbol=okx_symbol,
                                error=safe_error_text(position_error),
                            )
                    actual_rounded = int(round(actual or 0))
                    if actual <= 0:
                        message = (
                            f"OKX 因该交易对未成交委托数量限制，无法在本轮调整杠杆；"
                            f"目标杠杆 {leverage}x，但系统无法确认当前实际杠杆。"
                            "为避免在未知杠杆下开仓，本次不开仓。"
                        )
                        logger.warning(
                            "leverage 59670; rejecting unknown actual leverage",
                            symbol=decision.symbol,
                            okx_symbol=okx_symbol,
                            requested_leverage=requested_leverage,
                            target_leverage=leverage,
                            cleanup_result=cleanup_result,
                            error=set_error_text,
                        )
                        return {
                            "ok": False,
                            "error": message,
                            "ai_requested_leverage": requested_leverage,
                            "okx_max_leverage": max_leverage,
                            "okx_leverage_tier_selection": tier_selection,
                            "target_leverage": leverage,
                            "actual_leverage": None,
                            "set_response": None,
                            "verify_response": verify_response,
                            "cleanup_result": cleanup_result,
                            "open_order_limit_error": set_error_text,
                            "params": params,
                        }
                    fallback_leverage = actual
                    if actual > 0 and actual_rounded > leverage:
                        message = (
                            f"OKX 当前杠杆 {actual:g}x 高于系统目标 {leverage}x；"
                            "但 OKX 因该交易对未成交委托数量限制，无法在本轮降低杠杆。"
                            "为避免使用更高杠杆放大亏损，本次不开仓。"
                        )
                        logger.warning(
                            "leverage 59670; rejecting higher existing leverage",
                            symbol=decision.symbol,
                            okx_symbol=okx_symbol,
                            requested_leverage=requested_leverage,
                            target_leverage=leverage,
                            actual_leverage=actual,
                            cleanup_result=cleanup_result,
                            error=set_error_text,
                        )
                        return {
                            "ok": False,
                            "error": message,
                            "ai_requested_leverage": requested_leverage,
                            "okx_max_leverage": max_leverage,
                            "okx_leverage_tier_selection": tier_selection,
                            "target_leverage": leverage,
                            "actual_leverage": actual,
                            "set_response": None,
                            "verify_response": verify_response,
                            "cleanup_result": cleanup_result,
                            "open_order_limit_error": set_error_text,
                            "params": params,
                        }
                    decision.suggested_leverage = float(fallback_leverage)
                    logger.warning(
                        "leverage 59670; using safer existing leverage",
                        symbol=decision.symbol,
                        okx_symbol=okx_symbol,
                        requested_leverage=requested_leverage,
                        target_leverage=leverage,
                        fallback_leverage=fallback_leverage,
                        cleanup_result=cleanup_result,
                        error=set_error_text,
                    )
                    return {
                        "ok": True,
                        "skipped_set": True,
                        "reason": (
                            f"OKX 因该交易对未成交委托数量限制，无法在本轮调整杠杆；"
                            f"当前杠杆 {fallback_leverage:g}x 不高于系统目标 {leverage}x，"
                            "系统按较低风险杠杆继续下单。"
                        ),
                        "ai_requested_leverage": requested_leverage,
                        "okx_max_leverage": max_leverage,
                        "okx_leverage_tier_selection": tier_selection,
                        "target_leverage": leverage,
                        "actual_leverage": fallback_leverage,
                        "set_response": None,
                        "verify_response": verify_response,
                        "cleanup_result": cleanup_result,
                        "open_order_limit_error": set_error_text,
                        "params": params,
                    }

        if set_response is None:
            set_error_text = (
                str(leverage_limit_recovery.get("error") or "").strip()
                if leverage_limit_recovery
                else safe_error_text(set_error, limit=220)
            )
            message = (
                f"OKX 杠杆设置失败，本次未开仓。目标杠杆 {leverage}x。OKX 返回：{set_error_text}"
            )
            if cleanup_result:
                message += (
                    f" 已检查未成交委托 {cleanup_result.get('open_orders', 0)} 条，"
                    f"已取消可安全取消的旧开仓委托 {cleanup_result.get('cancelled', 0)} 条。"
                )
            logger.warning(
                "set leverage failed; rejecting entry order",
                symbol=decision.symbol,
                okx_symbol=okx_symbol,
                leverage=leverage,
                error=set_error_text,
                cleanup_result=cleanup_result,
            )
            return {
                "ok": False,
                "error": message,
                "ai_requested_leverage": requested_leverage,
                "okx_max_leverage": max_leverage,
                "okx_leverage_tier_selection": tier_selection,
                "target_leverage": leverage,
                "actual_leverage": actual or None,
                "set_response": set_response,
                "verify_response": verify_response,
                "cleanup_result": cleanup_result,
                "leverage_limit_recovery": leverage_limit_recovery,
                "params": params,
            }

        try:
            verify_response = await self._with_retry(ccxt.fetch_leverage, okx_symbol, params)
            actual = self._extract_verified_leverage(verify_response)
            self._cache_leverage(okx_symbol, params, actual)
        except Exception as e:
            error_text = safe_error_text(e, limit=220)
            message = (
                "OKX 杠杆已提交设置，但系统无法确认是否生效，本次未开仓。"
                f"目标杠杆 {leverage}x。确认查询返回：{error_text}"
            )
            logger.warning(
                "set leverage verification failed; rejecting entry order",
                symbol=decision.symbol,
                okx_symbol=okx_symbol,
                leverage=leverage,
                error=error_text,
                set_response=set_response,
            )
            return {
                "ok": False,
                "error": message,
                "ai_requested_leverage": requested_leverage,
                "okx_max_leverage": max_leverage,
                "okx_leverage_tier_selection": tier_selection,
                "target_leverage": leverage,
                "actual_leverage": None,
                "set_response": set_response,
                "verify_response": verify_response,
                "cleanup_result": cleanup_result,
                "leverage_limit_recovery": leverage_limit_recovery,
                "params": params,
            }

        if int(round(actual or 0)) != leverage:
            message = (
                "OKX 杠杆设置未生效，本次未开仓。"
                f"目标杠杆 {leverage}x，实际查询为 {actual or 0:g}x。"
            )
            logger.warning(
                "set leverage mismatch; rejecting entry order",
                symbol=decision.symbol,
                okx_symbol=okx_symbol,
                target_leverage=leverage,
                actual_leverage=actual,
                set_response=set_response,
                verify_response=verify_response,
            )
            return {
                "ok": False,
                "error": message,
                "ai_requested_leverage": requested_leverage,
                "okx_max_leverage": max_leverage,
                "okx_leverage_tier_selection": tier_selection,
                "target_leverage": leverage,
                "actual_leverage": actual,
                "set_response": set_response,
                "verify_response": verify_response,
                "cleanup_result": cleanup_result,
                "leverage_limit_recovery": leverage_limit_recovery,
                "params": params,
            }

        return {
            "ok": True,
            "ai_requested_leverage": requested_leverage,
            "okx_max_leverage": max_leverage,
            "okx_leverage_tier_selection": tier_selection,
            "target_leverage": leverage,
            "actual_leverage": actual,
            "set_response": set_response,
            "verify_response": verify_response,
            "cleanup_result": cleanup_result,
            "leverage_limit_recovery": leverage_limit_recovery,
            "params": params,
        }

    def _to_swap_symbol(self, symbol: str) -> str:
        """Convert app symbols to CCXT's OKX USDT perpetual swap symbol."""
        normalized = (symbol or "").strip().upper().replace("_", "-")
        if not normalized:
            return symbol
        if ":" in normalized:
            return normalized
        if normalized.endswith("-SWAP"):
            parts = normalized.split("-")
            if len(parts) >= 3:
                return f"{parts[0]}/{parts[1]}:{parts[1]}"
        if "/" in normalized:
            base, quote = normalized.split("/", 1)
            quote = quote.split(":")[0]
            if quote == "USDT":
                return f"{base}/USDT:USDT"
        if "-" in normalized:
            parts = normalized.split("-")
            if len(parts) >= 2 and parts[1] == "USDT":
                return f"{parts[0]}/USDT:USDT"
        return symbol

    async def _resolve_swap_symbol(self, symbol: str) -> str:
        """Return the CCXT symbol for an app symbol, honoring OKX native instIds."""

        candidate = self._to_swap_symbol(symbol)
        requested_symbol = normalize_trading_symbol(symbol)
        try:
            await self._ensure_markets_loaded()
            ccxt = await self._get_ccxt()
            try:
                market = ccxt.market(candidate)
                native_symbol = symbol_from_okx_market(market, fallback=symbol)
                if native_symbol and requested_symbol and native_symbol != requested_symbol:
                    raise ExchangeAPIError(
                        "OKX market symbol mismatch: "
                        f"requested {requested_symbol}, exchange instrument is {native_symbol}"
                    )
                return str(market.get("symbol") or candidate)
            except Exception as exc:
                # A newly listed or execution-only swap may be absent from
                # the local CCXT market cache even though OKX native
                # endpoints can address its instId. Preserve the strict
                # behavior for real API failures, but let missing-cache
                # errors continue through native instId resolution.
                if isinstance(exc, ExchangeAPIError) and not self._is_missing_market_symbol_error(exc):
                    raise
                logger.debug(
                    "OKX candidate CCXT symbol not found; trying native instId mapping",
                    symbol=symbol,
                    candidate=candidate,
                    error=safe_error_text(exc),
                )
            native = normalize_trading_symbol(symbol).replace("/", "-")
            market_id = f"{native}-SWAP" if native else ""
            by_id = (getattr(ccxt, "markets_by_id", None) or {}).get(market_id)
            markets = by_id if isinstance(by_id, list) else [by_id] if by_id else []
            for market in markets:
                if not isinstance(market, dict) or not market.get("symbol"):
                    continue
                info = market.get("info") if isinstance(market.get("info"), dict) else {}
                native_inst_id = str(info.get("instId") or market.get("id") or "").strip()
                native_symbol = symbol_from_okx_market(market, fallback=symbol)
                if native_symbol and requested_symbol and native_symbol != requested_symbol:
                    logger.warning(
                        "OKX markets_by_id returned mismatched instrument; ignoring candidate",
                        requested_symbol=requested_symbol,
                        market_id=market_id,
                        market_symbol=market.get("symbol"),
                        native_symbol=native_symbol,
                    )
                    continue
                market_symbol = normalize_trading_symbol(market.get("symbol"))
                if (
                    native_inst_id
                    and requested_symbol
                    and market_symbol
                    and market_symbol != requested_symbol
                ):
                    logger.warning(
                        "OKX markets_by_id symbol is an alias; using native instId",
                        requested_symbol=requested_symbol,
                        market_id=market_id,
                        market_symbol=market.get("symbol"),
                        native_inst_id=native_inst_id,
                    )
                    return native_inst_id
                return str(market["symbol"])
            # USDT perpetual instIds are deterministic. Querying the private
            # positions endpoint to resolve a symbol with no open position adds
            # latency and returns 51001 for demo-only capability gaps. The SDK
            # adapter accepts the canonical CCXT symbol and converts it to the
            # same native instId before every request.
            if requested_symbol:
                return candidate
        except ExchangeAPIError:
            raise
        except Exception as exc:
            logger.debug(
                "OKX swap symbol resolution fell back to direct conversion",
                symbol=symbol,
                candidate=candidate,
                error=safe_error_text(exc),
            )
        return candidate

    def _from_swap_symbol(self, symbol: str | None) -> str:
        """Convert OKX/CCXT swap symbols back to app symbols."""
        normalized = str(symbol or "").strip().upper()
        if not normalized:
            return ""
        normalized = normalized.split(":")[0]
        if normalized.endswith("-SWAP"):
            normalized = normalized[:-5]
        if "/" not in normalized and "-" in normalized:
            parts = normalized.split("-")
            if len(parts) >= 2:
                return f"{parts[0]}/{parts[1]}"
        return normalized

    @staticmethod
    def _execution_result_symbol(order: dict[str, Any], decision_symbol: str) -> str:
        exchange_symbol = symbol_from_okx_payload(order, fallback=decision_symbol)
        decision_normalized = normalize_trading_symbol(decision_symbol)
        return exchange_symbol or decision_normalized or str(decision_symbol or "")

    def _attached_sl_tp_prices(
        self,
        decision: DecisionOutput,
        entry_price: float,
        *,
        ticker: dict[str, Any] | None = None,
    ) -> tuple[float, float]:
        """Convert AI stop/take percentages into OKX trigger prices."""
        return entry_protection_prices(
            side="long" if decision.action == Action.LONG else "short",
            reference_price=entry_price,
            stop_loss_fraction=decision.stop_loss_pct,
            take_profit_fraction=decision.take_profit_pct,
            current_quote=ticker if isinstance(ticker, dict) else None,
        )

    def _format_attached_sl_tp_prices(
        self,
        ccxt,
        okx_symbol: str,
        decision: DecisionOutput,
        stop_loss_px: float,
        take_profit_px: float,
        reference_price: float,
    ) -> dict[str, Any]:
        """Format attached TP/SL trigger prices with OKX market precision."""

        def fmt(value: float) -> str | None:
            if value <= 0:
                return None
            try:
                text = str(ccxt.price_to_precision(okx_symbol, value))
            except Exception as exc:
                logger.debug(
                    "OKX price precision failed for attached protection",
                    symbol=okx_symbol,
                    price=value,
                    error=safe_error_text(exc),
                )
                text = format(value, ".12g")
            try:
                parsed = Decimal(text)
            except (InvalidOperation, ValueError):
                return None
            if parsed <= 0:
                return None
            return format(parsed.normalize(), "f")

        stop_text = fmt(stop_loss_px)
        take_text = fmt(take_profit_px)
        ref = self._safe_float(reference_price, 0.0)
        stop_value = self._safe_float(stop_text, 0.0)
        take_value = self._safe_float(take_text, 0.0)
        valid = bool(stop_text and take_text)
        if valid and ref > 0:
            if decision.action == Action.LONG:
                valid = stop_value < ref < take_value
            else:
                valid = take_value < ref < stop_value
        if not valid:
            action_label = "做多" if decision.action == Action.LONG else "做空"
            return {
                "ok": False,
                "error": (
                    f"OKX 保护单价格校验失败：{action_label}开仓的止损/止盈触发价不符合交易所精度或方向约束，"
                    "本次未提交订单，等待下一轮行情重新计算。"
                ),
                "okx_symbol": okx_symbol,
                "reference_price": ref,
                "raw_stop_loss_price": stop_loss_px,
                "raw_take_profit_price": take_profit_px,
                "stop_loss_price": stop_text,
                "take_profit_price": take_text,
            }
        return {
            "ok": True,
            "okx_symbol": okx_symbol,
            "reference_price": ref,
            "raw_stop_loss_price": stop_loss_px,
            "raw_take_profit_price": take_profit_px,
            "stop_loss_price": stop_text,
            "take_profit_price": take_text,
        }

    async def get_balance(self, asset: str = "USDT") -> float:
        try:
            snapshot = await self.get_balance_snapshot(asset)
            return float(snapshot.get("free") or 0.0)
        except Exception as e:
            logger.error("fetch balance failed", error=safe_error_text(e))
            return 0.0

    async def get_balance_snapshot(self, asset: str = "USDT") -> dict[str, Any]:
        ccxt = await self._get_ccxt()
        try:
            balance_data = await self._fetch_balance_without_markets(ccxt, asset)
            if not isinstance(balance_data, dict):
                return {
                    "free": 0.0,
                    "equity": 0.0,
                    "error": "OKX balance response is empty",
                    "error_kind": "empty_response",
                    "verified": False,
                }
            code = str(balance_data.get("code") or "0").strip()
            if code != "0":
                raise ExchangeAPIError(
                    f"OKX API error [{code}]: {safe_error_text(balance_data.get('msg'))}",
                    code=code,
                )
            if asset not in balance_data and isinstance(balance_data.get("data"), list):
                balance_data = self._balance_response_to_ccxt_shape(balance_data, asset)
            asset_data = balance_data.get(asset, {}) or {}
            if not isinstance(asset_data, dict) or not any(
                finite_balance_value(asset_data.get(key)) is not None
                for key in ("total", "used", "free")
            ):
                return {
                    "free": 0.0,
                    "equity": 0.0,
                    "error": f"OKX balance response has no {asset} account facts",
                    "error_kind": "empty_response",
                    "verified": False,
                }
            raw_detail = {}
            info = balance_data.get("info") or {}
            for item in info.get("data", []) if isinstance(info, dict) else []:
                if not isinstance(item, dict):
                    continue
                for detail in item.get("details", []) or []:
                    if isinstance(detail, dict) and detail.get("ccy") == asset:
                        raw_detail = detail
                        break
                if raw_detail:
                    break

            total_value = finite_balance_value(asset_data.get("total"))
            used = finite_balance_value(asset_data.get("used")) or 0.0
            free_value = finite_balance_value(asset_data.get("free"))
            available = (
                free_value
                if free_value is not None
                else finite_balance_value(raw_detail.get("availEq")) or 0.0
            )
            cash_value = finite_balance_value(raw_detail.get("cashBal"))
            equity_value = finite_balance_value(raw_detail.get("eq"))
            # Equity includes floating PnL. Cash/free balances must never
            # override an explicit lower (or zero) native equity value.
            normalized_total_is_placeholder = (
                total_value == 0.0
                and (available > 0.0 or used > 0.0)
                and equity_value is None
            )
            equity = (
                equity_value
                if equity_value is not None
                else available + used
                if normalized_total_is_placeholder or total_value is None
                else total_value
            )
            total = (
                available + used
                if normalized_total_is_placeholder
                else total_value
                if total_value is not None
                else equity
            )
            cash = cash_value if cash_value is not None else total
            return {
                "free": available,
                "used": used,
                "total": total,
                "cash": cash,
                "equity": equity,
                "allocatable": max(equity, 0.0),
                "verified": True,
                "source": "okx_account_balance",
            }
        except Exception as e:
            error_text = safe_error_text(e)
            logger.error("fetch balance snapshot failed", error=error_text)
            return {
                "free": 0.0,
                "used": 0.0,
                "total": 0.0,
                "error": error_text,
                "verified": False,
            }

    async def _fetch_balance_without_markets(
        self,
        ccxt: Any,
        asset: str,
    ) -> dict[str, Any]:
        """Fetch account balance without loading OKX instrument metadata."""

        if hasattr(ccxt, "privateGetAccountBalance"):
            return await self._with_retry(
                ccxt.privateGetAccountBalance,
                {"ccy": asset},
                # Balance is polled frequently and is already guarded by the
                # dashboard/service deadline. Retrying here multiplies a slow
                # private request into a 30s+ refresh storm.
                _max_attempts=1,
            )
        if hasattr(ccxt, "fetch_balance"):
            markets_before = getattr(ccxt, "markets", None)
            if markets_before is None:
                try:
                    ccxt.markets = {}
                except Exception as exc:
                    logger.debug(
                        "failed to set temporary OKX markets cache",
                        error=safe_error_text(exc),
                    )
            try:
                return await self._with_retry(ccxt.fetch_balance, _max_attempts=1)
            finally:
                if markets_before is None:
                    try:
                        ccxt.markets = markets_before
                    except Exception as exc:
                        logger.debug(
                            "failed to restore OKX markets cache",
                            error=safe_error_text(exc),
                        )
        raise ExchangeAPIError("OKX balance API is unavailable on this client")

    def _balance_response_to_ccxt_shape(
        self,
        response: dict[str, Any],
        asset: str,
    ) -> dict[str, Any]:
        """Convert native OKX account balance response without loading markets."""

        raw_detail: dict[str, Any] = {}
        data = response.get("data") if isinstance(response, dict) else None
        for item in data or []:
            if not isinstance(item, dict):
                continue
            for detail in item.get("details", []) or []:
                if isinstance(detail, dict) and detail.get("ccy") == asset:
                    raw_detail = detail
                    break
            if raw_detail:
                break
        if not raw_detail:
            return {"info": {"data": data or []}}

        def first_value(*keys: str) -> float | None:
            return next(
                (
                    number
                    for key in keys
                    if (number := finite_balance_value(raw_detail.get(key))) is not None
                ),
                None,
            )

        cash = first_value("cashBal")
        equity = first_value("eq", "cashBal")
        used = first_value("frozenBal") or 0.0
        available = first_value("availEq", "availBal", "disEq")
        if available is None and equity is not None:
            available = max(equity - used, 0.0)
        if not any(value is not None for value in (cash, equity, available)):
            return {"info": {"data": data or []}}
        return {
            asset: {
                "free": available,
                "used": used,
                "total": equity,
            },
            "info": {"data": data or []},
        }

    async def get_positions(self, symbol: str | None = None) -> list[dict]:
        try:
            return await self.get_positions_strict(symbol)
        except Exception as e:
            logger.error(
                "fetch OKX-native positions failed",
                symbol=symbol,
                error=safe_error_text(e),
            )
            return []

    async def get_positions_strict(self, symbol: str | None = None) -> list[dict]:
        """Fetch authoritative OKX-native positions and propagate failures."""
        inst_ids = [okx_inst_id_from_symbol(symbol)] if symbol else None
        return await self._native_facts_client().fetch_positions(inst_ids=inst_ids)

    async def entry_risk_facts(
        self,
        symbol: str,
        positions: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Return authoritative account, instrument, and leverage facts for sizing."""

        if not self._connected:
            await self.initialize()
        okx_symbol = await self._resolve_swap_symbol(symbol)
        position_symbols = [str(position.get("symbol") or "") for position in positions or []]
        requested_symbols = [symbol, *position_symbols]
        (
            balance_snapshot,
            contract_specs,
            leverage_tiers,
            instrument_availability,
        ) = await asyncio.gather(
            self.get_balance_snapshot(),
            self._native_facts_client().fetch_contract_specs(symbols=requested_symbols),
            self._fetch_okx_leverage_tiers(okx_symbol),
            self.entry_instrument_availability(symbol, okx_symbol=okx_symbol),
        )
        tier_leverages = [self._safe_float(tier.get("maxLeverage"), 0.0) for tier in leverage_tiers]
        tier_leverages = [value for value in tier_leverages if value > 0]
        reported_max_leverage = max(tier_leverages) if tier_leverages else 0.0
        equity = max(self._safe_float(balance_snapshot.get("equity"), 0.0), 0.0)
        available_margin = max(self._safe_float(balance_snapshot.get("free"), 0.0), 0.0)
        target_inst_id = okx_inst_id_from_symbol(symbol)
        required_inst_ids = {
            inst_id for item in requested_symbols if (inst_id := okx_inst_id_from_symbol(item))
        }
        missing_specs = sorted(required_inst_ids.difference(contract_specs))
        reasons: list[str] = []
        if equity <= 0:
            reasons.append("okx_account_equity_missing")
        if available_margin <= 0:
            reasons.append("okx_available_margin_missing")
        if not leverage_tiers or reported_max_leverage < 1:
            reasons.append("okx_leverage_tiers_missing")
        if not target_inst_id or target_inst_id not in contract_specs:
            reasons.append("target_okx_contract_spec_missing")
        if missing_specs:
            reasons.append("open_position_okx_contract_spec_missing")
        instrument_available = instrument_availability.get("available")
        instrument_probe_reason = str(
            instrument_availability.get("reason") or ""
        ).strip()
        # A private leverage probe can fail transiently while the public
        # execution contract, balance and leverage tiers are still valid. This
        # is advisory at the sizing stage: the final pre-order facts and the
        # submit path remain authoritative and must recheck the instrument
        # before an order can be sent. A confirmed 51001/unavailable result is
        # still a hard blocker.
        instrument_recheck_required = bool(
            instrument_available is not True
            and instrument_probe_reason
            in {
                "okx_private_entry_instrument_temporarily_unverified",
                "okx_private_entry_instrument_probe_failed",
            }
        )
        if instrument_available is False or (
            instrument_available is not True and not instrument_recheck_required
        ):
            reasons.append(
                str(
                    instrument_availability.get("reason")
                    or "okx_private_entry_instrument_availability_unverified"
                )
            )
        generated_at = datetime.now(UTC).isoformat()
        return {
            "production_eligible": not reasons,
            "account_equity_usdt": equity,
            "available_margin_usdt": available_margin,
            "reported_max_leverage": reported_max_leverage,
            "leverage_tiers": leverage_tiers,
            "margin_mode": "cross",
            "target_inst_id": target_inst_id,
            "contract_specs": contract_specs,
            "missing_contract_specs": missing_specs,
            "entry_instrument_availability": instrument_availability,
            "entry_instrument_recheck_required": instrument_recheck_required,
            "entry_instrument_advisory_reason": (
                instrument_probe_reason if instrument_recheck_required else ""
            ),
            "balance_snapshot": balance_snapshot,
            "policy_provenance": {
                "source": "okx_native_balance_contract_specs_and_leverage_tiers",
                "observation_window": "current_pre_entry_exchange_snapshot",
                "sample_count": len(contract_specs) + int(equity > 0) + len(leverage_tiers),
                "generated_at": generated_at,
                "strategy_version": "2026-07-15.okx-entry-risk-facts.v2",
                "fallback_reason": ",".join(reasons),
                "entry_instrument_recheck_required": instrument_recheck_required,
                "entry_instrument_advisory_reason": (
                    instrument_probe_reason if instrument_recheck_required else ""
                ),
            },
        }

    async def entry_instrument_availability(
        self,
        symbol: str,
        *,
        okx_symbol: str | None = None,
        force: bool = False,
        environment_compatibility: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Verify that this account and execution mode can address the instrument."""

        inst_id = okx_inst_id_from_symbol(symbol)
        now = time.monotonic()
        cached = self._entry_instrument_availability_cache.get(inst_id)
        if not force and cached and now - cached[1] <= cached[2]:
            return {**cached[0], "cache_hit": True}

        generated_at = datetime.now(UTC).isoformat()
        compatibility: dict[str, Any] = {}
        try:
            ccxt = await self._get_ccxt()
            compatibility = (
                dict(environment_compatibility)
                if environment_compatibility is not None
                else await self._entry_environment_compatibility(ccxt, symbol)
            )
            if compatibility.get("compatible") is False:
                if (
                    environment_compatibility is not None
                    and settings.is_okx_demo(self.executor_mode)
                    and {"execution_instrument_missing", "environment_price_missing"} <= set(
                        compatibility.get("blockers") or ()
                    )
                ):
                    # A bulk omission is temporary unless the demo endpoint
                    # explicitly rejects this instrument.
                    fetch_instrument = getattr(ccxt, "executionGetPublicInstruments", None)
                    if callable(fetch_instrument):
                        try:
                            await self._with_retry(
                                fetch_instrument,
                                {"instType": "SWAP", "instId": inst_id},
                                _expected_error_codes={"51001"},
                                _max_attempts=1,
                            )
                        except Exception as exc:
                            if self._exchange_error_code(exc, safe_error_text(exc)) == "51001":
                                raise
                result = {
                    "available": False,
                    "reason": "okx_entry_live_execution_environment_incompatible",
                    "source": "okx_private_account_and_live_execution_environment",
                    "symbol": normalize_trading_symbol(symbol),
                    "inst_id": inst_id,
                    "mode": self.executor_mode,
                    "demo": settings.is_okx_demo(self.executor_mode),
                    "environment_compatibility": compatibility,
                    "generated_at": generated_at,
                    "cache_hit": False,
                }
                ttl = (
                    entry_instrument_unavailable_cache_ttl(result)
                    or OKX_ENTRY_INSTRUMENT_PROBE_FAILURE_CACHE_SECONDS
                )
                self._entry_instrument_availability_cache[inst_id] = (
                    dict(result),
                    now,
                    ttl,
                )
                return result
            if (
                compatibility.get("checked") is True
                and compatibility.get("compatible") is not True
            ):
                raise ExchangeAPIError(
                    "OKX entry environment compatibility probe did not produce a usable result"
                )
            fetch_leverage = getattr(ccxt, "fetch_leverage", None)
            if not callable(fetch_leverage):
                raise ExchangeAPIError("OKX private account leverage API is unavailable")
            resolved_symbol = okx_symbol or await self._resolve_swap_symbol(symbol)
            response = await self._with_retry(
                fetch_leverage,
                resolved_symbol,
                {"mgnMode": "cross"},
                _expected_error_codes={"51001"},
                _max_attempts=1,
            )
            result = {
                "available": True,
                "reason": "okx_private_account_instrument_verified",
                "source": (
                    "okx_private_account_and_live_execution_environment"
                    if compatibility.get("checked") is True
                    else "okx_private_account_leverage_info"
                ),
                "symbol": normalize_trading_symbol(symbol),
                "inst_id": inst_id,
                "mode": self.executor_mode,
                "demo": settings.is_okx_demo(self.executor_mode),
                "reported_leverage": self._extract_verified_leverage(response),
                "environment_compatibility": compatibility,
                "generated_at": generated_at,
                "cache_hit": False,
            }
            ttl = OKX_ENTRY_INSTRUMENT_AVAILABILITY_CACHE_SECONDS
        except Exception as exc:
            error_text = safe_error_text(exc, limit=220)
            error_code = self._exchange_error_code(exc, error_text)
            unavailable = error_code == "51001" or "[51001]" in error_text
            temporarily_unverified = error_code == "50001" or "[50001]" in error_text
            result = {
                "available": False if unavailable else None,
                "reason": (
                    "okx_private_entry_instrument_unavailable"
                    if unavailable
                    else "okx_private_entry_instrument_temporarily_unverified"
                    if temporarily_unverified
                    else "okx_private_entry_instrument_probe_failed"
                ),
                "source": (
                    "okx_private_account_and_live_execution_environment"
                    if compatibility.get("checked") is True
                    else "okx_private_account_leverage_info"
                ),
                "symbol": normalize_trading_symbol(symbol),
                "inst_id": inst_id,
                "mode": self.executor_mode,
                "demo": settings.is_okx_demo(self.executor_mode),
                "error_code": error_code or None,
                "error": error_text,
                "environment_compatibility": compatibility,
                "generated_at": generated_at,
                "cache_hit": False,
                "analysis_only": not unavailable,
                "execution_verified": False,
            }
            ttl = (
                entry_instrument_unavailable_cache_ttl(result)
                or OKX_ENTRY_INSTRUMENT_PROBE_FAILURE_CACHE_SECONDS
            )
        if result.get("available") is True and compatibility.get("checked") is True:
            ttl = min(ttl, OKX_ENTRY_ENVIRONMENT_COMPATIBILITY_CACHE_SECONDS)
        self._entry_instrument_availability_cache[inst_id] = (dict(result), now, ttl)
        return result

    async def _entry_environment_compatibility(
        self,
        ccxt: Any,
        symbol: str,
    ) -> dict[str, Any]:
        """Compare live analysis facts with the paper execution environment."""

        if not settings.is_okx_demo(self.executor_mode):
            return {
                "checked": False,
                "compatible": True,
                "reason": "single_live_execution_environment",
                "blockers": [],
            }

        required = (
            "publicGetPublicInstruments",
            "executionGetPublicInstruments",
            "publicGetMarketTicker",
            "executionGetMarketTicker",
        )
        if any(not callable(getattr(ccxt, name, None)) for name in required):
            # Lightweight test doubles and legacy adapters do not expose both
            # public transports. The real SDK adapter always does; leave the
            # capability unasserted here so the private probe remains usable.
            return {
                "checked": False,
                "compatible": True,
                "reason": "environment_compatibility_probe_not_supported",
                "blockers": [],
            }

        inst_id = okx_inst_id_from_symbol(symbol)
        responses = await asyncio.gather(
            self._with_retry(
                ccxt.publicGetPublicInstruments,
                {"instType": "SWAP", "instId": inst_id},
                _max_attempts=1,
            ),
            self._with_retry(
                ccxt.executionGetPublicInstruments,
                {"instType": "SWAP", "instId": inst_id},
                _max_attempts=1,
            ),
            self._with_retry(
                ccxt.publicGetMarketTicker,
                {"instId": inst_id},
                _max_attempts=1,
            ),
            self._with_retry(
                ccxt.executionGetMarketTicker,
                {"instId": inst_id},
                _max_attempts=1,
            ),
            return_exceptions=True,
        )
        if any(isinstance(response, BaseException) for response in responses):
            errors = [
                safe_error_text(response, limit=220)
                for response in responses
                if isinstance(response, BaseException)
            ]
            raise RuntimeError(
                "environment compatibility probe failed: " + "; ".join(errors[:4])
            )
        live_response, execution_response, live_ticker, execution_ticker = responses
        live_rows = live_response.get("data") if isinstance(live_response, dict) else []
        execution_rows = (
            execution_response.get("data") if isinstance(execution_response, dict) else []
        )
        assessment = assess_okx_entry_environment_compatibility(
            live_instrument=live_rows[0] if isinstance(live_rows, list) and live_rows else {},
            execution_instrument=(
                execution_rows[0]
                if isinstance(execution_rows, list) and execution_rows
                else {}
            ),
            live_ticker=live_ticker,
            execution_ticker=execution_ticker,
        )
        return {"checked": True, **assessment}

    async def _entry_environment_compatibility_batch(
        self,
        ccxt: Any,
        symbols: list[str],
    ) -> dict[str, dict[str, Any]]:
        """Fetch live/demo instrument and ticker facts once for all symbols."""

        normalized_symbols = list(dict.fromkeys(str(symbol) for symbol in symbols if str(symbol)))
        if not normalized_symbols:
            return {}
        unchecked = {
            symbol: {
                "checked": False,
                "compatible": True,
                "reason": "environment_compatibility_probe_not_supported",
                "blockers": [],
            }
            for symbol in normalized_symbols
        }
        if not settings.is_okx_demo(self.executor_mode):
            return {
                symbol: {
                    "checked": False,
                    "compatible": True,
                    "reason": "single_live_execution_environment",
                    "blockers": [],
                }
                for symbol in normalized_symbols
            }
        required = (
            "publicGetPublicInstruments",
            "executionGetPublicInstruments",
            "publicGetMarketTickers",
            "executionGetMarketTickers",
        )
        if any(not callable(getattr(ccxt, name, None)) for name in required):
            return unchecked

        try:
            responses = await asyncio.gather(
                self._with_retry(
                    ccxt.publicGetPublicInstruments,
                    {"instType": "SWAP"},
                    _max_attempts=1,
                ),
                self._with_retry(
                    ccxt.executionGetPublicInstruments,
                    {"instType": "SWAP"},
                    _max_attempts=1,
                ),
                self._with_retry(
                    ccxt.publicGetMarketTickers,
                    {"instType": "SWAP"},
                    _max_attempts=1,
                ),
                self._with_retry(
                    ccxt.executionGetMarketTickers,
                    {"instType": "SWAP"},
                    _max_attempts=1,
                ),
                return_exceptions=True,
            )
        except Exception as exc:
            error = safe_error_text(exc, limit=220)
            return {
                symbol: {
                    "checked": True,
                    "compatible": None,
                    "reason": "environment_compatibility_probe_failed",
                    "blockers": ["environment_compatibility_probe_failed"],
                    "error": error,
                }
                for symbol in normalized_symbols
            }
        if any(isinstance(response, BaseException) for response in responses):
            errors = [
                safe_error_text(response, limit=220)
                for response in responses
                if isinstance(response, BaseException)
            ]
            error = "; ".join(errors[:4])
            return {
                symbol: {
                    "checked": True,
                    "compatible": None,
                    "reason": "environment_compatibility_probe_failed",
                    "blockers": ["environment_compatibility_probe_failed"],
                    "error": error,
                }
                for symbol in normalized_symbols
            }
        live_response, execution_response, live_tickers, execution_tickers = responses

        def rows_by_inst_id(response: Any) -> dict[str, dict[str, Any]]:
            rows = response.get("data") if isinstance(response, dict) else []
            return {
                str(row.get("instId") or "").strip().upper(): dict(row)
                for row in rows or []
                if isinstance(row, Mapping) and str(row.get("instId") or "").strip()
            }

        live_instruments = rows_by_inst_id(live_response)
        execution_instruments = rows_by_inst_id(execution_response)
        live_ticker_rows = rows_by_inst_id(live_tickers)
        execution_ticker_rows = rows_by_inst_id(execution_tickers)
        results: dict[str, dict[str, Any]] = {}
        for symbol in normalized_symbols:
            inst_id = okx_inst_id_from_symbol(symbol)
            results[symbol] = {
                "checked": True,
                **assess_okx_entry_environment_compatibility(
                    live_instrument=live_instruments.get(inst_id, {}),
                    execution_instrument=execution_instruments.get(inst_id, {}),
                    live_ticker=live_ticker_rows.get(inst_id, {}),
                    execution_ticker=execution_ticker_rows.get(inst_id, {}),
                ),
            }
        return results

    async def entry_instrument_availability_shortlist(
        self,
        symbols: list[str],
        *,
        target_count: int,
        concurrency: int = 4,
    ) -> dict[str, Any]:
        """Probe ranked instruments in bounded batches and stop once the target is met."""

        target = max(0, int(target_count or 0))
        ordered_symbols = list(dict.fromkeys(str(symbol) for symbol in symbols if str(symbol)))
        if target <= 0 or not ordered_symbols:
            return {
                "selected_symbols": [],
                "availability": {},
                "evaluated_count": 0,
                "probed_count": 0,
                "cache_hit_count": 0,
                "skipped_after_target_count": len(ordered_symbols),
            }

        batch_size = max(1, min(int(concurrency or 1), target, len(ordered_symbols)))
        selected: list[str] = []
        availability: dict[str, dict[str, Any]] = {}
        evaluated_count = 0
        probed_count = 0
        cache_hit_count = 0

        now = time.monotonic()
        uncached_symbols = [
            symbol
            for symbol in ordered_symbols
            if not (
                (cached := self._entry_instrument_availability_cache.get(okx_inst_id_from_symbol(symbol)))
                and now - cached[1] <= cached[2]
            )
        ]
        ccxt = await self._get_ccxt()
        environment_compatibility = await self._entry_environment_compatibility_batch(
            ccxt,
            uncached_symbols,
        )

        for offset in range(0, len(ordered_symbols), batch_size):
            if len(selected) >= target:
                break
            batch = ordered_symbols[offset : offset + batch_size]
            facts_rows = await asyncio.gather(
                *(
                    self.entry_instrument_availability(
                        symbol,
                        environment_compatibility=environment_compatibility.get(symbol),
                    )
                    for symbol in batch
                )
            )
            for symbol, facts in zip(batch, facts_rows, strict=True):
                normalized_facts = dict(facts) if isinstance(facts, dict) else {}
                availability[symbol] = normalized_facts
                evaluated_count += 1
                if normalized_facts.get("cache_hit") is True:
                    cache_hit_count += 1
                else:
                    probed_count += 1
                if normalized_facts.get("available") is True and len(selected) < target:
                    selected.append(symbol)

        for symbol in ordered_symbols[evaluated_count:]:
            availability[symbol] = {
                "available": None,
                "reason": "okx_private_entry_instrument_not_probed_after_target_filled",
                "cache_hit": False,
            }

        return {
            "selected_symbols": selected,
            "availability": availability,
            "evaluated_count": evaluated_count,
            "probed_count": probed_count,
            "cache_hit_count": cache_hit_count,
            "skipped_after_target_count": max(len(ordered_symbols) - evaluated_count, 0),
        }

    async def pre_order_execution_facts(
        self,
        symbol: str,
        side: str,
    ) -> dict[str, Any]:
        """Refresh native quote, book, mark, contract and fee facts before entry."""

        if not self._connected:
            await self.initialize()
        okx_symbol = await self._resolve_swap_symbol(symbol)
        inst_id = okx_inst_id_from_symbol(symbol)
        ccxt = await self._get_ccxt()
        # Paper analysis can read the live public market, but an order is only
        # meaningful when the same contract exists in the demo execution
        # environment. Check that capability before fetching sizing facts so a
        # demo-only 51001 becomes one explicit blocker instead of misleading
        # zero-depth/spec errors.
        if settings.is_okx_demo(self.executor_mode):
            try:
                compatibility = await self._entry_environment_compatibility(ccxt, symbol)
            except Exception as exc:
                error_text = safe_error_text(exc, limit=220)
                if "51001" in error_text:
                    return {
                        "production_eligible": False,
                        "reason": "okx_private_entry_instrument_unavailable",
                        "error_code": "51001",
                        "symbol": normalize_trading_symbol(symbol),
                        "side": str(side or "").lower(),
                        "okx_symbol": okx_symbol,
                        "inst_id": inst_id,
                        "feature_snapshot": {},
                        "environment_compatibility": {
                            "checked": True,
                            "compatible": False,
                            "reason": "okx_paper_execution_instrument_unavailable",
                            "blockers": ["execution_instrument_missing"],
                            "error": error_text,
                        },
                        "policy_provenance": {
                            "source": "okx_paper_execution_environment_probe",
                            "observation_window": "current_immediate_pre_order_refresh",
                            "sample_count": 0,
                            "generated_at": datetime.now(UTC).isoformat(),
                            "strategy_version": "2026-09-19.okx-pre-order-execution-facts.v3",
                            "fallback_reason": "okx_private_entry_instrument_unavailable",
                        },
                    }
                return {
                    "production_eligible": False,
                    "reason": "okx_pre_order_environment_probe_failed",
                    "symbol": normalize_trading_symbol(symbol),
                    "side": str(side or "").lower(),
                    "okx_symbol": okx_symbol,
                    "inst_id": inst_id,
                    "feature_snapshot": {},
                    "environment_compatibility": {
                        "checked": False,
                        "compatible": None,
                        "reason": "okx_pre_order_environment_probe_failed",
                        "blockers": ["environment_compatibility_probe_failed"],
                        "error": error_text,
                    },
                    "policy_provenance": {
                        "source": "okx_paper_execution_environment_probe",
                        "observation_window": "current_immediate_pre_order_refresh",
                        "sample_count": 0,
                        "generated_at": datetime.now(UTC).isoformat(),
                        "strategy_version": "2026-09-19.okx-pre-order-execution-facts.v3",
                        "fallback_reason": "okx_pre_order_environment_probe_failed",
                    },
                }
            if compatibility.get("compatible") is not True:
                blockers = list(compatibility.get("blockers") or [])
                return {
                    "production_eligible": False,
                    "reason": "okx_entry_live_execution_environment_incompatible",
                    "symbol": normalize_trading_symbol(symbol),
                    "side": str(side or "").lower(),
                    "okx_symbol": okx_symbol,
                    "inst_id": inst_id,
                    "feature_snapshot": {},
                    "environment_compatibility": compatibility,
                    "policy_provenance": {
                        "source": "okx_paper_execution_environment_probe",
                        "observation_window": "current_immediate_pre_order_refresh",
                        "sample_count": 0,
                        "generated_at": datetime.now(UTC).isoformat(),
                        "strategy_version": "2026-09-19.okx-pre-order-execution-facts.v3",
                        "fallback_reason": ",".join(blockers),
                    },
                }
        try:
            # The native endpoints can return valid quotes for a symbol that
            # the execution SDK cannot submit. Resolve the actual CCXT market
            # before declaring the pre-order contract eligible so a missing
            # execution market becomes a local blocker instead of an OKX
            # submission-time rejection.
            await self._market_for_symbol(okx_symbol, app_symbol=symbol)
        except Exception as exc:
            error_text = safe_error_text(exc, limit=220)
            if not self._is_missing_market_symbol_error(error_text):
                # Lightweight adapters may not expose CCXT market parsing even
                # though their native quote/spec endpoints are authoritative.
                # Keep those adapters on the native-facts path; only a proven
                # missing execution market is a pre-submit blocker.
                error_text = ""
            else:
                return {
                    "production_eligible": False,
                    "reason": "okx_pre_order_execution_market_unavailable",
                    "symbol": normalize_trading_symbol(symbol),
                    "side": str(side or "").lower(),
                    "okx_symbol": okx_symbol,
                    "inst_id": inst_id,
                    "feature_snapshot": {},
                    "environment_compatibility": {
                        "checked": True,
                        "compatible": False,
                        "reason": "okx_execution_market_unavailable",
                        "blockers": ["execution_market_unavailable"],
                        "error": error_text,
                    },
                    "policy_provenance": {
                        "source": "okx_pre_order_execution_market_probe",
                        "observation_window": "current_immediate_pre_order_refresh",
                        "sample_count": 0,
                        "generated_at": datetime.now(UTC).isoformat(),
                        "strategy_version": "2026-10-10.okx-pre-order-execution-market.v1",
                        "fallback_reason": "okx_pre_order_execution_market_unavailable",
                    },
                }
        fetch_order_book = getattr(ccxt, "executionFetchOrderBook", None)
        if not callable(fetch_order_book):
            fetch_order_book = ccxt.fetch_order_book
        fetch_mark_price = getattr(ccxt, "executionGetPublicMarkPrice", None)
        if not callable(fetch_mark_price):
            fetch_mark_price = ccxt.publicGetPublicMarkPrice

        async def fetch_with_receipt(fetcher: Any, *args: Any) -> tuple[Any, str]:
            response = await self._with_retry(fetcher, *args)
            return response, datetime.now(UTC).isoformat()

        (
            ticker,
            (book, book_received_at),
            (mark_response, mark_received_at),
            execution_specs,
            market_specs,
            fee,
            balance_snapshot,
            price_limit,
        ) = await asyncio.gather(
            self._fetch_native_ticker(symbol),
            fetch_with_receipt(fetch_order_book, okx_symbol),
            fetch_with_receipt(fetch_mark_price, {"instId": inst_id}),
            self._native_facts_client().fetch_contract_specs(symbols=[symbol]),
            self._native_facts_client().fetch_market_contract_specs(symbols=[symbol]),
            self.fetch_account_fee_snapshot(),
            self.get_balance_snapshot(),
            self._fetch_native_price_limit(symbol),
        )
        account_order_capacity = await self._fetch_account_order_capacity(
            ccxt,
            okx_symbol,
            side="buy" if str(side or "").lower() in {"long", "buy"} else "sell",
        )
        mark_rows = mark_response.get("data") if isinstance(mark_response, dict) else []
        mark_row = mark_rows[0] if isinstance(mark_rows, list) and mark_rows else {}
        mark_row = mark_row if isinstance(mark_row, dict) else {}
        mark_price = max(self._safe_float(mark_row.get("markPx"), 0.0), 0.0)
        execution_spec = (
            execution_specs.get(inst_id)
            if isinstance(execution_specs, dict)
            else None
        )
        execution_spec = execution_spec if isinstance(execution_spec, dict) else {}
        market_spec = (
            market_specs.get(inst_id)
            if isinstance(market_specs, dict)
            else None
        )
        market_spec = market_spec if isinstance(market_spec, dict) else {}
        # Analysis uses the live public market. Pre-order cost and quantity
        # must both use the account's execution book and contract; demo depth
        # and tick sizes can differ even when instrument identity is compatible.
        analysis_market_spec = market_spec
        market_spec = execution_spec
        ct_val = max(
            self._safe_float(execution_spec.get("ctVal"), 0.0),
            0.0,
        )
        ct_mult = max(
            self._safe_float(execution_spec.get("ctMult"), 0.0),
            0.0,
        )
        contract_value_base = ct_val * ct_mult
        bids = [
            [self._safe_float(level[0], 0.0), self._safe_float(level[1], 0.0)]
            for level in (book.get("bids") or [])
            if isinstance(level, (list, tuple)) and len(level) >= 2
        ]
        asks = [
            [self._safe_float(level[0], 0.0), self._safe_float(level[1], 0.0)]
            for level in (book.get("asks") or [])
            if isinstance(level, (list, tuple)) and len(level) >= 2
        ]
        # The top of the immediately sampled order book is the sole
        # executable quote authority.  Ticker bid/ask is independently
        # sampled and may legitimately lag during normal sub-second movement;
        # using it as a second execution source quarantines valid entries.
        bid = bids[0][0] if bids else max(self._safe_float(ticker.get("bid"), 0.0), 0.0)
        ask = asks[0][0] if asks else max(self._safe_float(ticker.get("ask"), 0.0), 0.0)
        bid_depth = sum(price * contracts * contract_value_base for price, contracts in bids)
        ask_depth = sum(price * contracts * contract_value_base for price, contracts in asks)
        total_depth = bid_depth + ask_depth
        imbalance = (bid_depth - ask_depth) / total_depth if total_depth > 0 else 0.0
        ticker_info = ticker.get("info") if isinstance(ticker.get("info"), dict) else {}
        ticker_last = max(self._safe_float(ticker.get("last"), 0.0), 0.0)
        volume_24h_contracts = max(
            self._safe_float(
                ticker.get("volume_24h_contracts")
                or ticker_info.get("vol24h"),
                0.0,
            ),
            0.0,
        )
        volume_24h_base = max(
            self._safe_float(
                ticker.get("volume_24h_base")
                or ticker_info.get("volCcy24h"),
                0.0,
            ),
            0.0,
        )
        notional_24h_usdt = max(
            self._safe_float(
                ticker.get("notional_24h_usdt")
                or ticker.get("volume_24h_quote")
                or ticker_info.get("volCcyQuote24h"),
                0.0,
            ),
            0.0,
        )
        if notional_24h_usdt <= 0 and volume_24h_base > 0 and ticker_last > 0:
            notional_24h_usdt = volume_24h_base * ticker_last
        orderbook_source_timestamp_ms = int(
            self._safe_float(book.get("timestamp"), 0.0)
            or self._safe_float((book.get("info") or {}).get("ts"), 0.0)
        )
        mark_source_timestamp_ms = int(self._safe_float(mark_row.get("ts"), 0.0))
        orderbook_fact = {
            "inst_id": inst_id,
            "inst_type": "SWAP",
            "source_endpoint": "okx_rest_market_books",
            "source_channel": "books",
            "source_timestamp_ms": orderbook_source_timestamp_ms,
            "received_at": book_received_at,
            "bid": bid,
            "ask": ask,
            "bid_depth_usdt": bid_depth,
            "ask_depth_usdt": ask_depth,
            "contract_spec_version": (
                str(market_spec.get("spec_version") or "").strip()
                or str(market_spec.get("contract_spec_version") or "").strip()
            ),
        }
        mark_price_fact = {
            "inst_id": inst_id,
            "inst_type": "SWAP",
            "source_endpoint": "okx_rest_public_mark_price",
            "source_channel": "mark-price",
            "source_timestamp_ms": mark_source_timestamp_ms,
            "received_at": mark_received_at,
            "price": mark_price,
        }
        # The order book is the executable quote authority for the immediate
        # paper entry.  The ticker is still retained for last-price telemetry,
        # but using its independently sampled bid/ask as a second executable
        # source made normal sub-second quote movement look like a source
        # contradiction and quarantined otherwise valid entries.
        executable_quote_snapshot = {
            "bid": bid,
            "ask": ask,
            "source": "rest",
            "source_endpoint": "okx_rest_market_books",
            "source_channel": "books",
            "timestamp": orderbook_source_timestamp_ms,
            "received_at": book_received_at,
            "last_price": ticker_last or ((bid + ask) / 2.0),
            "notional_24h_usdt": notional_24h_usdt,
            "volume_24h_contracts": volume_24h_contracts,
            "volume_24h_base": volume_24h_base,
            "orderbook_bid_depth": bid_depth,
            "orderbook_ask_depth": ask_depth,
            "contract_spec": execution_spec,
            "market_contract_spec": market_spec,
        }
        native_snapshot = {
            "symbol": normalize_trading_symbol(symbol),
            "inst_id": inst_id,
            "inst_type": "SWAP",
            "source": "rest",
            # The market fact below is the executable pre-order contract.
            # Its quote and provenance must come from the same order-book
            # sample; retaining ticker provenance here creates a mixed fact
            # (book bid/ask with ticker source/time) that the consistency
            # validator correctly rejects.
            "source_endpoint": "okx_rest_market_books",
            "source_channel": "books",
            "timestamp": orderbook_source_timestamp_ms,
            "received_at": book_received_at,
            "last_price": ticker_last or ((bid + ask) / 2.0),
            "bid": bid,
            "ask": ask,
            "high": self._safe_float(ticker.get("high"), 0.0),
            "low": self._safe_float(ticker.get("low"), 0.0),
            "mark_price": mark_price,
            "notional_24h_usdt": notional_24h_usdt,
            "volume_24h_contracts": volume_24h_contracts,
            "volume_24h_base": volume_24h_base,
            "orderbook_bid_depth": bid_depth,
            "orderbook_ask_depth": ask_depth,
            "orderbook_imbalance": imbalance,
            "contract_spec": execution_spec,
            "market_contract_spec": market_spec,
            "orderbook_fact": orderbook_fact,
            "mark_price_fact": mark_price_fact,
        }
        base_market_fact = build_market_fact(
            symbol,
            executable_quote_snapshot,
            contract_spec=market_spec,
            received_at=book_received_at,
        )
        market_source_consistency = build_market_source_consistency(
            base_market_fact,
            (),
            orderbook_fact=orderbook_fact,
            mark_price_fact=mark_price_fact,
            index_price_fact=None,
            bars=(),
            allow_authoritative_quote_without_path=True,
            generated_at=datetime.now(UTC),
        )
        primary_market_fact = build_market_fact(
            symbol,
            {
                **native_snapshot,
                "market_source_consistency": market_source_consistency,
            },
            contract_spec=market_spec,
            received_at=book_received_at,
        )
        reasons: list[str] = []
        if not inst_id:
            reasons.append("okx_pre_order_inst_id_missing")
        if max(self._safe_float(ticker.get("last"), 0.0), 0.0) <= 0:
            reasons.append("okx_pre_order_last_price_missing")
        if bid <= 0 or ask <= 0 or bid > ask:
            reasons.append("okx_pre_order_bid_ask_invalid")
        if mark_price <= 0:
            reasons.append("okx_pre_order_mark_price_missing")
        if contract_value_base <= 0 or not execution_spec:
            reasons.append("okx_pre_order_contract_spec_missing")
        if not market_spec:
            reasons.append("okx_pre_order_market_contract_spec_missing")
        if not bids or not asks or bid_depth <= 0 or ask_depth <= 0:
            reasons.append("okx_pre_order_orderbook_incomplete")
        if not fee.get("taker_fee_rate"):
            reasons.append("okx_pre_order_account_fee_missing")
        account_equity = max(self._safe_float(balance_snapshot.get("equity"), 0.0), 0.0)
        available_margin = max(self._safe_float(balance_snapshot.get("free"), 0.0), 0.0)
        if account_equity <= 0:
            reasons.append("okx_pre_order_account_equity_missing")
        if available_margin <= 0:
            reasons.append("okx_pre_order_available_margin_missing")
        if account_order_capacity.get("verified") is not True:
            reasons.append("okx_pre_order_account_order_capacity_unavailable")
        elif (
            self._safe_float(account_order_capacity.get("direction_max_contracts"), 0.0)
            <= 0
        ):
            reasons.append("okx_pre_order_account_direction_capacity_zero")
        generated_at = datetime.now(UTC).isoformat()
        feature_snapshot = {
            "current_price": (bid + ask) / 2.0 if bid > 0 and ask >= bid else 0.0,
            "last": self._safe_float(ticker.get("last"), 0.0),
            "buy_price_limit": self._safe_float(price_limit.get("buy_price_limit"), 0.0),
            "sell_price_limit": self._safe_float(price_limit.get("sell_price_limit"), 0.0),
            "bid": bid,
            "ask": ask,
            "mark_price": mark_price,
            "spread_pct": (
                (ask - bid) / ((ask + bid) / 2.0) * 100.0 if bid > 0 and ask >= bid else 0.0
            ),
            "orderbook_bids": bids,
            "orderbook_asks": asks,
            "orderbook_bid_depth": bid_depth,
            "orderbook_ask_depth": ask_depth,
            "orderbook_imbalance": imbalance,
            "contract_value_base": contract_value_base,
            "contract_spec": execution_spec,
            "market_contract_spec": market_spec,
            "analysis_market_contract_spec": analysis_market_spec,
            "execution_mode": self.executor_mode,
            "notional_24h_usdt": notional_24h_usdt,
            "volume_24h_contracts": volume_24h_contracts,
            "volume_24h_base": volume_24h_base,
            "taker_fee_rate": fee.get("taker_fee_rate"),
            "maker_fee_rate": fee.get("maker_fee_rate"),
            "entry_fee_rate": fee.get("entry_fee_rate"),
            "exit_fee_rate": fee.get("exit_fee_rate"),
            "fee_rate_source": fee.get("fee_rate_source"),
            "fee_rate_observed_at": fee.get("fee_rate_observed_at"),
            "account_fee_received_at": fee.get("account_fee_received_at"),
            "account_fee_source_observed_at": fee.get("account_fee_source_observed_at"),
            "fee_policy_provenance": fee.get("policy_provenance"),
            "market_fact": primary_market_fact,
            "market_source_consistency": market_source_consistency,
            "orderbook_fact": orderbook_fact,
            "mark_price_fact": mark_price_fact,
            "account_order_capacity": account_order_capacity,
        }
        return {
            "production_eligible": not reasons,
            "reason": "okx_native_pre_order_execution_facts_ready"
            if not reasons
            else ",".join(reasons),
            "symbol": normalize_trading_symbol(symbol),
            "side": str(side or "").lower(),
            "okx_symbol": okx_symbol,
            "inst_id": inst_id,
            "ticker_source_timestamp_ms": ticker.get("timestamp"),
            "orderbook_source_timestamp_ms": book.get("timestamp"),
            "mark_source_timestamp_ms": self._safe_float(mark_row.get("ts"), 0.0),
            "contract_spec": execution_spec,
            "market_contract_spec": market_spec,
            "fee_snapshot": fee,
            "balance_snapshot": balance_snapshot,
            "account_equity_usdt": account_equity,
            "available_margin_usdt": available_margin,
            "account_order_capacity": account_order_capacity,
            "feature_snapshot": feature_snapshot,
            "policy_provenance": {
                "source": "okx_native_ticker_orderbook_mark_contract_fee_and_balance",
                "observation_window": "current_immediate_pre_order_refresh",
                "sample_count": (
                    len(bids)
                    + len(asks)
                    + int(mark_price > 0)
                    + int(bool(market_spec))
                    + int(bool(execution_spec))
                ),
                "generated_at": generated_at,
                "strategy_version": "2026-09-19.okx-pre-order-execution-facts.v3",
                "fallback_reason": "" if not reasons else ",".join(reasons),
            },
        }

    async def _fetch_account_order_capacity(
        self,
        ccxt: Any,
        okx_symbol: str,
        *,
        side: str,
        force: bool = False,
    ) -> dict[str, Any]:
        """Read OKX's current account-level maxBuy/maxSell contract limit."""

        normalized_side = "buy" if str(side or "").lower() in {"buy", "long"} else "sell"
        cache_key = (okx_inst_id_from_symbol(okx_symbol), normalized_side)
        now = time.monotonic()
        cached = self._entry_account_order_capacity_cache.get(cache_key)
        if not force and cached and now - cached[1] < OKX_ENTRY_ACCOUNT_CAPACITY_RECHECK_SECONDS:
            return {**cached[0], "cache_hit": True}
        fetch = getattr(ccxt, "fetch_max_order_size", None)
        try:
            if not callable(fetch):
                raise ExchangeAPIError("OKX account max-order-size API is unavailable")
            payload = await self._with_retry(
                fetch,
                okx_symbol,
                "cross",
                _max_attempts=1,
            )
            if not isinstance(payload, Mapping) or payload.get("inst_id") != cache_key[0]:
                raise ExchangeAPIError("OKX account max-order-size instrument mismatch")
            max_buy = self._safe_float(payload.get("max_buy"), -1.0)
            max_sell = self._safe_float(payload.get("max_sell"), -1.0)
            if min(max_buy, max_sell) < 0:
                raise ExchangeAPIError("OKX account max-order-size direction limits missing")
            direction_max = max_buy if normalized_side == "buy" else max_sell
            result = {
                **dict(payload),
                "verified": True,
                "side": normalized_side,
                "direction_max_contracts": direction_max,
                "max_buy": max_buy,
                "max_sell": max_sell,
                "unit": "contracts",
                "cache_hit": False,
                "source": "okx_account_max_order_size",
                "checked_at": datetime.now(UTC).isoformat(),
            }
            if direction_max <= 0:
                self._entry_account_order_capacity_cache[cache_key] = (dict(result), now)
            else:
                self._entry_account_order_capacity_cache.pop(cache_key, None)
            return result
        except Exception as exc:
            return {
                "verified": False,
                "side": normalized_side,
                "direction_max_contracts": None,
                "reason": "okx_account_max_order_size_probe_failed",
                "error": safe_error_text(exc, limit=240),
                "source": "okx_account_max_order_size",
                "cache_hit": False,
                "checked_at": datetime.now(UTC).isoformat(),
            }

    async def get_open_orders(self, symbol: str | None = None) -> list[dict]:
        okx_symbol = self._to_swap_symbol(symbol) if symbol else None
        try:
            return await self.get_open_orders_strict(symbol)
        except Exception as e:
            logger.warning(
                "fetch open orders failed",
                symbol=okx_symbol,
                error=safe_error_text(e),
            )
            return []

    async def get_open_orders_strict(self, symbol: str | None = None) -> list[dict]:
        """Fetch authoritative OKX-native pending orders and propagate failures."""
        inst_ids = [okx_inst_id_from_symbol(symbol)] if symbol else None
        return await self._native_facts_client().fetch_open_orders(inst_ids=inst_ids)

    async def get_position_protection_orders(self, symbol: str | None = None) -> list[dict]:
        """Fetch active OKX-native TP/SL algo orders that protect open positions."""
        inst_ids = [okx_inst_id_from_symbol(symbol)] if symbol else None
        return await self._native_facts_client().fetch_position_protection_orders(
            inst_ids=inst_ids,
        )

    async def get_position_protection_reference_price(self, symbol: str) -> float:
        """Return the current OKX last price used to validate TP/SL direction."""

        # Demo trades can differ from public prices; OKX validates algo triggers
        # against the last trade in the account's execution environment.
        ticker = await self._fetch_native_ticker(symbol, execution_market=True)
        return self._safe_float(ticker.get("last"), 0.0)

    async def get_contract_specs_strict(
        self,
        symbols: list[str],
    ) -> dict[str, dict[str, Any]]:
        """Fetch authoritative OKX contract sizing rules and propagate failures."""

        return await self._native_facts_client().fetch_contract_specs(symbols=symbols)

    async def amend_position_protection_size(
        self,
        *,
        inst_id: str,
        algo_id: str,
        contracts: float,
    ) -> dict[str, Any]:
        """Amend only the OKX algo size while preserving its dynamic prices."""

        if contracts <= 0:
            raise ExchangeAPIError("Protection amend requires positive contracts")
        ccxt = await self._get_ccxt()
        amend = getattr(ccxt, "privatePostTradeAmendAlgos", None)
        if not callable(amend):
            raise ExchangeAPIError("OKX native amend-algo API is unavailable")
        return await self._with_retry(
            amend,
            {
                "instId": str(inst_id or "").upper(),
                "algoId": str(algo_id or ""),
                "newSz": self._format_okx_number(contracts),
                "cxlOnFail": "false",
            },
        )

    async def create_position_protection_order(
        self,
        *,
        inst_id: str,
        position_side: str,
        okx_position_side: str,
        contracts: float,
        stop_loss_price: float,
        take_profit_price: float,
    ) -> dict[str, Any]:
        """Create a reduce-only OCO for an uncovered position quantity."""

        normalized_side = str(position_side or "").lower()
        if normalized_side not in {"long", "short"}:
            raise ExchangeAPIError("Protection creation requires a position side")
        if contracts <= 0 or stop_loss_price <= 0 or take_profit_price <= 0:
            raise ExchangeAPIError("Protection creation requires positive size and prices")
        ccxt = await self._get_ccxt()
        place = getattr(ccxt, "privatePostTradeOrderAlgo", None)
        if not callable(place):
            raise ExchangeAPIError("OKX native place-algo API is unavailable")
        return await self._with_retry(
            place,
            {
                "instId": str(inst_id or "").upper(),
                "tdMode": "cross",
                "side": "sell" if normalized_side == "long" else "buy",
                "posSide": str(okx_position_side or "net").lower(),
                "ordType": "oco",
                "sz": self._format_okx_number(contracts),
                "reduceOnly": "true",
                "tpTriggerPx": self._format_okx_number(take_profit_price),
                "tpOrdPx": "-1",
                "slTriggerPx": self._format_okx_number(stop_loss_price),
                "slOrdPx": "-1",
                "tpTriggerPxType": "last",
                "slTriggerPxType": "last",
            },
        )

    async def cancel_position_protection_order(
        self,
        *,
        inst_id: str,
        algo_id: str,
    ) -> dict[str, Any]:
        """Cancel one proven orphan or zero-allocation OKX protection order."""

        ccxt = await self._get_ccxt()
        cancel = getattr(ccxt, "privatePostTradeCancelAlgos", None)
        if not callable(cancel):
            raise ExchangeAPIError("OKX native cancel-algo API is unavailable")
        payload = {
            "algoIds": [
                {
                    "instId": str(inst_id or "").upper(),
                    "algoId": str(algo_id or ""),
                }
            ]
        }
        try:
            return await self._with_retry(cancel, payload)
        except ExchangeAPIError as exc:
            # A stale orphan can disappear between inventory read and cancel.
            # OKX 51001 means the algo is already absent; treating it as an
            # idempotent success lets the repair converge on a clean inventory.
            error_text = safe_error_text(exc, limit=220)
            if self._exchange_error_code(exc, error_text) == "51001":
                logger.info(
                    "OKX protection algo already absent during cancel",
                    inst_id=str(inst_id or "").upper(),
                    algo_id=str(algo_id or ""),
                )
                return {
                    "code": "0",
                    "data": [
                        {
                            "algoId": str(algo_id or ""),
                            "sCode": "0",
                            "sMsg": "already_absent",
                        }
                    ],
                    "idempotent_absence": True,
                }
            raise

    def _record_post_only_observation(self, fact: Any) -> None:
        """Keep a bounded record of real post-only entry outcomes.

        Only attempts that actually rested at the touch are evidence of a
        passive fill share.  The record is capped so a long session cannot grow
        without bound, and it never rewrites history to flatter the maker rate.
        """

        if not isinstance(fact, dict):
            return
        if fact.get("post_only_attempted") is not True:
            return
        self._post_only_entry_observations.append(
            {
                "post_only_attempted": True,
                "maker_fill_contracts": self._safe_float(
                    fact.get("maker_fill_contracts"), 0.0
                ),
                "post_only_outcome": fact.get("post_only_outcome"),
            }
        )
        overflow = len(self._post_only_entry_observations) - POST_ONLY_OBSERVATION_LIMIT
        if overflow > 0:
            del self._post_only_entry_observations[:overflow]

    async def fetch_account_fee_snapshot(self) -> dict[str, Any]:
        """Read the current account-level SWAP maker and taker fees from OKX."""

        exchange = await self._get_ccxt()
        for attempt in range(2):
            response = await exchange.privateGetAccountFeeRates({"instType": "SWAP"})
            receipt = datetime.now(UTC)
            rows = response.get("data") if isinstance(response, dict) else []
            row = rows[0] if isinstance(rows, list) and rows else {}
            row = row if isinstance(row, dict) else {}
            observed_at_ms = self._safe_float(row.get("ts"), 0.0)
            source_ahead_seconds = (observed_at_ms / 1000.0) - receipt.timestamp()
            if source_ahead_seconds <= 0:
                break
            if attempt:
                raise ValueError("account_fee_source_after_receipt")
            # Give a slightly ahead source clock time to catch up before
            # fetching a new observation. The second receipt is checked again.
            await asyncio.sleep(min(source_ahead_seconds, 0.25))
        received_at = receipt.isoformat()
        taker_rate = 0.0
        taker_field = ""
        for field_name in ("takerU", "taker", "takerUSDC"):
            value = abs(self._safe_float(row.get(field_name), 0.0))
            if value > 0:
                taker_rate = value
                taker_field = field_name
                break
        # OKX reports maker fees as a negative rate because the account is
        # credited. The cost model needs the magnitude, matching the taker
        # convention already used across the stack.
        maker_rate = 0.0
        maker_field = ""
        for field_name in ("makerU", "maker", "makerUSDC"):
            value = abs(self._safe_float(row.get(field_name), 0.0))
            if value > 0:
                maker_rate = value
                maker_field = field_name
                break
        source_observed_at = (
            datetime.fromtimestamp(observed_at_ms / 1000.0, tz=UTC).isoformat()
            if observed_at_ms > 0
            else None
        )
        fallback_reason = "" if taker_rate > 0 else "okx_swap_taker_fee_missing"
        # Prefer the executor's own measured passive fill share.  The configured
        # value is only a fallback prior, so an absent measurement keeps the
        # estimate on the conservative taker basis instead of inventing a
        # maker discount.
        measured_fill = measured_post_only_fill_probability(
            self._post_only_entry_observations
        )
        configured_fill = self._safe_float(
            getattr(settings, "okx_entry_post_only_fill_probability", 0.0),
            0.0,
        )
        effective_fill_probability = (
            float(measured_fill["probability"])
            if measured_fill["eligible"]
            else configured_fill
        )
        return {
            "taker_fee_rate": taker_rate if taker_rate > 0 else None,
            "maker_fee_rate": maker_rate if maker_rate > 0 else None,
            "entry_fee_rate": taker_rate if taker_rate > 0 else None,
            "exit_fee_rate": taker_rate if taker_rate > 0 else None,
            "fee_rate_source": (
                f"okx_account_trade_fee.{taker_field}"
                if taker_field
                else "okx_account_trade_fee.missing"
            ),
            "maker_fee_rate_source": (
                f"okx_account_trade_fee.{maker_field}"
                if maker_field
                else "okx_account_trade_fee.maker_missing"
            ),
            # Publish the entry-leg policy with the fee facts so the decision
            # cost model prices the execution the executor will actually use.
            "entry_execution_style": (
                "post_only_with_market_fallback"
                if bool(getattr(settings, "okx_entry_post_only_enabled", False))
                else "market"
            ),
            "post_only_fill_probability": min(
                max(effective_fill_probability, 0.0),
                1.0,
            ),
            "post_only_fill_probability_source": (
                "measured_entry_history"
                if measured_fill["eligible"]
                else "configured_prior"
            ),
            "post_only_fill_attempt_count": int(measured_fill["attempt_count"]),
            "fee_rate_observed_at": source_observed_at or received_at,
            "account_fee_received_at": received_at,
            "account_fee_source_observed_at": source_observed_at,
            "policy_provenance": {
                "source": "okx_account_trade_fee_swap",
                "observation_window": "current_account_fee_tier",
                "sample_count": int(taker_rate > 0),
                "generated_at": received_at,
                "source_observed_at": source_observed_at,
                "strategy_version": "2026-11-09.okx-account-fee-snapshot.v2",
                "fallback_reason": fallback_reason,
                "maker_fee_rate_available": maker_rate > 0,
            },
        }

    async def _get_ccxt(self):
        if self._exchange is None:
            await self.initialize()
        self._ensure_rest_url()
        return self._exchange

    async def shutdown(self) -> None:
        if self._exchange:
            await self._exchange.close()
            self._exchange = None
            self._connected = False
            self._markets_loaded = False
        logger.info("OKX executor shut down")
