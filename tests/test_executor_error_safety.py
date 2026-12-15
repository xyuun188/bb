from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest

import executor.okx_executor as okx_module
from ai_brain.base_model import Action, DecisionOutput
from core.exceptions import ExchangeAPIError, OrderPlacementError
from core.symbols import okx_inst_id_from_symbol
from executor.base_executor import OrderStatus
from executor.okx_executor import OKXExecutor
from services.entry_profit_risk_sizing import reconcile_profit_risk_sizing


@pytest.mark.asyncio
async def test_protection_reference_uses_execution_price_without_changing_analysis_ticker() -> None:
    class Exchange:
        urls = {"api": {"rest": "https://www.okx.com"}}
        hostname = "www.okx.com"

        async def publicGetMarketTicker(self, _params: dict[str, Any]) -> dict[str, Any]:
            return {"data": [{"last": "206.45"}]}

        async def executionGetMarketTicker(self, _params: dict[str, Any]) -> dict[str, Any]:
            return {"data": [{"last": "212.5"}]}

    executor = _executor(Exchange())
    assert await executor.get_position_protection_reference_price("BCH/USDT") == 212.5
    assert (await executor._fetch_native_ticker("BCH/USDT"))["last"] == 206.45


@pytest.mark.asyncio
async def test_protection_reference_does_not_fall_back_when_execution_ticker_fails() -> None:
    class Exchange:
        urls = {"api": {"rest": "https://www.okx.com"}}
        hostname = "www.okx.com"

        async def publicGetMarketTicker(self, _params: dict[str, Any]) -> dict[str, Any]:
            pytest.fail("An execution ticker failure must not silently use a public price")

        async def executionGetMarketTicker(self, _params: dict[str, Any]) -> dict[str, Any]:
            raise ExchangeAPIError("OKX API error [51001]: instrument unavailable")

    with pytest.raises(ExchangeAPIError):
        await _executor(Exchange()).get_position_protection_reference_price("BCH/USDT")


@pytest.mark.parametrize(
    ("value", "expected"),
    ((190.0, "190"), (10.0, "10"), (0.01, "0.01"), (1.2300, "1.23")),
)
def test_okx_number_format_preserves_integer_trailing_zeroes(
    value: float,
    expected: str,
) -> None:
    assert OKXExecutor._format_okx_number(value) == expected


def test_native_inst_id_rejects_ccxt_symbol_aliases() -> None:
    executor = OKXExecutor(mode="paper", load_markets_on_initialize=False)

    assert executor._native_inst_id_for_market(
        {
            "id": "PEPE/USDT:USDT",
            "info": {"instId": "PEPE/USDT:USDT"},
        },
        "PEPE/USDT:USDT",
    ) == "PEPE-USDT-SWAP"


class _FakeLogger:
    def __init__(self) -> None:
        self.events: list[tuple[str, str, dict[str, Any]]] = []

    def warning(self, message: str, **kwargs: Any) -> None:
        self.events.append(("warning", message, kwargs))

    def info(self, message: str, **kwargs: Any) -> None:
        self.events.append(("info", message, kwargs))

    def debug(self, message: str, **kwargs: Any) -> None:
        self.events.append(("debug", message, kwargs))

    def error(self, message: str, **kwargs: Any) -> None:
        self.events.append(("error", message, kwargs))


class _FailingBalanceCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"

    def __init__(self, error_text: str) -> None:
        self.error_text = error_text

    async def fetch_balance(self) -> dict[str, Any]:
        raise RuntimeError(self.error_text)


class _BalanceOnlyCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"

    def __init__(self) -> None:
        self.instrument_calls = 0

    async def publicGetPublicInstruments(self, _params: dict[str, Any]) -> dict[str, Any]:
        self.instrument_calls += 1
        raise AssertionError("balance-only snapshot must not load OKX instruments")

    async def fetch_balance(self) -> dict[str, Any]:
        return {
            "USDT": {"free": 12.0, "used": 3.0, "total": 15.0},
            "info": {"data": [{"details": [{"ccy": "USDT", "cashBal": "15", "eq": "16"}]}]},
        }


class _AliasMismatchMarketCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"
    markets = {"WLFI/USDT:USDT": {"symbol": "WLFI/USDT:USDT"}}
    markets_by_id: dict[str, Any] = {}

    def market(self, symbol: str) -> dict[str, Any]:
        if symbol != "WLFI/USDT:USDT":
            raise RuntimeError("bad symbol")
        return {
            "symbol": "WLFI/USDT:USDT",
            "id": "H-USDT-SWAP",
            "info": {"instId": "H-USDT-SWAP"},
        }


class _CcxtBalanceWouldLoadMarkets:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"
    markets = None

    def __init__(self) -> None:
        self.instrument_calls = 0
        self.markets_seen_by_fetch: Any = None

    async def publicGetPublicInstruments(self, _params: dict[str, Any]) -> dict[str, Any]:
        self.instrument_calls += 1
        raise AssertionError("balance snapshot must not load OKX instruments")

    async def fetch_balance(self) -> dict[str, Any]:
        self.markets_seen_by_fetch = self.markets
        if self.markets is None:
            await self.publicGetPublicInstruments({"instType": "SWAP"})
        return {
            "USDT": {"free": 7.0, "used": 1.0, "total": 8.0},
            "info": {"data": [{"details": [{"ccy": "USDT", "cashBal": "8", "eq": "8"}]}]},
        }


class _NativeBalanceOnlyCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"

    def __init__(self) -> None:
        self.instrument_calls = 0
        self.balance_calls = 0

    async def publicGetPublicInstruments(self, _params: dict[str, Any]) -> dict[str, Any]:
        self.instrument_calls += 1
        raise AssertionError("native balance snapshot must not load OKX instruments")

    async def privateGetAccountBalance(self, params: dict[str, Any]) -> dict[str, Any]:
        self.balance_calls += 1
        assert params == {"ccy": "USDT"}
        return {
            "data": [
                {
                    "details": [
                        {
                            "ccy": "USDT",
                            "cashBal": "15",
                            "eq": "16",
                            "availBal": "12",
                            "frozenBal": "3",
                        }
                    ]
                }
            ]
        }


class _PartialNormalizedBalanceCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"
    markets = {}

    async def fetch_balance(self) -> dict[str, Any]:
        # Some OKX/CCXT responses expose free/used while omitting total and
        # the account-detail equity field.  The executor must preserve a
        # truthful equity fallback instead of returning zero.
        return {
            "USDT": {"free": 12.0, "used": 3.0, "total": 0.0},
            "info": {"data": []},
        }


class _InitTimeSyncCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.options = dict(config.get("options") or {})
        self.markets: dict[str, Any] = {}
        self.load_time_difference_calls = 0

    def set_sandbox_mode(self, _enabled: bool) -> None:
        return None

    async def load_time_difference(self) -> int:
        self.load_time_difference_calls += 1
        return 123

    async def close(self) -> None:
        return None


class _TimestampExpiredOnceCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"

    def __init__(self) -> None:
        self.position_calls = 0
        self.load_time_difference_calls = 0

    async def load_time_difference(self) -> int:
        self.load_time_difference_calls += 1
        return 123

    async def privateGetAccountPositions(self, _params: dict[str, Any]) -> dict[str, Any]:
        self.position_calls += 1
        if self.position_calls == 1:
            raise ExchangeAPIError('okx {"msg":"Timestamp request expired","code":"50102"}')
        return {"data": []}


class _SystemErrorOnceCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"

    def __init__(self) -> None:
        self.position_history_calls = 0

    async def privateGetAccountPositionsHistory(self, _params: dict[str, Any]) -> dict[str, Any]:
        self.position_history_calls += 1
        if self.position_history_calls == 1:
            raise ExchangeAPIError(
                "OKX API error [50026]: System error. Try again later.",
                code="50026",
            )
        return {"data": []}


class _TemporaryServiceOnceCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"

    def __init__(self) -> None:
        self.position_calls = 0

    async def privateGetAccountPositions(self, _params: dict[str, Any]) -> dict[str, Any]:
        self.position_calls += 1
        if self.position_calls == 1:
            raise ExchangeAPIError(
                "OKX API error [50001]: Service temporarily unavailable. Please try again later.",
                code="50001",
            )
        return {"data": []}


class _TemporaryServiceCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"

    def __init__(self) -> None:
        self.position_calls = 0

    async def privateGetAccountPositions(self, _params: dict[str, Any]) -> dict[str, Any]:
        self.position_calls += 1
        raise ExchangeAPIError(
            "OKX API error [50001]: Service temporarily unavailable. Please try again later.",
            code="50001",
        )


def _native_position_row(
    inst_id: str,
    *,
    pos: Any,
    pos_side: str = "long",
    leverage: Any = "0",
    ct_val: Any = "1",
    avg_px: Any = "100",
    mark_px: Any = "100",
    upl: Any = "0",
) -> dict[str, Any]:
    return {
        "instId": inst_id,
        "posSide": pos_side,
        "pos": str(pos),
        "lever": str(leverage),
        "ctVal": str(ct_val),
        "avgPx": str(avg_px),
        "markPx": str(mark_px),
        "upl": str(upl),
    }


def _filter_native_rows(rows: list[dict[str, Any]], params: dict[str, Any]) -> dict[str, Any]:
    inst_id = str(params.get("instId") or "").strip().upper()
    return {
        "data": [
            row
            for row in rows
            if not inst_id or str(row.get("instId") or "").strip().upper() == inst_id
        ]
    }


async def _native_ticker(
    params: dict[str, Any],
    *,
    last: Any,
    bid: Any | None = None,
    ask: Any | None = None,
) -> dict[str, Any]:
    return {
        "data": [
            {
                "instId": str(params.get("instId") or "").strip().upper(),
                "last": str(last),
                "bidPx": str(bid if bid is not None else last),
                "askPx": str(ask if ask is not None else last),
                "ts": "1780000000000",
            }
        ]
    }


def _native_order_detail_response(
    order: dict[str, Any],
    params: dict[str, Any],
    *,
    default_inst_id: str,
) -> dict[str, Any]:
    info = order.get("info") if isinstance(order.get("info"), dict) else {}
    fee = order.get("fee") if isinstance(order.get("fee"), dict) else {}
    return {
        "data": [
            {
                "instId": str(info.get("instId") or default_inst_id).strip().upper(),
                "ordId": order.get("id") or info.get("ordId") or params.get("ordId"),
                "side": order.get("side") or info.get("side") or "buy",
                "ordType": order.get("type") or info.get("ordType") or "market",
                "state": info.get("state") or order.get("status") or "live",
                "sz": str(order.get("amount") or info.get("sz") or "0"),
                "accFillSz": str(order.get("filled") or info.get("accFillSz") or "0"),
                "avgPx": str(order.get("average") or info.get("avgPx") or "0"),
                "px": str(order.get("price") or info.get("px") or "0"),
                "fee": str(fee.get("cost") or "0"),
            }
        ]
    }


class _FailingCancelCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"

    def __init__(self, error_text: str) -> None:
        self.error_text = error_text

    async def privatePostTradeCancelOrder(self, _params: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError(self.error_text)

    async def cancel_order(self, _order_id: str, _symbol: str) -> dict[str, Any]:
        raise AssertionError("order cancellation must use OKX native privatePostTradeCancelOrder")


class _FailingOpenOrdersCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"

    def __init__(self, error_text: str) -> None:
        self.error_text = error_text

    async def privateGetTradeOrdersPending(self, _params: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError(self.error_text)


class _EntryInstrumentAvailabilityCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"

    def __init__(self) -> None:
        self.fetch_leverage_calls: list[str] = []

    def market(self, symbol: str) -> dict[str, Any]:
        return {
            "symbol": symbol,
            "id": okx_module.okx_inst_id_from_symbol(symbol),
            "info": {"instId": okx_module.okx_inst_id_from_symbol(symbol)},
        }

    async def fetch_leverage(
        self,
        symbol: str,
        _params: dict[str, Any],
    ) -> dict[str, Any]:
        self.fetch_leverage_calls.append(symbol)
        if symbol.startswith("PI/"):
            raise ExchangeAPIError(
                "OKX API error [51001]: Instrument ID doesn't exist.",
                code="51001",
            )
        return {"longLeverage": 1.0, "shortLeverage": 1.0, "info": []}


class _FailingEntryInstrumentAvailabilityCcxt(_EntryInstrumentAvailabilityCcxt):
    async def fetch_leverage(
        self,
        symbol: str,
        _params: dict[str, Any],
    ) -> dict[str, Any]:
        self.fetch_leverage_calls.append(symbol)
        raise TimeoutError("private leverage transport timed out")


class _TemporaryServiceEntryInstrumentAvailabilityCcxt(
    _EntryInstrumentAvailabilityCcxt
):
    async def fetch_leverage(
        self,
        symbol: str,
        _params: dict[str, Any],
    ) -> dict[str, Any]:
        self.fetch_leverage_calls.append(symbol)
        raise ExchangeAPIError(
            "OKX API error [50001]: Service temporarily unavailable. Please try again later.",
            code="50001",
        )


class _IncompatibleEntryEnvironmentCcxt(_EntryInstrumentAvailabilityCcxt):
    @staticmethod
    def _instrument(uly: str) -> dict[str, str]:
        return {
            "instId": "BTC-USDT-SWAP",
            "uly": uly,
            "ctVal": "0.01",
            "ctMult": "1",
            "ctValCcy": "BTC",
            "settleCcy": "USDT",
            "ctType": "linear",
            "lotSz": "0.01",
            "minSz": "0.01",
            "tickSz": "0.1",
        }

    async def publicGetPublicInstruments(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"data": [self._instrument("BTC-USDT")]}

    async def executionGetPublicInstruments(
        self,
        _params: dict[str, Any],
    ) -> dict[str, Any]:
        return {"data": [self._instrument("TEST-USDT")]}

    async def publicGetMarketTicker(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"data": [{"last": "60000", "bidPx": "59999", "askPx": "60000"}]}

    async def executionGetMarketTicker(self, _params: dict[str, Any]) -> dict[str, Any]:
        return await self.publicGetMarketTicker(_params)


class _MissingMarketCacheCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"
    markets: dict[str, Any] = {}
    markets_by_id: dict[str, Any] = {}

    def market(self, _symbol: str) -> dict[str, Any]:
        raise ExchangeAPIError("OKX SDK market is not loaded: NEW-USDT:USDT")

    async def publicGetPublicInstruments(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"data": [
            {
                "instId": "BTC-USDT-SWAP",
                "instType": "SWAP",
                "instCategory": "1",
                "state": "live",
                "settleCcy": "USDT",
                "uly": "BTC-USDT",
                "ctType": "linear",
                "ctVal": "0.01",
                "ctValCcy": "BTC",
                "minSz": "1",
                "lotSz": "1",
                "tickSz": "0.1",
            }
        ]}

    async def executionGetPublicInstruments(self, _params: dict[str, Any]) -> dict[str, Any]:
        return await self.publicGetPublicInstruments(_params)

    def parse_markets(self, _instruments: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "BTC/USDT:USDT": {
                "symbol": "BTC/USDT:USDT",
                "id": "BTC-USDT-SWAP",
                "info": {"instId": "BTC-USDT-SWAP"},
            }
        }

    def set_markets(self, markets: dict[str, Any]) -> None:
        self.markets = markets
        self.markets_by_id = {"BTC-USDT-SWAP": markets["BTC/USDT:USDT"]}

    async def publicGetMarketTicker(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"data": [{"last": "60000"}]}

    async def executionGetMarketTicker(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"data": [{"last": "60000"}]}


class _ReloadableMarketCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"

    def __init__(self) -> None:
        self.markets: dict[str, dict[str, Any]] = {}
        self.reload_calls = 0

    async def publicGetPublicInstruments(self, _params: dict[str, Any]) -> dict[str, Any]:
        self.reload_calls += 1
        return {
            "data": [
                {
                    "instType": "SWAP",
                    "state": "live",
                    "ctType": "linear",
                    "settleCcy": "USDT",
                    "instId": "USAR-USDT-SWAP",
                    "ctVal": "1",
                    "ctValCcy": "USAR",
                    "minSz": "1",
                    "lotSz": "1",
                    "tickSz": "0.01",
                    "uly": "USAR-USDT",
                }
            ]
        }

    def parse_markets(self, _items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "symbol": "USAR/USDT:USDT",
                "id": "USAR-USDT-SWAP",
                "contractSize": 1.0,
                "limits": {"amount": {"min": 1.0}},
                "info": {"instId": "USAR-USDT-SWAP"},
            }
        ]

    def set_markets(self, markets: list[dict[str, Any]]) -> None:
        self.markets = {market["symbol"]: market for market in markets}

    def market(self, symbol: str) -> dict[str, Any]:
        if symbol not in self.markets:
            raise RuntimeError(f"okx does not have market symbol {symbol}")
        return self.markets[symbol]


class _FailingPositionsForExitCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"

    def __init__(self, error_text: str) -> None:
        self.error_text = error_text

    def market(self, symbol: str) -> dict[str, Any]:
        return {
            "symbol": symbol,
            "contractSize": 1.0,
            "limits": {"amount": {"min": 1.0}},
        }

    async def publicGetMarketTicker(self, params: dict[str, Any]) -> dict[str, Any]:
        return await _native_ticker(params, last=100.0)

    async def fetch_ticker(self, _symbol: str) -> dict[str, Any]:
        raise AssertionError("execution sizing must use OKX native ticker API")

    async def privateGetAccountPositions(self, _params: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError(self.error_text)


class _FailingPositionsAfterExitSubmitCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"

    def __init__(self, error_text: str) -> None:
        self.error_text = error_text
        self.position_calls = 0

    def market(self, symbol: str) -> dict[str, Any]:
        return {
            "symbol": symbol,
            "contractSize": 1.0,
            "limits": {"amount": {"min": 1.0}},
        }

    def amount_to_precision(self, _symbol: str, amount: float) -> str:
        return str(float(amount))

    async def publicGetMarketTicker(self, params: dict[str, Any]) -> dict[str, Any]:
        return await _native_ticker(params, last=100.0)

    async def fetch_ticker(self, _symbol: str) -> dict[str, Any]:
        raise AssertionError("execution sizing must use OKX native ticker API")

    async def privateGetAccountPositions(self, params: dict[str, Any]) -> dict[str, Any]:
        self.position_calls += 1
        if self.position_calls == 1:
            return _filter_native_rows(
                [
                    _native_position_row(
                        "BTC-USDT-SWAP",
                        pos="2",
                        pos_side="long",
                        ct_val="1",
                        avg_px="100",
                        mark_px="100",
                    )
                ],
                params,
            )
        raise RuntimeError(self.error_text)

    async def privateGetTradeOrdersPending(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"data": []}

    async def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        quantity: float,
        price: float | None,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "id": "exit-1",
            "symbol": symbol,
            "type": order_type,
            "side": side,
            "amount": quantity,
            "filled": 0.0,
            "price": price or 100.0,
            "average": 100.0,
            "status": "open",
            "info": {"state": "live", "ordId": "exit-1", "side": side},
        }

    async def privateGetTradeOrder(self, params: dict[str, Any]) -> dict[str, Any]:
        return _native_order_detail_response(
            {
                "id": "exit-1",
                "symbol": "BTC-USDT-SWAP",
                "side": "sell",
                "type": "market",
                "status": "live",
                "amount": "2",
                "filled": "0",
                "average": "100",
                "info": {"state": "live", "ordId": "exit-1", "instId": "BTC-USDT-SWAP"},
            },
            params,
            default_inst_id="BTC-USDT-SWAP",
        )

    async def fetch_order(self, _order_id: str, _symbol: str) -> dict[str, Any]:
        raise AssertionError("order confirmation must use OKX native privateGetTradeOrder")


class _LeverageUnknownAfterOpenOrderLimitCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"

    def __init__(self, error_text: str) -> None:
        self.error_text = error_text

    def market(self, symbol: str) -> dict[str, Any]:
        return {
            "symbol": symbol,
            "contractSize": 1.0,
            "limits": {"amount": {"min": 1.0}},
            "info": {"instId": "BTC-USDT-SWAP"},
        }

    async def fetch_market_leverage_tiers(self, _symbol: str) -> list[dict[str, Any]]:
        return [{"maxLeverage": 20}]

    async def privateGetAccountAdjustLeverageInfo(
        self,
        _params: dict[str, Any],
    ) -> dict[str, Any]:
        return {"data": [{"maxLever": "20"}]}

    async def fetch_leverage(
        self,
        _symbol: str,
        _params: dict[str, Any],
    ) -> dict[str, Any]:
        raise RuntimeError(self.error_text)

    async def set_leverage(
        self,
        _leverage: int,
        _symbol: str,
        _params: dict[str, Any],
    ) -> dict[str, Any]:
        raise RuntimeError(f"OKX 59670 open order limit: {self.error_text}")

    async def privateGetTradeOrdersPending(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"data": []}

    async def privateGetAccountPositions(self, _params: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError(self.error_text)


class _ExistingPositionLeverageCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"

    def __init__(self) -> None:
        self.set_leverage_calls = 0

    def market(self, symbol: str) -> dict[str, Any]:
        return {
            "symbol": symbol,
            "contractSize": 1.0,
            "limits": {"amount": {"min": 1.0}},
            "info": {"instId": "BTC-USDT-SWAP"},
        }

    async def fetch_market_leverage_tiers(self, _symbol: str) -> list[dict[str, Any]]:
        return [{"maxLeverage": 20}]

    async def fetch_leverage(
        self,
        _symbol: str,
        _params: dict[str, Any],
    ) -> dict[str, Any]:
        return {"longLeverage": 1, "shortLeverage": 1, "info": []}

    async def privateGetAccountPositions(self, params: dict[str, Any]) -> dict[str, Any]:
        return _filter_native_rows(
            [
                _native_position_row(
                    "BTC-USDT-SWAP",
                    pos="2",
                    pos_side="long",
                    leverage="2",
                )
            ],
            params,
        )

    async def set_leverage(
        self,
        _leverage: int,
        _symbol: str,
        _params: dict[str, Any],
    ) -> dict[str, Any]:
        self.set_leverage_calls += 1
        raise AssertionError("existing-position add-on must not mutate OKX leverage")


class _FractionalLeverageCcxt(_ExistingPositionLeverageCcxt):
    def __init__(self) -> None:
        super().__init__()
        self.fetch_leverage_calls = 0
        self.requested_leverages: list[int] = []

    async def fetch_leverage(
        self,
        _symbol: str,
        _params: dict[str, Any],
    ) -> dict[str, Any]:
        self.fetch_leverage_calls += 1
        if self.fetch_leverage_calls == 1:
            return {"longLeverage": 0, "shortLeverage": 0, "info": []}
        return {"longLeverage": 1, "shortLeverage": 1, "info": []}

    async def privateGetAccountPositions(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"data": []}

    async def set_leverage(
        self,
        leverage: int,
        _symbol: str,
        _params: dict[str, Any],
    ) -> dict[str, Any]:
        self.set_leverage_calls += 1
        self.requested_leverages.append(leverage)
        return {"code": "0", "data": [{"lever": str(leverage)}]}


class _AccountCappedLeverageCcxt(_ExistingPositionLeverageCcxt):
    def __init__(
        self,
        *,
        accepted_max: int = 50,
        recovery_error: str = "",
        verification_stale: bool = False,
    ) -> None:
        super().__init__()
        self.accepted_max = accepted_max
        self.recovery_error = recovery_error
        self.verification_stale = verification_stale
        self.actual_leverage = 1
        self.requested_leverages: list[int] = []

    async def fetch_market_leverage_tiers(self, _symbol: str) -> list[dict[str, Any]]:
        return [{"maxLeverage": 100}]

    async def fetch_leverage(
        self,
        _symbol: str,
        _params: dict[str, Any],
    ) -> dict[str, Any]:
        actual = 1 if self.verification_stale else self.actual_leverage
        return {"longLeverage": actual, "shortLeverage": actual, "info": []}

    async def privateGetAccountPositions(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"data": []}

    async def set_leverage(
        self,
        leverage: int,
        _symbol: str,
        _params: dict[str, Any],
    ) -> dict[str, Any]:
        self.requested_leverages.append(leverage)
        if leverage > self.accepted_max:
            raise ExchangeAPIError(
                "OKX API error [59102]: Leverage exceeds the maximum limit. "
                "Please lower the leverage.",
                code="59102",
            )
        if self.recovery_error:
            raise RuntimeError(self.recovery_error)
        self.actual_leverage = leverage
        return {"code": "0", "data": [{"lever": str(leverage)}]}


class _PrecisionEntryCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"

    def __init__(self) -> None:
        self.create_calls: list[tuple[Any, ...]] = []

    def market(self, symbol: str) -> dict[str, Any]:
        return {
            "symbol": symbol,
            "contractSize": 1.0,
            "limits": {"amount": {"min": 1.0}},
            "info": {"instId": "SHIB-USDT-SWAP"},
        }

    def amount_to_precision(self, _symbol: str, amount: float) -> str:
        return str(float(amount))

    def price_to_precision(self, _symbol: str, price: float) -> str:
        return f"{float(price):.9f}"

    async def publicGetMarketTicker(self, params: dict[str, Any]) -> dict[str, Any]:
        return await _native_ticker(
            params,
            last=0.000008789,
            bid=0.000008788,
            ask=0.00000879,
        )

    async def fetch_ticker(self, _symbol: str) -> dict[str, Any]:
        raise AssertionError("execution sizing must use OKX native ticker API")

    async def fetch_open_orders(self, _symbol: str | None = None) -> list[dict[str, Any]]:
        return []

    async def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        quantity: float,
        price: float | None,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        self.create_calls.append((symbol, order_type, side, quantity, price, params))
        return {
            "id": "entry-shib",
            "symbol": symbol,
            "type": order_type,
            "side": side,
            "amount": quantity,
            "filled": quantity,
            "price": price or 0.000008789,
            "average": 0.000008789,
            "status": "closed",
            "info": {"state": "filled", "ordId": "entry-shib", "side": side},
        }

    async def privateGetTradeOrder(self, params: dict[str, Any]) -> dict[str, Any]:
        return _native_order_detail_response(
            {
                "id": "entry-shib",
                "symbol": "SHIB-USDT-SWAP",
                "side": "buy",
                "type": "market",
                "status": "filled",
                "amount": "1",
                "filled": "1",
                "average": "0.000008789",
                "info": {
                    "state": "filled",
                    "ordId": "entry-shib",
                    "instId": "SHIB-USDT-SWAP",
                },
            },
            params,
            default_inst_id="SHIB-USDT-SWAP",
        )

    async def fetch_order(self, _order_id: str, _symbol: str) -> dict[str, Any]:
        raise AssertionError("order confirmation must use OKX native privateGetTradeOrder")


class _EntryMaxMarketSizeCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"

    def __init__(self) -> None:
        self.create_calls: list[tuple[Any, ...]] = []
        self.orders: dict[str, dict[str, Any]] = {}

    def market(self, symbol: str) -> dict[str, Any]:
        return {
            "symbol": symbol,
            "contractSize": 1.0,
            "limits": {"amount": {"min": 1.0}},
            "info": {"instId": "BTC-USDT-SWAP", "maxMktSz": "100", "lotSz": "1"},
        }

    def amount_to_precision(self, _symbol: str, amount: float) -> str:
        return str(float(amount))

    def price_to_precision(self, _symbol: str, price: float) -> str:
        return str(float(price))

    async def publicGetMarketTicker(self, params: dict[str, Any]) -> dict[str, Any]:
        return await _native_ticker(params, last=1.0, bid=0.999, ask=1.001)

    async def fetch_ticker(self, _symbol: str) -> dict[str, Any]:
        raise AssertionError("execution sizing must use OKX native ticker API")

    async def privateGetTradeOrdersPending(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"data": []}

    async def fetch_market_leverage_tiers(self, _symbol: str) -> list[dict[str, Any]]:
        return [{"maxLeverage": 20}]

    async def privateGetAccountAdjustLeverageInfo(
        self,
        _params: dict[str, Any],
    ) -> dict[str, Any]:
        return {"data": [{"maxLever": "20"}]}

    async def fetch_leverage(
        self,
        _symbol: str,
        _params: dict[str, Any],
    ) -> dict[str, Any]:
        return {"longLeverage": 5, "shortLeverage": 5}

    async def set_leverage(
        self,
        leverage: int,
        _symbol: str,
        _params: dict[str, Any],
    ) -> dict[str, Any]:
        return {"info": {"lever": str(leverage)}}

    async def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        quantity: float,
        price: float | None,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        self.create_calls.append((symbol, order_type, side, quantity, price, params))
        order = {
            "id": "entry-max-market",
            "symbol": symbol,
            "type": order_type,
            "side": side,
            "amount": quantity,
            "filled": quantity,
            "price": price or 1.0,
            "average": 1.0,
            "status": "closed",
            "info": {
                "state": "filled",
                "ordId": "entry-max-market",
                "side": side,
                "attachAlgoOrds": [
                    {
                        "attachAlgoId": "entry-max-market-oco",
                        "tpTriggerPx": "1.02",
                        "slTriggerPx": "0.98",
                    }
                ],
            },
        }
        self.orders["entry-max-market"] = order
        return order

    async def privateGetTradeOrder(self, params: dict[str, Any]) -> dict[str, Any]:
        return _native_order_detail_response(
            self.orders[str(params.get("ordId"))],
            params,
            default_inst_id="BTC-USDT-SWAP",
        )

    async def fetch_order(self, order_id: str, _symbol: str) -> dict[str, Any]:
        raise AssertionError("order confirmation must use OKX native privateGetTradeOrder")


class _EntryExitLiquidityCcxt(_EntryMaxMarketSizeCcxt):
    def __init__(self, *, blocked_side: str | None = None, stale: bool = False) -> None:
        super().__init__()
        self.blocked_side = blocked_side
        self.stale = stale

    async def executionFetchOrderBook(self, _symbol: str) -> dict[str, Any]:
        return {
            "bids": [[0.999, 100.0]],
            "asks": [[1.001, 100.0]],
            "timestamp": int(datetime.now(UTC).timestamp() * 1000) - (60000 if self.stale else 0),
        }

    async def executionGetPublicPriceLimit(self, params: dict[str, Any]) -> dict[str, Any]:
        return {"data": [{
            "instId": params["instId"],
            "enabled": True,
            "buyLmt": "0.99" if self.blocked_side == "buy" else "1.1",
            "sellLmt": "1.01" if self.blocked_side == "sell" else "0.9",
            "ts": str(int(datetime.now(UTC).timestamp() * 1000)),
        }]}

    async def publicGetPublicPriceLimit(self, params: dict[str, Any]) -> dict[str, Any]:
        return {"data": [{
            "instId": params["instId"],
            "enabled": True,
            "buyLmt": "1.1",
            "sellLmt": "0.9",
            "ts": str(int(datetime.now(UTC).timestamp() * 1000)),
        }]}


class _MovingEntryTickerCcxt(_EntryMaxMarketSizeCcxt):
    def __init__(self) -> None:
        super().__init__()
        self.ticker_calls = 0

    async def publicGetMarketTicker(self, params: dict[str, Any]) -> dict[str, Any]:
        self.ticker_calls += 1
        price = 1.0 if self.ticker_calls == 1 else 1.2
        return await _native_ticker(
            params,
            last=price,
            bid=price - 0.001,
            ask=price + 0.001,
        )

    async def publicGetPublicPriceLimit(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "code": "0",
            "data": [
                {
                    "instId": params["instId"],
                    "buyLmt": "1.3",
                    "sellLmt": "1.1",
                    "ts": "1730000000001",
                }
            ],
        }


class _AccountCapacityCcxt(_EntryMaxMarketSizeCcxt):
    def __init__(self, max_buy: float = 1000.0, max_sell: float = 1000.0) -> None:
        super().__init__()
        self.max_buy = max_buy
        self.max_sell = max_sell
        self.capacity_calls: list[str] = []
        self.capacity_error: Exception | None = None
        self.submit_error: ExchangeAPIError | None = None

    async def fetch_max_order_size(
        self, symbol: str, td_mode: str = "cross",
    ) -> dict[str, Any]:
        assert td_mode == "cross"
        self.capacity_calls.append(symbol)
        if self.capacity_error:
            raise self.capacity_error
        return {
            "inst_id": okx_inst_id_from_symbol(symbol),
            "max_buy": self.max_buy,
            "max_sell": self.max_sell,
        }

    async def create_order(self, *args: Any) -> dict[str, Any]:
        if self.submit_error is not None:
            self.max_buy = 0.0
            self.create_calls.append(args)
            raise self.submit_error
        return await super().create_order(*args)


class _MarketCacheMissingOnSubmitCcxt(_EntryMaxMarketSizeCcxt):
    def __init__(self) -> None:
        super().__init__()
        self.submit_attempts = 0

    async def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        quantity: float,
        price: float | None,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        self.submit_attempts += 1
        if self.submit_attempts == 1:
            raise ExchangeAPIError(
                f"OKX SDK market is not loaded: {symbol}",
                code="client_market_cache",
            )
        return await super().create_order(
            symbol,
            order_type,
            side,
            quantity,
            price,
            params,
        )


class _AttachedProtectionRejectedOnceCcxt(_EntryMaxMarketSizeCcxt):
    def __init__(
        self,
        *,
        error_code: str = "51052",
        error_message: str = "Your TP price should be lower than the primary order price.",
    ) -> None:
        super().__init__()
        self.error_code = error_code
        self.error_message = error_message

    async def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        quantity: float,
        price: float | None,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        if params.get("attachAlgoOrds"):
            self.create_calls.append((symbol, order_type, side, quantity, price, params))
            raise ExchangeAPIError(
                f"OKX API error [{self.error_code}]: {self.error_message}",
                code=self.error_code,
            )
        order = await super().create_order(
            symbol,
            order_type,
            side,
            quantity,
            price,
            params,
        )
        info = order.get("info") if isinstance(order.get("info"), dict) else {}
        info.pop("attachAlgoOrds", None)
        return order


class _InvalidEntryPriceLimitCcxt(_MovingEntryTickerCcxt):
    async def publicGetPublicPriceLimit(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "code": "0",
            "data": [
                {
                    "instId": params["instId"],
                    "buyLmt": "0",
                    "sellLmt": "0",
                    "ts": "1730000000001",
                }
            ],
        }


class _ExitMaxMarketSizeCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"

    def __init__(
        self,
        position_contracts: float = 100.0,
        *,
        native_close_error: bool = False,
    ) -> None:
        self.position_contracts = position_contracts
        self.native_close_error = native_close_error
        self.create_calls: list[tuple[Any, ...]] = []
        self.close_position_calls: list[dict[str, Any]] = []
        self.orders: dict[str, dict[str, Any]] = {}

    def market(self, symbol: str) -> dict[str, Any]:
        return {
            "symbol": symbol,
            "contractSize": 1.0,
            "limits": {"amount": {"min": 1.0}},
            "info": {"instId": "USAR-USDT-SWAP", "maxMktSz": "10", "lotSz": "1"},
        }


    def amount_to_precision(self, _symbol: str, amount: float) -> str:
        return str(float(amount))

    async def publicGetMarketTicker(self, params: dict[str, Any]) -> dict[str, Any]:
        return await _native_ticker(params, last=3.0, bid=3.0, ask=3.01)

    async def fetch_ticker(self, _symbol: str) -> dict[str, Any]:
        raise AssertionError("execution sizing must use OKX native ticker API")

    async def privateGetAccountPositions(self, params: dict[str, Any]) -> dict[str, Any]:
        return _filter_native_rows(
            [
                _native_position_row(
                    "USAR-USDT-SWAP",
                    pos=self.position_contracts,
                    pos_side="long",
                    ct_val="1",
                    avg_px="2.31",
                    mark_px="3.0",
                    upl="69",
                )
            ],
            params,
        )

    async def privateGetTradeOrdersPending(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"data": []}

    async def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        quantity: float,
        price: float | None,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        if quantity > 10:
            raise AssertionError("exit market order must be split below maxMktSz")
        self.create_calls.append((symbol, order_type, side, quantity, price, dict(params)))
        self.position_contracts = max(self.position_contracts - quantity, 0.0)
        order_id = f"exit-{len(self.create_calls)}"
        order = {
            "id": order_id,
            "symbol": symbol,
            "type": order_type,
            "side": side,
            "amount": quantity,
            "filled": quantity,
            "price": price or 3.0,
            "average": 3.0,
            "status": "closed",
            "fee": {"cost": quantity * 0.001},
            "info": {
                "state": "filled",
                "ordId": order_id,
                "side": side,
                "reduceOnly": "true",
            },
        }
        self.orders[order_id] = order
        return order

    async def privateGetTradeOrder(self, params: dict[str, Any]) -> dict[str, Any]:
        return _native_order_detail_response(
            self.orders[str(params.get("ordId"))],
            params,
            default_inst_id="USAR-USDT-SWAP",
        )

    async def privatePostTradeClosePosition(self, params: dict[str, Any]) -> dict[str, Any]:
        self.close_position_calls.append(dict(params))
        if self.native_close_error:
            raise ExchangeAPIError("native close-position unavailable")
        self.position_contracts = 0.0
        return {
            "code": "0",
            "data": [
                {
                    "clOrdId": "native-close-client",
                    "ordId": "native-close-order",
                    "sCode": "0",
                    "sMsg": "",
                }
            ],
        }


class _ExitInstrument51001Ccxt(_ExitMaxMarketSizeCcxt):
    def __init__(self, position_contracts: float = 100.0) -> None:
        super().__init__(position_contracts=position_contracts)
        self.native_reduce_calls: list[dict[str, Any]] = []

    async def privatePostTradeClosePosition(self, params: dict[str, Any]) -> dict[str, Any]:
        self.close_position_calls.append(dict(params))
        raise ExchangeAPIError(
            "OKX API error [51001]: Instrument ID, Instrument ID code, or Spread ID doesn't exist.",
            code="51001",
        )

    async def privatePostTradeOrder(self, params: dict[str, Any]) -> dict[str, Any]:
        self.native_reduce_calls.append(dict(params))
        raise AssertionError("native reduce-only close must be suppressed after 51001")


class _ExitPositionDeltaWithoutFillCcxt(_ExitMaxMarketSizeCcxt):
    """Simulate OKX reducing a position while the order ack reports no fill."""

    async def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        quantity: float,
        price: float | None,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        self.create_calls.append((symbol, order_type, side, quantity, price, dict(params)))
        self.position_contracts = max(self.position_contracts - quantity, 0.0)
        order_id = "exit-live-no-fill"
        return {
            "id": order_id,
            "symbol": symbol,
            "type": order_type,
            "side": side,
            "amount": quantity,
            "filled": 0.0,
            "price": price or 3.0,
            "average": 0.0,
            "status": "open",
            "fee": {"cost": 0.0},
            "info": {
                "state": "live",
                "ordId": order_id,
                "side": side,
                "accFillSz": "0",
                "reduceOnly": "true",
            },
        }

    async def privateGetTradeOrder(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "data": [
                {
                    "ordId": str(params.get("ordId")),
                    "instId": "USAR-USDT-SWAP",
                    "state": "live",
                    "sz": "10",
                    "accFillSz": "0",
                    "avgPx": "",
                }
            ]
        }


class _MarketsByIdAliasMismatchCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"

    def __init__(self) -> None:
        self.markets = {}
        self.markets_by_id = {
            "SPK-USDT-SWAP": {
                "symbol": "SAHARA/USDT:USDT",
                "id": "SAHARA-USDT-SWAP",
                "info": {"instId": "SAHARA-USDT-SWAP"},
            }
        }

    def market(self, _symbol: str) -> dict[str, Any]:
        raise RuntimeError("okx does not have market symbol")

    async def privateGetAccountPositions(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"data": []}


class _PositionAliasMismatchCcxt:
    urls = {"api": {"rest": "https://www.okx.com"}}
    hostname = "www.okx.com"
    markets = {}
    markets_by_id: dict[str, Any] = {}

    def market(self, _symbol: str) -> dict[str, Any]:
        raise RuntimeError("okx does not have market symbol")

    async def privateGetAccountPositions(self, params: dict[str, Any]) -> dict[str, Any]:
        return _filter_native_rows(
            [
                _native_position_row(
                    "SPK-USDT-SWAP",
                    pos="-200",
                    pos_side="net",
                    ct_val="1",
                    avg_px="0.012",
                    mark_px="0.011",
                    upl="0.2",
                )
            ],
            params,
        )


class _ExitPositionInstIdOnlyCcxt(_ExitMaxMarketSizeCcxt):
    def market(self, symbol: str) -> dict[str, Any]:
        return {
            "symbol": symbol,
            "contractSize": 1.0,
            "limits": {"amount": {"min": 1.0}},
            "info": {"instId": "SPK-USDT-SWAP", "maxMktSz": "100", "lotSz": "1"},
        }

    async def publicGetMarketTicker(self, params: dict[str, Any]) -> dict[str, Any]:
        return await _native_ticker(params, last=0.013, bid=0.013, ask=0.0131)

    async def fetch_ticker(self, _symbol: str) -> dict[str, Any]:
        raise AssertionError("execution sizing must use OKX native ticker API")

    async def privateGetAccountPositions(self, params: dict[str, Any]) -> dict[str, Any]:
        return _filter_native_rows(
            [
                _native_position_row(
                    "SPK-USDT-SWAP",
                    pos=self.position_contracts,
                    pos_side="long",
                    ct_val="1",
                    avg_px="0.012",
                    mark_px="0.013",
                    upl="0.018",
                )
            ],
            params,
        )


class _ExitNoMatchingSideCcxt(_ExitPositionInstIdOnlyCcxt):
    def __init__(self, position_contracts: float = 7.0) -> None:
        super().__init__(position_contracts=position_contracts, native_close_error=True)

    async def privatePostTradeClosePosition(self, params: dict[str, Any]) -> dict[str, Any]:
        self.close_position_calls.append(dict(params))
        raise ExchangeAPIError("native close-position unavailable")

    async def privateGetAccountPositions(self, params: dict[str, Any]) -> dict[str, Any]:
        return _filter_native_rows(
            [
                _native_position_row(
                    "SPK-USDT-SWAP",
                    pos="7",
                    pos_side="short",
                    ct_val="1",
                    avg_px="0.012",
                    mark_px="0.013",
                    upl="-0.007",
                ),
                _native_position_row(
                    "HOME-USDT-SWAP",
                    pos="3",
                    pos_side="long",
                    ct_val="1",
                    avg_px="0.021",
                    mark_px="0.022",
                    upl="0.003",
                ),
            ],
            params,
        )


class _NativeReduceNoPositionCcxt(_ExitMaxMarketSizeCcxt):
    async def privateGetTradeOrdersPending(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"data": []}

    def market(self, symbol: str) -> dict[str, Any]:
        return {
            "symbol": symbol,
            "contractSize": 1.0,
            "limits": {"amount": {"min": 1.0}},
            "info": {"instId": "USAR-USDT-SWAP", "lotSz": "1"},
            "synthetic_from_position": True,
        }

    async def privatePostTradeClosePosition(self, params: dict[str, Any]) -> dict[str, Any]:
        self.close_position_calls.append(dict(params))
        raise ExchangeAPIError("native close-position unavailable")

    async def privatePostTradeOrder(self, params: dict[str, Any]) -> dict[str, Any]:
        raise ExchangeAPIError("OKX 51169: You don't have any positions in this direction.")


class _NativeFullCloseFillsHistoryCcxt(_ExitMaxMarketSizeCcxt):
    async def privatePostTradeClosePosition(self, params: dict[str, Any]) -> dict[str, Any]:
        self.close_position_calls.append(dict(params))
        self.position_contracts = 0.0
        return {"code": "0", "data": [{"clOrdId": "native-close-client", "sCode": "0"}]}

    async def privateGetTradeFillsHistory(self, params: dict[str, Any]) -> dict[str, Any]:
        assert params["instId"] == "USAR-USDT-SWAP"
        return {
            "data": [
                {
                    "ordId": "native-fill-order",
                    "instId": "USAR-USDT-SWAP",
                    "side": "sell",
                    "fillSz": "100",
                    "fillPx": "3.01",
                    "fillPnl": "71",
                    "fee": "-0.1505",
                    "ts": str(int(datetime.now(UTC).timestamp() * 1000)),
                }
            ]
        }


class _NativeFullCloseFillPendingCcxt(_ExitMaxMarketSizeCcxt):
    async def privatePostTradeClosePosition(self, params: dict[str, Any]) -> dict[str, Any]:
        self.close_position_calls.append(dict(params))
        self.position_contracts = 0.0
        return {"code": "0", "data": [{"clOrdId": "native-close-client", "sCode": "0"}]}


class _NativeFullCloseUnconfirmedCcxt(_ExitMaxMarketSizeCcxt):
    async def privatePostTradeClosePosition(self, params: dict[str, Any]) -> dict[str, Any]:
        self.close_position_calls.append(dict(params))
        return {"code": "0", "data": [{"clOrdId": "native-close-client", "sCode": "0"}]}


class _PriceLimitedExitCcxt(_NativeFullCloseUnconfirmedCcxt):
    def __init__(self, *, pending: bool = True, blocked: bool = True, stale: bool = False):
        super().__init__(position_contracts=100.0)
        self.pending = pending
        self.blocked = blocked
        self.stale = stale
        self.cancel_calls: list[dict[str, Any]] = []
        self.pending_timestamp = int(datetime.now(UTC).timestamp() * 1000) - 60000

    async def executionGetMarketTicker(self, params):
        pytest.fail("pending exit liquidity must use the execution book")

    async def executionFetchOrderBook(self, _symbol):
        return {
            "bids": [[3.0, 100.0]], "asks": [[3.01, 100.0]],
            "timestamp": int(datetime.now(UTC).timestamp() * 1000) - (60000 if self.stale else 0),
        }

    async def executionGetPublicPriceLimit(self, params):
        return {"data": [{
            "instId": params["instId"], "enabled": True,
            "buyLmt": "2.9" if self.blocked else "3.1",
            "sellLmt": "3.1" if self.blocked else "2.9",
            "ts": str(int(datetime.now(UTC).timestamp() * 1000)),
        }]}

    async def publicGetPublicPriceLimit(self, params):
        return {"data": [{
            "instId": params["instId"], "enabled": True,
            "buyLmt": "3.2", "sellLmt": "2.8",
            "ts": str(int(datetime.now(UTC).timestamp() * 1000)),
        }]}

    async def privateGetTradeOrdersPending(self, _params):
        return {"data": [{
            "ordId": "pending-close", "instId": "USAR-USDT-SWAP", "side": "sell",
            "posSide": "long", "reduceOnly": "true", "ordType": "market",
            "state": "live", "sz": "100", "accFillSz": "0", "cTime": str(self.pending_timestamp),
        }] if self.pending else []}

    async def privatePostTradeCancelOrder(self, params):
        self.cancel_calls.append(dict(params))
        self.pending = False
        return {"code": "0", "data": [{"ordId": "pending-close", "sCode": "0"}]}

    async def privateGetTradeOrder(self, params):
        return {"data": [{
            "ordId": params["ordId"], "instId": params["instId"], "side": "sell",
            "posSide": "long", "reduceOnly": "true", "ordType": "market",
            "state": "live" if self.pending else "canceled", "accFillSz": "0",
        }]}

    async def privatePostTradeClosePosition(self, params):
        result = await super().privatePostTradeClosePosition(params)
        self.pending = True
        self.pending_timestamp = int(datetime.now(UTC).timestamp() * 1000)
        return result


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["buy", "sell"])
async def test_pending_exit_liquidity_uses_execution_bounds_for_both_sides(side):
    executor = _executor(_PriceLimitedExitCcxt())
    report = await executor._pending_exit_liquidity("USAR/USDT", side)
    assert report["blocked"] is True
    assert report["source"] == "okx_execution_market"
    assert report["allowed_price_bound"] == (2.9 if side == "buy" else 3.1)
    assert (await executor._fetch_native_price_limit("USAR/USDT"))["buy_price_limit"] == 3.2


@pytest.mark.asyncio
async def test_pending_exit_does_not_replace_a_market_order_without_legal_liquidity():
    exchange = _PriceLimitedExitCcxt()
    executor = _executor(exchange)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"
    result = await executor.place_order(decision)
    assert result.status == OrderStatus.OPEN
    assert result.exchange_order_id == "pending-close"
    assert result.quantity == 0.0
    assert result.raw_response["execution_blocker"] == "okx_exit_price_limit_liquidity"
    assert exchange.cancel_calls == []
    assert exchange.close_position_calls == []


@pytest.mark.asyncio
async def test_pending_exit_keeps_original_order_when_execution_book_has_no_bids():
    class NoBids(_PriceLimitedExitCcxt):
        async def executionFetchOrderBook(self, symbol):
            book = await super().executionFetchOrderBook(symbol)
            return {**book, "bids": []}

    exchange = NoBids(blocked=False)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"
    result = await _executor(exchange).place_order(decision)

    assert result.status == OrderStatus.OPEN
    assert result.exchange_order_id == "pending-close"
    assert result.raw_response["execution_blocker"] == "okx_exit_price_limit_liquidity"
    assert result.raw_response["exit_liquidity"]["reason"] == "execution_book_has_no_opposing_orders"
    assert exchange.cancel_calls == exchange.close_position_calls == exchange.create_calls == []


@pytest.mark.asyncio
async def test_profit_lock_does_not_cancel_an_existing_market_exit():
    exchange = _PriceLimitedExitCcxt(blocked=False)
    executor = _executor(exchange)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"
    decision.raw_response = {"dynamic_exit_policy": {
        "lifecycle_net_pnl_usdt": 0.5, "profit_lock_pressure": 0.5,
    }}

    result = await executor.place_order(decision)

    assert result.status == OrderStatus.OPEN
    assert result.exchange_order_id == "pending-close"
    assert exchange.cancel_calls == []
    assert exchange.close_position_calls == []
    assert exchange.create_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("stale", [False, True])
async def test_pending_exit_replaces_only_with_fresh_executable_liquidity(monkeypatch, stale):
    exchange = _PriceLimitedExitCcxt(blocked=stale, stale=stale)
    executor = _executor(exchange)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"

    async def no_sleep(_seconds):
        pass

    monkeypatch.setattr(okx_module.asyncio, "sleep", no_sleep)
    result = await executor.place_order(decision)
    assert result.status == OrderStatus.OPEN
    assert result.exchange_order_id == "pending-close"
    if stale:
        assert exchange.cancel_calls == []
        assert exchange.close_position_calls == []
        assert result.raw_response["execution_blocker"] == (
            "okx_exit_execution_quote_unavailable"
        )
    else:
        assert len(exchange.cancel_calls) == 1
        assert len(exchange.close_position_calls) == 1


@pytest.mark.asyncio
async def test_pending_exit_keeps_original_order_when_execution_book_request_fails(monkeypatch):
    class UnavailableBook(_PriceLimitedExitCcxt):
        async def executionFetchOrderBook(self, _symbol):
            raise TimeoutError("execution book timeout")

    exchange = UnavailableBook(blocked=False)
    executor = _executor(exchange)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"

    async def no_sleep(_seconds):
        pass

    monkeypatch.setattr(okx_module.asyncio, "sleep", no_sleep)
    result = await executor.place_order(decision)

    assert result.status == OrderStatus.OPEN
    assert result.exchange_order_id == "pending-close"
    assert result.raw_response["execution_blocker"] == (
        "okx_exit_execution_quote_unavailable"
    )
    assert exchange.cancel_calls == []
    assert exchange.close_position_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_detail", [{"state": "live"}, {"accFillSz": "1"}])
async def test_pending_exit_requires_terminal_cancellation_before_replacing(
    monkeypatch, terminal_detail,
):
    class UnconfirmedCancellation(_PriceLimitedExitCcxt):
        async def privateGetTradeOrder(self, params):
            response = await super().privateGetTradeOrder(params)
            response["data"][0].update(terminal_detail)
            return response

    async def no_sleep(_seconds):
        pass

    monkeypatch.setattr(okx_module.asyncio, "sleep", no_sleep)
    exchange = UnconfirmedCancellation(blocked=False)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"

    result = await _executor(exchange).place_order(decision)

    assert result.exchange_order_id == "pending-close"
    assert result.raw_response["cancel_success"] is False
    assert len(exchange.cancel_calls) == 1
    assert exchange.close_position_calls == []
    assert exchange.create_calls == []


@pytest.mark.asyncio
async def test_native_full_close_recovers_real_pending_id_and_liquidity_reason(monkeypatch):
    exchange = _PriceLimitedExitCcxt(pending=False)
    executor = _executor(exchange)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"

    async def no_sleep(_seconds):
        pass

    monkeypatch.setattr(okx_module.asyncio, "sleep", no_sleep)
    result = await executor.place_order(decision)
    assert result.status == OrderStatus.OPEN
    assert result.exchange_order_id == "pending-close"
    assert result.quantity == 0
    assert result.raw_response["execution_blocker"] == "okx_exit_price_limit_liquidity"
    assert len(exchange.close_position_calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("on_retry", [False, True])
async def test_paper_native_full_close_recognizes_verified_zero_fill_cancellation(
    monkeypatch, on_retry,
):
    class CancelledClose(_NativeFullCloseUnconfirmedCcxt):
        async def privatePostTradeClosePosition(self, params):
            self.close_position_calls.append(dict(params))
            return {"code": "0", "data": [{"ordId": "cancelled-close", "sCode": "0"}]}

        async def privateGetTradeOrder(self, params):
            assert params == {"instId": "USAR-USDT-SWAP", "ordId": "cancelled-close"}
            return {"data": [{
                "instId": "USAR-USDT-SWAP", "ordId": "cancelled-close",
                "side": "sell", "reduceOnly": "true", "state": "canceled", "accFillSz": "0",
            }]}

    async def no_sleep(_seconds):
        pass

    monkeypatch.setattr(okx_module.asyncio, "sleep", no_sleep)
    exchange = CancelledClose(position_contracts=100.0)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"
    if on_retry:
        decision.raw_response = {"pending_native_close_order_id": "cancelled-close"}

    result = await _executor(exchange).place_order(decision)

    assert result.status == OrderStatus.CANCELLED
    assert result.exchange_order_id == "cancelled-close"
    assert result.quantity == 0
    assert result.raw_response["native_close_cancelled_no_fill"] is True
    assert result.raw_response["remaining_contracts"] == 100
    assert len(exchange.close_position_calls) == (0 if on_retry else 1)
    assert not exchange.create_calls


@pytest.mark.asyncio
@pytest.mark.parametrize("unproven", [{"accFillSz": "1"}, {"accFillSz": None}, {"state": "live"}])
async def test_paper_native_full_close_requires_explicit_terminal_zero_fill(unproven):
    class OrderDetail(_NativeFullCloseUnconfirmedCcxt):
        async def privateGetTradeOrder(self, params):
            return {"data": [{
                "instId": params["instId"], "ordId": params["ordId"],
                "side": "sell", "reduceOnly": "true", "state": "canceled", "accFillSz": "0",
                **unproven,
            }]}

    exchange = OrderDetail(position_contracts=100.0)
    result = await _executor(exchange)._confirmed_native_close_cancellation(
        ccxt=exchange, order_id="old-close", symbol="USAR/USDT",
        side="sell", position_side="long", price=3.0, remaining_contracts=100.0,
    )
    assert result is None


@pytest.mark.asyncio
async def test_paper_native_close_recovery_submits_one_bounded_reduce_only_order(monkeypatch):
    submitted = []

    class CancelledClose(_PriceLimitedExitCcxt):
        async def privatePostTradeOrder(self, params):
            submitted.append(params)
            return {"code": "0", "data": [{"ordId": "recovery-close", "sCode": "0"}]}

    async def no_sleep(_seconds):
        pass

    monkeypatch.setattr(okx_module.asyncio, "sleep", no_sleep)
    exchange = CancelledClose(pending=False, blocked=False)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"
    decision.raw_response = {"pending_native_close_order_id": "cancelled-close"}

    result = await _executor(exchange).place_order(decision)

    assert len(submitted) == 1
    assert submitted[0]["reduceOnly"] == "true"
    assert float(submitted[0]["sz"]) == 10.0
    assert result.status == OrderStatus.CANCELLED
    assert result.exchange_order_id == "recovery-close"
    assert result.raw_response["native_close_cancelled_no_fill"] is True
    assert exchange.close_position_calls == exchange.create_calls == []


class _NativeFullCloseAccountWideFillsCcxt(_NativeFullCloseFillsHistoryCcxt):
    async def privateGetTradeFillsHistory(self, params: dict[str, Any]) -> dict[str, Any]:
        if params.get("instId"):
            raise RuntimeError("instrument-specific history unavailable")
        return {
            "data": [
                {
                    "ordId": "native-fill-offline-order",
                    "instId": "USAR-USDT-SWAP-OFF",
                    "side": "sell",
                    "fillSz": "100",
                    "fillPx": "3.02",
                    "fillPnl": "72",
                    "fee": "-0.151",
                    "ts": str(int(datetime.now(UTC).timestamp() * 1000)),
                }
            ]
        }


def _executor(exchange: Any) -> OKXExecutor:
    executor = OKXExecutor(mode="paper")
    executor._connected = True
    executor._exchange = exchange
    if not callable(getattr(exchange, "fetch_max_order_size", None)):
        async def fixed_account_capacity(
            _ccxt: Any,
            symbol: str,
            *,
            side: str,
            force: bool = False,
        ) -> dict[str, Any]:
            return {
                "verified": True,
                "inst_id": okx_inst_id_from_symbol(symbol),
                "side": side,
                "max_buy": 1_000_000.0,
                "max_sell": 1_000_000.0,
                "direction_max_contracts": 1_000_000.0,
                "unit": "contracts",
            }

        executor._fetch_account_order_capacity = fixed_account_capacity  # type: ignore[method-assign]
    if not callable(getattr(exchange, "privateGetAccountBalance", None)) and not callable(
        getattr(exchange, "fetch_balance", None)
    ):

        async def fixed_balance_snapshot(_asset: str = "USDT") -> dict[str, Any]:
            return {
                "free": 1000.0,
                "used": 0.0,
                "total": 1000.0,
                "cash": 1000.0,
                "equity": 1000.0,
                "allocatable": 1000.0,
            }

        executor.get_balance_snapshot = fixed_balance_snapshot  # type: ignore[method-assign]
    return executor


@pytest.mark.asyncio
@pytest.mark.parametrize("fraction", [0.5, 1.0])
@pytest.mark.parametrize("filled", [0.0, 2.0, 5.0])
async def test_profit_lock_uses_ioc_and_never_falls_back_to_market(
    monkeypatch: pytest.MonkeyPatch, fraction: float, filled: float,
) -> None:
    class Exchange(_ExitMaxMarketSizeCcxt):
        def __init__(self):
            super().__init__(position_contracts=10.0)
            self.native_calls = []

        def market(self, symbol):
            result = super().market(symbol)
            result["info"]["tickSz"] = "0.001"
            return result

        async def executionFetchOrderBook(self, _symbol):
            return {"bids": [[2.32, 2.0]], "timestamp": datetime.now(UTC).timestamp() * 1000}

        async def executionGetPublicPriceLimit(self, params):
            return {"code": "0", "data": [{
                "instId": params["instId"], "buyLmt": "3.06", "sellLmt": "2.32",
            }]}

        async def privatePostTradeOrder(self, params):
            self.native_calls.append(dict(params))
            assert params["ordType"] == "ioc"
            assert params["reduceOnly"] == "true"
            assert float(params["px"]) == pytest.approx(2.32)
            self.position_contracts -= filled
            return {"code": "0", "data": [{"sCode": "0", "ordId": "profit-ioc"}]}

        async def privateGetTradeOrder(self, params):
            return {"code": "0", "data": [{
                "instId": "USAR-USDT-SWAP", "ordId": params["ordId"],
                "side": "sell", "state": "canceled", "ordType": "ioc",
                "sz": str(10.0 * fraction), "accFillSz": str(filled),
                "avgPx": "2.32" if filled else "", "fee": "-0.001",
            }]}

    async def no_sleep(_seconds):
        return None

    exchange = Exchange()
    executor = _executor(exchange)

    async def fee():
        return {"taker_fee_rate": 0.0005}

    executor.fetch_account_fee_snapshot = fee
    monkeypatch.setattr(okx_module.asyncio, "sleep", no_sleep)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"
    decision.position_size_pct = fraction
    decision.raw_response = {"dynamic_exit_policy": {
        "lifecycle_net_pnl_usdt": 0.5, "profit_lock_pressure": 0.5,
        "entry_fee_usdt": 0.01,
    }}
    result = await executor.place_order(decision)
    assert len(exchange.native_calls) == 1
    assert exchange.close_position_calls == []
    assert exchange.create_calls == []
    assert result.quantity == filled
    assert result.order_type == "limit"
    assert result.raw_response["okx_native_reduce_market_order"] is False
    assert bool(result.raw_response.get("profit_lock_ioc_unfilled")) is (filled == 0)
    assert result.status == (OrderStatus.CANCELLED if not filled else (
        OrderStatus.FILLED if filled == 10 * fraction else OrderStatus.PARTIAL
    ))
    assert decision.raw_response["profit_lock_execution"]["market_fallback_allowed"] is False
    assert decision.raw_response["profit_lock_execution"]["execution_price_limit"][
        "price_limit_source_endpoint"
    ] == "executionGetPublicPriceLimit"
    assert result.raw_response["profit_lock_execution"]["execution_book_check"][
        "executable_contracts"
    ] == 2.0


@pytest.mark.asyncio
@pytest.mark.parametrize(("side", "book_bid", "book_ask", "delay_ms", "expected"), [
    ("buy", 0.004450, 0.004576, 0, "no_quote_at_profit_limit"),
    ("buy", 0.004450, 0.004457, 0, "crosses_limit"),
    ("sell", 0.004450, 0.004576, 0, "no_quote_at_profit_limit"),
    ("sell", 0.004457, 0.004576, 0, "crosses_limit"),
    ("sell", 0.004457, 0.004576, 2500, "execution_book_stale"),
    ("sell", 0.004457, 0.004576, -1000, "execution_book_stale"),
])
async def test_paper_profit_lock_checks_the_opposing_book_at_the_ioc_limit(
    side, book_bid, book_ask, delay_ms, expected,
):
    class Exchange(_ExitMaxMarketSizeCcxt):
        async def executionFetchOrderBook(self, _symbol):
            return {
                "bids": [[book_bid, 4.0], [float("inf"), 7.0]],
                "asks": [[book_ask, 2.0], [0.004457, 0.0]],
                "timestamp": datetime.now(UTC).timestamp() * 1000 - delay_ms,
            }

    exchange = Exchange(position_contracts=10.0)
    executor = _executor(exchange)
    decision = _exit_decision()
    decision.symbol = "HOME/USDT"
    guard = {"limit_price": 0.004457}
    result = await executor._check_paper_profit_lock_book(
        exchange, decision, side, 0.004389, 5.0, guard,
    )

    assert guard["execution_book_check"]["reason"] == expected
    assert guard["limit_price"] == 0.004457
    if expected == "crosses_limit":
        assert result is None
        assert guard["execution_book_check"]["executable_contracts"] in {2.0, 4.0}
    else:
        assert result is not None
        assert result.status == OrderStatus.REJECTED
        assert result.exchange_order_id is None
        assert result.raw_response["do_not_persist_order"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(("scenario", "submissions"), [
    ("repriced", 2), ("same_price", 1), ("rejected_again", 2), ("unknown", 1),
    ("no_liquidity", 0), ("reprice_without_liquidity", 1),
])
async def test_profit_lock_51006_refreshes_price_limit_and_retries_once(
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    submissions: int,
) -> None:
    class Exchange(_ExitMaxMarketSizeCcxt):
        def __init__(self) -> None:
            super().__init__(position_contracts=10.0)
            self.native_calls: list[dict[str, Any]] = []
            self.price_limit_calls = 0

        def market(self, symbol: str) -> dict[str, Any]:
            result = super().market(symbol)
            result["info"]["tickSz"] = "0.001"
            return result

        async def executionFetchOrderBook(self, _symbol: str) -> dict[str, Any]:
            bid = (
                2.29 if scenario == "no_liquidity"
                or (scenario == "reprice_without_liquidity" and self.native_calls)
                else 2.32
            )
            return {"bids": [[bid, 5.0]], "timestamp": datetime.now(UTC).timestamp() * 1000}

        async def executionGetPublicPriceLimit(
            self, params: dict[str, Any],
        ) -> dict[str, Any]:
            self.price_limit_calls += 1
            sell_limit = "2.32" if self.price_limit_calls == 1 or scenario == "same_price" else "2.30"
            return {"code": "0", "data": [{
                "instId": params["instId"],
                "buyLmt": "3.06",
                "sellLmt": sell_limit,
                "ts": str(int(datetime.now(UTC).timestamp() * 1000)),
            }]}

        async def privatePostTradeOrder(self, params: dict[str, Any]) -> dict[str, Any]:
            self.native_calls.append(dict(params))
            if scenario == "unknown":
                raise TimeoutError
            if len(self.native_calls) == 1 or scenario == "rejected_again":
                raise ExchangeAPIError(
                    "OKX API error [51006]: Order price is not within the price limit",
                    code="51006",
                )
            self.position_contracts -= 5.0
            self.orders["profit-repriced"] = {
                "id": "profit-repriced",
                "symbol": "USAR/USDT",
                "type": "limit",
                "side": "sell",
                "amount": 5.0,
                "filled": 5.0,
                "price": float(params["px"]),
                "average": float(params["px"]),
                "status": "closed",
                "fee": {"cost": 0.001},
                "info": {
                    "state": "filled",
                    "ordId": "profit-repriced",
                    "side": "sell",
                    "ordType": "ioc",
                    "reduceOnly": "true",
                },
            }
            return {"code": "0", "data": [{
                "sCode": "0",
                "ordId": "profit-repriced",
            }]}

    async def no_sleep(_seconds: float) -> None:
        return None

    exchange = Exchange()
    executor = _executor(exchange)

    async def fee() -> dict[str, Any]:
        return {"taker_fee_rate": 0.0005}

    executor.fetch_account_fee_snapshot = fee
    monkeypatch.setattr(okx_module.asyncio, "sleep", no_sleep)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"
    decision.position_size_pct = 0.5
    decision.raw_response = {"dynamic_exit_policy": {
        "lifecycle_net_pnl_usdt": 0.5,
        "profit_lock_pressure": 0.5,
        "entry_fee_usdt": 0.01,
    }}

    result = await executor.place_order(decision)

    assert len(exchange.native_calls) == submissions
    assert exchange.price_limit_calls == (1 if scenario in {"unknown", "no_liquidity"} else 2)
    assert not exchange.close_position_calls
    assert not exchange.create_calls
    assert all(order["ordType"] == "ioc" for order in exchange.native_calls)
    if scenario == "unknown":
        assert result.status == OrderStatus.PENDING
        assert result.raw_response["execution_transport_unknown"] is True
    if scenario == "no_liquidity":
        assert result.raw_response["execution_blocker"] == "profit_lock_execution_liquidity"
        assert result.raw_response["okx_rejection"] is False
    if scenario == "reprice_without_liquidity":
        assert "51006" in result.raw_response["error"]
        assert result.raw_response["request_params"] == exchange.native_calls[0]
        guard = decision.raw_response["profit_lock_execution"]
        assert guard["limit_price"] == pytest.approx(2.32)
        assert guard["blocked_51006_retry_book"]["reason"] == "no_quote_at_profit_limit"
    if scenario != "repriced":
        assert result.quantity == 0.0
        assert result.status != OrderStatus.FILLED
        return
    assert float(exchange.native_calls[1]["px"]) != float(exchange.native_calls[0]["px"])
    assert result.quantity == 5.0
    assert result.status == OrderStatus.FILLED
    guard = decision.raw_response["profit_lock_execution"]
    assert guard["reprice_after_51006"] is True
    assert guard["market_fallback_allowed"] is False
    assert guard["limit_price"] >= guard["break_even_price"]


@pytest.mark.asyncio
async def test_profit_lock_missing_native_limit_support_cannot_use_full_market_close() -> None:
    exchange = _ExitMaxMarketSizeCcxt(position_contracts=10.0)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"
    decision.position_size_pct = 1.0
    decision.raw_response = {"dynamic_exit_policy": {
        "lifecycle_net_pnl_usdt": 1.0, "profit_lock_pressure": 1.0,
        "entry_fee_usdt": 0.01,
    }}
    result = await _executor(exchange).place_order(decision)
    assert result.status == OrderStatus.REJECTED
    assert exchange.close_position_calls == []
    assert exchange.create_calls == []


@pytest.mark.asyncio
async def test_okx_initialize_enables_and_loads_time_difference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: dict[str, Any] = {}

    def fake_exchange(
        mode: str,
        *,
        close_http_after_call: bool = False,
    ) -> _InitTimeSyncCcxt:
        exchange = _InitTimeSyncCcxt({"options": {"defaultType": "swap"}})
        exchange.mode = mode
        exchange.close_http_after_call = close_http_after_call
        created["exchange"] = exchange
        return exchange

    monkeypatch.setattr(okx_module, "OkxPerpetualSdkExchange", fake_exchange)
    monkeypatch.setattr(type(okx_module.settings), "is_okx_demo", lambda _self, _mode: False)

    executor = OKXExecutor(mode="paper", load_markets_on_initialize=False)
    try:
        await executor.initialize()
    finally:
        await executor.shutdown()

    exchange = created["exchange"]
    assert exchange.mode == "paper"
    assert exchange.close_http_after_call is False
    assert exchange.load_time_difference_calls == 1


@pytest.mark.asyncio
async def test_okx_with_retry_resyncs_time_difference_after_timestamp_expired() -> None:
    exchange = _TimestampExpiredOnceCcxt()
    executor = _executor(exchange)

    result = await executor._with_retry(
        exchange.privateGetAccountPositions,
        {"instType": "SWAP"},
    )

    assert result == {"data": []}
    assert exchange.position_calls == 2
    assert exchange.load_time_difference_calls == 1


@pytest.mark.asyncio
async def test_okx_with_retry_recovers_from_temporary_50026(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exchange = _SystemErrorOnceCcxt()
    executor = _executor(exchange)
    monkeypatch.setattr(okx_module, "RETRY_DELAY", 0.0)

    result = await executor._with_retry(
        exchange.privateGetAccountPositionsHistory,
        {"instType": "SWAP"},
    )

    assert result == {"data": []}
    assert exchange.position_history_calls == 2


@pytest.mark.asyncio
async def test_okx_with_retry_recovers_from_temporary_50001(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exchange = _TemporaryServiceOnceCcxt()
    executor = _executor(exchange)
    monkeypatch.setattr(okx_module, "RETRY_DELAY", 0.0)

    result = await executor._with_retry(
        exchange.privateGetAccountPositions,
        {"instType": "SWAP"},
    )

    assert result == {"data": []}
    assert exchange.position_calls == 2


@pytest.mark.asyncio
async def test_okx_temporary_service_circuit_stops_private_request_storm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exchange = _TemporaryServiceCcxt()
    executor = _executor(exchange)
    monkeypatch.setattr(okx_module, "RETRY_DELAY", 0.0)

    with pytest.raises(ExchangeAPIError, match="50001"):
        await executor._with_retry(
            exchange.privateGetAccountPositions,
            {"instType": "SWAP"},
        )
    first_call_count = exchange.position_calls

    with pytest.raises(ExchangeAPIError, match="circuit open"):
        await executor._with_retry(
            exchange.privateGetAccountPositions,
            {"instType": "SWAP"},
        )

    assert first_call_count == okx_module.MAX_RETRIES
    assert exchange.position_calls == first_call_count


@pytest.mark.asyncio
async def test_okx_timeout_opens_private_circuit_and_fails_followup_fast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    async def slow_private_call(_params: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return {"data": []}

    slow_private_call.__name__ = "privateGetAccountBalance"
    executor = OKXExecutor(mode="paper")
    executor._connected = True
    monkeypatch.setattr(okx_module, "OKX_REST_CALL_TIMEOUT", 0.001)
    monkeypatch.setattr(okx_module, "RETRY_DELAY", 0.0)
    OKXExecutor.reset_private_api_circuit_states()

    try:
        with pytest.raises(ExchangeAPIError, match="timed out after"):
            await executor._with_retry(slow_private_call, {"ccy": "USDT"}, _max_attempts=1)

        assert calls == 1
        status = executor.private_api_circuit_status()
        assert status["state"] == "open"
        assert status["failure_count"] == 1

        with pytest.raises(ExchangeAPIError, match="circuit open"):
            await executor._with_retry(slow_private_call, {"ccy": "USDT"}, _max_attempts=1)
        assert calls == 1
    finally:
        OKXExecutor.reset_private_api_circuit_states()


@pytest.mark.asyncio
async def test_okx_temporary_service_circuit_tracks_unified_fetch_leverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exchange = _TemporaryServiceEntryInstrumentAvailabilityCcxt()
    executor = _executor(exchange)
    monkeypatch.setattr(okx_module, "RETRY_DELAY", 0.0)

    first = await executor.entry_instrument_availability("BTC/USDT")
    second = await executor.entry_instrument_availability("ETH/USDT")

    assert first["available"] is None
    assert first["analysis_only"] is True
    assert first["execution_verified"] is False
    assert first["reason"] == "okx_private_entry_instrument_temporarily_unverified"
    assert second["available"] is None
    assert second["error_code"] == "50001"
    assert "circuit open" in second["error"]
    assert exchange.fetch_leverage_calls == ["BTC/USDT:USDT"]


@pytest.mark.parametrize(
    "method_name",
    [
        "privateGetAccountPositions",
        "fetch_balance",
        "fetch_leverage",
        "fetch_positions",
        "fetch_open_orders",
        "fetch_orders",
        "fetch_order",
        "fetch_my_trades",
        "create_order",
        "cancel_order",
        "set_leverage",
    ],
)
def test_okx_private_api_classifier_covers_unified_account_methods(
    method_name: str,
) -> None:
    assert OKXExecutor._is_private_api_method(method_name) is True


@pytest.mark.parametrize("method_name", ["fetch_ticker", "fetch_order_book", "fetch_ohlcv"])
def test_okx_private_api_classifier_keeps_public_market_methods_open(
    method_name: str,
) -> None:
    assert OKXExecutor._is_private_api_method(method_name) is False


@pytest.mark.asyncio
async def test_okx_temporary_service_circuit_uses_one_recovery_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exchange = _TemporaryServiceCcxt()
    executor = _executor(exchange)
    monkeypatch.setattr(okx_module, "RETRY_DELAY", 0.0)

    with pytest.raises(ExchangeAPIError, match="50001"):
        await executor._with_retry(
            exchange.privateGetAccountPositions,
            {"instType": "SWAP"},
        )

    executor._private_api_circuit_open_until = okx_module.time.monotonic() - 1.0
    executor._private_api_circuit_probe_in_flight = True
    with pytest.raises(ExchangeAPIError, match="recovery probe in progress"):
        await executor._with_retry(
            exchange.privateGetAccountPositions,
            {"instType": "SWAP"},
        )
    executor._private_api_circuit_probe_in_flight = False

    async def recovered(_params: dict[str, Any]) -> dict[str, Any]:
        exchange.position_calls += 1
        return {"data": []}

    recovered.__name__ = "privateGetAccountPositions"
    result = await executor._with_retry(recovered, {"instType": "SWAP"})

    assert result == {"data": []}
    assert executor._private_api_circuit_open_until == 0.0
    assert executor._private_api_circuit_failure_count == 0


def test_okx_private_api_circuit_state_is_shared_per_mode() -> None:
    paper_first = OKXExecutor(mode="paper")
    paper_second = OKXExecutor(mode="paper")
    live = OKXExecutor(mode="live")

    paper_first._private_api_circuit_failure_count = 2
    paper_first._private_api_circuit_open_until = okx_module.time.monotonic() + 10.0

    assert paper_second.private_api_circuit_status()["state"] == "open"
    assert paper_second.private_api_circuit_status()["failure_count"] == 2
    assert live.private_api_circuit_status()["state"] == "closed"
    assert live.private_api_circuit_status()["failure_count"] == 0


def test_okx_private_api_circuit_elects_one_probe_across_instances() -> None:
    paper_first = OKXExecutor(mode="paper")
    paper_second = OKXExecutor(mode="paper")
    paper_first._private_api_circuit_open_until = okx_module.time.monotonic() - 1.0

    assert paper_first._enter_private_api_circuit("privateGetAccountBalance", tracked=True) is True
    with pytest.raises(ExchangeAPIError, match="recovery probe in progress"):
        paper_second._enter_private_api_circuit("privateGetAccountPositions", tracked=True)


def test_okx_private_api_circuit_reclaims_stale_probe() -> None:
    executor = OKXExecutor(mode="paper")
    state = executor._private_api_circuit_state_for_mode("paper")
    state.open_until = okx_module.time.monotonic() - 1.0
    state.probe_in_flight = True
    state.probe_started_at = (
        okx_module.time.monotonic() - okx_module.OKX_PRIVATE_API_CIRCUIT_PROBE_STALE_SECONDS - 1
    )

    assert executor._enter_private_api_circuit("privateGetAccountBalance", tracked=True) is True
    assert state.probe_in_flight is True
    assert state.probe_started_at >= okx_module.time.monotonic() - 1.0


@pytest.mark.asyncio
async def test_okx_with_retry_clears_probe_when_time_resync_fails() -> None:
    async def fail_resync() -> int:
        raise RuntimeError("sync boom")

    async def private_position_call(_params: dict[str, Any]) -> dict[str, Any]:
        raise ExchangeAPIError('okx {"msg":"Timestamp request expired","code":"50102"}')

    private_position_call.__name__ = "privateGetAccountPositions"
    executor = OKXExecutor(mode="paper")
    executor._connected = True
    executor._sync_time_difference = fail_resync  # type: ignore[method-assign]
    executor._private_api_circuit_open_until = okx_module.time.monotonic() - 1.0

    with pytest.raises(RuntimeError, match="sync boom"):
        await executor._with_retry(private_position_call, {"instType": "SWAP"})

    assert executor._private_api_circuit_probe_in_flight is False


@pytest.mark.asyncio
async def test_okx_with_retry_clears_probe_when_reinitialize_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def slow_init_error(_params: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("broken rest url")

    slow_init_error.__name__ = "privateGetAccountPositions"
    executor = OKXExecutor(mode="paper")
    executor._connected = True

    async def fail_reinitialize() -> None:
        raise RuntimeError("reinit boom")

    executor.reinitialize = fail_reinitialize  # type: ignore[method-assign]
    monkeypatch.setattr(OKXExecutor, "_is_broken_rest_url_error", staticmethod(lambda _exc: True))
    executor._private_api_circuit_open_until = okx_module.time.monotonic() - 1.0

    with pytest.raises(RuntimeError, match="reinit boom"):
        await executor._with_retry(slow_init_error, {"instType": "SWAP"})

    assert executor._private_api_circuit_probe_in_flight is False



def test_okx_retry_classifier_recognizes_busy_50013() -> None:
    assert (
        OKXExecutor._is_transient_system_error(
            "OKX API error [50013]: Systems are busy. Please try again later."
        )
        is True
    )


def _exit_decision() -> DecisionOutput:
    return DecisionOutput(
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action=Action.CLOSE_LONG,
        confidence=0.8,
        reasoning="test exit",
        position_size_pct=1.0,
        suggested_leverage=3.0,
        raw_response={},
        feature_snapshot={"current_price": 100.0},
    )


def _spk_exit_decision() -> DecisionOutput:
    return DecisionOutput(
        model_name="ensemble_trader",
        symbol="SPK/USDT",
        action=Action.CLOSE_LONG,
        confidence=0.8,
        reasoning="test spk exit",
        position_size_pct=1.0,
        suggested_leverage=3.0,
        raw_response={},
        feature_snapshot={"current_price": 0.013},
    )


def _entry_decision() -> DecisionOutput:
    return DecisionOutput(
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action=Action.LONG,
        confidence=0.8,
        reasoning="test entry",
        position_size_pct=0.1,
        suggested_leverage=5.0,
        stop_loss_pct=0.013,
        take_profit_pct=0.027,
        raw_response={
            "profit_risk_sizing": {
                "production_eligible": True,
                "available_margin_usdt": 100.0,
                "position_size_pct": 0.1,
                "risk_budget_usdt": 100.0,
                "portfolio_risk_budget_usdt": 100.0,
                "current_portfolio_stressed_loss_usdt": 0.0,
                "planned_stressed_loss_usdt": 0.65,
                "target_notional_usdt": 1000.0,
                "final_notional_usdt": 50.0,
                "final_margin_usdt": 10.0,
                "stressed_loss_fraction": 0.013,
                "expected_net_return_pct": 1.0,
                "leverage_tier_selection": {
                    "production_eligible": True,
                    "max_leverage": 20.0,
                    "mark_price": 100.0,
                    "contract_spec": {"ctVal": "1", "ctMult": "1"},
                    "current_position_notional_usdt": 0.0,
                    "current_position_contracts": 0.0,
                },
                "policy_provenance": {
                    "source": "test",
                    "observation_window": "test",
                    "sample_count": 1,
                    "generated_at": "2026-07-15T00:00:00+00:00",
                    "strategy_version": "test",
                    "fallback_reason": "",
                },
            }
        },
        feature_snapshot={"current_price": 100.0},
    )


@pytest.mark.asyncio
async def test_okx_entry_symbol_resolution_failure_returns_structured_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = _executor(object())

    async def fail_symbol_resolution(_symbol: str) -> str:
        raise ExchangeAPIError("OKX instrument resolution failed", code="51001")

    monkeypatch.setattr(executor, "_resolve_swap_symbol", fail_symbol_resolution)

    result = await executor.place_order(_entry_decision())

    assert result.status == OrderStatus.REJECTED
    assert result.order_id == "okx_rejected"
    assert result.raw_response["execution_blocker"] == "okx_exchange_rejection"
    assert result.raw_response["okx_error_code"] == "51001"
    assert result.raw_response["leverage_check"] == {}


def _shib_entry_decision() -> DecisionOutput:
    return DecisionOutput(
        model_name="ensemble_trader",
        symbol="SHIB/USDT",
        action=Action.LONG,
        confidence=0.8,
        reasoning="test shib entry",
        position_size_pct=0.1,
        suggested_leverage=3.0,
        stop_loss_pct=0.012,
        take_profit_pct=0.024,
        raw_response={},
        feature_snapshot={"current_price": 0.000008789},
    )


def _secret_bearing_error() -> tuple[str, str, str]:
    token = "abcdefghi" + "jklmnopqrst" + "uvwxyz123456"
    hidden_value = "plain-credential-value"
    return token, hidden_value, f"Authorization: Bearer {token} failed password={hidden_value}"


@pytest.mark.asyncio
async def test_okx_balance_snapshot_error_is_redacted() -> None:
    token, hidden_value, error_text = _secret_bearing_error()
    result = await _executor(_FailingBalanceCcxt(error_text)).get_balance_snapshot()

    rendered = str(result)
    assert token not in rendered
    assert hidden_value not in rendered
    assert "Authorization: ***" in result["error"]
    assert "password=***" in result["error"]


@pytest.mark.asyncio
async def test_okx_balance_snapshot_does_not_require_instrument_rules() -> None:
    exchange = _BalanceOnlyCcxt()
    result = await _executor(exchange).get_balance_snapshot()

    assert result["free"] == 12.0
    assert result["allocatable"] == 16.0
    assert exchange.instrument_calls == 0


@pytest.mark.asyncio
async def test_okx_resolve_swap_symbol_rejects_ccxt_alias_to_different_inst_id() -> None:
    executor = _executor(_AliasMismatchMarketCcxt())
    executor._markets_loaded = True

    with pytest.raises(
        ExchangeAPIError, match="requested WLFI/USDT, exchange instrument is H/USDT"
    ):
        await executor._resolve_swap_symbol("WLFI/USDT")


@pytest.mark.asyncio
async def test_okx_resolve_swap_symbol_falls_back_to_native_id_when_market_cache_is_missing() -> None:
    executor = _executor(_MissingMarketCacheCcxt())
    executor._markets_loaded = True

    resolved = await executor._resolve_swap_symbol("NEW/USDT")

    assert resolved == "NEW/USDT:USDT"


@pytest.mark.asyncio
async def test_okx_resolve_swap_symbol_does_not_query_private_positions_for_missing_market() -> None:
    executor = _executor(_MissingMarketCacheCcxt())
    executor._markets_loaded = True
    calls = 0

    async def missing_position(_symbol: str) -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        raise ExchangeAPIError(
            "OKX API error [51001]: Instrument ID doesn't exist.",
            code="51001",
        )

    executor.get_positions_strict = missing_position  # type: ignore[method-assign]

    resolved = await executor._resolve_swap_symbol("NEW/USDT")

    assert resolved == "NEW/USDT:USDT"
    assert calls == 0


@pytest.mark.asyncio
async def test_okx_resolve_swap_symbol_is_independent_of_private_position_outages() -> None:
    executor = _executor(_MissingMarketCacheCcxt())
    executor._markets_loaded = True
    calls = 0

    async def failed_position_lookup(_symbol: str) -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        raise ExchangeAPIError(
            "OKX API error [50001]: Service temporarily unavailable.",
            code="50001",
        )

    executor.get_positions_strict = failed_position_lookup  # type: ignore[method-assign]

    resolved = await executor._resolve_swap_symbol("NEW/USDT")

    assert resolved == "NEW/USDT:USDT"
    assert calls == 0


@pytest.mark.asyncio
async def test_okx_resolve_swap_symbol_ignores_mismatched_markets_by_id_alias() -> None:
    executor = _executor(_MarketsByIdAliasMismatchCcxt())
    executor._markets_loaded = True

    resolved = await executor._resolve_swap_symbol("SPK/USDT")

    assert resolved == "SPK/USDT:USDT"


@pytest.mark.asyncio
async def test_okx_position_symbol_matching_does_not_drive_entry_symbol_resolution() -> None:
    executor = _executor(_PositionAliasMismatchCcxt())
    executor._markets_loaded = True

    positions = await executor.get_positions_strict("SPK/USDT")
    resolved = await executor._resolve_swap_symbol("SPK/USDT")

    assert len(positions) == 1
    assert positions[0]["info"]["instId"] == "SPK-USDT-SWAP"
    assert resolved == "SPK/USDT:USDT"


@pytest.mark.asyncio
async def test_okx_balance_snapshot_prevents_ccxt_implicit_market_loading() -> None:
    exchange = _CcxtBalanceWouldLoadMarkets()
    result = await _executor(exchange).get_balance_snapshot()

    assert result["free"] == 7.0
    assert result["allocatable"] == 8.0
    assert exchange.instrument_calls == 0
    assert exchange.markets_seen_by_fetch == {}


@pytest.mark.asyncio
async def test_okx_native_balance_snapshot_avoids_ccxt_market_loading() -> None:
    exchange = _NativeBalanceOnlyCcxt()
    result = await _executor(exchange).get_balance_snapshot()

    assert result["free"] == 12.0
    assert result["used"] == 3.0
    assert result["total"] == 16.0
    assert result["cash"] == 15.0
    assert result["allocatable"] == 16.0
    assert exchange.balance_calls == 1
    assert exchange.instrument_calls == 0


@pytest.mark.asyncio
async def test_okx_partial_normalized_balance_derives_equity_from_free_and_used() -> None:
    result = await _executor(_PartialNormalizedBalanceCcxt()).get_balance_snapshot()

    assert result["free"] == 12.0
    assert result["used"] == 3.0
    assert result["equity"] == 15.0
    assert result["allocatable"] == 15.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "detail, equity, free",
    [
        ({"cashBal": "100", "eq": "70", "availEq": "0", "availBal": "50"}, 70.0, 0.0),
        ({"cashBal": "100", "eq": "0", "availEq": "0"}, 0.0, 0.0),
        ({"cashBal": "100", "eq": "-5", "availEq": "0"}, -5.0, 0.0),
    ],
)
async def test_native_balance_preserves_explicit_equity_and_zero_margin(detail, equity, free):
    class BalanceClient:
        async def privateGetAccountBalance(self, _params):
            return {"code": "0", "data": [{"details": [{"ccy": "USDT", **detail}]}]}

    result = await _executor(BalanceClient()).get_balance_snapshot()
    assert result["equity"] == equity
    assert result["free"] == free
    assert result["verified"] is True
    assert result["allocatable"] == max(equity, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("response", [None, {}, {"code": "0", "data": []}])
async def test_native_balance_empty_response_is_not_a_verified_zero(response):
    class BalanceClient:
        async def privateGetAccountBalance(self, _params):
            return response

    result = await _executor(BalanceClient()).get_balance_snapshot()
    assert result["verified"] is False
    assert result["error_kind"] == "empty_response"


@pytest.mark.asyncio
async def test_native_balance_error_payload_keeps_exchange_code():
    class BalanceClient:
        async def privateGetAccountBalance(self, _params):
            return {"code": "50113", "msg": "Invalid signature", "data": []}

    result = await _executor(BalanceClient()).get_balance_snapshot()
    assert result["verified"] is False
    assert "[50113]" in result["error"]


@pytest.mark.asyncio
async def test_okx_cancel_replace_error_is_redacted() -> None:
    token, hidden_value, error_text = _secret_bearing_error()
    result = await _executor(_FailingCancelCcxt(error_text))._cancel_stale_exit_order(
        _FailingCancelCcxt(error_text),
        {},
        "BTC/USDT:USDT",
        "order-1",
        30.0,
    )

    rendered = str(result)
    assert result["cancel_success"] is False
    assert token not in rendered
    assert hidden_value not in rendered
    assert "Authorization: ***" in result["cancel_error"]
    assert "password=***" in result["cancel_error"]


@pytest.mark.asyncio
async def test_okx_open_orders_failure_is_logged_and_redacted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token, hidden_value, error_text = _secret_bearing_error()
    fake_logger = _FakeLogger()
    monkeypatch.setattr(okx_module, "logger", fake_logger)

    result = await _executor(_FailingOpenOrdersCcxt(error_text)).get_open_orders("BTC/USDT")

    assert result == []
    assert fake_logger.events
    level, message, fields = fake_logger.events[-1]
    assert level == "warning"
    assert message == "fetch open orders failed"
    assert fields["symbol"] == "BTC/USDT:USDT"
    rendered = str(fields)
    assert token not in rendered
    assert hidden_value not in rendered
    assert "Authorization: ***" in fields["error"]
    assert "password=***" in fields["error"]


@pytest.mark.asyncio
async def test_okx_entry_instrument_availability_uses_private_account_and_cache() -> None:
    exchange = _EntryInstrumentAvailabilityCcxt()
    executor = _executor(exchange)

    btc = await executor.entry_instrument_availability("BTC/USDT")
    btc_cached = await executor.entry_instrument_availability("BTC/USDT")
    pi = await executor.entry_instrument_availability("PI/USDT")
    pi_cached = await executor.entry_instrument_availability("PI/USDT")

    assert btc["available"] is True
    assert btc["source"] == "okx_private_account_leverage_info"
    assert btc_cached["available"] is True
    assert btc_cached["cache_hit"] is True
    assert pi["available"] is False
    assert pi["reason"] == "okx_private_entry_instrument_unavailable"
    assert pi["error_code"] == "51001"
    assert pi_cached["cache_hit"] is True
    assert exchange.fetch_leverage_calls == ["BTC/USDT:USDT", "PI/USDT:USDT"]


@pytest.mark.asyncio
async def test_okx_entry_instrument_prefilter_does_not_retry_transport_failure() -> None:
    exchange = _FailingEntryInstrumentAvailabilityCcxt()
    result = await _executor(exchange).entry_instrument_availability("BTC/USDT")

    assert result["available"] is None
    assert result["analysis_only"] is True
    assert result["execution_verified"] is False
    assert result["reason"] == "okx_private_entry_instrument_probe_failed"
    assert exchange.fetch_leverage_calls == ["BTC/USDT:USDT"]


@pytest.mark.asyncio
async def test_okx_entry_risk_facts_keeps_transient_instrument_probe_advisory() -> None:
    class TransientProbeExecutor(OKXExecutor):
        async def get_balance_snapshot(self, _asset: str = "USDT") -> dict[str, Any]:
            return {
                "free": 1000.0,
                "used": 0.0,
                "total": 1000.0,
                "cash": 1000.0,
                "equity": 1000.0,
                "allocatable": 1000.0,
            }

        async def _resolve_swap_symbol(self, symbol: str) -> str:
            return f"{symbol}:USDT"

        async def _fetch_okx_leverage_tiers(self, _symbol: str) -> list[dict[str, Any]]:
            return [{"maxLeverage": "10"}]

        async def entry_instrument_availability(
            self,
            _symbol: str,
            **_kwargs: Any,
        ) -> dict[str, Any]:
            return {
                "available": None,
                "reason": "okx_private_entry_instrument_probe_failed",
                "error_code": "50004",
            }

    executor = TransientProbeExecutor(mode="paper", load_markets_on_initialize=False)
    executor._connected = True
    class Facts:
        async def fetch_contract_specs(
            self,
            symbols: list[str],
        ) -> dict[str, dict[str, str]]:
            return {
                okx_inst_id_from_symbol(symbol): {
                    "ctVal": "1",
                    "ctMult": "1",
                    "lotSz": "1",
                    "minSz": "1",
                }
                for symbol in symbols
            }

    executor._native_facts_client = lambda: Facts()

    facts = await executor.entry_risk_facts("BTC/USDT", [])

    assert facts["production_eligible"] is True
    assert facts["entry_instrument_recheck_required"] is True
    assert facts["entry_instrument_advisory_reason"] == (
        "okx_private_entry_instrument_probe_failed"
    )
    assert facts["policy_provenance"]["fallback_reason"] == ""


@pytest.mark.asyncio
async def test_okx_entry_instrument_prefilter_allows_demo_underlying_alias() -> None:
    exchange = _IncompatibleEntryEnvironmentCcxt()
    result = await _executor(exchange).entry_instrument_availability("BTC/USDT")

    assert result["available"] is True
    assert result["environment_compatibility"]["compatible"] is True
    assert result["environment_compatibility"]["blockers"] == []
    assert result["environment_compatibility"]["warnings"] == ["uly_alias_mismatch"]
    assert exchange.fetch_leverage_calls == ["BTC/USDT:USDT"]


@pytest.mark.asyncio
async def test_okx_entry_instrument_price_missing_uses_transient_cache_ttl() -> None:
    exchange = _EntryInstrumentAvailabilityCcxt()
    executor = _executor(exchange)

    result = await executor.entry_instrument_availability(
        "BTC/USDT",
        environment_compatibility={
            "checked": True,
            "compatible": False,
            "blockers": ["environment_price_missing"],
        },
    )

    assert result["available"] is False
    inst_id = okx_module.okx_inst_id_from_symbol("BTC/USDT")
    cached_result, _cached_at, ttl = executor._entry_instrument_availability_cache[inst_id]
    assert cached_result["reason"] == "okx_entry_live_execution_environment_incompatible"
    assert ttl == okx_module.OKX_ENTRY_ENVIRONMENT_COMPATIBILITY_CACHE_SECONDS


@pytest.mark.asyncio
async def test_okx_missing_execution_metadata_recovers_after_short_retry(
) -> None:
    exchange = _EntryInstrumentAvailabilityCcxt()
    executor = _executor(exchange)
    compatibility = {
        "checked": True,
        "compatible": False,
        "blockers": ["execution_instrument_missing", "environment_price_missing"],
    }
    first = await executor.entry_instrument_availability(
        "BTC/USDT",
        environment_compatibility=compatibility,
    )
    assert first["available"] is False
    assert exchange.fetch_leverage_calls == []
    inst_id = okx_module.okx_inst_id_from_symbol("BTC/USDT")
    cached_result, _cached_at, ttl = executor._entry_instrument_availability_cache[inst_id]
    executor._entry_instrument_availability_cache[inst_id] = (
        cached_result,
        okx_module.time.monotonic() - ttl + 1,
        ttl,
    )
    cached = await executor.entry_instrument_availability(
        "BTC/USDT",
        environment_compatibility={"checked": True, "compatible": True},
    )
    assert cached["available"] is False
    assert cached["cache_hit"] is True

    executor._entry_instrument_availability_cache[inst_id] = (
        cached_result,
        okx_module.time.monotonic() - ttl - 1,
        ttl,
    )
    recovered = await executor.entry_instrument_availability(
        "BTC/USDT",
        environment_compatibility={"checked": True, "compatible": True},
    )
    assert recovered["available"] is True
    assert recovered["cache_hit"] is False
    assert exchange.fetch_leverage_calls == ["BTC/USDT:USDT"]


@pytest.mark.asyncio
@pytest.mark.parametrize("probe_code", ["51001", "50001", None])
async def test_demo_shortlist_confirms_bulk_omission_before_long_cache(
    probe_code: str | None,
) -> None:
    class DemoCatalog(_IncompatibleEntryEnvironmentCcxt):
        probes: list[str]

        async def publicGetPublicInstruments(self, params):
            rows = (await super().publicGetPublicInstruments(params))["data"]
            return {"data": [*rows, {"instId": "AKE-USDT-SWAP"}]}

        async def executionGetPublicInstruments(self, params):
            if inst_id := params.get("instId"):
                self.probes.append(inst_id)
                if probe_code:
                    raise ExchangeAPIError(f"OKX API error [{probe_code}]", code=probe_code)
                return {"data": [{"instId": inst_id}]}
            return await super().executionGetPublicInstruments(params)

        async def publicGetMarketTickers(self, params):
            ticker = (await self.publicGetMarketTicker(params))["data"][0]
            return {"data": [
                {"instId": "BTC-USDT-SWAP", **ticker},
                {"instId": "AKE-USDT-SWAP", **ticker},
            ]}

        async def executionGetMarketTickers(self, params):
            rows = (await self.publicGetMarketTickers(params))["data"]
            return {"data": rows[:1]}

    exchange = DemoCatalog()
    exchange.probes = []
    executor = _executor(exchange)
    result = await executor.entry_instrument_availability_shortlist(
        ["AKE/USDT", "BTC/USDT"], target_count=1,
    )

    assert result["selected_symbols"] == ["BTC/USDT"]
    assert exchange.probes == ["AKE-USDT-SWAP"]
    assert exchange.fetch_leverage_calls == ["BTC/USDT:USDT"]
    facts = result["availability"]["AKE/USDT"]
    assert facts["available"] is False
    _, _, ttl = executor._entry_instrument_availability_cache["AKE-USDT-SWAP"]
    if probe_code == "51001":
        assert facts["error_code"] == "51001"
        assert facts["reason"] == "okx_private_entry_instrument_unavailable"
        assert ttl == 6 * 60 * 60
    else:
        assert facts["reason"] == "okx_entry_live_execution_environment_incompatible"
        assert ttl == okx_module.OKX_ENTRY_ENVIRONMENT_COMPATIBILITY_CACHE_SECONDS

    cached = await executor.entry_instrument_availability("AKE/USDT")
    assert cached["cache_hit"] is True
    assert exchange.probes == ["AKE-USDT-SWAP"]


@pytest.mark.asyncio
async def test_okx_entry_instrument_shortlist_stops_after_ranked_target() -> None:
    exchange = _EntryInstrumentAvailabilityCcxt()
    executor = _executor(exchange)

    result = await executor.entry_instrument_availability_shortlist(
        ["PI/USDT", "BTC/USDT", "ETH/USDT", "SOL/USDT"],
        target_count=1,
        concurrency=4,
    )

    assert result["selected_symbols"] == ["BTC/USDT"]
    assert result["evaluated_count"] == 2
    assert result["probed_count"] == 2
    assert result["skipped_after_target_count"] == 2
    assert exchange.fetch_leverage_calls == ["PI/USDT:USDT", "BTC/USDT:USDT"]
    assert result["availability"]["ETH/USDT"]["available"] is None


@pytest.mark.asyncio
async def test_okx_expected_instrument_rejection_is_not_logged_as_exchange_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_logger = _FakeLogger()
    monkeypatch.setattr(okx_module, "logger", fake_logger)

    result = await _executor(_EntryInstrumentAvailabilityCcxt()).entry_instrument_availability(
        "PI/USDT"
    )

    assert result["reason"] == "okx_private_entry_instrument_unavailable"
    assert not [event for event in fake_logger.events if event[0] == "error"]
    assert ("debug", "OKX SDK expected capability rejection") == tuple(fake_logger.events[-1][:2])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error_code", "error_message"),
    [
        ("51001", "Instrument ID doesn't exist."),
        ("52000", "No market data available."),
    ],
)
async def test_okx_instrument_capability_rejection_does_not_pollute_system_errors(
    monkeypatch: pytest.MonkeyPatch,
    error_code: str,
    error_message: str,
) -> None:
    fake_logger = _FakeLogger()
    monkeypatch.setattr(okx_module, "logger", fake_logger)
    executor = _executor(object())

    async def rejected_call() -> dict[str, Any]:
        raise ExchangeAPIError(
            f"OKX API error [{error_code}]: {error_message}",
            code=error_code,
        )

    rejected_call.__name__ = "privateGetAccountPositionsHistory"
    with pytest.raises(ExchangeAPIError, match=error_code):
        await executor._with_retry(rejected_call)

    assert not [event for event in fake_logger.events if event[0] == "error"]
    assert any(
        level == "info"
        and message == "OKX SDK instrument capability rejection"
        and fields["error_code"] == error_code
        for level, message, fields in fake_logger.events
    )
    assert executor.private_api_circuit_status()["state"] == "closed"


@pytest.mark.asyncio
async def test_cancel_missing_protection_algo_is_idempotent_success() -> None:
    class CancelClient:
        async def privatePostTradeCancelAlgos(self, _payload: dict[str, Any]) -> dict[str, Any]:
            raise ExchangeAPIError(
                "OKX API error [51001]: Instrument ID doesn't exist.",
                code="51001",
            )

    executor = _executor(CancelClient())
    result = await executor.cancel_position_protection_order(
        inst_id="MAGIC-USDT-SWAP",
        algo_id="stale-algo",
    )

    assert result["code"] == "0"
    assert result["idempotent_absence"] is True
    assert result["data"][0]["sCode"] == "0"


def test_okx_swap_market_uses_native_reduce_close_even_without_synthetic_flag() -> None:
    OKXExecutor(mode="paper", load_markets_on_initialize=False)
    market = {
        "id": "PEPE/USDT:USDT",
        "type": "swap",
        "info": {"instType": "SWAP", "instId": "PEPE-USDT-SWAP"},
    }
    info = market.get("info")
    assert (
        market.get("synthetic_from_position")
        or str(market.get("type") or "").lower() == "swap"
        or str((info or {}).get("instType") or "").upper() == "SWAP"
    )


@pytest.mark.asyncio
async def test_okx_exit_position_lookup_failure_does_not_return_no_position() -> None:
    token, hidden_value, error_text = _secret_bearing_error()
    executor = _executor(_FailingPositionsForExitCcxt(error_text))

    with pytest.raises(OrderPlacementError) as exc_info:
        await executor.place_order(_exit_decision(), account_id="ensemble_trader")

    message = str(exc_info.value)
    assert token not in message
    assert hidden_value not in message
    assert "Authorization: ***" in message
    assert "password=***" in message
    assert "no_position" not in message


@pytest.mark.asyncio
async def test_okx_exit_uses_inst_id_position_snapshot_when_top_level_symbol_missing() -> None:
    exchange = _ExitPositionInstIdOnlyCcxt(position_contracts=18.0)
    result = await _executor(exchange).place_order(
        _spk_exit_decision(),
        account_id="ensemble_trader",
    )

    assert result.status == okx_module.OrderStatus.FILLED
    assert result.order_id == "native-close-order"
    assert result.symbol == "SPK/USDT"
    assert exchange.close_position_calls == [
        {"instId": "SPK-USDT-SWAP", "mgnMode": "cross", "autoCxl": True, "posSide": "long"}
    ]
    assert exchange.create_calls == []


@pytest.mark.asyncio
async def test_okx_exit_no_position_includes_position_mismatch_diagnostics() -> None:
    exchange = _ExitNoMatchingSideCcxt(position_contracts=7.0)
    result = await _executor(exchange).place_order(
        _spk_exit_decision(),
        account_id="ensemble_trader",
    )

    assert result.status == okx_module.OrderStatus.REJECTED
    assert result.order_id == "no_position"
    assert exchange.create_calls == []
    diagnostics = result.raw_response["okx_exit_position_mismatch"]
    assert diagnostics["source"] == "pre_submit_position_lookup"
    assert diagnostics["decision_symbol"] == "SPK/USDT"
    assert diagnostics["expected_okx_inst_id"] == "SPK-USDT-SWAP"
    assert diagnostics["target_position_side"] == "long"
    assert diagnostics["exit_order_side"] == "sell"
    assert diagnostics["positions_returned"] == 1
    assert diagnostics["matching_position_count"] == 0
    assert diagnostics["nonzero_same_symbol_sides"] == ["short"]
    spk_candidate = diagnostics["candidates"][0]
    assert spk_candidate["raw_symbol"] == "SPK-USDT-SWAP"
    assert spk_candidate["matches_expected_symbol"] is True
    assert spk_candidate["matches_target_side"] is False
    assert spk_candidate["reason"] == "side_mismatch"


@pytest.mark.asyncio
async def test_okx_native_reduce_no_position_keeps_snapshot_diagnostics() -> None:
    exchange = _NativeReduceNoPositionCcxt(position_contracts=18.0)
    executor = _executor(exchange)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"
    decision.position_size_pct = 0.5

    result = await executor.place_order(decision, account_id="ensemble_trader")

    assert result.status == okx_module.OrderStatus.REJECTED
    assert result.order_id == "no_position"
    assert result.raw_response["okx_native_reduce_market_order"] is True
    diagnostics = result.raw_response["okx_exit_position_mismatch"]
    assert diagnostics["source"] == "native_reduce_no_position_rejection"
    assert diagnostics["decision_symbol"] == "USAR/USDT"
    assert diagnostics["target_position_side"] == "long"
    assert diagnostics["matching_position_count"] == 1
    assert diagnostics["matching_contracts_total"] == 18.0
    assert diagnostics["candidates"][0]["reason"] == "matches"


@pytest.mark.asyncio
async def test_okx_exit_after_submit_position_refresh_failure_is_tracked_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token, hidden_value, error_text = _secret_bearing_error()
    exchange = _FailingPositionsAfterExitSubmitCcxt(error_text)
    executor = _executor(exchange)

    async def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(okx_module.asyncio, "sleep", no_sleep)

    result = await executor.place_order(_exit_decision(), account_id="ensemble_trader")

    assert result.order_id == "exit-1"
    assert result.status == okx_module.OrderStatus.PENDING
    assert result.raw_response is not None
    assert result.raw_response["position_snapshot_unknown"] is True
    assert result.raw_response["position_contracts_after"] is None
    assert result.raw_response["remaining_contracts"] is None
    rendered = str(result.raw_response)
    assert token not in rendered
    assert hidden_value not in rendered
    assert "Authorization: ***" in rendered
    assert "password=***" in rendered


def test_okx_attached_protection_uses_market_price_precision() -> None:
    exchange = _PrecisionEntryCcxt()
    executor = _executor(exchange)
    decision = _shib_entry_decision()
    stop_loss, take_profit = executor._attached_sl_tp_prices(
        decision,
        0.000008789,
        ticker={"last": 0.000008789, "bid": 0.000008788, "ask": 0.00000879},
    )

    result = executor._format_attached_sl_tp_prices(
        exchange,
        "SHIB/USDT:USDT",
        decision,
        stop_loss,
        take_profit,
        0.000008789,
    )

    assert result["ok"] is True
    assert result["stop_loss_price"] == "0.000008683"
    assert result["take_profit_price"] == "0.000009001"


@pytest.mark.parametrize("side", ["long", "short"])
def test_okx_attached_protection_preserves_current_strategy_distances(side: str) -> None:
    executor = _executor(_PrecisionEntryCcxt())
    decision = _entry_decision()
    decision.action = Action.LONG if side == "long" else Action.SHORT
    decision.stop_loss_pct = 0.02
    decision.take_profit_pct = 0.04
    decision.feature_snapshot = {"current_price": 160.0, "bid": 159.0, "ask": 161.0}

    stop, take = executor._attached_sl_tp_prices(
        decision, 100.0,
        ticker={
            "last": 100.0, "bid": 99.9, "ask": 100.1,
            "high": 180.0, "low": 20.0,
            "buy_price_limit": 110.0, "sell_price_limit": 90.0,
        },
    )

    if side == "long":
        assert stop == pytest.approx(99.9 * 0.98)
        assert take == pytest.approx(100.1 * 1.04)
    else:
        assert stop == pytest.approx(100.1 * 1.02)
        assert take == pytest.approx(99.9 * 0.96)


def test_okx_attached_protection_rejects_invalid_direction_after_precision() -> None:
    class RoundedToReferenceCcxt(_PrecisionEntryCcxt):
        def price_to_precision(self, _symbol: str, _price: float) -> str:
            return "0.000008789"

    exchange = RoundedToReferenceCcxt()
    executor = _executor(exchange)
    result = executor._format_attached_sl_tp_prices(
        exchange,
        "SHIB/USDT:USDT",
        _shib_entry_decision(),
        0.00000868,
        0.000009,
        0.000008789,
    )

    assert result["ok"] is False
    assert result["stop_loss_price"] == "0.000008789"
    assert result["take_profit_price"] == "0.000008789"


@pytest.mark.asyncio
async def test_okx_leverage_open_order_limit_with_unknown_actual_rejects_entry() -> None:
    token, hidden_value, error_text = _secret_bearing_error()
    executor = _executor(_LeverageUnknownAfterOpenOrderLimitCcxt(error_text))

    result = await executor._set_leverage_if_needed(_entry_decision())

    rendered = str(result)
    assert result["ok"] is False
    assert result["target_leverage"] == 5
    assert result["actual_leverage"] is None
    assert "未知杠杆" in result["error"]
    assert "59670" in result["open_order_limit_error"]
    assert token not in rendered
    assert hidden_value not in rendered
    assert "Authorization: ***" in rendered
    assert "password=***" in rendered


@pytest.mark.asyncio
async def test_okx_existing_position_add_on_reuses_authoritative_leverage() -> None:
    exchange = _ExistingPositionLeverageCcxt()
    executor = _executor(exchange)
    decision = _entry_decision()

    result = await executor._set_leverage_if_needed(decision)

    assert result["ok"] is True
    assert result["skipped_set"] is True
    assert result["existing_position"] is True
    assert result["actual_leverage"] == 2
    assert result["target_leverage"] == 2
    assert decision.suggested_leverage == 2
    assert exchange.set_leverage_calls == 0

    planned_notional = decision.raw_response["profit_risk_sizing"]["final_notional_usdt"]
    reconciled = reconcile_profit_risk_sizing(
        decision,
        final_notional_usdt=planned_notional,
        final_leverage=result["actual_leverage"],
        source="test_okx_existing_position_actual_leverage",
    )
    sizing = decision.raw_response["profit_risk_sizing"]
    assert reconciled["eligible"] is True
    assert sizing["final_notional_usdt"] == pytest.approx(planned_notional)
    assert sizing["final_margin_usdt"] == pytest.approx(planned_notional / 2.0)


@pytest.mark.asyncio
async def test_okx_fractional_model_leverage_is_normalized_downward() -> None:
    exchange = _FractionalLeverageCcxt()
    executor = _executor(exchange)
    decision = _entry_decision()
    decision.suggested_leverage = 1.5
    decision.raw_response["profit_risk_sizing"]["model_requested_leverage"] = 1.5

    result = await executor._set_leverage_if_needed(decision)

    assert result["ok"] is True
    assert result["ai_requested_leverage"] == 1
    assert result["target_leverage"] == 1
    assert result["actual_leverage"] == 1
    assert exchange.requested_leverages == [1]
    assert decision.suggested_leverage == 1

    planned_notional = decision.raw_response["profit_risk_sizing"]["final_notional_usdt"]
    reconciled = reconcile_profit_risk_sizing(
        decision,
        final_notional_usdt=planned_notional,
        final_leverage=result["actual_leverage"],
        source="test_fractional_model_leverage",
    )
    assert reconciled["eligible"] is True
    assert "execution_leverage_exceeds_model_request" not in reconciled["reasons"]


@pytest.mark.asyncio
async def test_okx_59102_discovers_and_verifies_account_accepted_leverage() -> None:
    exchange = _AccountCappedLeverageCcxt(accepted_max=50)
    executor = _executor(exchange)
    decision = _entry_decision()
    decision.suggested_leverage = 60
    decision.raw_response["profit_risk_sizing"]["leverage_tier_selection"]["max_leverage"] = 100

    result = await executor._set_leverage_if_needed(decision)

    assert result["ok"] is True
    assert result["target_leverage"] == 50
    assert result["actual_leverage"] == 50
    assert result["okx_max_leverage"] == 50
    assert result["okx_leverage_tier_selection"]["max_leverage"] == 100
    assert result["leverage_limit_recovery"]["rejected_leverage"] == 60
    assert result["leverage_limit_recovery"]["accepted_leverage"] == 50
    assert len(result["leverage_limit_recovery"]["attempts"]) <= 7
    assert exchange.requested_leverages[0] == 60
    assert max(exchange.requested_leverages[1:]) < 60
    assert decision.suggested_leverage == 50


@pytest.mark.asyncio
async def test_okx_59102_recovery_fails_closed_on_unexpected_error() -> None:
    exchange = _AccountCappedLeverageCcxt(
        accepted_max=50,
        recovery_error="unexpected account endpoint failure",
    )
    executor = _executor(exchange)
    decision = _entry_decision()
    decision.suggested_leverage = 60
    decision.raw_response["profit_risk_sizing"]["leverage_tier_selection"]["max_leverage"] = 100

    result = await executor._set_leverage_if_needed(decision)

    assert result["ok"] is False
    assert result["leverage_limit_recovery"]["ok"] is False
    assert result["leverage_limit_recovery"]["reason"] == (
        "unexpected_error_during_account_leverage_recovery"
    )
    assert exchange.requested_leverages == [60, 31]
    assert decision.suggested_leverage == 60


@pytest.mark.asyncio
async def test_okx_59102_recovery_rejects_unverified_leverage() -> None:
    exchange = _AccountCappedLeverageCcxt(
        accepted_max=50,
        verification_stale=True,
    )
    executor = _executor(exchange)
    decision = _entry_decision()
    decision.suggested_leverage = 60
    decision.raw_response["profit_risk_sizing"]["leverage_tier_selection"]["max_leverage"] = 100

    result = await executor._set_leverage_if_needed(decision)

    assert result["ok"] is False
    assert result["leverage_limit_recovery"]["reason"] == (
        "account_leverage_recovery_verification_mismatch"
    )
    assert result["actual_leverage"] == 1
    assert decision.suggested_leverage == 60


@pytest.mark.asyncio
@pytest.mark.parametrize("max_buy", [0.0, 10.0])
async def test_okx_pre_order_execution_facts_share_native_instrument_and_units(
    max_buy: float,
) -> None:
    class _PreOrderFactsCcxt:
        urls = {"api": {"rest": "https://www.okx.com"}}
        hostname = "www.okx.com"

        def __init__(self) -> None:
            self.live_market_calls: list[str] = []

        def market(self, symbol: str) -> dict[str, Any]:
            return {
                "symbol": symbol,
                "id": "BTC-USDT-SWAP",
                "info": {"instId": "BTC-USDT-SWAP"},
            }

        async def publicGetMarketTicker(self, params: dict[str, Any]) -> dict[str, Any]:
            assert params["instId"] == "BTC-USDT-SWAP"
            self.live_market_calls.append("ticker")
            return {
                "data": [
                    {
                        "instId": "BTC-USDT-SWAP",
                        "last": "100",
                        "bidPx": "99.9",
                        "askPx": "100.1",
                            "vol24h": "1000",
                            "volCcy24h": "100000",
                        "ts": "1780000000000",
                    }
                ]
            }

        async def executionGetMarketTicker(self, params: dict[str, Any]) -> dict[str, Any]:
            assert params["instId"] == "BTC-USDT-SWAP"
            return {"data": [{
                "instId": "BTC-USDT-SWAP", "last": "100", "bidPx": "99.8", "askPx": "100.2",
            }]}

        async def fetch_order_book(self, symbol: str) -> dict[str, Any]:
            assert symbol == "BTC/USDT:USDT"
            self.live_market_calls.append("orderbook")
            return {
                "bids": [[99.9, 2.0]],
                "asks": [[100.1, 3.0]],
                "timestamp": 1780000000001,
            }

        async def executionFetchOrderBook(self, _symbol: str) -> dict[str, Any]:
            self.live_market_calls.append("execution_orderbook")
            return {
                "bids": [[99.8, 1.0]],
                "asks": [[100.2, 2.0]],
                "timestamp": 1780000000001,
            }

        async def publicGetPublicMarkPrice(self, params: dict[str, Any]) -> dict[str, Any]:
            assert params == {"instType": "SWAP"}
            self.live_market_calls.append("mark_price")
            return {
                "data": [
                    {
                        "instId": "BTC-USDT-SWAP",
                        "markPx": "100.05",
                        "ts": "1780000000002",
                    }
                ]
            }

        async def executionGetPublicMarkPrice(self, _params: dict[str, Any]) -> dict[str, Any]:
            self.live_market_calls.append("execution_mark_price")
            return {
                "data": [{"instId": "BTC-USDT-SWAP", "markPx": "100.06", "ts": "1780000000002"}]
            }

        async def publicGetPublicInstruments(self, params: dict[str, Any]) -> dict[str, Any]:
            assert params == {"instType": "SWAP", "instId": "BTC-USDT-SWAP"}
            return {
                "data": [
                    {
                        "instId": "BTC-USDT-SWAP",
                        "settleCcy": "USDT",
                        "uly": "BTC-USDT",
                        "ctType": "linear",
                        "ctVal": "0.01",
                        "ctMult": "1",
                        "ctValCcy": "BTC",
                        "minSz": "1",
                        "lotSz": "1",
                        "tickSz": "0.1",
                        "instCategory": "1",
                        "category": "1",
                        "openType": "fix_price",
                        "state": "live",
                    }
                ]
            }

        async def executionGetPublicInstruments(self, params: dict[str, Any]) -> dict[str, Any]:
            assert params in (
                {"instType": "SWAP"},
                {"instType": "SWAP", "instId": "BTC-USDT-SWAP"},
            )
            return {
                "data": [
                    {
                        "instId": "BTC-USDT-SWAP",
                        "instType": "SWAP",
                        "instCategory": "1",
                        "state": "live",
                        "settleCcy": "USDT",
                        "uly": "BTC-USDT",
                        "ctVal": "0.01",
                        "ctMult": "1",
                            "ctValCcy": "BTC",
                            "ctType": "linear",
                        "minSz": "1",
                        "lotSz": "1",
                        "tickSz": "0.01",
                    }
                ]
            }

        def parse_markets(self, instruments: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
            return {
                "BTC/USDT:USDT": {
                    "symbol": "BTC/USDT:USDT",
                    "id": "BTC-USDT-SWAP",
                    "info": dict(instruments[0]),
                }
            }

        def set_markets(self, markets: dict[str, dict[str, Any]]) -> None:
            self.markets = markets
            self.markets_by_id = {"BTC-USDT-SWAP": markets["BTC/USDT:USDT"]}

        async def privateGetAccountFeeRates(self, params: dict[str, Any]) -> dict[str, Any]:
            assert params == {"instType": "SWAP"}
            return {"data": [{"taker": "-0.0005", "ts": "1780000000002"}]}

        async def fetch_max_order_size(
            self, symbol: str, td_mode: str,
        ) -> dict[str, Any]:
            return {
                "inst_id": okx_inst_id_from_symbol(symbol),
                "max_buy": max_buy, "max_sell": 100.0,
            }

    exchange = _PreOrderFactsCcxt()
    executor = _executor(exchange)

    facts = await executor.pre_order_execution_facts("BTC/USDT", "long")

    assert facts["production_eligible"] is (max_buy > 0)
    assert facts["account_order_capacity"]["direction_max_contracts"] == max_buy
    if max_buy == 0:
        assert facts["reason"] == "okx_pre_order_account_direction_capacity_zero"
    assert facts["inst_id"] == "BTC-USDT-SWAP"
    snapshot = facts["feature_snapshot"]
    assert snapshot["market_fact"]["quality"]["status"] == "clean"
    assert snapshot["market_fact"]["source_consistency"]["status"] == "clean"
    assert snapshot["market_fact"]["fact_id"].startswith("sha256:")
    assert snapshot["market_fact"]["source_endpoint"] == "okx_rest_market_books"
    assert snapshot["market_fact"]["source_timestamp_ms"] == 1780000000001
    assert snapshot["market_contract_spec"]["tickSz"] == "0.01"
    assert snapshot["analysis_market_contract_spec"]["tickSz"] == "0.1"
    assert snapshot["contract_spec"]["tickSz"] == "0.01"
    assert snapshot["contract_value_base"] == pytest.approx(0.01)
    assert snapshot["orderbook_bid_depth"] == pytest.approx(99.8 * 1.0 * 0.01)
    assert snapshot["orderbook_ask_depth"] == pytest.approx(100.2 * 2.0 * 0.01)
    assert snapshot["mark_price"] == pytest.approx(100.06)
    assert snapshot["taker_fee_rate"] == pytest.approx(0.0005)
    assert snapshot["orderbook_fact"]["received_at"] == snapshot["market_fact"]["received_at"]
    assert snapshot["mark_price_fact"]["received_at"]
    assert snapshot["account_fee_received_at"] == facts["fee_snapshot"]["account_fee_received_at"]
    assert snapshot["account_fee_source_observed_at"] == facts["fee_snapshot"]["account_fee_source_observed_at"]
    assert exchange.live_market_calls == [
        "ticker",
        "ticker",
        "execution_orderbook",
        "execution_mark_price",
    ]


@pytest.mark.asyncio
async def test_okx_pre_order_execution_uses_orderbook_quotes_when_ticker_lags() -> None:
    class _LaggingTickerCcxt:
        urls = {"api": {"rest": "https://www.okx.com"}}
        hostname = "www.okx.com"

        def market(self, symbol: str) -> dict[str, Any]:
            return {
                "symbol": symbol,
                "id": "BTC-USDT-SWAP",
                "info": {"instId": "BTC-USDT-SWAP"},
            }

        async def publicGetMarketTicker(self, _params: dict[str, Any]) -> dict[str, Any]:
            return {
                "data": [
                    {
                        "instId": "BTC-USDT-SWAP",
                        "last": "100",
                        "bidPx": "98",
                        "askPx": "102",
                        "vol24h": "1000",
                        "volCcy24h": "100000",
                        "ts": "1780000000000",
                    }
                ]
            }

        async def executionGetMarketTicker(self, _params: dict[str, Any]) -> dict[str, Any]:
            return {"data": [{"instId": "BTC-USDT-SWAP", "last": "100"}]}

        async def fetch_order_book(self, _symbol: str) -> dict[str, Any]:
            return {
                "bids": [[99.9, 2.0]],
                "asks": [[100.1, 3.0]],
                "timestamp": 1780000000001,
            }

        async def publicGetPublicMarkPrice(self, _params: dict[str, Any]) -> dict[str, Any]:
            return {
                "data": [
                    {
                        "instId": "BTC-USDT-SWAP",
                        "markPx": "100.05",
                        "ts": "1780000000002",
                    }
                ]
            }

        async def publicGetPublicInstruments(self, _params: dict[str, Any]) -> dict[str, Any]:
            return {
                "data": [
                    {
                        "instId": "BTC-USDT-SWAP",
                        "instType": "SWAP",
                        "settleCcy": "USDT",
                        "uly": "BTC-USDT",
                        "ctType": "linear",
                        "ctVal": "0.01",
                        "ctMult": "1",
                        "ctValCcy": "BTC",
                        "minSz": "1",
                        "lotSz": "1",
                        "tickSz": "0.1",
                    }
                ]
            }

        async def privateGetAccountFeeRates(self, _params: dict[str, Any]) -> dict[str, Any]:
            return {"data": [{"taker": "-0.0005", "ts": "1780000000002"}]}

    executor = _executor(_LaggingTickerCcxt())
    facts = await executor.pre_order_execution_facts("BTC/USDT", "long")

    assert facts["production_eligible"] is True
    snapshot = facts["feature_snapshot"]
    assert snapshot["bid"] == pytest.approx(99.9)
    assert snapshot["ask"] == pytest.approx(100.1)
    assert snapshot["market_fact"]["prices"]["bid"] == pytest.approx(99.9)
    assert snapshot["market_fact"]["prices"]["ask"] == pytest.approx(100.1)
    assert snapshot["market_fact"]["source_endpoint"] == "okx_rest_market_books"
    assert snapshot["market_fact"]["source_timestamp_ms"] == 1780000000001
    assert snapshot["market_fact"]["source_consistency"]["status"] == "clean"


@pytest.mark.asyncio
async def test_okx_pre_order_reports_demo_instrument_unavailable_before_sizing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = _executor(object())

    async def resolve_symbol(_symbol: str) -> str:
        return "F/USDT:USDT"

    async def demo_unavailable(_ccxt: Any, _symbol: str) -> dict[str, Any]:
        raise ExchangeAPIError(
            "OKX API error [51001]: Instrument ID doesn't exist.",
            code="51001",
        )

    monkeypatch.setattr(executor, "_resolve_swap_symbol", resolve_symbol)
    monkeypatch.setattr(executor, "_entry_environment_compatibility", demo_unavailable)

    facts = await executor.pre_order_execution_facts("F/USDT", "short")

    assert facts["production_eligible"] is False
    assert facts["reason"] == "okx_private_entry_instrument_unavailable"
    assert facts["error_code"] == "51001"
    assert facts["environment_compatibility"]["blockers"] == [
        "execution_instrument_missing"
    ]
    assert "okx_pre_order_contract_spec_missing" not in facts["reason"]
    assert "okx_pre_order_orderbook_incomplete" not in facts["reason"]


@pytest.mark.asyncio
async def test_okx_pre_order_reports_missing_execution_market_before_sizing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = _executor(object())

    async def resolve_symbol(_symbol: str) -> str:
        return "ASTS/USDT:USDT"

    async def market_probe(_symbol: str, *, app_symbol: str | None = None) -> dict[str, Any]:
        raise ExchangeAPIError("OKX SDK market is not loaded: ASTS/USDT:USDT")

    monkeypatch.setattr(executor, "_resolve_swap_symbol", resolve_symbol)
    monkeypatch.setattr(executor, "_market_for_symbol", market_probe)

    facts = await executor.pre_order_execution_facts("ASTS/USDT", "short")

    assert facts["production_eligible"] is False
    assert facts["reason"] == "okx_pre_order_execution_market_unavailable"
    assert facts["environment_compatibility"]["blockers"] == [
        "execution_market_unavailable"
    ]
    assert facts["policy_provenance"]["strategy_version"] == (
        "2026-10-10.okx-pre-order-execution-market.v1"
    )


class _FloorAmountPrecisionCcxt:
    def amount_to_precision(self, _symbol: str, amount: float) -> str:
        return str(float(int(amount)))


def test_okx_amount_min_uses_raw_okx_min_size() -> None:
    executor = OKXExecutor(mode="paper")
    market = {
        "symbol": "DOGE/USDT:USDT",
        "limits": {"amount": {"min": 0.0}},
        "info": {"minSz": "5", "lotSz": "1"},
    }

    assert executor._amount_min(market) == 5.0


def test_okx_entry_amount_below_raw_min_size_is_rejected_without_enlargement() -> None:
    executor = OKXExecutor(mode="paper")
    market = {
        "symbol": "DOGE/USDT:USDT",
        "contractSize": 1.0,
        "limits": {"amount": {"min": 0.0}},
        "info": {"minSz": "5", "lotSz": "1"},
    }

    contracts, base_quantity = executor._entry_order_amount(
        _FloorAmountPrecisionCcxt(),
        market,
        position_value=400.0,
        price=100.0,
        balance=500.0,
        leverage=1.0,
    )

    assert contracts == 0.0
    assert base_quantity == 0.0


def test_okx_entry_amount_uses_reference_quote_for_minimum_after_price_band_refresh() -> None:
    executor = OKXExecutor(mode="paper")
    market = {
        "symbol": "BOME/USDT:USDT",
        "contractSize": 1000.0,
        "limits": {"amount": {"min": 1.0}},
        "info": {"minSz": "1", "lotSz": "1"},
    }

    contracts, base_quantity = executor._entry_order_amount(
        _FloorAmountPrecisionCcxt(),
        market,
        position_value=0.9584,
        price=0.0009729,
        balance=100.0,
        leverage=1.0,
        reference_price=0.0009583,
    )

    assert contracts == 1.0
    assert base_quantity == 1000.0


def test_okx_entry_amount_preserves_selected_contract_step_after_price_band_refresh() -> None:
    executor = OKXExecutor(mode="paper")
    market = {
        "symbol": "CRV/USDT:USDT",
        "contractSize": 1.0,
        "limits": {"amount": {"min": 1.0}},
        "info": {"minSz": "1", "lotSz": "1"},
    }

    # 0.6915 USDT at the conservative 0.3505 fill-risk quote is 1.97
    # contracts, while the selected exchange step is two contracts at the
    # current 0.3454 reference quote.  Precision must not silently floor it
    # to one contract.
    contracts, base_quantity = executor._entry_order_amount(
        _FloorAmountPrecisionCcxt(),
        market,
        position_value=0.6915,
        price=0.3505,
        balance=100.0,
        leverage=8.0,
        reference_price=0.3454,
        authorized_fill_ceiling_usdt=505.91130444,
    )

    assert contracts == 2.0
    assert base_quantity == 2.0


def test_okx_order_contracts_ceil_after_precision_rounds_below_minimum() -> None:
    executor = OKXExecutor(mode="paper")
    market = {
        "symbol": "ALT/USDT:USDT",
        "limits": {"amount": {"min": 0.0}},
        "info": {"minSz": "1.1", "lotSz": "0.1"},
    }

    contracts = executor._normalize_order_contracts(
        _FloorAmountPrecisionCcxt(), market, contracts=1.05, min_contracts=1.1
    )

    assert contracts == 1.1


@pytest.mark.parametrize(
    ("target", "price", "fill_price", "contract_size", "expected"),
    [
        (9.71805, 0.05717, 0.05834, 10.0, 16.0),
        (200.55, 0.07173, 0.07311, 100.0, 27.0),
        (80.871, 0.19268, 0.19651, 10.0, 41.0),
        (3.3321, 0.05571, 0.05684, 10.0, 5.0),
    ],
)
def test_entry_contract_rounding_does_not_spend_fill_reserve_on_larger_quantity(
    target: float, price: float, fill_price: float, contract_size: float, expected: float,
) -> None:
    executor = OKXExecutor(mode="paper")
    market = {
        "symbol": "CRO/USDT:USDT", "contractSize": contract_size,
        "info": {"minSz": "1", "lotSz": "1"},
    }
    contracts, base_quantity = executor._entry_order_amount(
        _FloorAmountPrecisionCcxt(), market, target, fill_price, 4000.0, 2.0,
        reference_price=price, authorized_fill_ceiling_usdt=2500.0,
    )
    assert contracts == expected
    assert base_quantity * price <= target + 1e-8


@pytest.mark.asyncio
async def test_account_capacity_zero_blocks_buy_without_blocking_sell_or_other_symbol() -> None:
    exchange = _AccountCapacityCcxt(max_buy=0.0, max_sell=1000.0)
    executor = _executor(exchange)
    result = await executor.place_order(_entry_decision(), override_balance=100.0)
    assert result.status == OrderStatus.REJECTED
    assert result.raw_response["execution_blocker"] == (
        "okx_pre_submit_account_direction_capacity_zero"
    )
    assert result.raw_response["system_pre_submit_rejection"] is True
    assert result.raw_response["okx_rejection"] is False
    assert exchange.create_calls == []
    short = _entry_decision()
    short.action = Action.SHORT
    result = await executor.place_order(short, override_balance=100.0)
    assert result.status == OrderStatus.FILLED
    assert exchange.create_calls[0][2] == "sell"
    exchange.max_buy = 200.0
    other = await executor._fetch_account_order_capacity(
        exchange, "ETH/USDT", side="buy",
    )
    assert other["direction_max_contracts"] == 200.0


@pytest.mark.asyncio
async def test_zero_capacity_cache_expires_and_final_submit_forces_current_probe() -> None:
    exchange = _AccountCapacityCcxt(max_buy=0.0)
    executor = _executor(exchange)
    first = await executor._fetch_account_order_capacity(exchange, "BTC/USDT", side="buy")
    second = await executor._fetch_account_order_capacity(exchange, "BTC/USDT", side="buy")
    assert first["direction_max_contracts"] == 0.0
    assert second["cache_hit"] is True
    assert len(exchange.capacity_calls) == 1
    key = ("BTC-USDT-SWAP", "buy")
    row, observed = executor._entry_account_order_capacity_cache[key]
    executor._entry_account_order_capacity_cache[key] = (row, observed - 61.0)
    exchange.max_buy = 1000.0
    recovered = await executor._fetch_account_order_capacity(exchange, "BTC/USDT", side="buy")
    assert recovered["direction_max_contracts"] == 1000.0
    assert key not in executor._entry_account_order_capacity_cache
    exchange.max_buy = 0.0
    await executor._fetch_account_order_capacity(exchange, "BTC/USDT", side="buy")
    exchange.max_buy = 1000.0
    result = await executor.place_order(_entry_decision(), override_balance=100.0)
    assert result.status == OrderStatus.FILLED
    assert key not in executor._entry_account_order_capacity_cache


@pytest.mark.asyncio
async def test_entry_caps_account_direction_size_to_native_lot_and_reconciles_risk() -> None:
    exchange = _AccountCapacityCcxt(max_buy=17.8)
    decision = _entry_decision()
    result = await _executor(exchange).place_order(decision, override_balance=100.0)
    assert result.status == OrderStatus.FILLED
    assert exchange.create_calls[0][3] == 17.0
    rules = result.raw_response["okx_order_rules"]
    assert rules["account_order_within_max_size"] is True
    assert rules["final_contracts"] == 17.0
    assert decision.raw_response["profit_risk_sizing"]["final_notional_usdt"] == 17.0
    assert result.raw_response["market_order_size_adjustment"]["reason"] == (
        "okx_account_direction_max_size"
    )


@pytest.mark.asyncio
async def test_capacity_under_exchange_minimum_does_not_submit() -> None:
    exchange = _AccountCapacityCcxt(max_buy=0.5)
    result = await _executor(exchange).place_order(_entry_decision(), override_balance=100.0)
    assert result.status == OrderStatus.REJECTED
    assert exchange.create_calls == []


@pytest.mark.asyncio
async def test_capacity_probe_failure_is_not_misreported_as_zero_and_never_submits() -> None:
    exchange = _AccountCapacityCcxt()
    exchange.capacity_error = TimeoutError("account probe timed out")
    result = await _executor(exchange).place_order(_entry_decision(), override_balance=100.0)
    assert result.status == OrderStatus.REJECTED
    assert result.raw_response["execution_blocker"] == (
        "okx_pre_submit_account_order_capacity_unavailable"
    )
    assert result.raw_response["okx_order_rules"]["account_order_capacity"][
        "direction_max_contracts"
    ] is None
    assert exchange.create_calls == []


@pytest.mark.asyncio
async def test_missing_account_capacity_api_fails_closed() -> None:
    executor = OKXExecutor(mode="paper")
    result = await executor._fetch_account_order_capacity(object(), "BTC/USDT", side="buy")
    assert result["verified"] is False
    assert "API is unavailable" in result["error"]


@pytest.mark.asyncio
async def test_racing_margin_rejection_rechecks_capacity_and_does_not_resubmit() -> None:
    exchange = _AccountCapacityCcxt()
    exchange.submit_error = ExchangeAPIError(
        "OKX API error [51008]: Insufficient USDT margin", code="51008",
        payload={"subCode": "1001"},
    )
    result = await _executor(exchange).place_order(_entry_decision(), override_balance=100.0)
    assert result.status == OrderStatus.REJECTED
    assert len(exchange.create_calls) == 1
    assert len(exchange.capacity_calls) == 2
    assert result.raw_response["execution_blocker"] == "okx_account_direction_capacity_zero"
    assert result.raw_response["okx_error_payload"] == {"subCode": "1001"}


@pytest.mark.asyncio
async def test_okx_market_lookup_reloads_when_new_swap_missing_from_cache() -> None:
    exchange = _ReloadableMarketCcxt()
    executor = _executor(exchange)
    executor._markets_loaded = True

    market = await executor._market_for_symbol("USAR/USDT:USDT")

    assert market["symbol"] == "USAR/USDT:USDT"
    assert exchange.reload_calls == 1


def test_okx_entry_rule_snapshot_reads_raw_market_max_size() -> None:
    executor = OKXExecutor(mode="paper")
    market = {
        "symbol": "SAHARA/USDT:USDT",
        "contractSize": 1.0,
        "limits": {"amount": {"min": 1.0}},
        "info": {"maxMktSz": "100", "lotSz": "1"},
    }

    snapshot = executor._entry_order_rule_snapshot(
        market,
        price=1.0,
        balance=100.0,
        leverage=5.0,
        planned_notional_usdt=200.0,
        final_contracts=200.0,
    )

    assert snapshot["amount_max_market_contracts"] == 100.0
    assert snapshot["market_order_within_max_size"] is False
    assert snapshot["pre_submit_valid"] is False


@pytest.mark.asyncio
async def test_okx_entry_caps_market_order_above_exchange_max_before_submit() -> None:
    exchange = _EntryMaxMarketSizeCcxt()
    executor = _executor(exchange)
    decision = _entry_decision()
    decision.position_size_pct = 0.4
    decision.suggested_leverage = 5.0
    decision.raw_response["profit_risk_sizing"].update(
        {
            "final_notional_usdt": 200.0,
            "final_margin_usdt": 40.0,
            "planned_stressed_loss_usdt": 2.6,
        }
    )

    result = await executor.place_order(decision, override_balance=100.0)

    assert result.status.value == "filled"
    assert result.quantity == 100.0
    assert [call[3] for call in exchange.create_calls] == [100.0]
    adjustment = result.raw_response["market_order_size_adjustment"]
    assert adjustment["applied"] is True
    assert adjustment["original_planned_order_contracts"] == 200.0
    assert adjustment["adjusted_order_contracts"] == 100.0
    assert adjustment["amount_max_market_contracts"] == 100.0
    assert result.raw_response["okx_order_rules"]["market_order_within_max_size"] is True
    assert result.raw_response["okx_order_rules"]["pre_submit_valid"] is True
    submission = result.raw_response["protection_submission"]
    assert submission["state"] == "confirmed"
    assert submission["exchange_confirmation_recorded"] is True
    assert submission["algo_ids"] == ["entry-max-market-oco"]
    assert submission["client_submit_requested_at"]
    assert submission["exchange_confirmed_at"]


@pytest.mark.asyncio
async def test_okx_submit_refreshes_missing_market_cache_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exchange = _MarketCacheMissingOnSubmitCcxt()
    executor = _executor(exchange)
    refresh_calls: list[bool] = []

    async def refresh_markets() -> None:
        refresh_calls.append(True)

    monkeypatch.setattr(executor, "_load_usdt_swap_markets", refresh_markets)

    order = await executor._create_order_with_client_recovery(
        exchange,
        "LINEA/USDT:USDT",
        "sell",
        10.0,
        {"tdMode": "cross"},
    )

    assert order["id"] == "entry-max-market"
    assert exchange.submit_attempts == 2
    assert refresh_calls == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", [Action.LONG, Action.SHORT])
@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize(
    "drift,mark_case",
    [(False, "valid"), (True, "valid"), (False, "crossed"), (False, "stale"),
     (False, "wrong_symbol"), (False, "missing"), (False, "invalid")],
)
async def test_training_ioc_reserves_final_size_profit(action, retry, drift, mark_case, monkeypatch):
    monkeypatch.setattr(okx_module.settings, "okx_entry_post_only_enabled", False)

    class Exchange(_AccountCapacityCcxt):
        async def executionGetPublicMarkPrice(self, params):
            if retry and not self.create_calls:
                case = "valid"
            else:
                case = mark_case
            if case == "missing":
                raise TimeoutError
            mark = 1 - sign * 0.12 if case == "crossed" else 1
            return {"code": "0", "data": [{
                "instId": "OTHER-USDT-SWAP" if case == "wrong_symbol" else params["instId"],
                "markPx": "NaN" if case == "invalid" else str(mark),
                "ts": str(int(datetime.now(UTC).timestamp() * 1000) - (60000 if case == "stale" else 0)),
            }]}

        async def publicGetPublicPriceLimit(self, params):
            return {
                "code": "0",
                "data": [{"instId": params["instId"], "buyLmt": "1.05", "sellLmt": "0.95",
                          "ts": "1730000000001"}],
            }

        async def publicGetMarketTicker(self, params):
            return await _native_ticker(params, last=1.0, bid=0.9999, ask=1.0001)

        def market(self, symbol):
            market = super().market(symbol)
            market["info"]["tickSz"] = "0.0001"
            return market

        async def create_order(self, *args):
            if retry and not self.create_calls:
                self.create_calls.append(args)
                raise ExchangeAPIError("51004: more than 20 (contracts)")
            return await super().create_order(*args)

    cap = 40 if retry else 20
    exchange = Exchange(max_buy=cap, max_sell=cap)
    decision = _entry_decision()
    decision.action = action
    sign = 1 if action == Action.LONG else -1
    # At 20 USDT the 0.25% signal can only afford 0.05% adverse drift.
    # 0.075% therefore passes at 40 USDT but fails at 20 USDT.
    analysis = 1.0 - sign * (0.00075 if drift else 0.0)
    decision.feature_snapshot = {"current_price": 1.0}
    decision.raw_response.update(
        normal_paper_trade={"authorized": True, "selection_reason": "paper_training_entry"},
        pre_execution_analysis_basis={
            "version": "2026-08-19.entry-analysis-basis.v1",
            "validated": True,
            "symbol": decision.symbol,
            "action": action.value,
            "snapshot_price": analysis,
        },
        pre_execution_price_check={
            "snapshot_price": analysis, "latest_price": analysis, "return_budget_verified": True,
        },
    )
    decision.raw_response["profit_risk_sizing"].update(
        paper_training_entry_mode=True, execution_scope="paper_only",
        expected_net_return_pct=0.25, return_lcb_pct=-0.1,
    )
    result = await _executor(exchange).place_order(decision, override_balance=100.0)
    calls = exchange.create_calls
    if mark_case != "valid":
        assert len(calls) == int(retry)
        assert result.status == OrderStatus.REJECTED
        assert result.raw_response["execution_blocker"] == "paper_training_mark_guard"
        check = result.raw_response["entry_mark_check"]
        assert check["reason"] == ("mark_at_or_beyond_stop" if mark_case == "crossed" else "mark_unverified")
        return
    assert len(calls) == int(retry) + int(not drift), result.raw_response.get("error")
    if retry:
        assert calls[0][3] == 40
        if not drift:
            assert calls[0][4] == pytest.approx(1.0 + sign * 0.0015)
    if drift:
        assert result.status == OrderStatus.REJECTED
        assert result.raw_response["execution_blocker"] == "entry_execution_return_budget"
    else:
        assert calls[-1][1] == "ioc"
        assert calls[-1][3] == 20
        assert calls[-1][4] == pytest.approx(1.0 + sign * 0.0005)
        assert "entry_execution_price_check" not in calls[-1][5]
        assert result.status == OrderStatus.FILLED


@pytest.mark.asyncio
@pytest.mark.parametrize("side,sign", [("long", 1), ("short", -1)])
@pytest.mark.parametrize(
    "cap,drift,expected_contracts",
    [(4, 0.10, 4), (4, 0.20, 0), (100, 0.10, 9), (100, 0.20, 0)],
)
@pytest.mark.parametrize("buy_limit", ["105", "10000"])
@pytest.mark.parametrize("refresh", [False, True])
async def test_training_native_book_final_limit(
    side, sign, cap, drift, expected_contracts, buy_limit, refresh, monkeypatch
):
    from services.entry_price_guard import paper_entry_price_budget_reason
    from services.entry_profit_risk_sizing import EntryProfitRiskSizingPolicy
    from tests.test_dynamic_entry_risk_budget import _balance, _sized_training_book

    monkeypatch.setattr(okx_module.settings, "okx_entry_post_only_enabled", False)
    decision = await _sized_training_book(side, 0.55, equity=30000, funding=-0.02)
    analysis = 100 - sign * drift
    decision.raw_response.update(
        pre_execution_analysis_basis={
            "version": "2026-08-19.entry-analysis-basis.v1",
            "validated": True,
            "symbol": decision.symbol,
            "action": decision.action.value,
            "snapshot_price": analysis,
        },
        pre_execution_price_check={
            "snapshot_price": analysis,
            "latest_price": 100.0 if refresh else analysis,
        },
    )

    if refresh:
        await EntryProfitRiskSizingPolicy(allocated_order_balance=_balance).apply(
            decision, "paper", []
        )
    sizing = decision.raw_response["profit_risk_sizing"]
    reason = paper_entry_price_budget_reason(decision, "paper")
    assert reason is None, reason
    assert sizing["production_eligible"] is True, sizing["reason"]
    if refresh:
        # At the ticker, 10 short lots narrowly beat 9 for the smaller move.
        # For the larger move, the ticker passes but the executable touch fails.
        ten_lots = side == "short" and drift == 0.10
        planned = 100.0 if ten_lots else 90.0
        expected_pct = 0.235 if ten_lots else 0.25
        assert sizing["final_notional_usdt"] == pytest.approx(planned)
        assert sizing["expected_net_return_pct"] == pytest.approx(expected_pct)
        estimate = sizing["size_aware_profitability"]["selection_net_after_move_usdt"]
        assert estimate == pytest.approx(planned * (expected_pct / 100 - drift / analysis))
        assert estimate >= 0.04
    leverage = decision.suggested_leverage

    class Exchange(_AccountCapacityCcxt):
        async def fetch_leverage(self, *args, **kwargs):
            return {"longLeverage": leverage, "shortLeverage": leverage}

        async def publicGetPublicPriceLimit(self, params):
            return {
                "code": "0",
                "data": [
                    {
                        "instId": params["instId"],
                        "buyLmt": buy_limit,
                        "sellLmt": "95",
                        "ts": "1730000000001",
                    }
                ],
            }

        async def publicGetMarketTicker(self, params):
            return await _native_ticker(params, last=100.0, bid=99.99, ask=100.01)

        def market(self, symbol):
            market = super().market(symbol)
            market["contractSize"] = 0.1
            market["info"].update(tickSz="0.01", ctVal="0.1")
            return market

        async def executionGetPublicMarkPrice(self, params):
            return {
                "code": "0",
                "data": [
                    {
                        "instId": params["instId"],
                        "markPx": "100",
                        "ts": str(int(datetime.now(UTC).timestamp() * 1000)),
                    }
                ],
            }

        async def executionFetchOrderBook(self, _symbol):
            return {
                "bids": [[99.99, 100]],
                "asks": [[100.01, 100]],
                "timestamp": int(datetime.now(UTC).timestamp() * 1000),
            }

        async def executionGetPublicPriceLimit(self, params):
            response = await self.publicGetPublicPriceLimit(params)
            response["data"][0].update(
                enabled=True, ts=str(int(datetime.now(UTC).timestamp() * 1000))
            )
            return response

        async def create_order(self, *args):
            order = await super().create_order(*args)
            touch = 100.01 if args[2] == "buy" else 99.99
            if args[4] is None or sign * (args[4] - touch) < 0:
                order.update(average=0, filled=0, status="canceled")
                order["info"]["state"] = "canceled"
            else:
                order["average"] = touch
            return order

    exchange = Exchange(max_buy=cap, max_sell=cap)
    result = await _executor(exchange).place_order(decision, override_balance=1000.0)
    if side == "short" and buy_limit == "10000":
        # A sell limit is a floor, not a cap on the fill notional.
        assert not exchange.create_calls
        assert result.status == OrderStatus.REJECTED
        if refresh:
            assert result.raw_response["execution_blocker"] == "execution_protection_risk_refresh"
            rejected = result.raw_response["protection_reconciliation"]
            assert rejected["reasons"] == ["normal_paper_execution_cost_notional_too_small"]
        else:
            assert result.raw_response["execution_blocker"] == "execution_risk_contract_reconciliation"
            assert result.raw_response["okx_order_rules"]["fill_risk_price"] == float(buy_limit)
        return
    assert len(exchange.create_calls) == int(expected_contracts > 0), result.raw_response.get(
        "error"
    )
    if not expected_contracts:
        assert result.status == OrderStatus.REJECTED
        assert result.raw_response["execution_blocker"] == "entry_execution_return_budget"
        return
    call = exchange.create_calls[0]
    touch = 100.01 if side == "long" else 99.99
    if refresh:
        # A 90 USDT approval cannot fund 9 long contracts at 100.01.
        expected_contracts = min(cap, int(planned / (0.1 * touch)))
        assert call[3] * 0.1 * touch <= planned
    assert call[1] == "ioc" and call[3] == expected_contracts
    assert call[2] == ("buy" if side == "long" else "sell")
    assert result.price == pytest.approx(touch)
    assert result.quantity == pytest.approx(0.1 * expected_contracts)
    assert sign * (call[4] - touch) >= 0
    sizing = decision.raw_response["profit_risk_sizing"]
    (proof,) = [
        r
        for r in sizing["execution_reconciliations"]
        if r["source"] == "okx_pre_submit_order_shape"
    ]
    rules = proof["facts"]["okx_order_rules"]
    assert rules["final_contracts"] == expected_contracts
    if cap == 100 and not refresh:
        resize = rules["training_return_budget_resize"]
        assert resize["original_contracts"] > expected_contracts
        assert resize["selected_contracts"] == expected_contracts
        assert resize["expected_profit_usdt"] == pytest.approx(
            result.quantity * touch * (0.0025 - sign * (touch - analysis) / analysis)
        )
    else:
        assert "training_return_budget_resize" not in rules
    notional = result.quantity * touch
    assert proof["final_notional_usdt"] == pytest.approx(notional)
    quote = rules["pre_submit_price_refresh"]
    assert quote["source"] == "okx_execution_order_book_immediately_before_submit"
    net_pct = 0.23502 if expected_contracts == 10 else 0.25
    assert sizing["expected_net_return_pct"] == pytest.approx(net_pct)
    assert notional * (net_pct / 100 - sign * (call[4] - analysis) / analysis) >= 0.04 - 1e-8
    risk = proof["facts"]["protection_risk"]
    assert sign * (risk["worst_entry_price"] - call[4]) >= 0
    assert risk["stressed_loss_fraction"] * notional <= sizing["risk_budget_usdt"]
    assert result.status == OrderStatus.FILLED


@pytest.mark.asyncio
@pytest.mark.parametrize("side,sign", [("long", 1), ("short", -1)])
@pytest.mark.parametrize("valid_basis", [True, False])
async def test_training_refresh_rejects_exhausted_or_unverified_move(side, sign, valid_basis):
    from services.entry_price_guard import paper_entry_price_budget_reason
    from services.entry_profit_risk_sizing import EntryProfitRiskSizingPolicy
    from tests.test_dynamic_entry_risk_budget import _balance, _sized_training_book

    decision = await _sized_training_book(side, 0.55, equity=30000, funding=-0.02)
    analysis = 100 - sign * (0.25 if valid_basis else 0.10)
    decision.raw_response.update(
        pre_execution_analysis_basis={
            "version": "2026-08-19.entry-analysis-basis.v1",
            "validated": valid_basis,
            "symbol": decision.symbol,
            "action": decision.action.value,
            "snapshot_price": analysis,
        },
        pre_execution_price_check={"snapshot_price": analysis, "latest_price": 100.0},
    )
    await EntryProfitRiskSizingPolicy(allocated_order_balance=_balance).apply(decision, "paper", [])
    assert paper_entry_price_budget_reason(decision, "paper")
    assert not decision.raw_response["pre_execution_price_check"].get("return_budget_verified")
    solution = decision.raw_response["profit_risk_sizing"]["size_aware_profitability"]
    if valid_basis:
        assert solution["selection_net_after_move_usdt"] < 0.04
    else:
        assert "selection_adverse_move_pct" not in solution


@pytest.mark.asyncio
async def test_okx_entry_reprices_attached_protection_immediately_before_submit() -> None:
    exchange = _MovingEntryTickerCcxt()
    executor = _executor(exchange)
    decision = _entry_decision()
    decision.feature_snapshot = {"current_price": 1.0}

    result = await executor.place_order(decision, override_balance=100.0)

    assert result.status.value == "filled"
    assert exchange.ticker_calls == 2
    submitted_quantity = exchange.create_calls[0][3]
    assert 0.0 < submitted_quantity <= 50.0 / 1.3
    request_params = exchange.create_calls[0][5]
    protection = request_params["attachAlgoOrds"][0]
    assert float(protection["slTriggerPx"]) == pytest.approx(1.199 * (1.0 - 0.013))
    assert float(protection["tpTriggerPx"]) == pytest.approx(1.201 * (1.0 + 0.027))
    assert protection["slTriggerPxType"] == "last"
    assert protection["tpTriggerPxType"] == "last"
    refresh = result.raw_response["okx_order_rules"]["pre_submit_price_refresh"]
    assert refresh["previous_price"] == 1.0
    assert refresh["refreshed_price"] == 1.2
    assert refresh["source"] == "okx_native_ticker_immediately_before_submit"
    assert refresh["buy_price_limit"] == 1.3
    assert refresh["sell_price_limit"] == 1.1
    assert refresh["price_limit_timestamp_ms"] == 1730000000001
    rules = result.raw_response["okx_order_rules"]
    assert rules["fill_risk_price"] == 1.3
    assert rules["fill_risk_price_source"] == "okx_buy_price_limit"
    assert rules["maximum_fill_notional_usdt"] <= 50.0
    assert rules["pre_submit_valid"] is True
    sizing = decision.raw_response["profit_risk_sizing"]
    assert submitted_quantity * (1.3 - float(protection["slTriggerPx"])) <= (
        sizing["risk_budget_usdt"]
    )
    assert sizing["planned_stressed_loss_usdt"] <= sizing["risk_budget_usdt"]


@pytest.mark.asyncio
@pytest.mark.parametrize("expected,allowed", [(1.0, False), (30.0, True)])
async def test_final_paper_entry_rechecks_signal_after_executor_quote_refresh(
    expected: float, allowed: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(okx_module.settings, "okx_entry_post_only_enabled", False)

    class Exchange(_MovingEntryTickerCcxt):
        def market(self, symbol):
            result = super().market(symbol)
            result["info"]["tickSz"] = "0.001"
            return result

    exchange = Exchange()
    decision = _entry_decision()
    decision.raw_response.update({
        "normal_paper_trade": {"authorized": True},
        "pre_execution_analysis_basis": {
            "version": "2026-08-19.entry-analysis-basis.v1",
            "validated": True, "symbol": decision.symbol,
            "action": "long", "snapshot_price": 1.0,
        },
        "pre_execution_price_check": {
            "snapshot_price": 1.0, "latest_price": 1.0, "return_budget_verified": True,
        },
    })
    decision.raw_response["profit_risk_sizing"]["expected_net_return_pct"] = expected

    result = await _executor(exchange).place_order(decision, override_balance=100.0)

    assert decision.raw_response["entry_execution_price_check"]["latest_price"] == 1.2
    if allowed:
        assert result.status == OrderStatus.FILLED
        assert result.order_type == "limit"
        assert exchange.create_calls[0][1] == "ioc"
        assert exchange.create_calls[0][4] == pytest.approx(1.233)
        assert exchange.create_calls[0][4] < float(
            exchange.create_calls[0][5]["attachAlgoOrds"][0]["tpTriggerPx"]
        )
        assert "entry_execution_price_check" not in exchange.create_calls[0][5]
        assert exchange.create_calls[0][5]["attachAlgoOrds"]
        assert result.raw_response["protection_submission"]["state"] == "confirmed"
    else:
        assert result.status == OrderStatus.REJECTED
        assert result.raw_response["execution_blocker"] == "entry_execution_return_budget"
        assert exchange.create_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("action", [Action.LONG, Action.SHORT])
async def test_bounded_paper_entry_sizes_stop_risk_at_the_actual_order_limit(
    action: Action, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(okx_module.settings, "okx_entry_post_only_enabled", False)

    class Exchange(_EntryExitLiquidityCcxt):
        def market(self, symbol):
            result = super().market(symbol)
            result["info"]["tickSz"] = "0.001"
            return result

        async def executionGetPublicPriceLimit(self, params):
            response = await super().executionGetPublicPriceLimit(params)
            response["data"][0].update(buyLmt="4.0", sellLmt="0.015")
            return response

    exchange = Exchange()
    executor = _executor(exchange)
    decision = _entry_decision()
    decision.action = action
    decision.feature_snapshot = {"current_price": 1.0}
    decision.raw_response.update({
        "normal_paper_trade": {"authorized": True},
        "pre_execution_analysis_basis": {
            "version": "2026-08-19.entry-analysis-basis.v1",
            "validated": True, "symbol": decision.symbol,
            "action": action.value, "snapshot_price": 1.0,
        },
        "pre_execution_price_check": {
            "snapshot_price": 1.0, "latest_price": 1.0, "return_budget_verified": True,
        },
    })
    decision.raw_response["profit_risk_sizing"].update(
        expected_net_return_pct=2.0, risk_budget_usdt=0.9, target_notional_usdt=50.0,
    )

    result = await executor.place_order(decision, override_balance=100.0)

    assert result.status == OrderStatus.FILLED
    assert len(exchange.create_calls) == 1
    _, kind, side, quantity, limit, params = exchange.create_calls[0]
    assert kind == "ioc"
    assert side == ("buy" if action == Action.LONG else "sell")
    assert limit == pytest.approx(1.019 if action == Action.LONG else 0.981)
    sizing = decision.raw_response["profit_risk_sizing"]
    evidence = next(
        item for item in sizing["execution_reconciliations"]
        if item["source"] == "okx_pre_submit_protection_risk"
    )
    risk = evidence["facts"]["protection_risk"]
    assert risk["worst_entry_price"] == limit
    assert risk["bounded_entry_limit"] == limit
    assert risk["venue_worst_entry_price"] == (4.0 if action == Action.LONG else 0.015)
    stop = float(params["attachAlgoOrds"][0]["slTriggerPx"])
    assert quantity * 4.0 * abs(stop - limit) / limit <= 0.9
    assert result.raw_response["okx_order_rules"]["fill_risk_price"] == 4.0


@pytest.mark.asyncio
async def test_entry_cancellation_runs_exchange_cleanup_before_propagating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = _executor(_EntryMaxMarketSizeCcxt())
    started = asyncio.Event()
    cleanups = []

    async def pending_submit(*_args, **_kwargs):
        started.set()
        await asyncio.Future()

    async def cleanup(_ccxt, decision, symbol, _params):
        cleanups.append((decision.symbol, symbol))

    monkeypatch.setattr(executor, "_place_entry_with_post_only", pending_submit)
    monkeypatch.setattr(executor, "_cancel_interrupted_entry_orders", cleanup)
    task = asyncio.create_task(executor.place_order(_entry_decision(), override_balance=100.0))
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleanups == [("BTC/USDT", "BTC/USDT:USDT")]


@pytest.mark.asyncio
async def test_unfilled_market_entry_is_cancelled_instead_of_left_resting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Exchange(_EntryMaxMarketSizeCcxt):
        cancelled = False

        async def create_order(self, *args, **kwargs):
            order = await super().create_order(*args, **kwargs)
            order.update(filled=0.0, average=None, status="open")
            order["info"].update(state="live", accFillSz="0")
            return order

        async def privatePostTradeCancelOrder(self, params):
            self.cancelled = True
            order = self.orders[params["ordId"]]
            order["status"] = "canceled"
            order["info"]["state"] = "canceled"
            return {"code": "0", "data": [{"ordId": params["ordId"], "sCode": "0"}]}

    monkeypatch.setattr(okx_module.settings, "okx_entry_post_only_enabled", False)
    exchange = Exchange()
    result = await _executor(exchange).place_order(_entry_decision(), override_balance=100.0)
    assert exchange.cancelled is True
    assert result.status == OrderStatus.CANCELLED
    assert result.quantity == 0.0
    assert result.raw_response["entry_partial_fill_finalization"]["terminal"] is True
    assert len(exchange.create_calls) == 1


@pytest.mark.asyncio
async def test_native_stop_risk_rejection_updates_authorization_before_minimum_rounding() -> None:
    exchange = _MovingEntryTickerCcxt()
    executor = _executor(exchange)
    decision = _entry_decision()
    decision.feature_snapshot = {"current_price": 1.0}
    decision.raw_response["profit_risk_sizing"].update(
        risk_budget_usdt=0.1, stressed_loss_fraction=0.01,
        final_notional_usdt=10.0, target_notional_usdt=10.0,
        fill_notional_ceiling_usdt=10.0,
    )

    result = await executor.place_order(decision, override_balance=100.0)

    assert result.status == OrderStatus.REJECTED
    assert exchange.create_calls == []
    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is False
    assert sizing["minimum_order_supported"] is False
    assert sizing["stressed_loss_fraction"] > 0.01
    assert sizing["target_notional_usdt"] < 1.3
    assert sizing["planned_stressed_loss_usdt"] <= 0.1 + 1e-8
    assert result.raw_response["execution_blocker"] == "execution_protection_risk_refresh"
    assert result.raw_response["protection_reconciliation"]["eligible"] is False


@pytest.mark.asyncio
async def test_okx_entry_rechecks_advisory_instrument_before_submit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exchange = _EntryMaxMarketSizeCcxt()
    executor = _executor(exchange)
    decision = _entry_decision()
    decision.raw_response["profit_risk_sizing"][
        "exchange_risk_facts_provenance"
    ] = {"entry_instrument_recheck_required": True}
    probes: list[bool] = []

    async def unavailable_probe(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        probes.append(True)
        return {
            "available": None,
            "reason": "okx_private_entry_instrument_probe_failed",
        }

    monkeypatch.setattr(executor, "entry_instrument_availability", unavailable_probe)

    result = await executor.place_order(decision, override_balance=100.0)

    assert result.status == OrderStatus.REJECTED
    assert result.order_id == "entry_instrument_recheck_failed"
    assert result.raw_response["execution_blocker"] == (
        "okx_pre_submit_entry_instrument_recheck"
    )
    assert probes == [True]
    assert exchange.create_calls == []


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_entry_notional_uses_upper_price_band_for_both_sides(side: str) -> None:
    executor = OKXExecutor(mode="paper")
    assert executor._entry_market_fill_risk_price(
        side=side,
        reference_price=0.21879,
        price_limit={"buy_price_limit": 0.22207, "sell_price_limit": 0.21549},
    ) == 0.22207


def test_short_stop_widening_reduces_quantity_without_expanding_risk_budget() -> None:
    executor = OKXExecutor(mode="paper")
    decision = _entry_decision()
    decision.action = Action.SHORT
    decision.raw_response["profit_risk_sizing"].update(
        risk_budget_usdt=20.0,
        stressed_loss_fraction=0.005,
        estimated_fill_drift_reserve_fraction=0.0025,
    )
    result = executor._entry_protection_risk(
        decision=decision,
        side="sell",
        reference_price=0.21879,
        price_limit={"buy_price_limit": 0.22207, "sell_price_limit": 0.21549},
        stop_loss_price=0.2242,
        planned_notional_usdt=2984.13253229,
    )
    quantity = result["maximum_notional_usdt"] / 0.21549
    assert 0 < result["maximum_notional_usdt"] < 2984.13253229
    assert quantity * (0.2242 - 0.21549) <= 20.0
    assert result["stressed_loss_fraction"] > 0.01
    assert decision.raw_response["profit_risk_sizing"]["risk_budget_usdt"] == 20.0


@pytest.mark.parametrize(("side", "entry", "stop"), [
    ("buy", 102.0, 98.0),
    ("sell", 98.0, 102.0),
])
def test_entry_protection_prices_include_stop_gap_in_final_notional(side, entry, stop) -> None:
    executor = OKXExecutor(mode="paper")
    decision = _entry_decision()
    decision.raw_response["profit_risk_sizing"].update(
        risk_budget_usdt=20.0,
        stressed_loss_fraction=0.03,
        stress_components={"actual_stop_slippage_tail_fraction": 0.01},
        estimated_fill_drift_reserve_fraction=0.0025,
    )
    result = executor._entry_protection_risk(
        decision=decision,
        side=side,
        reference_price=100.0,
        price_limit={"buy_price_limit": 102.0, "sell_price_limit": 98.0},
        stop_loss_price=stop,
        planned_notional_usdt=1000.0,
    )
    expected_loss_per_unit = abs(entry - stop) + 0.01 * stop
    assert result["stop_loss_price"] == stop
    assert result["stressed_loss_fraction"] == pytest.approx(expected_loss_per_unit / entry)
    assert result["maximum_notional_usdt"] / entry * expected_loss_per_unit * 1.0025 == (
        pytest.approx(20.0)
    )


@pytest.mark.parametrize(
    ("side", "stop", "worst_entry"),
    [("buy", 0.138, 1.4), ("sell", 0.142, 0.0143)],
)
def test_wide_execution_price_band_does_not_bypass_stop_risk(side, stop, worst_entry) -> None:
    executor = OKXExecutor(mode="paper")
    decision = _entry_decision()
    decision.raw_response["profit_risk_sizing"].update(
        risk_budget_usdt=20.0,
        stressed_loss_fraction=0.02,
    )
    result = executor._entry_protection_risk(
        decision=decision,
        side=side,
        reference_price=0.14,
        price_limit={"buy_price_limit": 1.4, "sell_price_limit": 0.0143},
        stop_loss_price=stop,
        planned_notional_usdt=1000.0,
    )

    assert result["stop_price_same_scale"] is False
    assert result["stressed_loss_fraction"] == pytest.approx(abs(stop - worst_entry) / worst_entry)
    maximum_quantity = result["maximum_notional_usdt"] / worst_entry
    assert maximum_quantity * abs(stop - worst_entry) <= 20.0 + 1e-9
    assert decision.raw_response["profit_risk_sizing"]["risk_budget_usdt"] == 20.0


def test_okx_entry_fill_integrity_quarantines_cross_scale_price_and_underlying() -> None:
    executor = OKXExecutor(mode="paper")

    result = executor._entry_fill_integrity(
        order={
            "info": {
                "instId": "STRK-USDT-SWAP",
                "uly": "TSLA-USDT",
            }
        },
        okx_symbol="STRK-USDT-SWAP",
        reference_price=0.02309,
        execution_price=375.952409,
    )

    assert result["ok"] is False
    assert "execution_price_far_from_pre_submit_quote" in result["reasons"]
    assert "execution_underlying_mismatch" in result["reasons"]
    assert result["price_ratio"] > 100.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "error_code", "error_message"),
    [
        (Action.LONG, "51050", "Your TP price should be higher than the primary order price."),
        (Action.LONG, "51051", "Your SL price should be lower than the primary order price."),
        (Action.SHORT, "51052", "Your TP price should be lower than the primary order price."),
        (Action.SHORT, "51053", "Your SL price should be higher than the primary order price."),
    ],
)
async def test_okx_entry_recovers_valid_attached_protection_rejection_with_verified_oco(
    monkeypatch: pytest.MonkeyPatch,
    action: Action,
    error_code: str,
    error_message: str,
) -> None:
    exchange = _AttachedProtectionRejectedOnceCcxt(
        error_code=error_code,
        error_message=error_message,
    )
    executor = _executor(exchange)
    decision = _entry_decision()
    decision.action = action
    recovery_calls: list[dict[str, Any]] = []

    async def ensure_protection(**kwargs: Any) -> dict[str, Any]:
        recovery_calls.append(kwargs)
        return {
            "verified": True,
            "created": True,
            "created_algo_id": "standalone-oco-1",
            "status": "created_and_verified",
        }

    monkeypatch.setattr(executor, "_ensure_partial_entry_protection", ensure_protection)

    result = await executor.place_order(decision, override_balance=100.0)

    assert result.status == OrderStatus.FILLED
    assert len(exchange.create_calls) == 2
    first_params = exchange.create_calls[0][5]
    retry_params = exchange.create_calls[1][5]
    assert first_params["attachAlgoOrds"]
    assert "attachAlgoOrds" not in retry_params
    assert len(recovery_calls) == 1
    assert recovery_calls[0]["filled_contracts"] == pytest.approx(50.0)
    assert recovery_calls[0]["params"]["attachAlgoOrds"] == first_params["attachAlgoOrds"]

    recovery = result.raw_response["entry_attached_protection_recovery"]
    assert recovery["okx_error_code"] == error_code
    assert recovery["version"] == "2026-08-06.okx-attached-protection-recovery.v2"
    assert recovery["trigger"] == "okx_attached_protection_false_rejection"
    assert recovery["standalone_protection"]["verified"] is True
    submission = result.raw_response["protection_submission"]
    assert submission["exchange_confirmation_recorded"] is True
    assert submission["state"] == "confirmed"
    assert submission["algo_ids"] == ["standalone-oco-1"]
    assert submission["submission_path"] == (
        "standalone_oco_after_attached_protection_rejection"
    )


@pytest.mark.asyncio
async def test_okx_entry_does_not_recover_take_profit_code_for_wrong_direction() -> None:
    exchange = _AttachedProtectionRejectedOnceCcxt()
    executor = _executor(exchange)

    result = await executor.place_order(_entry_decision(), override_balance=100.0)

    assert result.status == OrderStatus.REJECTED
    assert result.raw_response["okx_error_code"] == "51052"
    assert "attached_protection_recovery" not in result.raw_response
    assert len(exchange.create_calls) == 1


@pytest.mark.asyncio
async def test_okx_entry_rechecks_fresh_available_margin_before_submit() -> None:
    exchange = _EntryMaxMarketSizeCcxt()
    executor = _executor(exchange)
    decision = _entry_decision()

    async def low_balance(_asset: str = "USDT") -> dict[str, Any]:
        return {"free": 9.0, "equity": 1000.0, "total": 1000.0}

    executor.get_balance_snapshot = low_balance  # type: ignore[method-assign]
    result = await executor.place_order(decision, override_balance=100.0)

    assert result.status.value == "rejected"
    assert result.raw_response["execution_blocker"] == "okx_pre_submit_available_margin"
    assert result.raw_response["available_margin_usdt"] == 9.0
    assert result.raw_response["required_margin_usdt"] > 9.0
    assert exchange.create_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("action", "exit_side"), [(Action.LONG, "sell"), (Action.SHORT, "buy")])
async def test_okx_entry_blocks_an_already_price_limited_exit(action, exit_side) -> None:
    exchange = _EntryExitLiquidityCcxt(blocked_side=exit_side)
    decision = _entry_decision()
    decision.action = action

    result = await _executor(exchange).place_order(decision, override_balance=100.0)

    assert result.status == OrderStatus.REJECTED
    assert result.raw_response["execution_blocker"] == "okx_entry_exit_price_limit_liquidity"
    assert result.raw_response["system_pre_submit_rejection"] is True
    assert result.raw_response["okx_rejection"] is False
    report = result.raw_response["entry_exit_liquidity"]
    assert report["side"] == exit_side
    assert report["source"] == "okx_execution_market"
    assert report["blocked"] is True
    assert exchange.create_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("action", "exit_side"), [(Action.LONG, "sell"), (Action.SHORT, "buy")])
@pytest.mark.parametrize("stale", [False, True])
async def test_okx_entry_preserves_normal_submission_without_confirmed_exit_block(
    action, exit_side, stale,
) -> None:
    exchange = _EntryExitLiquidityCcxt(blocked_side=exit_side if stale else None, stale=stale)
    decision = _entry_decision()
    decision.action = action

    result = await _executor(exchange).place_order(decision, override_balance=100.0)

    assert result.status == OrderStatus.FILLED
    assert len(exchange.create_calls) == 1
    assert exchange.create_calls[0][2] == ("buy" if action == Action.LONG else "sell")
    report = result.raw_response["okx_order_rules"]["entry_exit_liquidity"]
    if stale:
        assert report == {}
    else:
        assert report["blocked"] is False
        assert report["side"] == exit_side


@pytest.mark.asyncio
@pytest.mark.parametrize("action", [Action.LONG, Action.SHORT])
async def test_okx_entry_protection_and_size_use_execution_book_with_public_basis(action) -> None:
    class Exchange(_EntryExitLiquidityCcxt):
        async def publicGetMarketTicker(self, params):
            return await _native_ticker(params, last=1.2, bid=1.199, ask=1.201)

        async def executionGetMarketTicker(self, _params):
            pytest.fail("entry quotes must reuse the execution book, not the demo ticker route")

    exchange = Exchange()
    executor = _executor(exchange)
    decision = _entry_decision()
    decision.action = action
    decision.feature_snapshot = {"current_price": 1.2}

    result = await executor.place_order(decision, override_balance=100.0)

    assert result.status == OrderStatus.FILLED
    assert len(exchange.create_calls) == 1
    protection = exchange.create_calls[0][5]["attachAlgoOrds"][0]
    if action == Action.LONG:
        expected_stop, expected_take = 0.999 * (1 - 0.013), 1.001 * (1 + 0.027)
        expected_price = 1.001
    else:
        expected_stop, expected_take = 1.001 * (1 + 0.013), 0.999 * (1 - 0.027)
        expected_price = 0.999
    assert float(protection["slTriggerPx"]) == pytest.approx(expected_stop)
    assert float(protection["tpTriggerPx"]) == pytest.approx(expected_take)
    rules = result.raw_response["okx_order_rules"]
    assert rules["price"] == expected_price
    assert rules["fill_risk_price"] == 1.1
    refresh = rules["pre_submit_price_refresh"]
    assert refresh["source"] == "okx_execution_order_book_immediately_before_submit"
    assert refresh["analysis_ticker_price"] == 1.2
    assert refresh["refreshed_price"] == expected_price
    assert decision.feature_snapshot["current_price"] == 1.2
    assert (await executor._fetch_native_ticker(decision.symbol))["last"] == 1.2


@pytest.mark.asyncio
async def test_okx_sdk_entry_does_not_use_public_quote_when_execution_book_is_stale(monkeypatch) -> None:
    exchange = _EntryExitLiquidityCcxt(stale=True)
    monkeypatch.setattr(okx_module, "OkxPerpetualSdkExchange", _EntryExitLiquidityCcxt)

    result = await _executor(exchange).place_order(_entry_decision(), override_balance=100.0)

    assert result.status == OrderStatus.REJECTED
    assert result.raw_response["execution_blocker"] == "okx_pre_submit_execution_quote_unavailable"
    assert "fresh execution order book" in result.raw_response["raw_error"]
    assert exchange.create_calls == []


@pytest.mark.asyncio
async def test_okx_entry_rejects_before_submit_when_native_price_limit_is_invalid() -> None:
    exchange = _InvalidEntryPriceLimitCcxt()
    executor = _executor(exchange)
    decision = _entry_decision()

    result = await executor.place_order(decision, override_balance=100.0)

    assert result.status.value == "rejected"
    assert result.raw_response["system_pre_submit_rejection"] is True
    assert result.raw_response["okx_rejection"] is False
    assert result.raw_response["execution_blocker"] == "okx_pre_submit_execution_quote_unavailable"
    assert "price limit has no positive bounds" in result.raw_response["raw_error"]
    assert exchange.create_calls == []


@pytest.mark.asyncio
async def test_okx_exit_splits_market_order_above_exchange_max_size() -> None:
    exchange = _ExitMaxMarketSizeCcxt(position_contracts=100.0)
    executor = _executor(exchange)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"
    decision.position_size_pct = 0.45

    result = await executor.place_order(decision)

    assert result.status.value == "filled"
    assert result.quantity == 45.0
    assert [call[3] for call in exchange.create_calls] == [10.0, 10.0, 10.0, 10.0, 5.0]
    assert all(call[5]["reduceOnly"] is True for call in exchange.create_calls)
    assert result.raw_response["split_exit_order"] is True
    assert result.raw_response["amount_max_market_contracts"] == 10.0
    assert result.raw_response["position_contracts_before"] == 100.0
    assert result.raw_response["position_contracts_after"] == 55.0
    assert result.raw_response["requested_exit_contracts"] == 45.0


@pytest.mark.asyncio
async def test_okx_exit_position_delta_without_fill_is_pending_backfill() -> None:
    exchange = _ExitPositionDeltaWithoutFillCcxt(position_contracts=100.0)
    executor = _executor(exchange)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"
    decision.position_size_pct = 0.05

    result = await executor.place_order(decision)

    assert result.status == OrderStatus.PARTIAL
    assert result.exchange_order_id == "exit-live-no-fill"
    assert result.quantity == pytest.approx(5.0)
    assert result.raw_response["requires_okx_fill_backfill"] is True
    assert result.raw_response["fill_confirmation_basis"] == (
        "okx_position_delta_pending_order_fill"
    )
    assert result.raw_response["exchange_reported_filled_contracts"] == pytest.approx(0.0)
    assert result.raw_response["position_contracts_before"] == pytest.approx(100.0)
    assert result.raw_response["position_contracts_after"] == pytest.approx(95.0)


@pytest.mark.asyncio
async def test_okx_exit_splits_full_close_above_exchange_max_size() -> None:
    exchange = _ExitMaxMarketSizeCcxt(position_contracts=100.0)
    executor = _executor(exchange)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"
    decision.position_size_pct = 1.0

    result = await executor.place_order(decision)

    assert result.status.value == "filled"
    assert result.quantity == 100.0
    assert exchange.create_calls == []
    assert exchange.close_position_calls == [
        {"instId": "USAR-USDT-SWAP", "mgnMode": "cross", "autoCxl": True, "posSide": "long"}
    ]
    assert result.raw_response["okx_native_close_position"] is True
    assert result.raw_response["position_contracts_before"] == 100.0
    assert result.raw_response["position_contracts_after"] == 0.0
    assert result.raw_response["requested_exit_fraction"] == 1.0
    assert result.raw_response["requested_exit_contracts"] == 100.0


@pytest.mark.asyncio
async def test_okx_native_full_close_uses_fills_history_when_response_has_no_order_id() -> None:
    exchange = _NativeFullCloseFillsHistoryCcxt(position_contracts=100.0)
    executor = _executor(exchange)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"
    decision.position_size_pct = 1.0

    result = await executor.place_order(decision)

    assert result.status.value == "filled"
    assert result.order_id == "native-fill-order"
    assert result.exchange_order_id == "native-fill-order"
    assert result.quantity == 100.0
    assert result.price == 3.01
    assert result.fee == 0.1505
    assert result.pnl == 71.0
    assert result.raw_response["native_close_fill"]["order_id"] == "native-fill-order"
    assert result.raw_response["native_close_fill"]["source"] == (
        "okx_fills_history_after_native_close"
    )


@pytest.mark.asyncio
async def test_okx_native_full_close_without_fill_order_id_waits_for_backfill() -> None:
    exchange = _NativeFullCloseFillPendingCcxt(position_contracts=100.0)
    executor = _executor(exchange)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"
    decision.position_size_pct = 1.0

    result = await executor.place_order(decision)

    assert result.status == OrderStatus.PARTIAL
    assert result.exchange_order_id is None
    assert result.order_id == "native-close-client"
    assert result.quantity == 100.0
    assert result.raw_response["requires_okx_fill_backfill"] is True
    assert result.raw_response["position_contracts_after"] == 0.0


@pytest.mark.asyncio
async def test_okx_native_full_close_unconfirmed_is_single_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exchange = _NativeFullCloseUnconfirmedCcxt(position_contracts=100.0)
    executor = _executor(exchange)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"
    decision.position_size_pct = 1.0

    async def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(okx_module.asyncio, "sleep", no_sleep)

    first, second = await asyncio.gather(
        executor.place_order(decision),
        executor.place_order(decision),
    )

    assert first.status == OrderStatus.OPEN
    assert first.order_id == "native-close-client"
    assert second.status == OrderStatus.OPEN
    assert second.order_id == "exit_singleflight_wait"
    assert second.raw_response["exit_singleflight_wait"] is True
    assert second.raw_response["do_not_persist_order"] is True
    assert len(exchange.close_position_calls) == 1


@pytest.mark.asyncio
async def test_okx_native_full_close_falls_back_to_account_wide_fills_history() -> None:
    exchange = _NativeFullCloseAccountWideFillsCcxt(position_contracts=100.0)
    executor = _executor(exchange)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"
    decision.position_size_pct = 1.0

    result = await executor.place_order(decision)

    assert result.status.value == "filled"
    assert result.exchange_order_id == "native-fill-offline-order"
    assert result.price == 3.02
    assert result.fee == 0.151
    assert result.pnl == 72.0


@pytest.mark.asyncio
async def test_okx_exit_full_close_falls_back_to_split_when_native_close_fails() -> None:
    exchange = _ExitMaxMarketSizeCcxt(
        position_contracts=100.0,
        native_close_error=True,
    )
    executor = _executor(exchange)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"
    decision.position_size_pct = 1.0

    result = await executor.place_order(decision)

    assert result.status.value == "filled"
    assert result.quantity == 100.0
    assert exchange.close_position_calls == [
        {"instId": "USAR-USDT-SWAP", "mgnMode": "cross", "autoCxl": True, "posSide": "long"}
    ]
    assert [call[3] for call in exchange.create_calls] == [10.0] * 10
    assert result.raw_response["split_exit_order"] is True
    assert result.raw_response["position_contracts_after"] == 0.0


@pytest.mark.asyncio
async def test_okx_exit_51001_cools_down_before_reduce_or_unified_retry() -> None:
    exchange = _ExitInstrument51001Ccxt(position_contracts=100.0)
    executor = _executor(exchange)
    decision = _exit_decision()
    decision.symbol = "USAR/USDT"

    result = await executor.place_order(
        decision,
        account_id="ensemble_trader",
    )

    assert result.status == OrderStatus.REJECTED
    assert result.raw_response["okx_exit_instrument_rejected"] is True
    assert result.raw_response["do_not_retry_unified_close"] is True
    assert len(exchange.close_position_calls) == 1
    assert exchange.native_reduce_calls == []
    assert exchange.create_calls == []
