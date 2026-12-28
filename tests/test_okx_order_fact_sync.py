from __future__ import annotations

import asyncio
import inspect
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import event, select
from sqlalchemy.dialects import postgresql

from ai_brain.base_model import Action, DecisionOutput
from config.settings import settings
from db.session import close_db, get_session_ctx, init_db
from models.decision import AIDecision
from models.trade import Order, Position
from services import okx_order_fact_sync as order_fact_sync_module
from services.normal_paper_trade import (
    attach_normal_paper_order_identity,
    build_normal_paper_trade_contract,
    reconcile_normal_paper_trade_contract,
)
from services.okx_execution_slippage import (
    OKX_FILL_MARK_SLIPPAGE_VERSION,
    build_okx_fill_mark_slippage,
)
from services.okx_native_facts import (
    OKX_ACCOUNT_BILLS_TRADE_SOURCE,
    OkxNativeFillGroup,
)
from services.okx_order_fact_sync import (
    OKX_SYNC_CONFIRMED,
    OKX_SYNC_EXECUTION_RESULT_CONFIRMED,
    OKX_SYNC_EXIT_FILL_BACKFILL_PENDING,
    OKX_SYNC_ORDER_DETAIL_CONFIRMED,
    OKX_SYNC_UNVERIFIED,
    OkxOrderFactSyncService,
    _account_order_fill_recovery_ids,
    _build_contract_size_catalog,
    _configure_order_fact_write_transaction,
    _database_timeout_stage,
    _decision_for_order_fact,
    _dedupe_fills_by_order_id,
    _prioritized_exchange_order_ids,
    _rebuild_stored_slippage_fact,
    _recover_confirmed_entry_decision,
    _repair_stored_fill_contract_size_from_instruments,
    _stored_slippage_fact_needs_refresh,
    _target_fill_query_requires_historical,
    authoritative_order_fee_fact_source,
    authoritative_orders_by_exchange_id,
)
from tests.normal_paper_test_fixtures import paper_quality_permissions


@pytest.mark.parametrize("suffix", ["", "P"])
def test_normal_paper_client_identity_recovers_exact_decision_lineage(suffix: str) -> None:
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support={
            "eligible": True,
            "selected_side": "long",
            "prediction_horizon_minutes": 30.0,
            "expected_net_return_pct": 0.2,
            "objective_net_return_pct": 0.1,
            "loss_probability": 0.4,
            "quant_evidence_families": ["local_ml"],
            "quant_quality_permissions": paper_quality_permissions(),
            "strong_expert_opposition": False,
        },
    )
    output = DecisionOutput(
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action=Action.LONG,
        confidence=0.7,
        reasoning="test",
        position_size_pct=0.1,
        raw_response={"normal_paper_trade": contract},
    )
    identity = attach_normal_paper_order_identity(
        output,
        model_mode="paper",
        decision_id=88,
    )
    decision = AIDecision(
        id=88,
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action="long",
        confidence=0.7,
        is_paper=True,
        raw_llm_response=output.raw_response,
    )
    fill = OkxNativeFillGroup(
        order_id="okx-entry-88",
        trade_ids=("trade-88",),
        inst_id="BTC-USDT-SWAP",
        symbol="BTC/USDT",
        side="buy",
        pos_side="long",
        contracts=2.0,
        avg_price=100.0,
        fee_abs=0.01,
        fill_pnl=0.0,
        timestamp_ms=0.0,
        timestamp=datetime.now(UTC),
        raw_count=1,
        rows=({"clOrdId": identity["client_order_id"] + suffix},),
    )

    assert (
        _decision_for_order_fact(
            fill=fill,
            order_row={"clOrdId": identity["client_order_id"] + suffix},
            decisions_by_id={88: decision},
        )
        is decision
    )

    wrong_side_fill = replace(fill, side="sell")
    assert (
        _decision_for_order_fact(
            fill=wrong_side_fill,
            order_row={"clOrdId": identity["client_order_id"] + suffix},
            decisions_by_id={88: decision},
        )
        is None
    )


def _interrupted_confirmed_entry():
    now = datetime.now(UTC)
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support={
            "eligible": True,
            "selected_side": "long",
            "prediction_horizon_minutes": 30.0,
            "expected_net_return_pct": 0.2,
            "objective_net_return_pct": 0.1,
            "loss_probability": 0.4,
            "quant_evidence_families": ["local_ml"],
            "quant_quality_permissions": paper_quality_permissions(),
            "strong_expert_opposition": False,
        },
    )
    output = DecisionOutput(
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action=Action.LONG,
        confidence=0.7,
        reasoning="test",
        raw_response={"normal_paper_trade": contract},
    )
    identity = attach_normal_paper_order_identity(output, model_mode="paper", decision_id=88)
    decision = AIDecision(
        id=88,
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action="long",
        confidence=0.7,
        is_paper=True,
        was_executed=True,
        execution_reason="本轮执行仍在处理中：开仓执行交接超时。",
        raw_llm_response=output.raw_response,
    )
    row = {
        "ordId": "okx-entry-88",
        "tradeId": "trade-88",
        "instId": "BTC-USDT-SWAP",
        "clOrdId": identity["client_order_id"],
        "side": "buy",
        "posSide": "net",
        "fillSz": "2",
        "fillPx": "100",
        "fee": "-0.01",
        "fillPnl": "0",
        "ts": str(int(now.timestamp() * 1000)),
    }
    fill = OkxNativeFillGroup(
        order_id="okx-entry-88",
        trade_ids=("trade-88",),
        inst_id="BTC-USDT-SWAP",
        symbol="BTC/USDT",
        side="buy",
        pos_side="net",
        contracts=2.0,
        avg_price=100.0,
        fee_abs=0.01,
        fill_pnl=0.0,
        timestamp_ms=now.timestamp() * 1000,
        timestamp=now,
        raw_count=1,
        rows=(row,),
    )
    order = Order(
        id=88,
        decision_id=88,
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="BTC/USDT",
        side="buy",
        order_type="market",
        quantity=2.0,
        price=100.0,
        status="filled",
        created_at=now,
        okx_raw_fills={"protection_submission": {"state": "confirmed"}},
    )
    OkxOrderFactSyncService._apply_fill_to_order(
        order,
        fill,
        now=now,
        sync_status=OKX_SYNC_CONFIRMED,
        contract_size=1.0,
        contract_size_source="okx_public_instruments",
    )
    return decision, order, fill, now


@pytest.mark.parametrize("orphan_passive", [False, True])
@pytest.mark.parametrize("partial_cancel", [False, True])
def test_matching_confirmed_fill_recovers_interrupted_entry_decision_once(
    orphan_passive, partial_cancel
) -> None:
    decision, order, fill, now = _interrupted_confirmed_entry()
    order_rows = {}
    if orphan_passive:
        order.decision_id = None
        order.model_name = "okx_authoritative_sync"
        order.okx_raw_fills["rows"][0]["clOrdId"] += "P"
    if partial_cancel:
        client_id = "BBNP88P" if orphan_passive else "BBNP88"
        order_rows[fill.order_id] = {
            "ordId": fill.order_id,
            "clOrdId": client_id,
            "instId": fill.inst_id,
            "side": "buy",
            "state": "canceled",
            "accFillSz": "2",
            "sz": "4",
            "avgPx": "100",
        }
        fill = replace(fill, rows=({**fill.rows[0], "clOrdId": client_id},))
        decision.was_executed = False
        raw = decision.raw_llm_response
        raw["execution_result"] = {"status": "cancelled", "exchange_order_id": fill.order_id}
        raw["normal_paper_trade"] = reconcile_normal_paper_trade_contract(
            raw["normal_paper_trade"], {"expected_net_return_pct": 0.17, "return_lcb_pct": 0.07}
        )
    original_contract = decision.raw_llm_response["normal_paper_trade"]
    report = OkxOrderFactSyncService(mode="paper")._apply_local_order_facts(
        [order],
        fills=[fill],
        fills_by_order_id={fill.order_id: fill},
        order_rows_by_id=order_rows,
        protection_execution_by_order_id={},
        contract_sizes={"BTC-USDT-SWAP": 1.0},
        decisions_by_id={88: decision},
        now=now,
        since=now - timedelta(minutes=1),
        authoritative_absence_order_ids=set(),
    )

    assert any(row["kind"] == "confirmed_entry_decision_recovered" for row in report[-1])
    assert decision.was_executed is True
    assert order.decision_id == decision.id
    assert order.model_name == decision.model_name
    receipt = decision.raw_llm_response["execution_result"]
    assert receipt["exchange_confirmed"] is True
    assert receipt["exchange_order_id"] == fill.order_id
    assert receipt["status"] == ("partial" if partial_cancel else "filled")
    assert receipt["quantity"] == order.quantity
    assert receipt["raw_response"]["protection_submission"]["state"] == "confirmed"
    assert decision.raw_llm_response["normal_paper_trade"] == original_contract
    assert "结果未知" not in decision.execution_reason
    assert "超时" not in decision.execution_reason
    assert (
        decision.raw_llm_response["decision_state_machine"]["current_stage"] == "exchange_confirm"
    )
    assert _recover_confirmed_entry_decision(order, decision, now=now) is False


def test_passive_fill_does_not_replace_confirmed_market_fallback_receipt() -> None:
    decision, order, _fill, now = _interrupted_confirmed_entry()
    order.okx_raw_fills["rows"][0]["clOrdId"] += "P"
    order.decision_id = None
    raw = dict(decision.raw_llm_response)
    raw["execution_result"] = {
        "exchange_confirmed": True,
        "status": "filled",
        "exchange_order_id": "market-fallback-order",
        "quantity": 5.0,
    }
    decision.raw_llm_response = raw

    assert _recover_confirmed_entry_decision(order, decision, now=now) is False
    stored_fill = order_fact_sync_module.group_okx_native_fill_rows(order.okx_raw_fills["rows"])[0]
    assert (
        _decision_for_order_fact(
            fill=stored_fill,
            order_row=None,
            decisions_by_id={88: decision},
        )
        is None
    )
    assert decision.raw_llm_response["execution_result"]["quantity"] == 5.0


@pytest.mark.parametrize("stale_field", ["exit_progress", "stage"])
def test_confirmed_entry_receipt_still_repairs_stale_execution_state(stale_field) -> None:
    decision, order, fill, now = _interrupted_confirmed_entry()
    decision.execution_reason = "OKX confirmed"
    raw = dict(decision.raw_llm_response)
    raw["execution_result"] = {
        "status": "filled",
        "exchange_confirmed": True,
        "exchange_order_id": fill.order_id,
        "exit_progress": stale_field == "exit_progress",
    }
    raw["decision_state_machine"] = {
        "current_stage": "exchange_submit" if stale_field == "stage" else "exchange_confirm",
        "current_status": "unknown" if stale_field == "stage" else "completed",
    }
    decision.raw_llm_response = raw

    assert _recover_confirmed_entry_decision(order, decision, now=now) is True
    assert decision.raw_llm_response["execution_result"]["exit_progress"] is False
    assert decision.raw_llm_response["decision_state_machine"]["current_status"] == "completed"
    assert _recover_confirmed_entry_decision(order, decision, now=now) is False


@pytest.mark.parametrize("mismatch", ["client", "side", "symbol", "partial", "unverified", "live"])
def test_entry_decision_recovery_rejects_unproven_or_mismatched_facts(mismatch) -> None:
    decision, order, _fill, now = _interrupted_confirmed_entry()
    if mismatch == "client":
        order.okx_raw_fills["rows"][0]["clOrdId"] = "BBNP89"
    elif mismatch == "side":
        decision.action = "short"
    elif mismatch == "symbol":
        decision.symbol = "ETH/USDT"
    elif mismatch == "partial":
        order.okx_raw_fills["fills_pagination_complete"] = False
    elif mismatch == "unverified":
        order.okx_raw_fills["contract_size_verified"] = False
    elif mismatch == "live":
        decision.is_paper = False

    assert _recover_confirmed_entry_decision(order, decision, now=now) is False
    assert "execution_result" not in decision.raw_llm_response
    assert "超时" in decision.execution_reason


@pytest.mark.asyncio
async def test_priority_fill_recovery_does_not_load_unrelated_decision_payloads(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "targeted-decision-payloads.db")
    decision, order, fill, now = _interrupted_confirmed_entry()
    decision.was_executed = False
    decision.created_at = now
    loaded_decision_ids = []

    def record_loaded_decision(value, _context):
        loaded_decision_ids.append(value.id)

    try:
        async with get_session_ctx() as session:
            session.add_all(
                [
                    decision,
                    order,
                    AIDecision(
                        id=89,
                        model_name="ensemble_trader",
                        symbol="BTC/USDT",
                        action="long",
                        confidence=0.7,
                        is_paper=True,
                        was_executed=False,
                        created_at=now,
                        raw_llm_response={"unrelated_transcript": "untouched"},
                    ),
                    Order(
                        id=89,
                        decision_id=89,
                        model_name="ensemble_trader",
                        execution_mode="paper",
                        symbol="BTC/USDT",
                        side="buy",
                        order_type="market",
                        quantity=1.0,
                        price=100.0,
                        status="filled",
                        created_at=now,
                        filled_at=now,
                        exchange_order_id="unrelated-order",
                    ),
                ]
            )
        event.listen(AIDecision, "load", record_loaded_decision)
        try:
            report = await OkxOrderFactSyncService(mode="paper")._persist_priority_fill_facts(
                since=now - timedelta(minutes=1),
                since_naive=(now - timedelta(minutes=1)).replace(tzinfo=None),
                target_order_ids={fill.order_id},
                fills=[fill],
                contract_sizes={"BTC-USDT-SWAP": 1.0},
            )
        finally:
            event.remove(AIDecision, "load", record_loaded_decision)

        assert loaded_decision_ids == [decision.id]
        assert any(row["kind"] == "confirmed_entry_decision_recovered" for row in report[-1])
        async with get_session_ctx() as session:
            recovered = await session.get(AIDecision, decision.id)
            unrelated = await session.get(AIDecision, 89)
            assert recovered.was_executed is True
            assert recovered.raw_llm_response["execution_result"]["exchange_confirmed"] is True
            assert "超时" not in recovered.execution_reason
            assert unrelated.was_executed is False
            assert unrelated.raw_llm_response == {"unrelated_transcript": "untouched"}
    finally:
        await close_db()


class _ScalarResult:
    def __init__(self, value: Any) -> None:
        self.value = value

    def scalar(self) -> Any:
        return self.value


class _EmptyRowsResult:
    def scalars(self) -> _EmptyRowsResult:
        return self

    def all(self) -> list[Any]:
        return []


class _StatementCaptureSession:
    def __init__(self) -> None:
        self.statements: list[Any] = []

    async def execute(
        self,
        statement: Any,
        params: dict[str, Any] | None = None,
    ) -> _EmptyRowsResult:
        self.statements.append(statement)
        return _EmptyRowsResult()


class _AdvisoryLockConnection:
    def __init__(self, values: list[Any]) -> None:
        self.values = list(values)
        self.calls: list[tuple[Any, dict[str, Any]]] = []
        self.commit_count = 0
        self.invalidate_count = 0

    async def execute(self, statement: Any, params: dict[str, Any]) -> _ScalarResult:
        self.calls.append((statement, params))
        return _ScalarResult(self.values.pop(0) if self.values else None)

    async def commit(self) -> None:
        self.commit_count += 1

    async def invalidate(self) -> None:
        self.invalidate_count += 1


class _AdvisoryLockEngine:
    def __init__(self, connection: Any) -> None:
        self.connection = connection
        self.connect_count = 0

    @asynccontextmanager
    async def _connect(self):
        self.connect_count += 1
        yield self.connection

    def connect(self):
        return self._connect()


class _FakeCcxt:
    def __init__(
        self,
        *,
        fills: list[dict[str, Any]] | None = None,
        orders: list[dict[str, Any]] | None = None,
        instruments: list[dict[str, Any]] | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self.fills = list(fills or [])
        self.orders = list(orders or [])
        self.instruments = (
            list(instruments)
            if instruments is not None
            else [
                {
                    "instId": "BTC-USDT-SWAP",
                    "instType": "SWAP",
                    "ctVal": "0.01",
                    "ctMult": "1",
                    "lotSz": "1",
                    "minSz": "1",
                    "settleCcy": "USDT",
                }
            ]
        )
        self.delay_seconds = delay_seconds
        self.calls: list[str] = []

    async def privateGetTradeFillsHistory(self, params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append("fills")
        if self.delay_seconds:
            await asyncio.sleep(self.delay_seconds)
        order_id = str(params.get("ordId") or "")
        rows = [row for row in self.fills if not order_id or row.get("ordId") == order_id]
        return {"data": rows}

    async def privateGetTradeFills(self, params: dict[str, Any]) -> dict[str, Any]:
        return await self.privateGetTradeFillsHistory(params)

    async def privateGetTradeOrdersHistory(self, params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append("orders")
        if self.delay_seconds:
            await asyncio.sleep(self.delay_seconds)
        order_id = str(params.get("ordId") or "")
        rows = [row for row in self.orders if not order_id or row.get("ordId") == order_id]
        return {"data": rows}

    async def privateGetTradeOrdersAlgoHistory(self, _params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append("protection")
        return {"data": []}

    async def publicGetPublicInstruments(self, _params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append("contract_specs")
        return {"data": self.instruments}


class _RecentOnlyCcxt(_FakeCcxt):
    async def privateGetTradeFills(self, params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append("fills")
        order_id = str(params.get("ordId") or "")
        rows = [row for row in self.fills if not order_id or row.get("ordId") == order_id]
        return {"data": rows}

    async def privateGetTradeFillsHistory(
        self,
        _params: dict[str, Any],
    ) -> dict[str, Any]:
        self.calls.append("fills")
        return {"data": []}


class _HistoricalOnlyTargetCcxt(_FakeCcxt):
    async def privateGetTradeFills(self, params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append("fills_recent_targeted")
        return {"data": []}

    async def privateGetTradeFillsHistory(
        self,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        self.calls.append("fills_historical_targeted")
        order_id = str(params.get("ordId") or "")
        rows = [row for row in self.fills if not order_id or row.get("ordId") == order_id]
        return {"data": rows}


class _SlowAccountFastTargetCcxt(_FakeCcxt):
    async def privateGetTradeFillsHistory(self, params: dict[str, Any]) -> dict[str, Any]:
        order_id = str(params.get("ordId") or "")
        self.calls.append("fills_targeted" if order_id else "fills_account")
        if not order_id:
            await asyncio.sleep(2.0)
            return {"data": []}
        return {"data": [row for row in self.fills if row.get("ordId") == order_id]}

    async def privateGetTradeFills(self, params: dict[str, Any]) -> dict[str, Any]:
        return await self.privateGetTradeFillsHistory(params)


class _FakeExecutor:
    def __init__(self, ccxt: _FakeCcxt) -> None:
        self.ccxt = ccxt
        self.closed = False

    async def initialize(self) -> None:
        return None

    async def shutdown(self) -> None:
        self.closed = True

    async def _get_ccxt(self) -> _FakeCcxt:
        return self.ccxt

    async def _with_retry(self, fn, *args, **kwargs):
        result = fn(*args, **kwargs)
        return await result if inspect.isawaitable(result) else result


def _executor_factory(ccxt: _FakeCcxt):
    def factory(*_args, **_kwargs) -> _FakeExecutor:
        return _FakeExecutor(ccxt)

    return factory


def _ms(value: datetime) -> str:
    return str(int(value.timestamp() * 1000))


def _fill_row(now: datetime, *, order_id: str = "okx-order-1") -> dict[str, Any]:
    return {
        "instId": "BTC-USDT-SWAP",
        "ordId": order_id,
        "tradeId": f"trade-{order_id}",
        "side": "buy",
        "posSide": "long",
        "fillSz": "2",
        "fillPx": "60000",
        "fillMarkPx": "59990",
        "fee": "-0.12",
        "fillPnl": "0",
        "ts": _ms(now),
    }


def _order_row(now: datetime, *, order_id: str = "okx-order-1") -> dict[str, Any]:
    return {
        "instId": "BTC-USDT-SWAP",
        "ordId": order_id,
        "side": "buy",
        "state": "filled",
        "ordType": "market",
        "sz": "2",
        "avgPx": "60000",
        "cTime": _ms(now),
        "fillTime": _ms(now),
    }


def _act_fill_row(now: datetime, *, order_id: str = "act-order-1") -> dict[str, Any]:
    return {
        "instId": "ACT-USDT-SWAP",
        "ordId": order_id,
        "tradeId": f"trade-{order_id}",
        "side": "buy",
        "posSide": "long",
        "fillSz": "4",
        "fillPx": "0.00895",
        "fillMarkPx": "0.00890",
        "fee": "-0.001",
        "fillPnl": "0",
        "ts": _ms(now),
    }


def _act_order_row(now: datetime, *, order_id: str = "act-order-1") -> dict[str, Any]:
    return {
        "instId": "ACT-USDT-SWAP",
        "ordId": order_id,
        "side": "buy",
        "state": "filled",
        "ordType": "market",
        "sz": "4",
        "avgPx": "0.00895",
        "cTime": _ms(now),
        "fillTime": _ms(now),
    }


def _act_instrument_row() -> dict[str, Any]:
    return {
        "instId": "ACT-USDT-SWAP",
        "instType": "SWAP",
        "ctVal": "1",
        "ctMult": "1",
        "lotSz": "1",
        "minSz": "1",
        "settleCcy": "USDT",
    }


def _act_slippage_fact(now: datetime, *, order_id: str) -> dict[str, Any]:
    row = _act_fill_row(now, order_id=order_id)
    return build_okx_fill_mark_slippage(
        order_id=order_id,
        inst_id="ACT-USDT-SWAP",
        side="buy",
        contracts=4.0,
        average_price=0.00895,
        contract_size=1.0,
        rows=[row],
    )


async def _init_test_db(tmp_path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    await close_db()
    monkeypatch.setattr(
        settings,
        "database_url",
        f"sqlite+aiosqlite:///{(tmp_path / name).as_posix()}",
    )
    await init_db()


def _confirmed_order_fact(
    *,
    order_id: str,
    inst_id: str,
    quantity: float,
    price: float,
    fee: float,
    confirmed: bool = True,
) -> dict[str, Any]:
    return {
        "fills_history_confirmed": confirmed,
        "order_id": order_id,
        "trade_ids": [f"trade-{order_id}"],
        "inst_id": inst_id,
        "contracts": quantity,
        "avg_price": price,
        "contract_size": 1.0,
        "contract_size_verified": True,
        "contract_size_source": "okx_public_instruments",
        "base_quantity": quantity,
        "fee_abs": fee,
    }


def test_account_bill_trade_fact_is_authoritative_and_wins_duplicate_selection() -> None:
    order_id = "delisted-lab-order"
    authoritative = SimpleNamespace(
        id=10,
        exchange_order_id=order_id,
        okx_inst_id="LAB-USDT-SWAP",
        quantity=50.0,
        price=9.7,
        fee=0.01,
        decision_id=123,
        okx_raw_fills={
            "source": OKX_ACCOUNT_BILLS_TRADE_SOURCE,
            "account_bills_trade_confirmed": True,
            "fills_history_confirmed": False,
            "order_id": order_id,
            "trade_ids": ["trade-lab"],
            "inst_id": "LAB-USDT-SWAP",
            "contracts": 5.0,
            "avg_price": 9.7,
            "contract_size": 10.0,
            "contract_size_verified": True,
            "contract_size_source": "okx_public_instruments",
            "base_quantity": 50.0,
            "fee_abs": 0.01,
            "rows": [{"tradeId": "trade-lab"}],
        },
    )
    incomplete_duplicate = SimpleNamespace(
        id=11,
        exchange_order_id=order_id,
        okx_inst_id="LAB-USDT-SWAP",
        quantity=50.0,
        price=9.7,
        fee=0.01,
        decision_id=None,
        okx_raw_fills={},
    )

    assert (
        authoritative_order_fee_fact_source(authoritative, order_id=order_id)
        == OKX_ACCOUNT_BILLS_TRADE_SOURCE
    )
    selected = authoritative_orders_by_exchange_id([authoritative, incomplete_duplicate])
    assert selected[order_id] is authoritative


@pytest.mark.asyncio
async def test_order_fact_sync_auto_recovers_exact_exit_decision_lineage(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "exit-lineage-auto-recovery.db")
    now = datetime.now(UTC)
    order_id = "act-raced-close"
    fill = OkxNativeFillGroup(
        order_id=order_id,
        trade_ids=("trade-act-raced-close",),
        inst_id="ACT-USDT-SWAP",
        symbol="ACT/USDT",
        side="buy",
        pos_side="short",
        contracts=4.0,
        avg_price=0.00895,
        fee_abs=0.001,
        fill_pnl=-0.02,
        timestamp_ms=float(_ms(now)),
        timestamp=now,
        raw_count=1,
        rows=(_act_fill_row(now, order_id=order_id),),
    )
    try:
        async with get_session_ctx() as session:
            original = AIDecision(
                model_name="ensemble_trader",
                symbol="ACT/USDT",
                action="close_short",
                confidence=0.8,
                is_paper=True,
                was_executed=True,
                raw_llm_response={
                    "dynamic_exit_policy": {"eligible": True, "close_fraction": 1.0},
                    "execution_result": {"exchange_order_id": order_id},
                },
            )
            synthetic = AIDecision(
                model_name="ensemble_trader",
                symbol="ACT/USDT",
                action="close_short",
                confidence=1.0,
                is_paper=True,
                was_executed=True,
                executed_at=now,
                raw_llm_response={
                    "system_sync": True,
                    "source": "okx_position_reconcile",
                    "close_fill": {"order_id": order_id},
                },
            )
            session.add_all([original, synthetic])
            await session.flush()
            original_id = int(original.id)
            synthetic_id = int(synthetic.id)
            session.add(
                Order(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="ACT/USDT",
                    side="buy",
                    order_type="market",
                    quantity=4.0,
                    price=0.00895,
                    status="filled",
                    fee=0.001,
                    decision_id=synthetic_id,
                    exchange_order_id=order_id,
                    filled_at=now,
                    created_at=now,
                )
            )
            session.add(
                Position(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="ACT/USDT",
                    side="short",
                    quantity=4.0,
                    entry_price=0.009,
                    realized_pnl=-0.02,
                    is_open=False,
                    closed_at=now,
                    close_exchange_order_id=order_id,
                )
            )

        service = OkxOrderFactSyncService(mode="paper")
        samples: list[dict[str, Any]] = []
        async with get_session_ctx() as session:
            order = (
                await session.execute(select(Order).where(Order.exchange_order_id == order_id))
            ).scalar_one()
            recovered_count, errors = await service._recover_exit_decision_lineages(
                session,
                orders=[order],
                fills=[fill],
                samples=samples,
            )

        assert recovered_count == 1
        assert errors == []
        assert samples[-1]["kind"] == "exit_decision_lineage_auto_recovered"
        async with get_session_ctx() as session:
            order = (
                await session.execute(select(Order).where(Order.exchange_order_id == order_id))
            ).scalar_one()
            original = await session.get(AIDecision, original_id)
            synthetic = await session.get(AIDecision, synthetic_id)
            assert order.decision_id == original_id
            assert original.was_executed is True
            assert synthetic.was_executed is False
            recovered_count, errors = await service._recover_exit_decision_lineages(
                session,
                orders=[order],
                fills=[fill],
                samples=[],
            )
            assert recovered_count == 0
            assert errors == []
    finally:
        await close_db()


@pytest.mark.asyncio
@pytest.mark.parametrize("receipt_side", ["buy", "sell"])
async def test_order_fact_sync_recovers_unlinked_ioc_partial_without_settling_pnl(
    tmp_path,
    monkeypatch,
    receipt_side,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "exit-ioc-lineage.db")
    now = datetime.now(UTC)
    order_id = "4113009162681298945"
    fill = OkxNativeFillGroup(
        order_id=order_id,
        trade_ids=("353620271",),
        inst_id="ACT-USDT-SWAP",
        symbol="ACT/USDT",
        side="buy",
        pos_side="short",
        contracts=0.5,
        avg_price=1.0,
        fee_abs=0.001,
        fill_pnl=0.002,
        timestamp_ms=float(_ms(now)),
        timestamp=now,
        raw_count=1,
    )
    service = OkxOrderFactSyncService(mode="paper")
    try:
        async with get_session_ctx() as session:
            decision = AIDecision(
                model_name="ensemble_trader",
                symbol=fill.symbol,
                action="close_short",
                confidence=0.8,
                is_paper=True,
                was_executed=False,
                created_at=now,
                raw_llm_response={
                    "execution_result": {
                        "exchange_order_id": order_id,
                        "status": "cancelled",
                        "quantity": 0,
                        "exchange_confirmed": False,
                        "raw_response": {
                            "submitted_order_id": order_id,
                            "order_detail": {
                                "info": {
                                    "ordId": order_id,
                                    "instId": fill.inst_id,
                                    "side": fill.side,
                                    "state": "canceled",
                                    "accFillSz": "0.5",
                                }
                            },
                            "request_params": {
                                "instId": fill.inst_id,
                                "posSide": "short",
                                "side": receipt_side,
                                "ordType": "ioc",
                                "reduceOnly": "true",
                                "sz": "117.9",
                            },
                        },
                    },
                },
            )
            order = Order(
                model_name="okx_authoritative_sync",
                execution_mode="paper",
                symbol=fill.symbol,
                side=fill.side,
                exchange_order_id=order_id,
                order_type="limit",
                status="filled",
                created_at=now,
            )
            service._apply_fill_to_order(
                order,
                fill,
                now=now,
                sync_status="okx_only_backfilled",
                contract_size=0.1,
                contract_size_source="okx_public_instruments",
            )
            session.add_all([decision, order])
            await session.flush()

            count, errors = await service._recover_exit_decision_lineages(
                session,
                orders=(),
                fills=[fill],
                samples=[],
            )
            assert errors == []
            if receipt_side != fill.side:
                assert count == 0
                assert order.decision_id is None
                assert decision.was_executed is False
                return

            assert count == 1
            assert order.decision_id == decision.id
            assert order.model_name == decision.model_name
            assert order.status == "partial"
            assert order.okx_state == "canceled"
            assert decision.was_executed is True
            assert decision.outcome is None
            result = decision.raw_llm_response["execution_result"]
            assert result["status"] == "partial"
            assert result["quantity"] == pytest.approx(0.05)
            assert result["exchange_confirmed"] is True
            machine = decision.raw_llm_response["decision_state_machine"]
            assert machine["current_status"] == "completed"
            await session.flush()
            assert await service._recover_exit_decision_lineages(
                session,
                orders=[order],
                fills=[fill],
                samples=[],
            ) == (0, [])
            service._recover_local_stored_order_facts(
                [order],
                decisions_by_id={decision.id: decision},
                now=now,
                samples=[],
            )
            service._apply_fill_to_order(
                order,
                fill,
                now=now,
                sync_status=order.okx_sync_status,
                contract_size=0.1,
                contract_size_source="okx_public_instruments",
            )
            assert order.status == "partial"
            assert order.okx_state == "canceled"
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_order_fact_sync_recovers_only_exact_confirmed_missing_closed_position(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "missing-position-auto-recovery.db")
    opened_at = datetime.now(UTC) - timedelta(minutes=5)
    closed_at = opened_at + timedelta(minutes=3)
    try:
        async with get_session_ctx() as session:
            entry_decision = AIDecision(
                model_name="ensemble_trader",
                symbol="OP/USDT",
                action="long",
                confidence=0.8,
                is_paper=True,
                was_executed=True,
            )
            close_decision = AIDecision(
                model_name="ensemble_trader",
                symbol="OP/USDT",
                action="close_long",
                confidence=0.8,
                is_paper=True,
                was_executed=True,
            )
            session.add_all([entry_decision, close_decision])
            await session.flush()
            entry_order = Order(
                model_name="ensemble_trader",
                execution_mode="paper",
                symbol="OP/USDT",
                side="buy",
                order_type="market",
                quantity=1.0,
                price=0.71,
                status="filled",
                fee=0.0001,
                decision_id=entry_decision.id,
                exchange_order_id="okx-op-entry",
                okx_inst_id="OP-USDT-SWAP",
                okx_raw_fills=_confirmed_order_fact(
                    order_id="okx-op-entry",
                    inst_id="OP-USDT-SWAP",
                    quantity=1.0,
                    price=0.71,
                    fee=0.0001,
                ),
                filled_at=opened_at,
                created_at=opened_at,
            )
            close_order = Order(
                model_name="ensemble_trader",
                execution_mode="paper",
                symbol="OP/USDT",
                side="sell",
                order_type="market",
                quantity=1.0,
                price=0.7099,
                status="filled",
                fee=0.0001,
                decision_id=close_decision.id,
                exchange_order_id="okx-op-close",
                okx_inst_id="OP-USDT-SWAP",
                okx_raw_fills=_confirmed_order_fact(
                    order_id="okx-op-close",
                    inst_id="OP-USDT-SWAP",
                    quantity=1.0,
                    price=0.7099,
                    fee=0.0001,
                ),
                filled_at=closed_at,
                created_at=closed_at,
            )
            session.add_all([entry_order, close_order])

        service = OkxOrderFactSyncService(mode="paper")
        samples: list[dict[str, Any]] = []
        since_naive = (opened_at - timedelta(minutes=1)).replace(tzinfo=None)
        async with get_session_ctx() as session:
            candidates = await service._load_missing_closed_position_recovery_orders(
                session,
                since_naive,
            )
            recovered = await service._recover_missing_closed_positions(
                session,
                orders=candidates,
                samples=samples,
            )

        assert recovered == 1
        assert samples[-1]["kind"] == "missing_closed_position_auto_recovered"
        async with get_session_ctx() as session:
            position = (await session.execute(select(Position))).scalar_one()
            candidates = await service._load_missing_closed_position_recovery_orders(
                session,
                since_naive,
            )
            repeated = await service._recover_missing_closed_positions(
                session,
                orders=candidates,
                samples=[],
            )
        assert position.close_exchange_order_id == "okx-op-close"
        assert position.entry_exchange_order_id == "okx-op-entry"
        assert position.settlement_source == "missing_closed_position_repair"
        assert repeated == 0
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_order_fact_sync_does_not_recover_with_unconfirmed_entry_fact(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "missing-position-unconfirmed-entry.db")
    opened_at = datetime.now(UTC) - timedelta(minutes=5)
    closed_at = opened_at + timedelta(minutes=3)
    try:
        async with get_session_ctx() as session:
            entry_decision = AIDecision(
                model_name="ensemble_trader",
                symbol="OP/USDT",
                action="long",
                confidence=0.8,
                is_paper=True,
                was_executed=True,
            )
            close_decision = AIDecision(
                model_name="ensemble_trader",
                symbol="OP/USDT",
                action="close_long",
                confidence=0.8,
                is_paper=True,
                was_executed=True,
            )
            session.add_all([entry_decision, close_decision])
            await session.flush()
            session.add_all(
                [
                    Order(
                        model_name="ensemble_trader",
                        execution_mode="paper",
                        symbol="OP/USDT",
                        side="buy",
                        order_type="market",
                        quantity=1.0,
                        price=0.71,
                        status="filled",
                        fee=0.0001,
                        decision_id=entry_decision.id,
                        exchange_order_id="okx-unconfirmed-entry",
                        okx_inst_id="OP-USDT-SWAP",
                        okx_raw_fills=_confirmed_order_fact(
                            order_id="okx-unconfirmed-entry",
                            inst_id="OP-USDT-SWAP",
                            quantity=1.0,
                            price=0.71,
                            fee=0.0001,
                            confirmed=False,
                        ),
                        filled_at=opened_at,
                        created_at=opened_at,
                    ),
                    Order(
                        model_name="ensemble_trader",
                        execution_mode="paper",
                        symbol="OP/USDT",
                        side="sell",
                        order_type="market",
                        quantity=1.0,
                        price=0.7099,
                        status="filled",
                        fee=0.0001,
                        decision_id=close_decision.id,
                        exchange_order_id="okx-confirmed-close",
                        okx_inst_id="OP-USDT-SWAP",
                        okx_raw_fills=_confirmed_order_fact(
                            order_id="okx-confirmed-close",
                            inst_id="OP-USDT-SWAP",
                            quantity=1.0,
                            price=0.7099,
                            fee=0.0001,
                        ),
                        filled_at=closed_at,
                        created_at=closed_at,
                    ),
                ]
            )

        service = OkxOrderFactSyncService(mode="paper")
        async with get_session_ctx() as session:
            candidates = await service._load_missing_closed_position_recovery_orders(
                session,
                (opened_at - timedelta(minutes=1)).replace(tzinfo=None),
            )
            recovered = await service._recover_missing_closed_positions(
                session,
                orders=candidates,
                samples=[],
            )
        assert recovered == 0
        async with get_session_ctx() as session:
            positions = list((await session.execute(select(Position))).scalars().all())
        assert positions == []
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_postgres_single_writer_lock_defers_overlapping_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock_connection = _AdvisoryLockConnection([False])
    lock_engine = _AdvisoryLockEngine(lock_connection)

    async def fake_get_engine():
        return lock_engine

    service = OkxOrderFactSyncService(mode="paper")
    sync_called = False

    async def fake_sync_single_writer() -> dict[str, Any]:
        nonlocal sync_called
        sync_called = True
        return {"status": "ok"}

    monkeypatch.setattr(settings, "database_url", "postgresql+asyncpg://test")
    monkeypatch.setattr(order_fact_sync_module, "get_engine", fake_get_engine)
    monkeypatch.setattr(service, "_sync_single_writer", fake_sync_single_writer)

    report = await service.sync()

    assert sync_called is False
    assert report["status"] == "deferred"
    assert report["deferred_stages"] == ["single_writer_lock"]
    assert len(lock_connection.calls) == 1
    assert lock_connection.commit_count == 0
    assert lock_engine.connect_count == 1


@pytest.mark.asyncio
async def test_postgres_single_writer_lock_is_released_after_sync_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock_connection = _AdvisoryLockConnection([True, True])
    lock_engine = _AdvisoryLockEngine(lock_connection)

    async def fake_get_engine():
        return lock_engine

    service = OkxOrderFactSyncService(mode="live")

    async def failing_sync_single_writer() -> dict[str, Any]:
        raise RuntimeError("sync failed")

    monkeypatch.setattr(settings, "database_url", "postgresql+asyncpg://test")
    monkeypatch.setattr(order_fact_sync_module, "get_engine", fake_get_engine)
    monkeypatch.setattr(service, "_sync_single_writer", failing_sync_single_writer)

    with pytest.raises(RuntimeError, match="sync failed"):
        await service.sync()

    assert len(lock_connection.calls) == 2
    assert "pg_advisory_unlock" in str(lock_connection.calls[1][0])
    assert lock_connection.commit_count == 1
    assert lock_connection.invalidate_count == 0


@pytest.mark.asyncio
async def test_postgres_hard_deadline_cancels_sync_and_releases_writer_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock_connection = _AdvisoryLockConnection([True, True])
    lock_engine = _AdvisoryLockEngine(lock_connection)
    cancelled = asyncio.Event()
    events: list[str] = []
    execute = lock_connection.execute

    async def tracking_execute(
        statement: Any,
        params: dict[str, Any],
    ) -> _ScalarResult:
        if "pg_advisory_unlock" in str(statement):
            events.append("unlock")
        return await execute(statement, params)

    lock_connection.execute = tracking_execute  # type: ignore[method-assign]

    async def fake_get_engine():
        return lock_engine

    service = OkxOrderFactSyncService(mode="paper")
    service.timeout_seconds = 0.01

    async def never_finish() -> dict[str, Any]:
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            events.append("cancelled")
            cancelled.set()

    monkeypatch.setattr(settings, "database_url", "postgresql+asyncpg://test")
    monkeypatch.setattr(
        order_fact_sync_module,
        "ORDER_FACT_SYNC_HARD_DEADLINE_GRACE_SECONDS",
        0.01,
    )
    monkeypatch.setattr(order_fact_sync_module, "get_engine", fake_get_engine)
    monkeypatch.setattr(service, "_sync_single_writer", never_finish)

    started = time.monotonic()
    report = await service.sync()
    elapsed = time.monotonic() - started

    assert elapsed < 0.5
    assert cancelled.is_set() is True
    assert report["status"] == "deferred"
    assert report["okx_pull_available"] is False
    assert report["deferred_stages"] == ["hard_deadline"]
    assert report["error"] == "order_fact_sync_hard_deadline_exceeded"
    assert len(lock_connection.calls) == 2
    assert "pg_advisory_unlock" in str(lock_connection.calls[1][0])
    assert events == ["cancelled", "unlock"]
    assert lock_connection.commit_count == 1
    assert lock_connection.invalidate_count == 0


@pytest.mark.asyncio
async def test_postgres_hard_deadline_includes_writer_lock_acquisition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock_wait_cancelled = asyncio.Event()

    class SlowLockSession:
        async def execute(self, _statement: Any, _params: dict[str, Any]) -> _ScalarResult:
            try:
                await asyncio.Event().wait()
            finally:
                lock_wait_cancelled.set()
            return _ScalarResult(False)

    lock_engine = _AdvisoryLockEngine(SlowLockSession())

    async def fake_get_engine():
        return lock_engine

    service = OkxOrderFactSyncService(mode="paper")
    service.timeout_seconds = 0.01
    monkeypatch.setattr(settings, "database_url", "postgresql+asyncpg://test")
    monkeypatch.setattr(
        order_fact_sync_module,
        "ORDER_FACT_SYNC_HARD_DEADLINE_GRACE_SECONDS",
        0.01,
    )
    monkeypatch.setattr(order_fact_sync_module, "get_engine", fake_get_engine)

    report = await service.sync()

    assert lock_wait_cancelled.is_set() is True
    assert report["status"] == "deferred"
    assert report["deferred_stages"] == ["hard_deadline"]


@pytest.mark.asyncio
async def test_postgres_order_fact_writes_configure_bounded_database_waits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _StatementCaptureSession()
    monkeypatch.setattr(settings, "database_url", "postgresql+asyncpg://test")

    await _configure_order_fact_write_transaction(session)

    statements = [str(statement) for statement in session.statements]
    assert any("lock_timeout" in statement for statement in statements)
    assert any("statement_timeout" in statement for statement in statements)


def test_database_timeout_stage_classifies_postgres_lock_and_statement_timeouts() -> None:
    assert _database_timeout_stage(RuntimeError("canceling statement due to lock timeout")) == (
        "database_lock_timeout"
    )
    assert (
        _database_timeout_stage(RuntimeError("canceling statement due to statement timeout"))
        == "database_statement_timeout"
    )
    assert _database_timeout_stage(RuntimeError("unrelated failure")) is None


def test_database_timeout_stage_classifies_postgres_deadlocks() -> None:
    assert _database_timeout_stage(RuntimeError("deadlock detected")) == "database_deadlock"

    class _PostgresDeadlock(Exception):
        sqlstate = "40P01"

    assert _database_timeout_stage(_PostgresDeadlock("transaction aborted")) == (
        "database_deadlock"
    )


@pytest.mark.asyncio
async def test_non_postgres_sync_uses_same_hard_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancelled = asyncio.Event()
    service = OkxOrderFactSyncService(mode="paper")
    service.timeout_seconds = 0.01

    async def never_finish() -> dict[str, Any]:
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(settings, "database_url", "sqlite+aiosqlite:///test.db")
    monkeypatch.setattr(
        order_fact_sync_module,
        "ORDER_FACT_SYNC_HARD_DEADLINE_GRACE_SECONDS",
        0.01,
    )
    monkeypatch.setattr(service, "_sync_single_writer", never_finish)

    report = await service.sync()

    assert cancelled.is_set() is True
    assert report["status"] == "deferred"
    assert report["deferred_stages"] == ["hard_deadline"]
    assert report["error"] == "order_fact_sync_hard_deadline_exceeded"


@pytest.mark.asyncio
async def test_background_fact_queries_never_wait_on_busy_order_rows() -> None:
    service = OkxOrderFactSyncService(mode="paper")
    session = _StatementCaptureSession()

    await service._load_stored_slippage_refresh_orders(
        session,
        for_update=False,
    )
    await service._load_stored_slippage_refresh_orders(
        session,
        for_update=True,
    )
    await service._load_writable_refresh_orders(
        session,
        datetime.now(UTC).replace(tzinfo=None),
    )

    statements = [
        str(
            statement.compile(
                dialect=postgresql.dialect(),
                compile_kwargs={"literal_binds": True},
            )
        ).upper()
        for statement in session.statements
    ]
    assert "FOR UPDATE" not in statements[0]
    assert all("FOR UPDATE SKIP LOCKED" in statement for statement in statements[1:])


@pytest.mark.asyncio
async def test_order_fact_sync_only_calls_order_fact_endpoints_and_confirms_fill(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "order-fact-confirm.db")
    now = datetime.now(UTC)
    ccxt = _FakeCcxt(fills=[_fill_row(now)], orders=[_order_row(now)])
    try:
        async with get_session_ctx() as session:
            session.add(
                Order(
                    model_name="rule_strategy",
                    execution_mode="paper",
                    symbol="BTC/USDT",
                    side="buy",
                    order_type="market",
                    quantity=0.02,
                    price=60000.0,
                    status="filled",
                    fee=0.0,
                    exchange_order_id="okx-order-1",
                    created_at=now,
                    filled_at=now,
                )
            )

        report = await OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=5.0,
            executor_factory=_executor_factory(ccxt),
        ).sync()

        assert report["confirmed_count"] == 1
        assert report["unverified_count"] == 0
        assert "position_history" not in report["completed_stages"]
        assert "account_bills" not in report["completed_stages"]
        assert set(ccxt.calls) <= {"fills", "orders", "protection", "contract_specs"}
        async with get_session_ctx() as session:
            order = (await session.execute(select(Order))).scalar_one()
        assert order.okx_sync_status == OKX_SYNC_CONFIRMED
        assert order.okx_trade_ids == "trade-okx-order-1"
        assert order.fee == pytest.approx(0.12)
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_order_fact_sync_repairs_account_fill_group_truncated_by_pagination(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "order-fact-truncated-account-fill.db")
    now = datetime.now(UTC)
    order_id = "okx-truncated-order"
    partial_row = {
        **_fill_row(now, order_id=order_id),
        "tradeId": "trade-partial",
        "fillSz": "2",
    }
    complete_rows = [
        partial_row,
        {
            **_fill_row(now + timedelta(seconds=1), order_id=order_id),
            "tradeId": "trade-rest",
            "fillSz": "4",
        },
    ]

    class _TruncatedAccountFillCcxt(_FakeCcxt):
        async def privateGetTradeFillsHistory(self, params: dict[str, Any]) -> dict[str, Any]:
            self.calls.append("fills_targeted" if params.get("ordId") else "fills_account")
            if params.get("ordId"):
                return {"data": complete_rows}
            return {"data": [partial_row]}

    ccxt = _TruncatedAccountFillCcxt(
        fills=complete_rows,
        orders=[
            {
                **_order_row(now, order_id=order_id),
                "accFillSz": "6",
                "sz": "6",
            }
        ],
    )
    try:
        async with get_session_ctx() as session:
            session.add(
                Order(
                    model_name="rule_strategy",
                    execution_mode="paper",
                    symbol="BTC/USDT",
                    side="buy",
                    order_type="market",
                    quantity=0.02,
                    price=60000.0,
                    status="filled",
                    fee=0.12,
                    exchange_order_id=order_id,
                    okx_inst_id="BTC-USDT-SWAP",
                    okx_trade_ids="trade-partial",
                    okx_fill_contracts=2.0,
                    okx_fill_pnl=0.0,
                    okx_sync_status=OKX_SYNC_CONFIRMED,
                    okx_raw_fills={
                        **_confirmed_order_fact(
                            order_id=order_id,
                            inst_id="BTC-USDT-SWAP",
                            quantity=2.0,
                            price=60000.0,
                            fee=0.12,
                        ),
                        "rows": [partial_row],
                        "execution_slippage": {
                            "version": OKX_FILL_MARK_SLIPPAGE_VERSION,
                            "complete": True,
                            "recovery_terminal": False,
                        },
                    },
                    created_at=now,
                    filled_at=now,
                )
            )

        report = await OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=5.0,
            executor_factory=_executor_factory(ccxt),
        ).sync()

        assert report["status"] == "ok"
        assert "fills_history_targeted_incomplete" in report["completed_stages"]
        assert "fills_account" in ccxt.calls
        assert "fills_targeted" in ccxt.calls
        async with get_session_ctx() as session:
            order = (await session.execute(select(Order))).scalar_one()
        assert order.quantity == pytest.approx(0.06)
        assert order.okx_fill_contracts == pytest.approx(6.0)
        assert set(str(order.okx_trade_ids).split(",")) == {"trade-partial", "trade-rest"}
        assert order.okx_raw_fills["base_quantity"] == pytest.approx(0.06)
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_account_discovery_backfills_other_instrument_and_history_only_fill(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "account-discovery-unseen.db")
    now = datetime.now(UTC)
    known_row = _fill_row(now, order_id="known-btc")
    unseen_row = _act_fill_row(now - timedelta(minutes=2), order_id="unseen-act")
    targeted_ids: list[str] = []

    class DiscoveryCcxt(_FakeCcxt):
        async def privateGetTradeFillsHistory(self, params):
            order_id = str(params.get("ordId") or "")
            if order_id:
                targeted_ids.append(order_id)
                return {"data": [row for row in self.fills if row["ordId"] == order_id]}
            # The account page cap omits ACT entirely; orders-history still discovers it.
            return {"data": [known_row]}

    ccxt = DiscoveryCcxt(
        fills=[known_row, unseen_row],
        orders=[
            _order_row(now, order_id="known-btc"),
            _act_order_row(now - timedelta(minutes=2), order_id="unseen-act"),
        ],
        instruments=[_act_instrument_row(), _FakeCcxt().instruments[0]],
    )
    try:
        async with get_session_ctx() as session:
            session.add(
                Order(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="BTC/USDT",
                    side="buy",
                    order_type="market",
                    quantity=0.02,
                    price=60000,
                    status="filled",
                    exchange_order_id="known-btc",
                    created_at=now,
                    filled_at=now,
                )
            )
        service = OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=20,
            executor_factory=_executor_factory(ccxt),
        )
        # Keep an unresolved BTC target without triggering the priority-only early return.
        monkeypatch.setattr(
            order_fact_sync_module, "_prioritized_exchange_order_ids", lambda *a, **k: []
        )
        report = await service.sync()

        assert report["status"] == "ok"
        assert report["backfilled_count"] == 1
        assert "unseen-act" in targeted_ids
        async with get_session_ctx() as session:
            order = (
                await session.execute(select(Order).where(Order.exchange_order_id == "unseen-act"))
            ).scalar_one()
        assert order.quantity == pytest.approx(4)
        assert order.okx_raw_fills["fills_history_confirmed"] is True
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_account_discovery_fill_pull_is_not_filtered_by_local_refresh_symbols(
    tmp_path,
    monkeypatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "account-discovery-symbols.db")
    now = datetime.now(UTC)
    ccxt = _FakeCcxt(
        fills=[_fill_row(now, order_id="known-btc"), _act_fill_row(now, order_id="unseen-act")],
        orders=[_order_row(now, order_id="known-btc"), _act_order_row(now, order_id="unseen-act")],
        instruments=[_act_instrument_row(), _FakeCcxt().instruments[0]],
    )
    try:
        async with get_session_ctx() as session:
            session.add(
                Order(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="BTC/USDT",
                    side="buy",
                    order_type="market",
                    quantity=0.02,
                    price=60000,
                    status="filled",
                    exchange_order_id="known-btc",
                    created_at=now,
                    filled_at=now,
                )
            )
        monkeypatch.setattr(
            order_fact_sync_module, "_prioritized_exchange_order_ids", lambda *a, **k: []
        )
        report = await OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=20,
            executor_factory=_executor_factory(ccxt),
        ).sync()
        assert report["backfilled_count"] == 1
        async with get_session_ctx() as session:
            assert (
                await session.execute(select(Order).where(Order.exchange_order_id == "unseen-act"))
            ).scalar_one().symbol == "ACT/USDT"
    finally:
        await close_db()


def test_account_fill_recovery_prioritizes_old_gaps_without_requerying_verified_orders() -> None:
    now = datetime.now(UTC)
    rows = {
        "new": _order_row(now, order_id="new"),
        "old": _order_row(now - timedelta(hours=1), order_id="old"),
        "zero-cancel": {**_order_row(now), "state": "canceled", "accFillSz": "0"},
    }
    rows["zero-cancel"]["ordId"] = "zero-cancel"
    assert _account_order_fill_recovery_ids([], rows, []) == ["old", "new"]


@pytest.mark.asyncio
@pytest.mark.parametrize("known_order_history", [False, True])
async def test_account_fill_recovery_does_not_starve_missing_orders_with_stored_complete_facts(
    tmp_path,
    monkeypatch,
    known_order_history,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "account-recovery-budget.db")
    now = datetime.now(UTC)
    known_ids = [f"known-{index}" for index in range(6)]
    order_rows = [
        {**_order_row(now - timedelta(hours=1), order_id=order_id), "accFillSz": "2"}
        for order_id in known_ids
    ]
    missing_id = "missing-act"
    order_rows.append(_act_order_row(now, order_id=missing_id))
    complete_fills = [
        OkxNativeFillGroup(
            order_id=order_id,
            trade_ids=(f"trade-{order_id}-a", f"trade-{order_id}-b"),
            inst_id="BTC-USDT-SWAP",
            symbol="BTC/USDT",
            side="buy",
            pos_side="long",
            contracts=2,
            avg_price=60000,
            fee_abs=0.12,
            fill_pnl=0,
            timestamp_ms=now.timestamp() * 1000,
            timestamp=now,
            raw_count=2,
            rows=tuple(
                {
                    **_fill_row(now, order_id=order_id),
                    "tradeId": f"trade-{order_id}-{part}",
                    "fillSz": "1",
                    "fee": "-0.06",
                }
                for part in ("a", "b")
            ),
        )
        for order_id in known_ids
    ]
    missing_fill = OkxNativeFillGroup(
        order_id=missing_id,
        trade_ids=("trade-missing-act",),
        inst_id="ACT-USDT-SWAP",
        symbol="ACT/USDT",
        side="buy",
        pos_side="long",
        contracts=4,
        avg_price=0.00895,
        fee_abs=0.001,
        fill_pnl=0,
        timestamp_ms=now.timestamp() * 1000,
        timestamp=now,
        raw_count=1,
        rows=(_act_fill_row(now, order_id=missing_id),),
    )
    targeted_ids: list[str] = []

    async def fetch_fill_groups(_self, **kwargs):
        ids = list(kwargs.get("order_ids") or [])
        if ids:
            targeted_ids.extend(ids)
            return [fill for fill in [*complete_fills, missing_fill] if fill.order_id in ids]
        return [
            replace(
                fill,
                contracts=1,
                fee_abs=0.06,
                raw_count=1,
                trade_ids=(fill.trade_ids[0],),
                rows=(fill.rows[0],),
                pagination_complete=False,
            )
            for fill in complete_fills
        ]

    monkeypatch.setattr(
        order_fact_sync_module.OkxNativeFactsClient, "fetch_fill_groups", fetch_fill_groups
    )
    monkeypatch.setattr(
        order_fact_sync_module, "_prioritized_exchange_order_ids", lambda *a, **k: []
    )
    ccxt = _FakeCcxt(
        orders=order_rows if known_order_history else [order_rows[-1]],
        instruments=[_act_instrument_row(), _FakeCcxt().instruments[0]],
    )
    try:
        async with get_session_ctx() as session:
            for fill in complete_fills:
                order = Order(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="BTC/USDT",
                    side="buy",
                    order_type="market",
                    quantity=0.02,
                    price=60000,
                    status="filled",
                    exchange_order_id=fill.order_id,
                    created_at=now,
                    filled_at=now,
                )
                OkxOrderFactSyncService._apply_fill_to_order(
                    order,
                    fill,
                    now=now,
                    sync_status=OKX_SYNC_CONFIRMED,
                    contract_size=0.01,
                    contract_size_source="okx_public_instruments",
                )
                session.add(order)
        report = await OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=20,
            executor_factory=_executor_factory(ccxt),
        ).sync()

        assert targeted_ids == [missing_id]
        assert report["status"] == "ok"
        assert report["backfilled_count"] == 1
        assert "stored_complete_order_facts_preserved" in report["completed_stages"]
        assert "account_order_fill_recovery_pending" not in report["deferred_stages"]
        async with get_session_ctx() as session:
            orders = (await session.execute(select(Order))).scalars().all()
        by_id = {order.exchange_order_id: order for order in orders}
        assert by_id[missing_id].okx_fill_contracts == pytest.approx(4)
        for order_id in known_ids:
            assert by_id[order_id].okx_fill_contracts == pytest.approx(2)
            assert by_id[order_id].okx_raw_fills["fills_pagination_complete"] is True
    finally:
        await close_db()


@pytest.mark.parametrize(
    "change",
    [
        "contracts",
        "inst_id",
        "side",
        "pagination",
        "price",
        "observed_contracts",
        "observed_instrument",
        "observed_side",
        "observed_trade_ids",
    ],
)
def test_account_fill_recovery_keeps_genuine_stored_fact_discrepancies(change) -> None:
    now = datetime.now(UTC)
    fill = OkxNativeFillGroup(
        order_id="known",
        trade_ids=("trade-known",),
        inst_id="BTC-USDT-SWAP",
        symbol="BTC/USDT",
        side="buy",
        pos_side="long",
        contracts=2,
        avg_price=60000,
        fee_abs=0.12,
        fill_pnl=0,
        timestamp_ms=now.timestamp() * 1000,
        timestamp=now,
        raw_count=1,
        rows=(_fill_row(now, order_id="known"),),
    )
    order = Order(
        exchange_order_id="known",
        side="buy",
        symbol="BTC/USDT",
        quantity=0.02,
        price=60000,
        status="filled",
    )
    OkxOrderFactSyncService._apply_fill_to_order(
        order,
        fill,
        now=now,
        sync_status=OKX_SYNC_CONFIRMED,
        contract_size=0.01,
        contract_size_source="okx_public_instruments",
    )
    row = {**_order_row(now, order_id="known"), "accFillSz": "2"}
    partial = replace(fill, contracts=1, pagination_complete=False)
    if change == "contracts":
        row["accFillSz"] = "3"
    elif change == "inst_id":
        row["instId"] = "ACT-USDT-SWAP"
    elif change == "side":
        row["side"] = "sell"
    elif change == "pagination":
        order.okx_raw_fills["fills_pagination_complete"] = False
    elif change == "price":
        row["avgPx"] = "60010"
    elif change == "observed_contracts":
        partial = replace(partial, contracts=3)
    elif change == "observed_instrument":
        partial = replace(partial, inst_id="ACT-USDT-SWAP")
    elif change == "observed_side":
        partial = replace(partial, side="sell")
    elif change == "observed_trade_ids":
        partial = replace(partial, trade_ids=("trade-unseen",))
    assert _account_order_fill_recovery_ids([partial], {"known": row}, [order]) == ["known"]


@pytest.mark.parametrize("change", [None, "fee", "trade_id", "status", "pagination"])
def test_complete_stored_fact_covers_only_exact_account_rows_without_order_history(change):
    now = datetime.now(UTC)
    fill = OkxNativeFillGroup(
        order_id="known",
        trade_ids=("trade-known",),
        inst_id="BTC-USDT-SWAP",
        symbol="BTC/USDT",
        side="buy",
        pos_side="long",
        contracts=2,
        avg_price=60000,
        fee_abs=0.12,
        fill_pnl=0,
        timestamp_ms=now.timestamp() * 1000,
        timestamp=now,
        raw_count=1,
        rows=(_fill_row(now, order_id="known"),),
    )
    order = Order(
        exchange_order_id="known",
        side="buy",
        symbol="BTC/USDT",
        quantity=0.02,
        price=60000,
        status="filled",
    )
    OkxOrderFactSyncService._apply_fill_to_order(
        order,
        fill,
        now=now,
        sync_status=OKX_SYNC_CONFIRMED,
        contract_size=0.01,
        contract_size_source="okx_public_instruments",
    )
    observed = replace(fill, pagination_complete=False)
    if change == "fee":
        observed = replace(observed, rows=({**fill.rows[0], "fee": "-0.13"},))
    elif change == "trade_id":
        observed = replace(
            observed, trade_ids=("new-trade",), rows=({**fill.rows[0], "tradeId": "new-trade"},)
        )
    elif change == "status":
        order.status = "partial"
    elif change == "pagination":
        order.okx_raw_fills["fills_pagination_complete"] = False
    assert _account_order_fill_recovery_ids([observed], {}, [order]) == (
        [] if change is None else ["known"]
    )


@pytest.mark.parametrize("order_history", [False, True])
@pytest.mark.parametrize("changed_fee", [False, True])
def test_priority_partial_fill_preserves_only_exact_stored_complete_execution(
    order_history,
    changed_fee,
) -> None:
    now = datetime.now(UTC)
    rows = tuple(
        {
            **_fill_row(now, order_id="known"),
            "tradeId": f"trade-{index}",
            "fillSz": "1",
            "fee": "-0.06",
        }
        for index in range(2)
    )
    complete = OkxNativeFillGroup(
        order_id="known",
        trade_ids=("trade-0", "trade-1"),
        inst_id="BTC-USDT-SWAP",
        symbol="BTC/USDT",
        side="buy",
        pos_side="long",
        contracts=2,
        avg_price=60000,
        fee_abs=0.12,
        fill_pnl=0,
        timestamp_ms=now.timestamp() * 1000,
        timestamp=now,
        raw_count=2,
        rows=rows,
    )
    order = Order(
        id=7,
        exchange_order_id="known",
        side="buy",
        symbol="BTC/USDT",
        quantity=0.02,
        price=60000,
        status="filled",
        created_at=now,
    )
    OkxOrderFactSyncService._apply_fill_to_order(
        order,
        complete,
        now=now,
        sync_status=OKX_SYNC_CONFIRMED,
        contract_size=0.01,
        contract_size_source="okx_public_instruments",
    )
    partial = replace(
        complete,
        contracts=1,
        trade_ids=("trade-0",),
        raw_count=1,
        rows=({**rows[0], "fee": "-0.13"} if changed_fee else rows[0],),
        pagination_complete=False,
    )
    result = OkxOrderFactSyncService(mode="paper")._apply_local_order_facts(
        [order],
        fills=[partial],
        fills_by_order_id={"known": partial},
        order_rows_by_id=(
            {"known": {**_order_row(now, order_id="known"), "accFillSz": "2"}}
            if order_history
            else {}
        ),
        protection_execution_by_order_id={},
        contract_sizes={"BTC-USDT-SWAP": 0.01},
        now=now,
        since=now - timedelta(days=1),
        authoritative_absence_order_ids=set(),
    )
    assert result[1] == (1 if changed_fee else 0)
    assert order.okx_sync_status == OKX_SYNC_CONFIRMED
    assert order.okx_fill_contracts == pytest.approx(2)
    assert order.okx_raw_fills["rows"] == [
        order_fact_sync_module._authoritative_fill_row(row) for row in rows
    ]


def test_shared_decision_receipt_id_cannot_pair_this_order_with_another_orders_row() -> None:
    # An OKX-triggered close shares the entry decision, so its completed-submit
    # receipt names the entry order whose order-history row carries the entry's
    # filled size. Pairing this order's own bounded partial pull with that
    # foreign row reported an exchange-confirmed fill as unverified and paused
    # every new entry.
    now = datetime.now(UTC)
    own_id, receipt_id = "okx-close-own", "okx-entry-receipt"
    rows = tuple(
        {
            **_fill_row(now, order_id=own_id),
            "tradeId": f"trade-{index}",
            "fillSz": "1",
            "fee": "-0.06",
        }
        for index in range(2)
    )
    complete = OkxNativeFillGroup(
        order_id=own_id,
        trade_ids=("trade-0", "trade-1"),
        inst_id="BTC-USDT-SWAP",
        symbol="BTC/USDT",
        side="buy",
        pos_side="long",
        contracts=2,
        avg_price=60000,
        fee_abs=0.12,
        fill_pnl=0,
        timestamp_ms=now.timestamp() * 1000,
        timestamp=now,
        raw_count=2,
        rows=rows,
    )
    order = Order(
        id=24080,
        exchange_order_id=own_id,
        side="buy",
        symbol="BTC/USDT",
        quantity=0.02,
        price=60000,
        status="filled",
        created_at=now,
        decision_id=973608,
    )
    OkxOrderFactSyncService._apply_fill_to_order(
        order,
        complete,
        now=now,
        sync_status=OKX_SYNC_CONFIRMED,
        contract_size=0.01,
        contract_size_source="okx_public_instruments",
    )
    partial = replace(
        complete,
        contracts=1,
        trade_ids=("trade-0",),
        raw_count=1,
        rows=(rows[0],),
        pagination_complete=False,
    )
    decision = AIDecision(
        id=973608,
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action="short",
        confidence=0.5,
        reasoning="test",
        is_paper=True,
        raw_llm_response={
            "decision_state_machine": {
                "stages": [
                    {
                        "stage": "exchange_submit",
                        "status": "passed",
                        "data": {
                            "has_execution_result": True,
                            "status": "filled",
                            "exchange_order_id": receipt_id,
                        },
                    }
                ],
            },
        },
    )

    result = OkxOrderFactSyncService(mode="paper")._apply_local_order_facts(
        [order],
        fills=[partial],
        fills_by_order_id={own_id: partial},
        order_rows_by_id={receipt_id: {**_order_row(now, order_id=receipt_id), "accFillSz": "7.3"}},
        protection_execution_by_order_id={},
        contract_sizes={"BTC-USDT-SWAP": 0.01},
        decisions_by_id={973608: decision},
        now=now,
        since=now - timedelta(days=1),
        authoritative_absence_order_ids=set(),
    )

    assert result[1] == 0
    assert order.okx_sync_status == OKX_SYNC_CONFIRMED
    assert order.okx_fill_contracts == pytest.approx(2)
    assert order.okx_raw_fills["rows"] == [
        order_fact_sync_module._authoritative_fill_row(row) for row in rows
    ]


def test_order_fact_report_prioritizes_blocking_samples() -> None:
    samples = [{"kind": "local_order_stored_fill_already_verified"} for _ in range(20)]
    issue = {"kind": "local_order_incomplete_fill_pull_deferred", "local_order_id": 7}
    selected = order_fact_sync_module._diagnostic_samples([*samples, issue])
    assert selected[0] == issue
    assert len(selected) == 8


@pytest.mark.parametrize("change", [None, "inst_id", "contracts", "generated_order_id"])
def test_fill_refresh_preserves_only_identity_matching_confirmed_protection(change) -> None:
    now = datetime.now(UTC)
    fill = OkxNativeFillGroup(
        order_id="protection",
        trade_ids=("trade-1",),
        inst_id="ACT-USDT-SWAP",
        symbol="ACT/USDT",
        side="buy",
        pos_side="net",
        contracts=4,
        avg_price=0.00895,
        fee_abs=0.001,
        fill_pnl=0,
        timestamp_ms=now.timestamp() * 1000,
        timestamp=now,
        raw_count=1,
        rows=(_act_fill_row(now, order_id="protection"),),
    )
    lifecycle = {
        "lifecycle_complete": True,
        "source_authority": "okx_algo_history_plus_fills_history",
        "generated_order_id": "protection",
        "inst_id": "ACT-USDT-SWAP",
        "close_side": "buy",
        "position_side": "short",
        "contracts": 4,
        "algo_id": "algo-1",
        "reduce_only": True,
    }
    if change is not None:
        lifecycle[change] = 5 if change == "contracts" else "wrong-identity"
    order = Order(
        status="filled",
        exchange_order_id="protection",
        quantity=4,
        okx_raw_fills={
            "fills_history_confirmed": True,
            "base_quantity": 4,
            "protection_execution": lifecycle,
        },
    )
    OkxOrderFactSyncService._apply_fill_to_order(
        order,
        fill,
        now=now,
        sync_status=OKX_SYNC_CONFIRMED,
        contract_size=1,
        contract_size_source="okx_public_instruments",
    )
    assert ("protection_execution" in order.okx_raw_fills) is (change is None)


@pytest.mark.asyncio
@pytest.mark.parametrize("stuck_cursor", [False, True])
async def test_recent_order_sync_requires_all_fill_pages(
    tmp_path, monkeypatch, stuck_cursor
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "recent-many-fills.db")
    now = datetime.now(UTC)
    rows = [
        {
            **_fill_row(now - timedelta(milliseconds=index), order_id="many-fills"),
            "billId": str(1000 - index),
            "tradeId": f"trade-{index}",
            "fillSz": "1",
            "fillPx": str(60000 + index),
        }
        for index in range(205)
    ]

    class PagedCcxt(_FakeCcxt):
        async def privateGetTradeFills(self, params):
            self.calls.append(str(params.get("after") or "first"))
            start = 0
            if params.get("after") and not stuck_cursor:
                start = next(
                    index + 1 for index, row in enumerate(rows) if row["billId"] == params["after"]
                )
            return {"data": rows[start : start + 100]}

    ccxt = PagedCcxt()
    try:
        async with get_session_ctx() as session:
            session.add(
                Order(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="BTC/USDT",
                    side="buy",
                    order_type="market",
                    quantity=2.05,
                    price=60102.0,
                    status="filled",
                    fee=0.0,
                    exchange_order_id="many-fills",
                    created_at=now,
                    filled_at=now,
                )
            )
        report = await OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=5.0,
            priority_only=True,
            executor_factory=_executor_factory(ccxt),
        ).sync()
        async with get_session_ctx() as session:
            order = (await session.execute(select(Order))).scalar_one()
        assert order.quantity == pytest.approx(2.05)
        assert order.price == pytest.approx(60102.0)
        if stuck_cursor:
            assert report["confirmed_count"] == 0
            assert order.okx_sync_status != OKX_SYNC_CONFIRMED
        else:
            assert report["confirmed_count"] == 1
            assert order.okx_fill_contracts == 205.0
            assert len(order.okx_raw_fills["rows"]) == 205
            assert order.okx_raw_fills["fills_pagination_complete"] is True
    finally:
        await close_db()


def test_stored_first_page_is_not_permanently_authoritative() -> None:
    order = SimpleNamespace(
        status="filled",
        exchange_order_id="many-fills",
        okx_inst_id="BTC-USDT-SWAP",
        okx_raw_fills={
            "fills_history_confirmed": True,
            "order_id": "many-fills",
            "inst_id": "BTC-USDT-SWAP",
            "contracts": 100.0,
            "avg_price": 60000.0,
            "trade_ids": [str(index) for index in range(100)],
            "rows": [{"tradeId": str(index)} for index in range(100)],
        },
    )
    assert order_fact_sync_module._order_needs_okx_pull(order) is True
    assert order_fact_sync_module._order_has_authoritative_stored_okx_fill_fact(order) is False
    order.okx_raw_fills["fills_pagination_complete"] = True
    assert order_fact_sync_module._order_has_authoritative_stored_okx_fill_fact(order) is True


@pytest.mark.asyncio
async def test_account_discovery_persists_signed_stop_fill(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "signed-stop-discovery.db")
    now = datetime.now(UTC)
    order_id = "new-stop-close"
    filled = {
        **_fill_row(now, order_id=order_id),
        "side": "sell",
        "fillPx": "59400",
        "fillPnl": "-12",
        "_bb_okx_credential_scope": "paper-signing-key",
    }
    algo = {
        "algoId": "stop-protection",
        "ordId": "another-child",
        "ordIdList": ["another-child", order_id],
        "instId": "BTC-USDT-SWAP",
        "side": "sell",
        "posSide": "long",
        "state": "effective",
        "reduceOnly": "true",
        "actualSide": "sl",
        "slTriggerPx": "60000",
        "triggerTime": _ms(now - timedelta(seconds=1)),
        "_bb_okx_credential_scope": "paper-signing-key",
    }

    class StopHistoryCcxt(_FakeCcxt):
        async def privateGetTradeOrdersAlgoHistory(self, params):
            return {"data": [algo] if params.get("ordType") == "oco" else []}

    ccxt = StopHistoryCcxt(
        fills=[filled],
        orders=[
            {
                **_order_row(now, order_id=order_id),
                "side": "sell",
                "posSide": "long",
                "accFillSz": "2",
                "avgPx": "59400",
            }
        ],
    )
    try:
        report = await OkxOrderFactSyncService(
            mode="paper",
            executor_factory=_executor_factory(ccxt),
        ).sync()

        assert "protection_algo_history" in report["completed_stages"]
        async with get_session_ctx() as session:
            order = (
                await session.execute(select(Order).where(Order.exchange_order_id == order_id))
            ).scalar_one()
            protection = order.okx_raw_fills["protection_execution"]
            assert protection["stop_loss_slippage_credential_scope"] == "paper-signing-key"
            assert protection["stop_loss_slippage_pct"] == pytest.approx(1.0)
    finally:
        await close_db()


@pytest.mark.asyncio
@pytest.mark.parametrize("matching_scope", [True, False])
async def test_account_discovery_recovers_signed_stop_outside_recent_fill_pages(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    matching_scope: bool,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "historical-signed-stop.db")
    now = datetime.now(UTC)
    old = now - timedelta(hours=36)
    order_id = "historical-stop-close"
    filled = {
        **_fill_row(old, order_id=order_id),
        "side": "sell",
        "fillPx": "59400",
        "fillPnl": "-12",
    }
    signed_fill = {
        **filled,
        "_bb_okx_credential_scope": "same-key" if matching_scope else "another-key",
    }
    algo = {
        "algoId": "historical-stop",
        "ordIdList": [order_id],
        "instId": "BTC-USDT-SWAP",
        "side": "sell",
        "posSide": "long",
        "state": "effective",
        "reduceOnly": "true",
        "actualSide": "sl",
        "slTriggerPx": "60000",
        "triggerTime": _ms(old - timedelta(seconds=1)),
        "_bb_okx_credential_scope": "same-key",
    }

    class HistoricalStopCcxt(_FakeCcxt):
        async def privateGetTradeFills(self, params):
            return {"data": [row for row in self.fills if row["ordId"] != order_id]}

        async def privateGetTradeOrdersAlgoHistory(self, params):
            return {"data": [algo] if params.get("ordType") == "oco" else []}

    service = OkxOrderFactSyncService(
        mode="paper",
        limit=1,
        phase3_order_sync_start=now - timedelta(days=7),
        executor_factory=_executor_factory(
            HistoricalStopCcxt(
                fills=[signed_fill, _fill_row(now, order_id="recent-fill")],
            )
        ),
    )
    async with get_session_ctx() as session:
        stop = Order(
            model_name="ensemble_trader",
            execution_mode="paper",
            order_type="market",
            created_at=old,
        )
        service._apply_fill_to_order(
            stop,
            order_fact_sync_module.group_okx_native_fill_rows([filled])[0],
            now=old,
            sync_status=OKX_SYNC_CONFIRMED,
            contract_size=0.01,
            contract_size_source="okx_public_instruments",
        )
        session.add(stop)
        session.add(
            Order(
                model_name="ensemble_trader",
                execution_mode="paper",
                symbol="BTC/USDT",
                side="buy",
                order_type="market",
                quantity=0.02,
                price=60000.0,
                status="filled",
                fee=0.0,
                exchange_order_id="recent-fill",
                created_at=now,
                filled_at=now,
            )
        )

    try:
        report = await service.sync()
        assert "priority_order_facts_persisted" in report["completed_stages"]
        assert "stop_fill_history_recovery" in report["completed_stages"]
        async with get_session_ctx() as session:
            order = (
                await session.execute(select(Order).where(Order.exchange_order_id == order_id))
            ).scalar_one()
            assert order.quantity == pytest.approx(0.02)
            assert order.price == pytest.approx(59400.0)
            assert order.okx_fill_pnl == pytest.approx(-12.0)
            assert order.fee == pytest.approx(0.12)
            execution = order.okx_raw_fills.get("protection_execution")
            if matching_scope:
                assert execution["stop_loss_slippage_credential_scope"] == "same-key"
                assert execution["stop_loss_slippage_pct"] == pytest.approx(1.0)
            else:
                assert execution is None
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_recovery_order_continues_through_protection_history(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "order-fact-recovery-stages.db")
    now = datetime.now(UTC)
    order_id = "okx-recovery-order"
    ccxt = _FakeCcxt(
        fills=[_fill_row(now, order_id=order_id)],
        orders=[_order_row(now, order_id=order_id)],
    )
    try:
        report = await OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=5.0,
            recovery_order_ids=(order_id,),
            executor_factory=_executor_factory(ccxt),
        ).sync()

        assert "protection" in ccxt.calls
        assert report["source"] == "okx_native_orders_and_fills"
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_protection_history_can_complete_after_legacy_stage_budget(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "protection-history-stage-budget.db")

    async def fetch_protection_history_after_legacy_budget(
        _client: Any,
        **_kwargs: Any,
    ) -> list[dict[str, Any]]:
        await asyncio.sleep(1.6)
        return []

    monkeypatch.setattr(
        order_fact_sync_module.OkxNativeFactsClient,
        "fetch_protection_algo_history_rows",
        fetch_protection_history_after_legacy_budget,
    )
    try:
        report = await OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=6.0,
            executor_factory=_executor_factory(_FakeCcxt()),
        ).sync()

        assert "protection_algo_history" in report["completed_stages"]
        assert "protection_algo_history" not in report["deferred_stages"]
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_stored_fact_fallback_recovers_confirmed_protection_position(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "stored-protection-recovery.db")
    now = datetime.now(UTC)
    entry_order_id = "stored-entry"
    close_order_id = "stored-protection-close"
    try:
        async with get_session_ctx() as session:
            position = Position(
                model_name="ensemble_trader",
                execution_mode="paper",
                symbol="ETH/USDT",
                side="long",
                quantity=0.5,
                entry_price=1900.0,
                current_price=1920.0,
                is_open=False,
                closed_at=now - timedelta(minutes=10),
                okx_inst_id="ETH-USDT-SWAP",
                entry_exchange_order_id=entry_order_id,
                close_exchange_order_id="okx_orphan_quarantine:5721",
                settlement_status="settlement_quarantined",
                current_management_contract={
                    "original_entry_order_ids": [entry_order_id],
                    "protection_orders": [
                        {"algo_id": "stored-protection-algo", "reduce_only": True}
                    ],
                },
            )
            close_order = Order(
                model_name="okx_authoritative_sync",
                execution_mode="paper",
                symbol="ETH/USDT",
                side="sell",
                order_type="market",
                quantity=0.5,
                price=1930.0,
                status="filled",
                fee=0.2,
                exchange_order_id=close_order_id,
                filled_at=now,
                okx_inst_id="ETH-USDT-SWAP",
                okx_fill_pnl=15.0,
                okx_sync_status=OKX_SYNC_CONFIRMED,
                okx_raw_fills={
                    "fills_history_confirmed": True,
                    "order_id": close_order_id,
                    "base_quantity": 0.5,
                    "protection_execution": {
                        "lifecycle_complete": True,
                        "source_authority": "okx_algo_history_plus_fills_history",
                        "generated_order_id": close_order_id,
                        "algo_id": "stored-protection-algo",
                        "inst_id": "ETH-USDT-SWAP",
                        "position_side": "long",
                        "close_side": "sell",
                        "reduce_only": True,
                    },
                },
                created_at=now,
            )
            session.add_all([position, close_order])

        since = now - timedelta(days=1)
        report = await OkxOrderFactSyncService(
            mode="paper",
            executor_factory=_executor_factory(_FakeCcxt()),
        )._sync_from_stored_facts(
            since=since,
            since_naive=since.replace(tzinfo=None),
            started_at=now,
            completed_stages=[],
            deferred_stages=["initialize"],
            stage_errors=[],
            pull_error="test OKX initialization failure",
            initial_confirmed_count=0,
            initial_samples=[],
        )

        async with get_session_ctx() as session:
            recovered = (
                await session.execute(select(Position).where(Position.symbol == "ETH/USDT"))
            ).scalar_one()
        assert report["status"] == "degraded"
        assert report["position_lifecycle_recovered_count"] == 1
        assert recovered.close_exchange_order_id == close_order_id
        assert recovered.settlement_status == "settlement_quarantined"
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_order_fact_sync_timeout_defers_without_marking_missing_fill_unverified(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "order-fact-timeout.db")
    now = datetime.now(UTC)
    cancelled = asyncio.Event()

    class _SlowCcxt(_FakeCcxt):
        async def privateGetTradeFillsHistory(self, _params):
            self.calls.append("fills")
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

    ccxt = _SlowCcxt()
    try:
        async with get_session_ctx() as session:
            session.add(
                Order(
                    model_name="rule_strategy",
                    execution_mode="paper",
                    symbol="BTC/USDT",
                    side="buy",
                    order_type="market",
                    quantity=0.02,
                    price=60000.0,
                    status="filled",
                    fee=0.0,
                    exchange_order_id="slow-order-1",
                    created_at=now,
                    filled_at=now,
                )
            )

        service = OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=0.5,
            executor_factory=_executor_factory(ccxt),
        )
        report = await asyncio.wait_for(service.sync(), timeout=2.0)

        assert cancelled.is_set()
        assert report["status"] == "deferred"
        assert "fills_history_account" in report["deferred_stages"]
        assert report["unverified_count"] == 0
        async with get_session_ctx() as session:
            order = (await session.execute(select(Order))).scalar_one()
        assert order.okx_sync_status is None
    finally:
        await close_db()


def test_fill_deduplication_keeps_complete_cumulative_order_fact() -> None:
    partial = OkxNativeFillGroup(
        order_id="order-1",
        trade_ids=("fill-1",),
        inst_id="BTC-USDT-SWAP",
        symbol="BTC/USDT",
        side="sell",
        pos_side="net",
        contracts=1.0,
        avg_price=60000.0,
        fee_abs=0.01,
        fill_pnl=0.0,
        timestamp_ms=1_000.0,
        timestamp=datetime.fromtimestamp(1, tz=UTC),
        raw_count=1,
    )
    complete = OkxNativeFillGroup(
        order_id="order-1",
        trade_ids=("fill-1", "fill-2"),
        inst_id="BTC-USDT-SWAP",
        symbol="BTC/USDT",
        side="sell",
        pos_side="net",
        contracts=2.0,
        avg_price=60001.0,
        fee_abs=0.02,
        fill_pnl=0.5,
        timestamp_ms=2_000.0,
        timestamp=datetime.fromtimestamp(2, tz=UTC),
        raw_count=2,
    )

    assert _dedupe_fills_by_order_id([partial, complete]) == [complete]


def test_targeted_fill_queries_prioritize_unconfirmed_recent_fill_over_slippage_refresh() -> None:
    now = datetime.now(UTC)
    recent = SimpleNamespace(
        exchange_order_id="recent-generic",
        filled_at=now,
        created_at=now,
        okx_raw_fills={"execution_result_confirmed": True},
    )
    incomplete_slippage = SimpleNamespace(
        exchange_order_id="older-slippage-gap",
        okx_inst_id="BTC-USDT-SWAP",
        filled_at=now - timedelta(days=3),
        created_at=now - timedelta(days=3),
        okx_raw_fills={
            "fills_history_confirmed": True,
            "order_id": "older-slippage-gap",
            "trade_ids": ["trade-older-slippage-gap"],
            "inst_id": "BTC-USDT-SWAP",
            "contracts": 2.0,
            "avg_price": 60000.0,
            "execution_slippage": {
                "version": OKX_FILL_MARK_SLIPPAGE_VERSION,
                "complete": False,
                "recovery_terminal": False,
            },
        },
    )

    assert _prioritized_exchange_order_ids(
        [recent, incomplete_slippage],
        limit=1,
    ) == ["recent-generic"]


def test_targeted_fill_query_uses_history_outside_okx_recent_retention() -> None:
    now = datetime.now(UTC)
    recent = SimpleNamespace(
        exchange_order_id="recent-order",
        filled_at=now - timedelta(hours=2),
        created_at=now - timedelta(hours=2),
    )
    old = SimpleNamespace(
        exchange_order_id="old-order",
        filled_at=now - timedelta(days=4),
        created_at=now - timedelta(days=4),
    )

    assert not _target_fill_query_requires_historical(
        ["recent-order"],
        orders=[recent, old],
        now=now,
    )
    assert _target_fill_query_requires_historical(
        ["old-order"],
        orders=[recent, old],
        now=now,
    )
    assert _target_fill_query_requires_historical(
        ["explicit-recovery-without-local-row"],
        orders=[recent, old],
        now=now,
    )


@pytest.mark.asyncio
async def test_old_targeted_fill_recovers_from_okx_historical_endpoint(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "old-targeted-historical-fill.db")
    now = datetime.now(UTC)
    filled_at = now - timedelta(days=4)
    order_id = "historical-fill-order"
    ccxt = _HistoricalOnlyTargetCcxt(
        fills=[_fill_row(filled_at, order_id=order_id)],
    )
    try:
        async with get_session_ctx() as session:
            session.add(
                Order(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="BTC/USDT",
                    side="buy",
                    order_type="market",
                    quantity=0.02,
                    price=60000.0,
                    status="filled",
                    fee=0.0,
                    exchange_order_id=order_id,
                    created_at=filled_at,
                    filled_at=filled_at,
                )
            )

        report = await OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=3.0,
            priority_only=True,
            executor_factory=_executor_factory(ccxt),
        ).sync()

        async with get_session_ctx() as session:
            order = (await session.execute(select(Order))).scalar_one()
        assert ccxt.calls[0] == "fills_historical_targeted"
        assert "fills_recent_targeted" not in ccxt.calls
        assert report["status"] == "ok"
        assert report["confirmed_count"] == 1
        assert report["unverified_count"] == 0
        assert order.okx_sync_status == OKX_SYNC_CONFIRMED
        assert order.okx_raw_fills["fills_history_confirmed"] is True
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_priority_sync_recovers_confirmed_entry_receipt_without_local_order(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "priority-missing-entry-order.db")
    decision, _order, fill, now = _interrupted_confirmed_entry()
    decision.was_executed = False
    decision.created_at = now
    decision.raw_llm_response = {
        **decision.raw_llm_response,
        "execution_result": {
            "exchange_confirmed": True,
            "status": "filled",
            "exchange_order_id": fill.order_id,
        },
    }
    ccxt = _FakeCcxt(fills=[dict(row) for row in fill.rows])
    try:
        async with get_session_ctx() as session:
            session.add(decision)
        service = OkxOrderFactSyncService(
            mode="paper",
            priority_only=True,
            executor_factory=_executor_factory(ccxt),
        )

        report = await service.sync()

        assert report["status"] == "ok"
        assert report["backfilled_count"] == 1
        assert "recovery_order_facts_persisted" in report["completed_stages"]
        async with get_session_ctx() as session:
            stored_order = (await session.execute(select(Order))).scalar_one()
            stored_decision = await session.get(AIDecision, decision.id)
            assert stored_order.exchange_order_id == fill.order_id
            assert stored_order.decision_id == decision.id
            assert stored_decision.was_executed is True
            assert (
                stored_decision.raw_llm_response["execution_result"]["exchange_confirmed"] is True
            )

        second = await service.sync()
        assert second["backfilled_count"] == 0
        async with get_session_ctx() as session:
            assert len((await session.execute(select(Order))).scalars().all()) == 1
    finally:
        await close_db()


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmed,status", [(False, "filled"), (True, "rejected")])
async def test_priority_sync_does_not_promote_unconfirmed_entry_receipt(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    confirmed: bool,
    status: str,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "priority-unconfirmed-entry.db")
    decision, _order, fill, now = _interrupted_confirmed_entry()
    decision.was_executed = False
    decision.created_at = now
    decision.raw_llm_response = {
        **decision.raw_llm_response,
        "execution_result": {
            "exchange_confirmed": confirmed,
            "status": status,
            "exchange_order_id": fill.order_id,
        },
    }
    ccxt = _FakeCcxt(fills=[dict(row) for row in fill.rows])
    try:
        async with get_session_ctx() as session:
            session.add(decision)
        report = await OkxOrderFactSyncService(
            mode="paper",
            priority_only=True,
            executor_factory=_executor_factory(ccxt),
        ).sync()
        assert report["completed_stages"] == ["priority_queue_idle"]
        assert ccxt.calls == []
        async with get_session_ctx() as session:
            assert (await session.execute(select(Order))).scalars().all() == []
            assert (await session.get(AIDecision, decision.id)).was_executed is False
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_priority_only_sync_is_idle_without_pending_local_order(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "priority-only-idle.db")
    ccxt = _FakeCcxt()
    try:
        report = await OkxOrderFactSyncService(
            mode="paper",
            priority_only=True,
            executor_factory=_executor_factory(ccxt),
        ).sync()

        assert report["status"] == "ok"
        assert report["source"] == "okx_native_order_priority_sync"
        assert report["completed_stages"] == ["priority_queue_idle"]
        assert ccxt.calls == []
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_recovery_order_id_backfills_okx_only_fill_before_account_history(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "targeted-recovery-fast-lane.db")
    now = datetime.now(UTC)
    recovery_order_id = "3785286327831597056"
    ccxt = _SlowAccountFastTargetCcxt(
        fills=[_act_fill_row(now, order_id=recovery_order_id)],
        orders=[_act_order_row(now, order_id=recovery_order_id)],
        instruments=[_act_instrument_row()],
    )
    try:
        report = await OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=2.0,
            priority_only=True,
            recovery_order_ids=[recovery_order_id],
            executor_factory=_executor_factory(ccxt),
        ).sync()

        async with get_session_ctx() as session:
            order = (await session.execute(select(Order))).scalar_one()
        assert ccxt.calls[0] == "fills_targeted"
        assert "fills_account" not in ccxt.calls
        assert "recovery_order_facts_persisted" in report["completed_stages"]
        assert report["backfilled_count"] == 1
        assert report["status"] == "ok"
        assert report["deferred_stages"] == []
        assert report["recovery_order_ids_pending"] == []
        assert "priority_queue_complete" in report["completed_stages"]
        assert order.exchange_order_id == recovery_order_id
        assert order.model_name == "okx_authoritative_sync"
        assert order.decision_id is None
        assert order.okx_raw_fills["contract_size_verified"] is True
    finally:
        await close_db()


def test_order_fact_sync_keeps_all_explicit_recovery_ids() -> None:
    order_ids = [f"recovery-{index}" for index in range(9)]

    service = OkxOrderFactSyncService(
        mode="paper",
        priority_only=True,
        recovery_order_ids=order_ids,
    )

    assert service.recovery_order_ids == tuple(order_ids)


@pytest.mark.asyncio
async def test_explicit_recovery_order_uses_historical_fills_for_recent_large_order(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "targeted-recovery-historical-fill.db")
    now = datetime.now(UTC)
    recovery_order_id = "3785286327831597058"
    ccxt = _HistoricalOnlyTargetCcxt(
        fills=[
            {
                **_fill_row(now, order_id=recovery_order_id),
                "fillSz": "6",
                "tradeId": "trade-full-recovery",
            }
        ],
        orders=[_order_row(now, order_id=recovery_order_id)],
    )
    try:
        async with get_session_ctx() as session:
            session.add(
                Order(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="BTC/USDT",
                    side="buy",
                    order_type="market",
                    quantity=0.02,
                    price=60000.0,
                    status="filled",
                    fee=0.12,
                    exchange_order_id=recovery_order_id,
                    okx_inst_id="BTC-USDT-SWAP",
                    okx_fill_contracts=2.0,
                    okx_fill_pnl=0.0,
                    okx_sync_status=OKX_SYNC_CONFIRMED,
                    okx_raw_fills={
                        **_confirmed_order_fact(
                            order_id=recovery_order_id,
                            inst_id="BTC-USDT-SWAP",
                            quantity=2.0,
                            price=60000.0,
                            fee=0.12,
                        ),
                        "rows": [],
                    },
                    created_at=now,
                    filled_at=now,
                )
            )

        report = await OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=5.0,
            recovery_order_ids=(recovery_order_id,),
            executor_factory=_executor_factory(ccxt),
        ).sync()

        assert report["confirmed_count"] == 1
        assert ccxt.calls[0] == "fills_historical_targeted"
        async with get_session_ctx() as session:
            order = (await session.execute(select(Order))).scalar_one()
        assert order.quantity == pytest.approx(0.06)
        assert order.okx_fill_contracts == pytest.approx(6.0)
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_recovery_checks_order_state_even_after_confirming_target_fill(
    tmp_path,
    monkeypatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "targeted-recovery-terminal-state.db")
    now = datetime.now(UTC)
    order_id = "3785286327831597056"

    class TargetOnlyOrderHistory(_FakeCcxt):
        async def privateGetTradeOrdersHistory(self, params):
            if not params.get("ordId"):
                return {"data": []}
            return await super().privateGetTradeOrdersHistory(params)

    ccxt = TargetOnlyOrderHistory(
        fills=[_act_fill_row(now, order_id=order_id)],
        orders=[
            {
                **_act_order_row(now, order_id=order_id),
                "state": "canceled",
                "ordType": "ioc",
                "sz": "10",
                "accFillSz": "4",
            }
        ],
        instruments=[_act_instrument_row()],
    )
    try:
        await OkxOrderFactSyncService(
            mode="paper",
            recovery_order_ids=[order_id],
            executor_factory=_executor_factory(ccxt),
        ).sync()
        async with get_session_ctx() as session:
            order = (await session.execute(select(Order))).scalar_one()
            assert order.status == "partial"
            assert order.okx_state == "canceled"
            assert order.okx_fill_contracts == 4
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_recovery_order_id_defers_without_public_contract_size(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "targeted-recovery-no-contract.db")
    now = datetime.now(UTC)
    recovery_order_id = "3785286327831597057"
    ccxt = _SlowAccountFastTargetCcxt(
        fills=[_act_fill_row(now, order_id=recovery_order_id)],
        instruments=[],
    )
    try:
        report = await OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=2.0,
            priority_only=True,
            recovery_order_ids=[recovery_order_id],
            executor_factory=_executor_factory(ccxt),
        ).sync()

        async with get_session_ctx() as session:
            orders = list((await session.execute(select(Order))).scalars().all())
        assert orders == []
        assert report["backfilled_count"] == 0
        assert report["contract_size_deferred_count"] == 1
        assert report["status"] == "deferred"
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_targeted_recent_fill_is_persisted_before_slow_account_history(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "targeted-fill-fast-lane.db")
    now = datetime.now(UTC)
    ccxt = _SlowAccountFastTargetCcxt(
        fills=[_act_fill_row(now, order_id="act-fast-lane")],
        orders=[_act_order_row(now, order_id="act-fast-lane")],
        instruments=[_act_instrument_row()],
    )
    try:
        async with get_session_ctx() as session:
            session.add(
                Order(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="ACT/USDT",
                    side="buy",
                    order_type="market",
                    quantity=4.0,
                    price=0.00895,
                    status="filled",
                    fee=0.001,
                    exchange_order_id="act-fast-lane",
                    okx_inst_id="ACT-USDT-SWAP",
                    okx_fill_contracts=4.0,
                    okx_fill_pnl=0.0,
                    okx_sync_status=OKX_SYNC_EXECUTION_RESULT_CONFIRMED,
                    okx_raw_fills={
                        "fills_history_confirmed": False,
                        "execution_result_confirmed": True,
                        "order_id": "act-fast-lane",
                        "trade_ids": ["trade-act-fast-lane"],
                        "inst_id": "ACT-USDT-SWAP",
                        "contracts": 4.0,
                        "avg_price": 0.00895,
                        "fee_abs": 0.001,
                        "fill_pnl": 0.0,
                        "contract_size": 1.0,
                        "contract_size_verified": True,
                        "contract_size_source": "okx_public_instruments",
                        "base_quantity": 4.0,
                    },
                    created_at=now,
                    filled_at=now,
                )
            )

        service = OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=0.8,
            priority_only=True,
            executor_factory=_executor_factory(ccxt),
        )
        slippage_refresh_called = False

        async def blocked_slippage_refresh() -> tuple[int, list[dict[str, Any]]]:
            nonlocal slippage_refresh_called
            slippage_refresh_called = True
            await asyncio.Event().wait()
            return 0, []

        monkeypatch.setattr(
            service,
            "_refresh_stored_slippage_from_rows",
            blocked_slippage_refresh,
        )

        report = await service.sync()

        async with get_session_ctx() as session:
            order = (await session.execute(select(Order))).scalar_one()
        assert slippage_refresh_called is False
        assert ccxt.calls[0] == "fills_targeted"
        assert "fills_account" not in ccxt.calls
        assert "account_history_after_priority_fast_lane" in report["deferred_stages"]
        assert report["confirmed_count"] == 1
        assert order.okx_sync_status == OKX_SYNC_CONFIRMED
        assert order.okx_raw_fills["fills_history_confirmed"] is True
    finally:
        await close_db()


@pytest.mark.asyncio
@pytest.mark.parametrize("action,exit_progress", [("long", False), ("close_short", True)])
@pytest.mark.parametrize("already_confirmed", [False, True])
async def test_completed_submit_stage_recovers_only_unconfirmed_execution(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    exit_progress: bool,
    already_confirmed: bool,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "completed-submit-fill-recovery.db")
    now = datetime.now(UTC)
    ccxt = _SlowAccountFastTargetCcxt(
        fills=[_fill_row(now, order_id="okx-timeout-fill")],
        orders=[_order_row(now, order_id="okx-timeout-fill")],
    )
    try:
        async with get_session_ctx() as session:
            decision = AIDecision(
                model_name="ensemble_trader",
                symbol="BTC/USDT",
                action=action,
                confidence=0.5,
                reasoning="test",
                is_paper=True,
                was_executed=already_confirmed,
                execution_reason="exchange confirmed" if already_confirmed else "outer timeout",
                raw_llm_response={
                    "decision_state_machine": {
                        "current_stage": "local_sync" if already_confirmed else "exchange_submit",
                        "current_status": "completed" if already_confirmed else "failed",
                        "stages": [
                            {
                                "stage": "exchange_submit",
                                "status": "passed",
                                "data": {
                                    "has_execution_result": True,
                                    "status": "filled",
                                    "exchange_order_id": "okx-timeout-fill",
                                },
                            },
                            {
                                "stage": "local_sync" if already_confirmed else "exchange_submit",
                                "status": "completed" if already_confirmed else "failed",
                                "data": {} if already_confirmed else {"error_type": "cancelled"},
                            },
                        ],
                    },
                    "execution_result": {
                        "source": "exchange_confirmed"
                        if already_confirmed
                        else "exchange_not_confirmed",
                        "status": "filled" if already_confirmed else "rejected",
                        "exchange_confirmed": already_confirmed,
                        "exchange_order_id": "okx-timeout-fill" if already_confirmed else None,
                        "raw_response": {"protection_submission": {"state": "confirmed"}},
                    },
                    "trade_recommendation_contract": {"execution": {"status": "pending"}},
                },
            )
            session.add(decision)
            await session.flush()
            session.add(
                Order(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="BTC/USDT",
                    side="buy",
                    order_type="market",
                    quantity=0.0,
                    price=0.0,
                    status="rejected",
                    decision_id=decision.id,
                    exchange_order_id=None,
                    created_at=now,
                    filled_at=now,
                )
            )

        report = await OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=0.8,
            executor_factory=_executor_factory(ccxt),
        ).sync()

        async with get_session_ctx() as session:
            order = (await session.execute(select(Order))).scalar_one()
            recovered_decision = (
                await session.execute(select(AIDecision).where(AIDecision.id == order.decision_id))
            ).scalar_one()
        assert ccxt.calls[0] == "fills_targeted"
        assert "fills_account" not in ccxt.calls
        assert report["confirmed_count"] == 1
        assert report["samples"][0]["kind"] == (
            "local_order_confirmed"
            if already_confirmed
            else "local_order_confirmed_from_completed_submit_stage"
        )
        assert order.status == "filled"
        assert order.exchange_order_id == "okx-timeout-fill"
        assert order.quantity == pytest.approx(0.02)
        assert order.okx_sync_status == OKX_SYNC_CONFIRMED
        assert recovered_decision.was_executed is True
        assert recovered_decision.raw_llm_response["execution_result"]["exchange_confirmed"] is True
        raw = recovered_decision.raw_llm_response
        if already_confirmed:
            assert recovered_decision.execution_reason == "exchange confirmed"
            assert raw["execution_result"]["source"] == "exchange_confirmed"
            assert raw["decision_state_machine"]["current_stage"] == "local_sync"
            assert "completed_submit_fill_recovery" not in raw
            return
        assert raw["execution_result"]["exit_progress"] is exit_progress
        assert (
            raw["execution_result"]["raw_response"]["protection_submission"]["state"] == "confirmed"
        )
        assert raw["trade_recommendation_contract"]["execution"]["exit_progress"] is exit_progress
        assert raw["decision_state_machine"]["current_stage"] == "exchange_confirm"
        assert raw["decision_state_machine"]["current_status"] == "completed"
        assert (
            recovered_decision.raw_llm_response["completed_submit_fill_recovery"][
                "exchange_order_id"
            ]
            == "okx-timeout-fill"
        )
    finally:
        await close_db()


def test_contract_catalog_keeps_only_public_specification() -> None:
    catalog = _build_contract_size_catalog(
        public_sizes={"BTC-USDT-SWAP": 0.01},
    )

    assert catalog["BTC-USDT-SWAP"] == pytest.approx(0.01)


def test_orders_history_complete_execution_is_confirmed_without_fills_history() -> None:
    now = datetime.now(UTC)
    order_id = "orders-history-only"
    order = Order(
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="BTC/USDT",
        side="buy",
        order_type="market",
        quantity=0.02,
        price=60000.0,
        status="filled",
        exchange_order_id=order_id,
        okx_inst_id="BTC-USDT-SWAP",
        created_at=now,
        filled_at=now,
    )
    row = {
        "ordId": order_id,
        "instId": "BTC-USDT-SWAP",
        "side": "buy",
        "posSide": "net",
        "state": "filled",
        "accFillSz": "2",
        "avgPx": "60001.25",
        "fee": "-0.012",
        "pnl": "0",
        "tradeId": "orders-history-trade",
        "fillTime": str(int(now.timestamp() * 1000)),
    }

    confirmed, unverified, _skipped, deferred, samples = OkxOrderFactSyncService(
        mode="paper"
    )._apply_local_order_facts(
        [order],
        fills=[],
        fills_by_order_id={},
        order_rows_by_id={order_id: row},
        protection_execution_by_order_id={},
        contract_sizes={"BTC-USDT-SWAP": 0.01},
        now=now,
        since=now - timedelta(minutes=1),
        authoritative_absence_order_ids={order_id},
    )

    assert (confirmed, unverified, deferred) == (1, 0, 0)
    assert samples[0]["kind"] == "local_order_confirmed_from_order_history_detail"
    assert order.quantity == pytest.approx(0.02)
    assert order.price == pytest.approx(60001.25)
    assert order.fee == pytest.approx(0.012)
    assert order.okx_fill_pnl == pytest.approx(0.0)
    assert order.okx_sync_status == OKX_SYNC_ORDER_DETAIL_CONFIRMED
    assert order.okx_raw_fills["source"] == "okx_order_detail"
    assert order.okx_raw_fills["order_detail_confirmed"] is True
    assert order.okx_raw_fills["fills_history_confirmed"] is False
    assert order.okx_raw_fills["execution_result_confirmed"] is False
    assert order.okx_raw_fills["pnl_source"] == "pnl"
    assert "execution_slippage" not in order.okx_raw_fills


def test_orders_history_missing_execution_fields_stays_unverified() -> None:
    now = datetime.now(UTC)
    order_id = "orders-history-incomplete"
    order = Order(
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="BTC/USDT",
        side="buy",
        order_type="market",
        quantity=0.02,
        price=60000.0,
        status="filled",
        exchange_order_id=order_id,
        okx_inst_id="BTC-USDT-SWAP",
        created_at=now,
        filled_at=now,
    )
    row = {
        "ordId": order_id,
        "instId": "BTC-USDT-SWAP",
        "side": "buy",
        "state": "filled",
    }

    confirmed, unverified, _skipped, deferred, samples = OkxOrderFactSyncService(
        mode="paper"
    )._apply_local_order_facts(
        [order],
        fills=[],
        fills_by_order_id={},
        order_rows_by_id={order_id: row},
        protection_execution_by_order_id={},
        contract_sizes={"BTC-USDT-SWAP": 0.01},
        now=now,
        since=now - timedelta(minutes=1),
        authoritative_absence_order_ids={order_id},
    )

    assert (confirmed, unverified, deferred) == (0, 1, 0)
    assert samples[0]["kind"] == "local_filled_unverified"
    assert order.okx_sync_status == OKX_SYNC_UNVERIFIED


def test_stored_fill_cannot_recover_missing_raw_contracts_from_local_columns() -> None:
    now = datetime.now(UTC)
    order = Order(
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="ACT/USDT",
        side="buy",
        order_type="market",
        quantity=4.0,
        price=0.00895,
        status="filled",
        exchange_order_id="act-local-only",
        okx_inst_id="ACT-USDT-SWAP",
        okx_fill_contracts=4.0,
        okx_sync_status=OKX_SYNC_CONFIRMED,
        okx_raw_fills={
            "fills_history_confirmed": True,
            "order_id": "act-local-only",
            "trade_ids": ["trade-act-local-only"],
            "inst_id": "ACT-USDT-SWAP",
        },
    )

    changed = _repair_stored_fill_contract_size_from_instruments(
        order,
        contract_sizes={"ACT-USDT-SWAP": 1.0},
        now=now,
    )

    assert changed is False
    assert order.okx_raw_fills.get("contract_size_verified") is not True


def test_public_contract_spec_repairs_account_derived_order_quantity() -> None:
    now = datetime.now(UTC)
    order = Order(
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="ACT/USDT",
        side="buy",
        order_type="market",
        quantity=40.0,
        price=0.00895,
        status="filled",
        exchange_order_id="act-order-1",
        okx_inst_id="ACT-USDT-SWAP",
        okx_fill_contracts=4.0,
        okx_sync_status=OKX_SYNC_CONFIRMED,
        okx_raw_fills={
            "fills_history_confirmed": True,
            "order_id": "act-order-1",
            "trade_ids": ["trade-act-order-1"],
            "inst_id": "ACT-USDT-SWAP",
            "contracts": 4.0,
            "avg_price": 0.00895,
            "contract_size": 10.0,
            "contract_size_verified": True,
            "contract_size_source": "okx_account_position_history_pnl_fill_crosscheck",
            "base_quantity": 40.0,
        },
    )

    changed = _repair_stored_fill_contract_size_from_instruments(
        order,
        contract_sizes={"ACT-USDT-SWAP": 1.0},
        now=now,
    )

    assert changed is True
    assert order.quantity == pytest.approx(4.0)
    assert order.okx_raw_fills["contract_size"] == pytest.approx(1.0)
    assert order.okx_raw_fills["contract_size_source"] == "okx_public_instruments"


def test_authoritative_stored_fill_is_repaired_before_decision_recovery() -> None:
    now = datetime.now(UTC)
    order = Order(
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="ACT/USDT",
        side="buy",
        order_type="market",
        quantity=40.0,
        price=0.00895,
        status="filled",
        decision_id=7,
        exchange_order_id="act-order-priority",
        okx_inst_id="ACT-USDT-SWAP",
        okx_fill_contracts=4.0,
        okx_sync_status=OKX_SYNC_CONFIRMED,
        okx_raw_fills={
            "fills_history_confirmed": True,
            "order_id": "act-order-priority",
            "trade_ids": ["trade-act-order-priority"],
            "inst_id": "ACT-USDT-SWAP",
            "contracts": 4.0,
            "avg_price": 0.00895,
            "contract_size": 10.0,
            "contract_size_verified": True,
            "contract_size_source": "okx_account_position_history_pnl_fill_crosscheck",
            "base_quantity": 40.0,
        },
        created_at=now,
        filled_at=now,
    )
    decision = SimpleNamespace(
        id=7,
        raw_llm_response={
            "close_fill": {
                "order_id": "act-order-priority",
                "instId": "ACT-USDT-SWAP",
                "contracts": 4.0,
                "price": 0.00895,
                "contract_size": 10.0,
                "quantity": 40.0,
            }
        },
    )

    confirmed, unverified, skipped, deferred, samples = OkxOrderFactSyncService(
        mode="paper"
    )._apply_local_order_facts(
        [order],
        fills=[],
        fills_by_order_id={},
        order_rows_by_id={},
        protection_execution_by_order_id={},
        contract_sizes={"ACT-USDT-SWAP": 1.0},
        decisions_by_id={7: decision},
        now=now,
        since=now - timedelta(minutes=1),
        authoritative_absence_order_ids=set(),
    )

    assert (confirmed, unverified, skipped, deferred) == (1, 0, 0, 0)
    assert samples[0]["kind"] == "local_order_contract_size_repaired"
    assert order.quantity == pytest.approx(4.0)
    assert order.okx_raw_fills["contract_size"] == pytest.approx(1.0)
    assert order.okx_raw_fills["contract_size_source"] == "okx_public_instruments"
    assert "recovered_from_decision" not in order.okx_raw_fills


def test_exit_position_delta_with_zero_ack_fill_stays_unverified() -> None:
    now = datetime.now(UTC)
    order_id = "3846095810174091264"
    order = Order(
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="ETH/USDT",
        side="buy",
        order_type="market",
        quantity=0.081,
        price=1919.69,
        status="filled",
        decision_id=360058,
        exchange_order_id=order_id,
        okx_sync_status="okx_unverified",
        okx_raw_fills={"fills_history_confirmed": False},
        created_at=now,
        filled_at=now,
    )
    decision = SimpleNamespace(
        id=360058,
        raw_llm_response={
            "execution_result": {
                "source": "exchange_confirmed",
                "exchange_confirmed": True,
                "status": "filled",
                "exchange_order_id": order_id,
                "quantity": 0.081,
                "price": 1919.69,
                "raw_response": {
                    "id": order_id,
                    "symbol": "ETH-USDT-SWAP",
                    "filled": 0.0,
                    "filled_contracts": 0.81,
                    "exit_tracking": True,
                    "position_contracts_before": 5.29,
                    "position_contracts_after": 4.48,
                    "info": {
                        "ordId": order_id,
                        "instId": "ETH-USDT-SWAP",
                        "accFillSz": "0",
                        "avgPx": "",
                    },
                },
            }
        },
    )

    confirmed, unverified, skipped, deferred, samples = OkxOrderFactSyncService(
        mode="paper"
    )._apply_local_order_facts(
        [order],
        fills=[],
        fills_by_order_id={},
        order_rows_by_id={},
        protection_execution_by_order_id={},
        contract_sizes={"ETH-USDT-SWAP": 0.1},
        decisions_by_id={360058: decision},
        now=now,
        since=now - timedelta(minutes=1),
        authoritative_absence_order_ids={order_id},
    )

    assert (confirmed, unverified, skipped, deferred) == (0, 1, 0, 0)
    assert samples[0]["kind"] == "local_filled_unverified"
    assert order.okx_sync_status == OKX_SYNC_UNVERIFIED
    assert order.okx_fill_contracts is None
    assert order.quantity == pytest.approx(0.081)
    assert "confirmation_basis" not in (order.okx_raw_fills or {})


def test_regular_exit_fill_pending_state_is_preserved_until_okx_fact_arrives() -> None:
    now = datetime.now(UTC)
    order_id = "3846095810174091264"
    order = Order(
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="ETH/USDT",
        side="buy",
        order_type="market",
        quantity=0.081,
        price=1919.69,
        status="partial",
        exchange_order_id=order_id,
        okx_sync_status=OKX_SYNC_EXIT_FILL_BACKFILL_PENDING,
        okx_raw_fills={
            "source": OKX_SYNC_EXIT_FILL_BACKFILL_PENDING,
            "requires_okx_fill_backfill": True,
            "fills_history_confirmed": False,
            "order_id": order_id,
            "inst_id": "ETH-USDT-SWAP",
            "contracts": 0.81,
            "base_quantity": 0.081,
            "avg_price": 1919.69,
            "position_contracts_before": 5.29,
            "position_contracts_after": 4.48,
        },
        created_at=now,
        filled_at=now,
    )

    confirmed, unverified, skipped, deferred, samples = OkxOrderFactSyncService(
        mode="paper"
    )._apply_local_order_facts(
        [order],
        fills=[],
        fills_by_order_id={},
        order_rows_by_id={},
        protection_execution_by_order_id={},
        contract_sizes={"ETH-USDT-SWAP": 0.1},
        now=now,
        since=now - timedelta(minutes=1),
        authoritative_absence_order_ids={order_id},
    )

    assert (confirmed, unverified, skipped, deferred) == (0, 0, 0, 0)
    assert samples[0]["kind"] == "local_exit_fill_backfill_pending"
    assert order.okx_sync_status == OKX_SYNC_EXIT_FILL_BACKFILL_PENDING
    assert order.okx_state == "fill_backfill_pending"
    assert "不会把仓位差伪造成权威成交" in order.okx_last_error


def test_unconfirmed_or_unmatched_position_delta_cannot_recover_execution_fact() -> None:
    now = datetime.now(UTC)
    order_id = "position-delta-mismatch"
    order = Order(
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="ETH/USDT",
        side="buy",
        order_type="market",
        quantity=0.081,
        price=1919.69,
        status="filled",
        decision_id=99,
        exchange_order_id=order_id,
        created_at=now,
        filled_at=now,
    )
    decision = SimpleNamespace(
        id=99,
        raw_llm_response={
            "execution_result": {
                "exchange_confirmed": True,
                "status": "filled",
                "exchange_order_id": order_id,
                "price": 1919.69,
                "raw_response": {
                    "id": order_id,
                    "symbol": "ETH-USDT-SWAP",
                    "filled_contracts": 0.81,
                    "exit_tracking": True,
                    "position_contracts_before": 5.29,
                    "position_contracts_after": 4.49,
                    "info": {"accFillSz": "0", "instId": "ETH-USDT-SWAP"},
                },
            }
        },
    )

    confirmed, unverified, _skipped, deferred, _samples = OkxOrderFactSyncService(
        mode="paper"
    )._apply_local_order_facts(
        [order],
        fills=[],
        fills_by_order_id={},
        order_rows_by_id={},
        protection_execution_by_order_id={},
        contract_sizes={"ETH-USDT-SWAP": 0.1},
        decisions_by_id={99: decision},
        now=now,
        since=now - timedelta(minutes=1),
        authoritative_absence_order_ids={order_id},
    )

    assert (confirmed, unverified, deferred) == (0, 1, 0)
    assert order.okx_sync_status == OKX_SYNC_UNVERIFIED


def test_already_verified_stored_fill_is_not_counted_as_missing_contract_size() -> None:
    now = datetime.now(UTC)
    order = Order(
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="ACT/USDT",
        side="buy",
        order_type="market",
        quantity=4.0,
        price=0.00895,
        status="filled",
        exchange_order_id="act-order-verified",
        okx_inst_id="ACT-USDT-SWAP",
        okx_fill_contracts=4.0,
        okx_sync_status=OKX_SYNC_CONFIRMED,
        okx_raw_fills={
            "fills_history_confirmed": True,
            "order_id": "act-order-verified",
            "trade_ids": ["trade-act-order-verified"],
            "inst_id": "ACT-USDT-SWAP",
            "contracts": 4.0,
            "avg_price": 0.00895,
            "contract_size": 1.0,
            "contract_size_verified": True,
            "contract_size_source": "okx_public_instruments",
            "base_quantity": 4.0,
            "rows": [_act_fill_row(now, order_id="act-order-verified")],
            "execution_slippage": _act_slippage_fact(
                now,
                order_id="act-order-verified",
            ),
        },
        created_at=now,
        filled_at=now,
    )

    confirmed, unverified, skipped, deferred, samples = OkxOrderFactSyncService(
        mode="paper"
    )._apply_local_order_facts(
        [order],
        fills=[],
        fills_by_order_id={},
        order_rows_by_id={},
        protection_execution_by_order_id={},
        contract_sizes={"ACT-USDT-SWAP": 1.0},
        decisions_by_id={},
        now=now,
        since=now - timedelta(minutes=1),
        authoritative_absence_order_ids=set(),
    )

    assert (confirmed, unverified, skipped, deferred) == (0, 0, 0, 0)
    assert samples[0]["kind"] == "local_order_stored_fill_already_verified"


@pytest.mark.parametrize("case", ["available", "owned", "two_receipts", "ambiguous"])
def test_native_close_sync_does_not_claim_same_exchange_id_twice(case: str) -> None:
    now = datetime.now(UTC)
    pending_status = "okx_native_full_close_pending_backfill"

    def make_receipt(order_id: int) -> Order:
        return Order(
            id=order_id,
            execution_mode="paper",
            symbol="ACT/USDT",
            side="sell",
            status="partial",
            quantity=4.0,
            filled_at=now,
            okx_inst_id="ACT-USDT-SWAP",
            okx_sync_status=pending_status,
            okx_raw_fills={
                "source": pending_status,
                "contracts": 4.0,
                "base_quantity": 4.0,
            },
        )

    def make_fill(order_id: str) -> OkxNativeFillGroup:
        return OkxNativeFillGroup(
            order_id=order_id,
            trade_ids=(f"trade-{order_id}",),
            inst_id="ACT-USDT-SWAP",
            symbol="ACT/USDT",
            side="sell",
            pos_side="net",
            contracts=4.0,
            avg_price=0.01,
            fee_abs=0.001,
            fill_pnl=-0.01,
            timestamp=now,
            timestamp_ms=now.timestamp() * 1000,
            raw_count=1,
        )

    receipts = [make_receipt(1)]
    if case == "two_receipts":
        receipts.append(make_receipt(2))
    fills = [make_fill("100")]
    if case == "ambiguous":
        fills.append(make_fill("101"))

    confirmed, _, _, _, samples = OkxOrderFactSyncService(mode="paper")._apply_local_order_facts(
        receipts,
        fills=fills,
        fills_by_order_id={fill.order_id: fill for fill in fills},
        order_rows_by_id={},
        protection_execution_by_order_id={},
        contract_sizes={"ACT-USDT-SWAP": 1.0},
        now=now,
        since=now - timedelta(minutes=1),
        authoritative_absence_order_ids=set(),
        occupied_fill_ids={"100"} if case == "owned" else set(),
    )

    if case == "available":
        assert confirmed == 1
        assert [order.exchange_order_id for order in receipts].count("100") == 1
    else:
        assert confirmed == 0
        assert all(order.exchange_order_id is None for order in receipts)
    if case == "owned":
        assert samples[-1]["kind"] == "native_full_close_fill_already_owned"
    if case == "two_receipts":
        assert samples[-1]["kind"] == "native_full_close_fill_pending_ambiguous"


def test_matching_native_fill_still_refreshes_missing_slippage_fact() -> None:
    now = datetime.now(UTC)
    order_id = "act-matching-fill"
    row = _act_fill_row(now, order_id=order_id)
    fill = OkxNativeFillGroup(
        order_id=order_id,
        trade_ids=(f"trade-{order_id}",),
        inst_id="ACT-USDT-SWAP",
        symbol="ACT/USDT",
        side="buy",
        pos_side="net",
        contracts=4.0,
        avg_price=0.00895,
        fee_abs=0.001,
        fill_pnl=0.0,
        timestamp_ms=now.timestamp() * 1000.0,
        timestamp=now,
        raw_count=1,
        rows=(row,),
    )
    order = Order(
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="ACT/USDT",
        side="buy",
        order_type="market",
        quantity=4.0,
        price=0.00895,
        status="filled",
        fee=0.001,
        exchange_order_id=order_id,
        okx_inst_id="ACT-USDT-SWAP",
        okx_trade_ids=f"trade-{order_id}",
        okx_fill_contracts=4.0,
        okx_fill_pnl=0.0,
        okx_sync_status=OKX_SYNC_CONFIRMED,
        okx_raw_fills={
            "fills_history_confirmed": True,
            "order_id": order_id,
            "trade_ids": [f"trade-{order_id}"],
            "inst_id": "ACT-USDT-SWAP",
            "contracts": 4.0,
            "avg_price": 0.00895,
            "fee_abs": 0.001,
            "fill_pnl": 0.0,
            "contract_size": 1.0,
            "contract_size_verified": True,
            "contract_size_source": "okx_public_instruments",
            "base_quantity": 4.0,
            "rows": [row],
        },
        created_at=now,
        filled_at=now,
    )

    confirmed, unverified, skipped, deferred, samples = OkxOrderFactSyncService(
        mode="paper"
    )._apply_local_order_facts(
        [order],
        fills=[fill],
        fills_by_order_id={order_id: fill},
        order_rows_by_id={},
        protection_execution_by_order_id={},
        contract_sizes={"ACT-USDT-SWAP": 1.0},
        decisions_by_id={},
        now=now,
        since=now - timedelta(minutes=1),
        authoritative_absence_order_ids=set(),
    )

    assert (confirmed, unverified, skipped, deferred) == (1, 0, 0, 0)
    assert samples[0]["kind"] == "local_order_slippage_fact_refreshed"
    assert order.okx_raw_fills["execution_slippage"]["complete"] is True


def test_matching_native_fill_refreshes_missing_protection_execution() -> None:
    now = datetime.now(UTC)
    order_id = "act-protection-fill"
    row = _act_fill_row(now, order_id=order_id)
    fill = OkxNativeFillGroup(
        order_id=order_id,
        trade_ids=(f"trade-{order_id}",),
        inst_id="ACT-USDT-SWAP",
        symbol="ACT/USDT",
        side="buy",
        pos_side="net",
        contracts=4.0,
        avg_price=0.00895,
        fee_abs=0.001,
        fill_pnl=0.0,
        timestamp_ms=now.timestamp() * 1000.0,
        timestamp=now,
        raw_count=1,
        rows=(row,),
    )
    order = Order(
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="ACT/USDT",
        side="buy",
        order_type="market",
        quantity=4.0,
        price=0.00895,
        status="filled",
        fee=0.001,
        exchange_order_id=order_id,
        created_at=now,
        filled_at=now,
    )
    service = OkxOrderFactSyncService(mode="paper")
    service._apply_fill_to_order(
        order,
        fill,
        now=now,
        sync_status=OKX_SYNC_CONFIRMED,
        contract_size=1.0,
        contract_size_source="okx_public_instruments",
    )
    lifecycle = {
        "lifecycle_complete": True,
        "source_authority": "okx_algo_history_plus_fills_history",
        "actual_side": "tp",
    }

    confirmed, unverified, skipped, deferred, samples = service._apply_local_order_facts(
        [order],
        fills=[fill],
        fills_by_order_id={order_id: fill},
        order_rows_by_id={},
        protection_execution_by_order_id={order_id: lifecycle},
        contract_sizes={"ACT-USDT-SWAP": 1.0},
        decisions_by_id={},
        now=now,
        since=now - timedelta(minutes=1),
        authoritative_absence_order_ids=set(),
    )

    assert (confirmed, unverified, skipped, deferred) == (1, 0, 0, 0)
    assert samples[0]["kind"] == "local_order_protection_execution_refreshed"
    assert order.okx_raw_fills["protection_execution"] == lifecycle


def test_fill_reuses_canonical_order_when_recovery_projection_has_same_exchange_id() -> None:
    now = datetime.now(UTC)
    order_id = "act-canonical-fact"
    row = _act_fill_row(now, order_id=order_id)
    fill = OkxNativeFillGroup(
        order_id=order_id,
        trade_ids=(f"trade-{order_id}",),
        inst_id="ACT-USDT-SWAP",
        symbol="ACT/USDT",
        side="buy",
        pos_side="net",
        contracts=4.0,
        avg_price=0.00895,
        fee_abs=0.001,
        fill_pnl=0.0,
        timestamp_ms=now.timestamp() * 1000.0,
        timestamp=now,
        raw_count=1,
        rows=(row,),
    )
    canonical = Order(
        id=10,
        model_name="okx_authoritative_sync",
        execution_mode="paper",
        symbol="ACT/USDT",
        side="buy",
        order_type="market",
        quantity=0.0,
        price=0.0,
        status="pending",
        fee=0.0,
        exchange_order_id=order_id,
        created_at=now,
    )
    recovery_projection = Order(
        id=11,
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="ACT/USDT",
        side="buy",
        order_type="market",
        quantity=4.0,
        price=0.00895,
        status="filled",
        fee=0.001,
        decision_id=99,
        created_at=now,
        filled_at=now,
    )
    recovery_decision = AIDecision(
        id=99,
        model_name="ensemble_trader",
        symbol="ACT/USDT",
        action="long",
        confidence=0.7,
        raw_llm_response={
            "decision_state_machine": {
                "stages": [
                    {
                        "stage": "exchange_submit",
                        "status": "passed",
                        "data": {
                            "has_execution_result": True,
                            "status": "filled",
                            "exchange_order_id": order_id,
                        },
                    }
                ]
            }
        },
    )

    result = OkxOrderFactSyncService(mode="paper")._apply_local_order_facts(
        [recovery_projection],
        fills=[fill],
        fills_by_order_id={order_id: fill},
        order_rows_by_id={},
        protection_execution_by_order_id={},
        contract_sizes={"ACT-USDT-SWAP": 1.0},
        decisions_by_id={99: recovery_decision},
        now=now,
        since=now - timedelta(minutes=1),
        authoritative_absence_order_ids=set(),
        canonical_orders_by_exchange_id={order_id: canonical},
    )

    assert result[:4] == (1, 0, 0, 0)
    assert canonical.okx_sync_status == OKX_SYNC_CONFIRMED
    assert canonical.exchange_order_id == order_id
    assert recovery_projection.exchange_order_id is None
    assert any(item["kind"] == "local_fill_reused_canonical_exchange_fact" for item in result[4])


def test_fill_storage_keeps_every_compact_row_without_twenty_row_truncation() -> None:
    now = datetime.now(UTC)
    order_id = "act-many-fills"
    rows: list[dict[str, Any]] = []
    for index in range(21):
        row = _act_fill_row(now, order_id=order_id)
        row["tradeId"] = f"trade-{index}"
        row["fillSz"] = "1"
        row["fee"] = "-0.00025"
        rows.append(row)
    fill = OkxNativeFillGroup(
        order_id=order_id,
        trade_ids=tuple(f"trade-{index}" for index in range(21)),
        inst_id="ACT-USDT-SWAP",
        symbol="ACT/USDT",
        side="buy",
        pos_side="net",
        contracts=21.0,
        avg_price=0.00895,
        fee_abs=0.00525,
        fill_pnl=0.0,
        timestamp_ms=now.timestamp() * 1000.0,
        timestamp=now,
        raw_count=21,
        rows=tuple(rows),
    )
    order = Order(
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="ACT/USDT",
        side="buy",
        order_type="market",
        quantity=21.0,
        price=0.00895,
        status="filled",
        fee=0.00525,
        exchange_order_id=order_id,
    )

    OkxOrderFactSyncService(mode="paper")._apply_fill_to_order(
        order,
        fill,
        now=now,
        sync_status=OKX_SYNC_CONFIRMED,
        contract_size=1.0,
        contract_size_source="okx_public_instruments",
    )

    assert len(order.okx_raw_fills["rows"]) == 21
    assert set(order.okx_raw_fills["rows"][0]) == {
        "ordId",
        "instId",
        "tradeId",
        "billId",
        "clOrdId",
        "side",
        "posSide",
        "fillSz",
        "fillPx",
        "fillMarkPx",
        "fee",
        "feeCcy",
        "fillPnl",
        "ts",
        "fillTime",
    }
    assert order.okx_raw_fills["execution_slippage"]["complete"] is True


def test_complete_official_pull_marks_missing_fill_mark_terminal() -> None:
    now = datetime.now(UTC)
    order_id = "act-no-fill-mark"
    row = _act_fill_row(now, order_id=order_id)
    row["fillMarkPx"] = ""
    fill = OkxNativeFillGroup(
        order_id=order_id,
        trade_ids=(f"trade-{order_id}",),
        inst_id="ACT-USDT-SWAP",
        symbol="ACT/USDT",
        side="buy",
        pos_side="net",
        contracts=4.0,
        avg_price=0.00895,
        fee_abs=0.001,
        fill_pnl=0.0,
        timestamp_ms=now.timestamp() * 1000.0,
        timestamp=now,
        raw_count=1,
        rows=(row,),
    )
    order = Order(
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="ACT/USDT",
        side="buy",
        order_type="market",
        quantity=4.0,
        price=0.00895,
        status="filled",
        fee=0.001,
        exchange_order_id=order_id,
    )

    OkxOrderFactSyncService(mode="paper")._apply_fill_to_order(
        order,
        fill,
        now=now,
        sync_status=OKX_SYNC_CONFIRMED,
        contract_size=1.0,
        contract_size_source="okx_public_instruments",
    )

    slippage = order.okx_raw_fills["execution_slippage"]
    assert slippage["complete"] is False
    assert slippage["recovery_terminal"] is True
    assert slippage["recovery_source"] == "okx_fills_history_current_pull"
    assert _stored_slippage_fact_needs_refresh(order) is False


def test_stored_rows_upgrade_slippage_version_without_false_quantity_gap() -> None:
    now = datetime.now(UTC)
    order_id = "act-old-slippage-contract"
    row = _act_fill_row(now, order_id=order_id)
    row["fillMarkPx"] = ""
    old_slippage = build_okx_fill_mark_slippage(
        order_id=order_id,
        inst_id="ACT-USDT-SWAP",
        side="buy",
        contracts=4.0,
        average_price=0.00895,
        contract_size=1.0,
        rows=[row],
    )
    old_slippage.update(
        {
            "version": "2026-07-24.okx-fill-mark-slippage.v1",
            "reasons": [
                "fill_row_mark_price_invalid",
                "fill_row_contract_total_mismatch",
            ],
            "contracts": 0.0,
            "fill_vwap": None,
            "recovery_terminal": True,
            "recovery_source": "okx_fills_history_current_pull",
        }
    )
    order = Order(
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="ACT/USDT",
        side="buy",
        order_type="market",
        quantity=4.0,
        price=0.00895,
        status="filled",
        fee=0.001,
        exchange_order_id=order_id,
        okx_inst_id="ACT-USDT-SWAP",
        okx_fill_contracts=4.0,
        okx_raw_fills={
            "fills_history_confirmed": True,
            "order_id": order_id,
            "trade_ids": [f"trade-{order_id}"],
            "inst_id": "ACT-USDT-SWAP",
            "contracts": 4.0,
            "avg_price": 0.00895,
            "fee_abs": 0.001,
            "contract_size": 1.0,
            "contract_size_verified": True,
            "contract_size_source": "okx_public_instruments",
            "base_quantity": 4.0,
            "rows": [row],
            "execution_slippage": old_slippage,
        },
        created_at=now,
        filled_at=now,
    )

    assert _rebuild_stored_slippage_fact(order, now=now) is True

    slippage = order.okx_raw_fills["execution_slippage"]
    assert slippage["version"] == OKX_FILL_MARK_SLIPPAGE_VERSION
    assert slippage["reasons"] == ["fill_row_mark_price_invalid"]
    assert slippage["contracts"] == 4.0
    assert slippage["fill_vwap"] == pytest.approx(0.00895)
    assert slippage["recovery_terminal"] is True
    assert slippage["recovery_source"] == "stored_okx_fill_rows_contract_upgrade"
    assert _stored_slippage_fact_needs_refresh(order) is False


@pytest.mark.asyncio
async def test_confirmed_fill_queries_public_spec_and_repairs_polluted_quantity(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "confirmed-contract-repair.db")
    now = datetime.now(UTC)
    ccxt = _FakeCcxt(
        fills=[_act_fill_row(now)],
        orders=[_act_order_row(now)],
        instruments=[_act_instrument_row()],
    )
    try:
        async with get_session_ctx() as session:
            session.add(
                Order(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="ACT/USDT",
                    side="buy",
                    order_type="market",
                    quantity=40.0,
                    price=0.00895,
                    status="filled",
                    fee=0.001,
                    exchange_order_id="act-order-1",
                    okx_inst_id="ACT-USDT-SWAP",
                    okx_fill_contracts=4.0,
                    okx_fill_pnl=0.0,
                    okx_sync_status=OKX_SYNC_CONFIRMED,
                    okx_raw_fills={
                        "fills_history_confirmed": True,
                        "order_id": "act-order-1",
                        "trade_ids": ["trade-act-order-1"],
                        "inst_id": "ACT-USDT-SWAP",
                        "contracts": 4.0,
                        "avg_price": 0.00895,
                        "fee_abs": 0.001,
                        "fill_pnl": 0.0,
                        "contract_size": 10.0,
                        "contract_size_verified": True,
                        "contract_size_source": (
                            "okx_account_position_history_pnl_fill_crosscheck"
                        ),
                        "base_quantity": 40.0,
                    },
                    created_at=now,
                    filled_at=now,
                )
            )

        report = await OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=5.0,
            executor_factory=_executor_factory(ccxt),
        ).sync()

        async with get_session_ctx() as session:
            order = (await session.execute(select(Order))).scalar_one()
        assert ccxt.calls.count("fills") >= 2
        assert "contract_specs" in ccxt.calls
        assert report["confirmed_count"] == 1
        assert report["contract_size_deferred_count"] == 0
        assert order.quantity == pytest.approx(4.0)
        assert order.okx_fill_contracts == pytest.approx(4.0)
        assert order.okx_raw_fills["contract_size"] == pytest.approx(1.0)
        assert order.okx_raw_fills["contract_size_source"] == "okx_public_instruments"
        assert order.okx_raw_fills["contract_size_verified"] is True
        assert order.okx_raw_fills["base_quantity"] == pytest.approx(4.0)
        assert order.okx_raw_fills["execution_slippage"]["complete"] is True
        assert order.okx_raw_fills["execution_slippage"]["adverse_slippage_usdt"] == pytest.approx(
            0.0002
        )
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_stored_fill_slippage_is_refreshed_outside_recent_window(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "stored-slippage-refresh.db")
    now = datetime.now(UTC)
    filled_at = now - timedelta(days=10)
    order_id = "act-stored-slippage"
    raw_row = _act_fill_row(filled_at, order_id=order_id)
    ccxt = _FakeCcxt(
        fills=[],
        orders=[],
        instruments=[_act_instrument_row()],
    )
    try:
        async with get_session_ctx() as session:
            session.add(
                Order(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="ACT/USDT",
                    side="buy",
                    order_type="market",
                    quantity=4.0,
                    price=0.00895,
                    status="filled",
                    fee=0.001,
                    exchange_order_id=order_id,
                    okx_inst_id="ACT-USDT-SWAP",
                    okx_trade_ids=f"trade-{order_id}",
                    okx_fill_contracts=4.0,
                    okx_fill_pnl=0.0,
                    okx_sync_status=OKX_SYNC_CONFIRMED,
                    okx_raw_fills={
                        "fills_history_confirmed": True,
                        "order_id": order_id,
                        "trade_ids": [f"trade-{order_id}"],
                        "inst_id": "ACT-USDT-SWAP",
                        "contracts": 4.0,
                        "avg_price": 0.00895,
                        "fee_abs": 0.001,
                        "fill_pnl": 0.0,
                        "contract_size": 1.0,
                        "contract_size_verified": True,
                        "contract_size_source": "okx_public_instruments",
                        "base_quantity": 4.0,
                        "rows": [raw_row],
                    },
                    created_at=filled_at,
                    filled_at=filled_at,
                )
            )

        report = await OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=5.0,
            executor_factory=_executor_factory(ccxt),
        ).sync()

        async with get_session_ctx() as session:
            order = (await session.execute(select(Order))).scalar_one()
        assert report["confirmed_count"] == 1
        assert report["skipped_old_count"] == 0
        assert order.okx_raw_fills["execution_slippage"]["complete"] is True
        assert order.okx_raw_fills["execution_slippage"]["adverse_slippage_usdt"] == pytest.approx(
            0.0002
        )
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_missing_public_spec_preserves_existing_confirmed_fill_fact(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "missing-contract-preserves-order.db")
    now = datetime.now(UTC)
    raw_fill = {
        "fills_history_confirmed": True,
        "order_id": "act-order-2",
        "trade_ids": ["trade-act-order-2"],
        "inst_id": "ACT-USDT-SWAP",
        "contracts": 4.0,
        "avg_price": 0.00895,
        "fee_abs": 0.001,
        "fill_pnl": 0.0,
        "contract_size": 1.0,
        "contract_size_verified": True,
        "contract_size_source": "okx_public_instruments",
        "base_quantity": 4.0,
    }
    ccxt = _FakeCcxt(
        fills=[_act_fill_row(now, order_id="act-order-2")],
        orders=[_act_order_row(now, order_id="act-order-2")],
        instruments=[],
    )
    try:
        async with get_session_ctx() as session:
            session.add(
                Order(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="ACT/USDT",
                    side="buy",
                    order_type="market",
                    quantity=4.0,
                    price=0.00895,
                    status="filled",
                    fee=0.001,
                    exchange_order_id="act-order-2",
                    okx_inst_id="ACT-USDT-SWAP",
                    okx_fill_contracts=4.0,
                    okx_fill_pnl=0.0,
                    okx_sync_status=OKX_SYNC_CONFIRMED,
                    okx_raw_fills=raw_fill,
                    created_at=now,
                    filled_at=now,
                )
            )

        report = await OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=5.0,
            executor_factory=_executor_factory(ccxt),
        ).sync()

        async with get_session_ctx() as session:
            order = (await session.execute(select(Order))).scalar_one()
        assert report["contract_size_deferred_count"] == 1
        assert "order_facts_missing_public_contract_size" in report["deferred_stages"]
        assert order.quantity == pytest.approx(4.0)
        assert order.okx_fill_contracts == pytest.approx(4.0)
        assert order.okx_raw_fills == raw_fill
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_okx_only_fill_without_public_spec_is_not_persisted(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "missing-contract-skips-backfill.db")
    now = datetime.now(UTC)
    ccxt = _FakeCcxt(
        fills=[_act_fill_row(now, order_id="act-order-3")],
        orders=[_act_order_row(now, order_id="act-order-3")],
        instruments=[],
    )
    try:
        report = await OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=5.0,
            executor_factory=_executor_factory(ccxt),
        ).sync()

        async with get_session_ctx() as session:
            orders = list((await session.execute(select(Order))).scalars().all())
        assert orders == []
        assert report["backfilled_count"] == 0
        assert report["contract_size_deferred_count"] == 1
        assert "order_facts_missing_public_contract_size" in report["deferred_stages"]
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_recent_fill_ledger_upgrades_execution_result_to_native_fill_fact(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "recent-fill-upgrades-execution-result.db")
    now = datetime.now(UTC)
    ccxt = _RecentOnlyCcxt(
        fills=[_act_fill_row(now, order_id="act-recent-order")],
        orders=[_act_order_row(now, order_id="act-recent-order")],
        instruments=[_act_instrument_row()],
    )
    try:
        async with get_session_ctx() as session:
            session.add(
                Order(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="ACT/USDT",
                    side="buy",
                    order_type="market",
                    quantity=4.0,
                    price=0.00895,
                    status="filled",
                    fee=0.001,
                    exchange_order_id="act-recent-order",
                    okx_inst_id="ACT-USDT-SWAP",
                    okx_fill_contracts=4.0,
                    okx_fill_pnl=0.0,
                    okx_sync_status=OKX_SYNC_EXECUTION_RESULT_CONFIRMED,
                    okx_raw_fills={
                        "fills_history_confirmed": False,
                        "execution_result_confirmed": True,
                        "order_id": "act-recent-order",
                        "trade_ids": ["trade-act-recent-order"],
                        "inst_id": "ACT-USDT-SWAP",
                        "contracts": 4.0,
                        "avg_price": 0.00895,
                        "fee_abs": 0.001,
                        "fill_pnl": 0.0,
                        "contract_size": 1.0,
                        "contract_size_verified": True,
                        "contract_size_source": "okx_public_instruments",
                        "base_quantity": 4.0,
                    },
                    created_at=now,
                    filled_at=now,
                )
            )

        report = await OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=5.0,
            executor_factory=_executor_factory(ccxt),
        ).sync()

        async with get_session_ctx() as session:
            order = (await session.execute(select(Order))).scalar_one()
        assert report["confirmed_count"] == 1
        assert report["contract_size_deferred_count"] == 0
        assert order.okx_sync_status == OKX_SYNC_CONFIRMED
        assert order.okx_raw_fills["fills_history_confirmed"] is True
        assert order.okx_raw_fills["contract_size_source"] == "okx_public_instruments"
        assert order.okx_raw_fills["base_quantity"] == pytest.approx(4.0)
        assert order.okx_raw_fills["execution_slippage"]["complete"] is True
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_complete_embedded_okx_order_detail_is_promoted_from_execution_result(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "embedded-order-detail.db")
    now = datetime.now(UTC)
    order_id = "act-order-detail"
    trade_id = "trade-act-order-detail"
    detail_row = {
        "state": "filled",
        "ordId": order_id,
        "instId": "ACT-USDT-SWAP",
        "side": "buy",
        "tradeId": trade_id,
        "accFillSz": "4",
        "fillSz": "4",
        "avgPx": "0.00895",
        "fillPx": "0.00895",
        "fee": "-0.001",
        "pnl": "0",
        "fillTime": _ms(now),
        "uTime": _ms(now),
    }
    ccxt = _FakeCcxt(
        fills=[],
        orders=[{**detail_row, "ordType": "market", "cTime": _ms(now)}],
        instruments=[_act_instrument_row()],
    )
    try:
        async with get_session_ctx() as session:
            session.add(
                Order(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="ACT/USDT",
                    side="buy",
                    order_type="market",
                    quantity=4.0,
                    price=0.00895,
                    status="filled",
                    fee=0.001,
                    exchange_order_id=order_id,
                    okx_inst_id="ACT-USDT-SWAP",
                    okx_fill_contracts=4.0,
                    okx_fill_pnl=0.0,
                    okx_sync_status=OKX_SYNC_EXECUTION_RESULT_CONFIRMED,
                    okx_raw_fills={
                        "source": "okx_execution_result",
                        "fills_history_confirmed": False,
                        "execution_result_confirmed": True,
                        "order_id": order_id,
                        "trade_ids": [trade_id],
                        "inst_id": "ACT-USDT-SWAP",
                        "contracts": 4.0,
                        "avg_price": 0.00895,
                        "fee_abs": 0.001,
                        "fill_pnl": 0.0,
                        "contract_size": 1.0,
                        "contract_size_verified": True,
                        "contract_size_source": "okx_public_instruments",
                        "base_quantity": 4.0,
                        "rows": [detail_row],
                    },
                    created_at=now,
                    filled_at=now,
                )
            )

        report = await OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=5.0,
            executor_factory=_executor_factory(ccxt),
        ).sync()

        async with get_session_ctx() as session:
            order = (await session.execute(select(Order))).scalar_one()
        assert report["confirmed_count"] == 1
        assert order.okx_sync_status == OKX_SYNC_ORDER_DETAIL_CONFIRMED
        assert order.okx_raw_fills["source"] == "okx_order_detail"
        assert order.okx_raw_fills["order_detail_confirmed"] is True
        assert order.okx_raw_fills["execution_result_confirmed"] is False
        assert order.okx_raw_fills["fills_history_confirmed"] is False
    finally:
        await close_db()


@pytest.mark.asyncio
@pytest.mark.parametrize("state, local_status", [("filled", "filled"), ("canceled", "partial")])
async def test_sync_recovers_detail_without_fills_and_upgrades_idempotently(
    tmp_path,
    monkeypatch,
    state,
    local_status,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "detail-upgrade.db")
    now = datetime.now(UTC)
    order_id = "detail-upgrade-1"
    detail = {
        **_act_order_row(now, order_id=order_id),
        "state": state,
        "accFillSz": "4",
        "tradeId": "last-detail-trade",
        "fee": 0,
        "pnl": 0,
        "fillPnl": "999",
        "uTime": _ms(now),
    }

    class DetailCcxt(_FakeCcxt):
        async def privateGetTradeOrder(self, params):
            assert params == {"instId": "ACT-USDT-SWAP", "ordId": order_id}
            return {"data": [detail]}

    ccxt = DetailCcxt(instruments=[_act_instrument_row()])
    service = OkxOrderFactSyncService(
        mode="paper",
        timeout_seconds=5,
        executor_factory=_executor_factory(ccxt),
    )
    try:
        async with get_session_ctx() as session:
            session.add(
                Order(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="ACT/USDT",
                    side="buy",
                    order_type="market",
                    quantity=9,
                    price=0.00895,
                    status="filled",
                    fee=8,
                    okx_fill_pnl=999,
                    exchange_order_id=order_id,
                    created_at=now,
                    filled_at=now,
                )
            )
        report = await service.sync()
        assert report["confirmed_count"] == 1
        async with get_session_ctx() as session:
            order = (await session.execute(select(Order))).scalar_one()
            assert order.quantity == 4
            assert order.status == local_status
            assert order.okx_state == state
            assert order.okx_fill_pnl == 0
            assert order.fee == 0
            assert order.okx_raw_fills["fills_history_confirmed"] is False
            assert "execution_slippage" not in order.okx_raw_fills
        await service.sync()
        async with get_session_ctx() as session:
            order = (await session.execute(select(Order))).scalar_one()
            assert order.okx_sync_status == OKX_SYNC_ORDER_DETAIL_CONFIRMED
            assert order.okx_state == state
            assert order.okx_fill_pnl == 0
        ccxt.fills = [_act_fill_row(now, order_id=order_id)]
        await service.sync()
        await service.sync()
        async with get_session_ctx() as session:
            order = (await session.execute(select(Order))).scalar_one()
            assert order.okx_sync_status == OKX_SYNC_CONFIRMED
            assert order.okx_raw_fills["fills_history_confirmed"] is True
            assert order.quantity == 4
    finally:
        await close_db()


@pytest.mark.asyncio
async def test_terminal_partial_fill_order_detail_is_authoritative(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _init_test_db(tmp_path, monkeypatch, "terminal-partial-order-detail.db")
    now = datetime.now(UTC)
    order_id = "3846322281048145920"
    trade_id = "103708280"
    detail_row = {
        "state": "canceled",
        "ordId": order_id,
        "instId": "YGG-USDT-SWAP",
        "side": "sell",
        "tradeId": trade_id,
        "sz": "33045",
        "accFillSz": "22569.1",
        "fillSz": "10475",
        "avgPx": "0.0194709270639946",
        "fillPx": "0.0194",
        "fee": "-0.21972065",
        "pnl": "0",
        "fillTime": _ms(now),
        "uTime": _ms(now),
    }
    ccxt = _FakeCcxt(
        fills=[],
        orders=[{**detail_row, "ordType": "market", "cTime": _ms(now)}],
        instruments=[
            {
                "instId": "YGG-USDT-SWAP",
                "instType": "SWAP",
                "ctVal": "1",
                "lotSz": "0.1",
                "minSz": "0.1",
            }
        ],
    )
    try:
        async with get_session_ctx() as session:
            session.add(
                Order(
                    model_name="ensemble_trader",
                    execution_mode="paper",
                    symbol="YGG/USDT",
                    side="sell",
                    order_type="market",
                    quantity=22569.1,
                    price=0.0194709270639946,
                    status="partial",
                    fee=0.21972065,
                    exchange_order_id=order_id,
                    okx_inst_id="YGG-USDT-SWAP",
                    okx_fill_contracts=22569.1,
                    okx_fill_pnl=0.0,
                    okx_sync_status=OKX_SYNC_EXECUTION_RESULT_CONFIRMED,
                    okx_raw_fills={
                        "source": "okx_execution_result",
                        "fills_history_confirmed": False,
                        "execution_result_confirmed": True,
                        "order_id": order_id,
                        "trade_ids": [trade_id],
                        "inst_id": "YGG-USDT-SWAP",
                        "contracts": 22569.1,
                        "avg_price": 0.0194709270639946,
                        "fee_abs": 0.21972065,
                        "fill_pnl": 0.0,
                        "contract_size": 1.0,
                        "contract_size_verified": True,
                        "contract_size_source": "okx_public_instruments",
                        "base_quantity": 22569.1,
                        "rows": [detail_row],
                    },
                    created_at=now,
                    filled_at=now,
                )
            )

        report = await OkxOrderFactSyncService(
            mode="paper",
            timeout_seconds=5.0,
            executor_factory=_executor_factory(ccxt),
        ).sync()

        async with get_session_ctx() as session:
            order = (await session.execute(select(Order))).scalar_one()
        assert report["unverified_count"] == 0
        assert report["confirmed_count"] == 1
        assert order.status == "partial"
        assert order.okx_sync_status == OKX_SYNC_ORDER_DETAIL_CONFIRMED
        assert order.okx_raw_fills["order_detail_confirmed"] is True
        assert order.okx_raw_fills["execution_result_confirmed"] is False
        assert order.okx_raw_fills["fills_history_confirmed"] is False
    finally:
        await close_db()


@pytest.mark.parametrize("conflict", ["quantity", "order", "client", "unconfirmed"])
def test_partial_recovery_rejects_conflicting_or_absent_facts(conflict):
    decision, order, fill, now = _interrupted_confirmed_entry()
    decision.was_executed = False
    order.status = "partial"
    order.okx_state = "canceled"
    raw = decision.raw_llm_response
    raw["execution_result"] = {"status": "cancelled", "exchange_order_id": fill.order_id}
    if conflict == "quantity":
        order.okx_raw_fills["rows"][0]["fillSz"] = "1"
    elif conflict == "order":
        raw["execution_result"]["exchange_order_id"] = "other"
    elif conflict == "client":
        order.okx_raw_fills["order_rows"] = [{"ordId": fill.order_id, "clOrdId": "BBNP89"}]
    else:
        order.okx_raw_fills["rows"] = []
    assert not _recover_confirmed_entry_decision(order, decision, now=now)
    assert not decision.was_executed
    assert raw["execution_result"]["status"] == "cancelled"
