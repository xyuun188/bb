from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import services.sync_service as sync_module
from ai_brain.base_model import Action, DecisionOutput
from core.symbols import normalize_trading_symbol
from services.current_position_management import (
    CURRENT_POSITION_MANAGEMENT_KIND,
    CURRENT_POSITION_MANAGEMENT_VERSION,
    build_current_position_management_contract,
    current_position_management_contract_complete,
    protection_coverage_evidence,
)
from services.dynamic_exit_policy import apply_dynamic_exit
from services.exit_execution_singleflight import EXIT_INTENT_KEY, PROFIT_LOCK_LEDGER_KEY
from services.normal_paper_trade import (
    NORMAL_PAPER_TRADE_LEVERAGE_POLICY,
    NORMAL_PAPER_TRADE_VERSION,
    PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION,
    _contract_fingerprint_payload,
    _fingerprint,
    build_normal_paper_trade_contract,
)
from services.position_profit_peaks import PositionProfitPeakTracker
from services.position_time import PositionTimeParser
from services.sync_service import (
    OkxSyncService,
    _confirmed_local_close_fill_for_position,
    _merge_local_position_candidates,
    _okx_close_fill_order_payload,
    normalized_open_position_context,
)
from tests.normal_paper_test_fixtures import paper_quality_permissions


def _float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


@pytest.mark.asyncio
@pytest.mark.parametrize("remaining_quantity", [10.0, 5.0])
async def test_exit_refresh_preserves_quantity_scaled_peak_across_policy_passes(
    tmp_path,
    remaining_quantity,
) -> None:
    opened_at = datetime.now(UTC) - timedelta(minutes=30)
    tracker_path = tmp_path / "peaks.json"
    tracker = PositionProfitPeakTracker(path=tracker_path)
    tracker.update(
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        side="long",
        entry_price=100.0,
        current_price=102.0,
        unrealized_pnl=20.0,
        hold_minutes=25.0,
        quantity=10.0,
    )
    # Exercise persisted peaks as well as the in-memory path.
    tracker = PositionProfitPeakTracker(path=tracker_path)

    class Exchange:
        async def get_positions_strict(self):
            return [
                {
                    "symbol": "BTC/USDT:USDT",
                    "contractSize": 1.0,
                    "info": {
                        "instId": "BTC-USDT-SWAP",
                        "posSide": "net",
                        "pos": str(remaining_quantity),
                        "ctVal": "1",
                        "avgPx": "100",
                        "markPx": "101",
                        "upl": str(remaining_quantity),
                    },
                }
            ]

    exchange = Exchange()
    service = OkxSyncService(
        symbol_normalizer=normalize_trading_symbol,
        float_parser=_float,
        active_okx_provider=lambda: exchange,
        exchange_position_open_checker=lambda p: bool(p),
        position_profit_peak_recorder=tracker.update,
        position_age_minutes_provider=PositionTimeParser().position_age_minutes,
    )
    management = build_current_position_management_contract(
        {
            "symbol": "BTC/USDT",
            "side": "long",
            "quantity": remaining_quantity,
            "contracts": remaining_quantity,
            "entry_price": 100.0,
            "current_price": 101.0,
            "entry_fee_usdt": 0.5,
            "full_entry_fee_usdt": 0.5,
            "full_entry_notional_usdt": 100.0 * remaining_quantity,
            "entry_fee_evidence_complete": True,
            "entry_fee_source": "okx_fills_history",
            "stop_loss_price": 98.0,
            "take_profit_price": 110.0,
            "protection_evidence_complete": True,
            "protection_orders": [
                {
                    "algo_id": "oco-1",
                    "state": "live",
                    "contracts": remaining_quantity,
                    "reduce_only": True,
                    "stop_loss_price": 98.0,
                    "take_profit_price": 110.0,
                }
            ],
            "position_stressed_loss_usdt": 2.0 * remaining_quantity,
            "portfolio_stressed_loss_usdt": 2.0 * remaining_quantity,
            "portfolio_gross_notional_usdt": 101.0 * remaining_quantity,
            "account_equity_usdt": 10_000.0,
            "open_position_count": 1,
            "entry_order_ids": ["entry-1"],
            "entry_decision_ids": [],
            "original_entry_contract_complete": False,
            "original_entry_contract_gaps": ["historical_contract_missing"],
        }
    )
    service.get_local_open_positions_context = AsyncMock(
        return_value=[
            {
                "symbol": "BTC/USDT",
                "side": "long",
                "model_name": "ensemble_trader",
                "quantity": remaining_quantity,
                "created_at": opened_at,
                "entry_price": 100.0,
                "entry_fee": 0.5,
                "stop_loss": 98.0,
                "take_profit": 110.0,
                "current_management_contract": management,
            }
        ]
    )
    decision = DecisionOutput(
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action=Action.CLOSE_LONG,
        confidence=0.0,
        reasoning="profit retrace review",
        position_size_pct=0.0,
    )
    for force_refresh in (False, True):
        if force_refresh:
            exchange.get_positions_strict = AsyncMock(wraps=exchange.get_positions_strict)
        positions = await service.get_open_positions_context(force_refresh=force_refresh)
        if force_refresh:
            exchange.get_positions_strict.assert_awaited_once()
        assert positions[0]["peak_unrealized_pnl"] == pytest.approx(2 * remaining_quantity)
        result = apply_dynamic_exit(decision, positions)
        assert result.eligible is True, result.reason
        assert result.profit_retrace_ratio == pytest.approx(0.5)
        assert result.target_close_fraction >= 0.5

    exchange.get_positions_strict = AsyncMock(side_effect=TimeoutError)
    with pytest.raises(TimeoutError):
        await service.get_open_positions_context(force_refresh=True)
    exchange.get_positions_strict.assert_awaited_once()


def test_protection_evidence_accepts_safe_oco_overcoverage_after_partial_close() -> None:
    complete, covered, overcoverage = protection_coverage_evidence(
        [
            {
                "algo_id": "oco-1",
                "state": "live",
                "contracts": "1767",
                "reduce_only": True,
                "stop_loss_price": "0.11526",
                "take_profit_price": "0.10893",
            }
        ],
        883.0,
    )

    assert complete is True
    assert covered == pytest.approx(1767.0)
    assert overcoverage == pytest.approx(884.0)


def test_protection_evidence_rejects_undercovered_oco() -> None:
    complete, covered, overcoverage = protection_coverage_evidence(
        [
            {
                "algo_id": "oco-1",
                "state": "live",
                "contracts": "882",
                "reduce_only": True,
                "stop_loss_price": "0.11526",
                "take_profit_price": "0.10893",
            }
        ],
        883.0,
    )

    assert complete is False
    assert covered == pytest.approx(882.0)
    assert overcoverage == 0.0


@pytest.mark.asyncio
async def test_partial_entry_recovery_runs_single_flight_and_requests_fact_sync() -> None:
    recovery_requests: list[str] = []
    release = asyncio.Event()
    calls = 0

    class Executor:
        async def finalize_active_partial_entries(self) -> list[dict[str, object]]:
            nonlocal calls
            calls += 1
            await release.wait()
            return [{"order_id": "partial-entry", "terminal": True}]

    service = OkxSyncService(
        order_fact_recovery_trigger=lambda mode: recovery_requests.append(mode)
    )

    assert service._start_partial_entry_recovery(Executor()) is True
    assert service._start_partial_entry_recovery(Executor()) is False
    release.set()
    task = service._partial_entry_recovery_task
    assert task is not None
    await task
    await asyncio.sleep(0)

    assert calls == 1
    assert recovery_requests == ["paper"]
    assert service._partial_entry_recovery_task is None


def test_normalized_open_position_context_uses_contract_value_and_stable_open_time() -> None:
    opened_at = datetime.now(UTC) - timedelta(hours=7)
    updated_at = datetime.now(UTC)
    context = normalized_open_position_context(
        {
            "model_name": "ensemble_trader",
            "symbol": "AUCTION/USDT:USDT",
            "side": "short",
            "quantity": 99.5,
            "contracts": 99.5,
            "contractSize": 0.1,
            "entryPrice": 3.532,
            "markPrice": 3.528,
            "unrealizedPnl": 0.0398,
            "leverage": 10,
            "info": {
                "instId": "AUCTION-USDT-SWAP",
                "posId": "auction-pos",
                "pos": "99.5",
                "ctVal": "0.1",
                "avgPx": "3.532",
                "markPx": "3.528",
                "last": "3.7",
                "upl": "0.0398",
                "cTime": str(int(opened_at.timestamp() * 1000)),
                "uTime": str(int(updated_at.timestamp() * 1000)),
            },
        },
        symbol_normalizer=normalize_trading_symbol,
        float_parser=_float,
    )

    assert context["symbol"] == "AUCTION/USDT"
    assert context["quantity"] == pytest.approx(9.95)
    assert context["current_price"] == 3.528
    assert context["protection_trigger_price"] == 3.7
    assert context["contracts"] == pytest.approx(99.5)
    assert context["contract_size"] == pytest.approx(0.1)
    assert context["notional"] == pytest.approx(35.1434)
    assert str(context["created_at"]).startswith(opened_at.isoformat(timespec="seconds")[:19])
    assert not str(context["created_at"]).startswith(updated_at.isoformat(timespec="seconds")[:19])


def test_normalized_open_position_context_does_not_copy_obsolete_policy_metadata() -> None:
    context = normalized_open_position_context(
        {
            "model_name": "ensemble_trader",
            "symbol": "BTC/USDT:USDT",
            "side": "long",
            "contracts": "10",
            "entry_price": "100",
            "current_price": "101",
            "entry_exchange_order_id": "entry-a,entry-b",
            "entry_legs": [{"exchange_order_id": "entry-a"}, {"exchange_order_id": "entry-b"}],
            "entry_fee": 0.12,
            "current_management_contract": {
                "contract_version": "2026-07-15.current-position-management.v1",
                "management_eligible": True,
                "exit_fee_rate_proxy": 0.0006,
            },
            "profit_first_trade_plan": {"decision_lane": "old"},
            "profit_first_exit_plan": {"max_hold_minutes": 360},
            "info": {"ctVal": "0.1", "instId": "BTC-USDT-SWAP", "posId": "btc-pos"},
        },
        symbol_normalizer=normalize_trading_symbol,
        float_parser=_float,
    )

    assert context["entry_exchange_order_id"] == "entry-a,entry-b"
    assert context["entry_legs"] == [
        {"exchange_order_id": "entry-a"},
        {"exchange_order_id": "entry-b"},
    ]
    assert context["entry_fee_usdt"] == pytest.approx(0.12)
    assert context["exit_fee_rate"] == pytest.approx(0.0006)
    assert context["current_management_contract"]["management_eligible"] is True
    assert "profit_first_trade_plan" not in context
    assert "profit_first_exit_plan" not in context


def test_normalized_context_preserves_paper_training_horizon_lifecycle() -> None:
    lifecycle = {
        "version": "2026-07-22.paper-training-position-lifecycle.v1",
        "kind": "normal_paper_training_position",
        "symbol": "PEPE/USDT",
        "side": "short",
        "horizon_minutes": 10.0,
    }
    context = normalized_open_position_context(
        {
            "symbol": "PEPE/USDT:USDT",
            "side": "short",
            "contracts": 171.7,
            "entry_price": 0.00000284,
            "current_price": 0.00000285,
            "execution_mode": "paper",
            "paper_training_lifecycle": lifecycle,
            "info": {
                "ctVal": "10000000",
                "instId": "PEPE-USDT-SWAP",
                "posId": "pepe-pos",
            },
        },
        symbol_normalizer=normalize_trading_symbol,
        float_parser=_float,
    )

    assert context["paper_training_lifecycle"] == lifecycle


@pytest.mark.parametrize("native", [False, True])
def test_normal_training_scope_survives_context_normalization(native: bool) -> None:
    lifecycle = {"selection_reason": "paper_training_entry", "entry_decision_id": 786153}
    payload = {
        "symbol": "BTC/USDT",
        "side": "short",
        "quantity": 2.0,
        "entry_price": 100.0,
        "current_price": 100.0,
        "normal_paper_lifecycle": lifecycle,
        "execution_mode": "paper",
    }
    if native:
        payload.update(contracts=2.0, contractSize=1.0)
    context = normalized_open_position_context(
        payload,
        symbol_normalizer=normalize_trading_symbol,
        float_parser=_float,
    )
    assert context["normal_paper_lifecycle"] == lifecycle


@pytest.mark.asyncio
@pytest.mark.parametrize("decision_side", ["short", "long"])
async def test_local_context_recovers_training_scope_from_exact_entry_snapshot(
    monkeypatch,
    decision_side,
) -> None:
    contract = {
        "version": NORMAL_PAPER_TRADE_VERSION,
        "symbol": "BTC/USDT",
        "side": decision_side,
        "selection_reason": "paper_training_entry",
        "prediction_horizon_minutes": 30.0,
        "expected_net_return_pct": 0.8,
        "current_raw_expected_return_pct": 0.9,
        "direction_objective_net_return_pct": 0.3,
        "objective_net_return_pct": 0.3,
        "authorized": True,
        "execution_scope": "paper_only",
        "entry_type": "normal_strategy_trade",
        "trade_kind": "normal_strategy_trade",
        "trade_mode": "paper",
        "decision_authority": "ensemble",
        "production_permission": False,
        "current_edge_validated": True,
        "paper_quality_observation_only": False,
        "paper_quality_mode": "training",
        "paper_training_only": True,
        "strong_expert_opposition": False,
        "uses_shared_order_pipeline": True,
        "uses_shared_position_ledger": True,
        "continuous_training_after_trusted_settlement": True,
        "risk_override_permission": False,
        "valid_for_seconds": 1800.0,
        "single_trade_risk_fraction_cap": PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION,
        "leverage_policy": NORMAL_PAPER_TRADE_LEVERAGE_POLICY,
        "model_leverage_role": "upper_bound_when_explicit",
        "loss_probability": 0.25,
        "quant_evidence_families": ["local_ml"],
        "quant_quality_permissions": paper_quality_permissions(),
        "paper_training_reasons": ["historical_quality_gate_is_observation_only"],
    }
    contract["contract_fingerprint"] = _fingerprint(_contract_fingerprint_payload(contract))
    contract["paper_quality_mode"] = "training"
    contract["paper_quality_observation_only"] = False
    contract["paper_training_only"] = True
    contract["paper_training_reasons"] = ["historical_quality_gate_is_observation_only"]
    contract["uses_shared_order_pipeline"] = True
    contract["uses_shared_position_ledger"] = True
    contract["continuous_training_after_trusted_settlement"] = True
    contract["risk_override_permission"] = False
    contract["contract_fingerprint"] = _fingerprint(_contract_fingerprint_payload(contract))
    position = SimpleNamespace(
        id=1,
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        side="short",
        entry_price=100.0,
        current_price=100.0,
        quantity=1.0,
        leverage=2.0,
        unrealized_pnl=0.0,
        stop_loss_price=104.0,
        take_profit_price=94.0,
        is_open=True,
        created_at=datetime.now(UTC),
        entry_exchange_order_id="entry-1",
        current_management_contract={},
        execution_mode="paper",
    )
    decision = SimpleNamespace(
        id=9,
        symbol="BTC/USDT",
        action=decision_side,
        is_paper=True,
        was_executed=True,
        executed_at=datetime.now(UTC),
        decision_learning_snapshot={"normal_paper_trade": contract},
    )

    class Session:
        calls = 0

        async def execute(self, _statement):
            self.calls += 1
            return SimpleNamespace(all=lambda: [("entry-1", 9)] if self.calls == 1 else [decision])

    @asynccontextmanager
    async def read_session():
        yield Session()

    class Repo:
        def __init__(self, session):
            pass

        async def get_position_records(self, **kwargs):
            return [position]

    monkeypatch.setattr(sync_module, "get_read_session_ctx", read_session)
    monkeypatch.setattr(sync_module, "TradeRepository", Repo)
    service = OkxSyncService(
        symbol_normalizer=normalize_trading_symbol,
        float_parser=_float,
    )
    positions = await service.get_local_open_positions_context(strict=True)
    lifecycle = positions[0]["normal_paper_lifecycle"]
    if decision_side == "short":
        assert lifecycle["selection_reason"] == "paper_training_entry"
        assert lifecycle["entry_decision_id"] == 9
    else:
        assert lifecycle == {}


def _management_contract(*, contracts: float = 109.0, quantity: float = 109.0) -> dict:
    return {
        "contract_version": CURRENT_POSITION_MANAGEMENT_VERSION,
        "kind": CURRENT_POSITION_MANAGEMENT_KIND,
        "management_eligible": True,
        "blockers": [],
        "symbol": "KAITO/USDT",
        "side": "long",
        "contracts": contracts,
        "quantity": quantity,
    }


def test_normalized_context_restores_contract_size_from_matching_management_contract() -> None:
    context = normalized_open_position_context(
        {
            "symbol": "KAITO/USDT:USDT",
            "side": "long",
            "contracts": 109.0,
            "entryPrice": 0.80,
            "markPrice": 0.81,
            "notional": 88.225557,
            "execution_mode": "paper",
            "current_management_contract": _management_contract(),
            "info": {
                "instId": "KAITO-USDT-SWAP",
                "pos": "109",
                "avgPx": "0.80",
                "markPx": "0.81",
                "notionalUsd": "88.225557",
            },
        },
        symbol_normalizer=normalize_trading_symbol,
        float_parser=_float,
    )

    assert context["quantity"] == pytest.approx(109.0)
    assert context["contract_size"] == pytest.approx(1.0)
    assert context["contract_size_source"] == ("current_management_contract_okx_contract_spec")


def test_normalized_context_does_not_restore_contract_size_after_contracts_change() -> None:
    context = normalized_open_position_context(
        {
            "symbol": "KAITO/USDT:USDT",
            "side": "long",
            "contracts": 108.0,
            "entryPrice": 0.80,
            "markPrice": 0.81,
            "notional": 87.415557,
            "execution_mode": "paper",
            "current_management_contract": _management_contract(),
            "info": {
                "instId": "KAITO-USDT-SWAP",
                "pos": "108",
                "avgPx": "0.80",
                "markPx": "0.81",
                "notionalUsd": "87.415557",
            },
        },
        symbol_normalizer=normalize_trading_symbol,
        float_parser=_float,
    )

    assert context["quantity"] != pytest.approx(109.0)
    assert context["contract_size_source"] == "exchange_position_snapshot"


def test_normalized_context_keeps_inverse_contract_dynamic_base_quantity() -> None:
    context = normalized_open_position_context(
        {
            "symbol": "BTC/USD:BTC",
            "side": "long",
            "contracts": 10.0,
            "entryPrice": 99000.0,
            "markPrice": 100000.0,
            "notional": 1000.0,
            "current_management_contract": {
                **_management_contract(contracts=10.0, quantity=0.02),
                "symbol": "BTC/USD",
                "contract_size": 100.0,
                "ct_type": "inverse",
            },
            "contractSpec": {
                "instId": "BTC-USD-SWAP",
                "ctVal": "100",
                "ctMult": "1",
                "ctValCcy": "USD",
                "settleCcy": "BTC",
                "ctType": "inverse",
                "source": "okx_public_instruments",
            },
            "info": {
                "instId": "BTC-USD-SWAP",
                "pos": "10",
                "avgPx": "99000",
                "markPx": "100000",
                "notionalUsd": "1000",
            },
        },
        symbol_normalizer=normalize_trading_symbol,
        float_parser=_float,
    )

    assert context["quantity"] == pytest.approx(0.01)
    assert context["contract_size"] == pytest.approx(100.0)
    assert context["notional"] == pytest.approx(1000.0)


def test_merge_local_position_candidates_keeps_order_identity_without_old_plans() -> None:
    merged = _merge_local_position_candidates(
        [
            {
                "symbol": "BTC/USDT",
                "side": "long",
                "created_at": "2026-07-03T01:00:00+00:00",
                "entry_exchange_order_id": "entry-a",
                "entry_legs": [{"exchange_order_id": "entry-a"}],
            },
            {
                "symbol": "BTC/USDT",
                "side": "long",
                "created_at": "2026-07-03T02:00:00+00:00",
                "entry_exchange_order_id": "entry-b",
                "entry_legs": [{"exchange_order_id": "entry-b"}],
            },
        ],
        exchange_position={"symbol": "BTC-USDT-SWAP", "side": "long", "info": {"posId": "btc-pos"}},
    )

    assert merged["entry_exchange_order_id"] == "entry-a,entry-b"
    assert merged["created_at"] == "2026-07-03T01:00:00+00:00"
    assert {leg["exchange_order_id"] for leg in merged["entry_legs"]} == {"entry-a", "entry-b"}
    assert "profit_first_trade_plan" not in merged
    assert "profit_first_exit_plan" not in merged


def test_okx_close_fill_order_payload_persists_native_fill_fact() -> None:
    filled_at = datetime(2026, 7, 2, 1, 20, 53, tzinfo=UTC)
    payload = _okx_close_fill_order_payload(
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="SAND/USDT",
        side="buy",
        quantity=1455.0,
        price=0.0498,
        fee=0.0289836,
        decision_id=123,
        close_order_id="3706182741831417856",
        filled_at=filled_at,
        close_fill={
            "source": "okx_fills_history",
            "pnl": -3.58808175,
            "contracts": 145.5,
            "contract_size": 10.0,
            "contract_size_source": "okx_public_instruments",
            "quantity": 1455.0,
            "order_info": {
                "instId": "SAND-USDT-SWAP",
                "tradeId": "sand-close-trade",
                "fillSz": "145.5",
                "fillPnl": "-3.58808175",
                "ts": str(int(filled_at.timestamp() * 1000)),
            },
        },
        okx_inst_id="SAND-USDT-SWAP",
    )

    assert payload["okx_sync_status"] == "okx_confirmed"
    assert payload["okx_fill_contracts"] == pytest.approx(145.5)
    assert payload["okx_fill_pnl"] == pytest.approx(-3.58808175)
    assert payload["okx_raw_fills"]["fills_history_confirmed"] is True
    assert payload["okx_raw_fills"]["contract_size_verified"] is True
    assert payload["okx_raw_fills"]["contract_size_source"] == "okx_public_instruments"


def test_okx_close_fill_order_payload_does_not_invent_contract_size_authority() -> None:
    payload = _okx_close_fill_order_payload(
        model_name="ensemble_trader",
        execution_mode="paper",
        symbol="HBAR/USDT",
        side="sell",
        quantity=190.0,
        price=0.0738,
        fee=0.007011,
        decision_id=112901,
        close_order_id="3771703227805569024",
        filled_at=datetime(2026, 7, 24, 15, 45, 15, tzinfo=UTC),
        close_fill={
            "source": "okx_fills_history",
            "contracts": 1.9,
            "contract_size": 100.0,
            "order_info": {
                "instId": "HBAR-USDT-SWAP",
                "tradeId": "40613588",
                "fillSz": "1.9",
            },
        },
        okx_inst_id="HBAR-USDT-SWAP",
    )

    assert payload["okx_raw_fills"]["contract_size"] == 100.0
    assert payload["okx_raw_fills"]["contract_size_verified"] is False
    assert payload["okx_raw_fills"]["contract_size_source"] == "missing"


@pytest.mark.parametrize("terminal_partial", [False, True])
@pytest.mark.parametrize("concurrent_exit", [False, True])
@pytest.mark.asyncio
async def test_management_refresh_builds_one_contract_for_fragmented_okx_net_position(
    monkeypatch: pytest.MonkeyPatch,
    concurrent_exit: bool,
    terminal_partial: bool,
) -> None:
    first = SimpleNamespace(
        id=1,
        is_open=True,
        execution_mode="paper",
        symbol="BTC/USDT",
        side="long",
        quantity=2.0,
        entry_price=100.0,
        entry_fee=9.0,
        entry_exchange_order_id="entry-a",
        current_management_contract={},
        updated_at=None,
    )
    second = SimpleNamespace(
        id=2,
        is_open=True,
        execution_mode="paper",
        symbol="BTC/USDT",
        side="long",
        quantity=1.0,
        entry_price=100.0,
        entry_fee=7.0,
        entry_exchange_order_id="entry-b",
        current_management_contract={},
        updated_at=None,
    )
    orders = [
        SimpleNamespace(
            exchange_order_id="entry-a",
            status="filled",
            okx_raw_fills={
                "fee_abs": 0.2,
                "fills_history_confirmed": True,
                "order_id": "entry-a",
            },
            price=100.0,
            quantity=2.0,
            decision_id=11,
        ),
        SimpleNamespace(
            exchange_order_id="entry-b",
            status="filled",
            okx_raw_fills={
                "fee_abs": 0.1,
                "fills_history_confirmed": True,
                "order_id": "entry-b",
            },
            price=100.0,
            quantity=1.0,
            decision_id=12,
        ),
    ]

    if terminal_partial:
        for order in orders:
            order.status = "partial"
            order.okx_state = "canceled"
            order.okx_sync_status = "okx_confirmed"
            order.okx_fill_contracts = order.quantity
            order.okx_trade_ids = "fill-" + order.exchange_order_id

    decision_rows = [
        SimpleNamespace(
            id=11,
            symbol="BTC/USDT",
            action="open_long",
            is_paper=True,
            was_executed=True,
            decision_learning_snapshot={
                "profit_risk_sizing": {"risk_fraction": 0.01},
                "normal_paper_trade": build_normal_paper_trade_contract(
                    symbol="BTC/USDT",
                    side="long",
                    selection_reason="paper_training_entry",
                    direction_support={
                        "eligible": True,
                        "selected_side": "long",
                        "prediction_horizon_minutes": 30.0,
                        "expected_net_return_pct": 0.8,
                        "raw_expected_return_pct": 0.9,
                        "objective_net_return_pct": 0.3,
                        "loss_probability": 0.25,
                        "quant_evidence_families": ["local_ml"],
                        "quant_quality_permissions": paper_quality_permissions(),
                        "paper_training_only": True,
                        "paper_training_reasons": ["historical_quality_gate_is_observation_only"],
                        "strong_expert_opposition": False,
                    },
                ),
            },
        ),
        SimpleNamespace(
            id=12,
            symbol="BTC/USDT",
            action="open_long",
            is_paper=True,
            was_executed=True,
            decision_learning_snapshot={"profit_risk_sizing": {"risk_fraction": 0.01}},
        ),
    ]
    # The exchange order was filled before training became observation-only.
    submitted = decision_rows[0].decision_learning_snapshot["normal_paper_trade"]
    assert submitted["authorized"] is False
    submitted["authorized"] = True
    submitted["contract_fingerprint"] = _fingerprint(_contract_fingerprint_payload(submitted))

    class Result:
        def __init__(self, rows):
            self.rows = rows

        def scalars(self):
            return self

        def all(self):
            return self.rows

    class Session:
        calls = 0

        async def execute(self, _statement):
            self.calls += 1
            if "FOR UPDATE" in str(_statement):
                return Result(
                    [
                        SimpleNamespace(id=1, current_management_contract={}),
                        SimpleNamespace(
                            id=2,
                            current_management_contract=(
                                {
                                    EXIT_INTENT_KEY: {
                                        "state": "exchange_progress_confirmed",
                                        "token": "new-confirmed-exit",
                                        "updated_at": "2026-11-16T07:51:05+00:00",
                                    },
                                    PROFIT_LOCK_LEDGER_KEY: {
                                        "realized_quantity": 0.5,
                                        "updated_at": "2026-11-16T07:51:05+00:00",
                                    },
                                }
                                if concurrent_exit
                                else {}
                            ),
                        ),
                    ]
                )
            return Result(orders if self.calls == 1 else decision_rows)

    monkeypatch.setattr(
        sync_module,
        "validate_entry_contract_lineage",
        lambda _decision, _orders: ({"contract_complete": True}, []),
    )

    async def balance(_mode):
        return {"equity": 1_000.0}

    fee_calls = []

    async def account_fee():
        fee_calls.append("fees")
        return {
            "taker_fee_rate": 0.0005,
            "fee_rate_source": "okx_account_trade_fee.takerU",
            "account_fee_received_at": "2026-11-16T08:00:00+00:00",
        }

    async def executor(_mode):
        return SimpleNamespace(fetch_account_fee_snapshot=account_fee)

    service = OkxSyncService(account_equity_provider=balance, okx_executor_provider=executor)
    refreshed = await service._refresh_current_position_management_contracts(
        session=Session(),
        positions=[first, second],
        exchange_positions=[
            {
                "symbol": "BTC/USDT:USDT",
                "side": "long",
                "contracts": 3.0,
                "contractSize": 1.0,
                "entryPrice": 100.0,
                "markPrice": 101.0,
                "info": {"instId": "BTC-USDT-SWAP", "pos": "3", "posSide": "long"},
            }
        ],
        protection_by_key={
            ("BTC/USDT", "long"): {
                "stop_loss_price": 95.0,
                "take_profit_price": 110.0,
                "protection_orders": [
                    {
                        "algo_id": "oco-a",
                        "state": "live",
                        "contracts": 3.0,
                        "reduce_only": True,
                        "stop_loss_price": 95.0,
                        "take_profit_price": 110.0,
                    }
                ],
            }
        },
        symbol_normalizer=normalize_trading_symbol,
        float_parser=_float,
    )

    contract = first.current_management_contract
    assert refreshed == 2
    assert second.current_management_contract == contract
    assert contract["position_scope"] == "exchange_net_position_group"
    assert contract["position_fragment_ids"] == [1, 2]
    assert contract["original_entry_contract_status"] == "complete_at_entry"
    assert contract["original_entry_contract_gaps"] == []
    assert contract["entry_fee_evidence_complete"] is True
    assert "authoritative_entry_fee_evidence_incomplete" not in contract["blockers"]
    assert contract["entry_fee_usdt"] == pytest.approx(0.3)
    assert fee_calls == ["fees"]
    assert contract["exit_fee_rate"] == pytest.approx(0.0005)
    assert contract["exit_fee_rate_source"] == "okx_account_trade_fee.takerU"
    context = normalized_open_position_context(
        {
            "symbol": "BTC/USDT",
            "side": "long",
            "quantity": 3.0,
            "entry_price": 100.0,
            "current_management_contract": contract,
        },
        symbol_normalizer=normalize_trading_symbol,
        float_parser=_float,
    )
    assert context["exit_fee_rate"] == pytest.approx(0.0005)
    assert first.entry_fee == pytest.approx(0.2)
    assert second.entry_fee == pytest.approx(0.1)
    assert contract["contracts"] == pytest.approx(3.0)
    assert contract["normal_paper_lifecycle"]["selection_reason"] == "paper_training_entry"
    assert contract["normal_paper_lifecycle"]["entry_decision_id"] == 11
    if concurrent_exit:
        assert contract[EXIT_INTENT_KEY]["token"] == "new-confirmed-exit"
        assert contract[PROFIT_LOCK_LEDGER_KEY]["realized_quantity"] == pytest.approx(0.5)
    assert current_position_management_contract_complete(
        SimpleNamespace(
            symbol="BTC/USDT",
            side="long",
            quantity=3.0,
            entry_price=100.0,
            entry_fee=0.3,
            stop_loss_price=95.0,
            take_profit_price=110.0,
        ),
        contract,
    )


@pytest.mark.asyncio
async def test_management_fee_cache_preserves_receipt_and_bounds_stale_fallback() -> None:
    calls = []

    async def fees():
        calls.append("fees")
        if len(calls) > 1:
            raise RuntimeError("temporary fee endpoint failure")
        return {
            "taker_fee_rate": 0.0005,
            "fee_rate_source": "okx_account_trade_fee.takerU",
            "account_fee_received_at": "2026-11-16T08:00:00+00:00",
        }

    async def executor(_mode):
        return SimpleNamespace(fetch_account_fee_snapshot=fees)

    service = OkxSyncService(okx_executor_provider=executor)
    first = await service._current_management_exit_fee_facts()
    first["exit_fee_rate"] = 0.0
    second = await service._current_management_exit_fee_facts()
    assert second["exit_fee_rate"] == 0.0005
    assert calls == ["fees"]

    cached_at, cached = service._management_exit_fee_snapshot
    service._management_exit_fee_snapshot = (cached_at - 61.0, cached)
    fallback = await service._current_management_exit_fee_facts()
    assert fallback == second
    assert service._management_exit_fee_snapshot[0] == cached_at - 61.0

    service._management_exit_fee_snapshot = (cached_at - 301.0, cached)
    assert await service._current_management_exit_fee_facts() == {}
    assert len(calls) == 3


@pytest.mark.parametrize("rate", [None, 0.0, -0.0005, float("nan"), float("inf")])
@pytest.mark.asyncio
async def test_management_fee_cache_rejects_invalid_account_rate(rate) -> None:
    async def fees():
        return {"taker_fee_rate": rate, "account_fee_received_at": "2026-11-16T08:00:00Z"}

    async def executor(_mode):
        return SimpleNamespace(fetch_account_fee_snapshot=fees)

    service = OkxSyncService(okx_executor_provider=executor)
    assert await service._current_management_exit_fee_facts() == {}
    assert service._management_exit_fee_snapshot is None


@pytest.mark.parametrize("mark_price", [101.0, 99.0])
@pytest.mark.asyncio
async def test_management_refresh_adds_only_matching_lifecycle_funding_bills(
    monkeypatch: pytest.MonkeyPatch,
    mark_price: float,
) -> None:
    opened_at = datetime(2026, 8, 15, 0, 0, tzinfo=UTC)
    position = SimpleNamespace(
        id=3,
        is_open=True,
        execution_mode="paper",
        symbol="BTC/USDT",
        side="long",
        quantity=2.0,
        entry_price=100.0,
        entry_fee=0.2,
        entry_exchange_order_id="entry-funding",
        current_management_contract={},
        created_at=opened_at,
        updated_at=None,
    )
    order = SimpleNamespace(
        exchange_order_id="entry-funding",
        status="filled",
        okx_raw_fills={
            "fee_abs": 0.2,
            "fills_history_confirmed": True,
            "order_id": "entry-funding",
        },
        price=100.0,
        quantity=2.0,
        decision_id=13,
    )
    bills = [
        SimpleNamespace(
            inst_id="BTC-USDT-SWAP",
            pos_side="long",
            bill_ts=opened_at + timedelta(hours=8),
            funding_fee=12.5,
        ),
        SimpleNamespace(
            inst_id="BTC-USDT-SWAP",
            pos_side="short",
            bill_ts=opened_at + timedelta(hours=8),
            funding_fee=999.0,
        ),
        SimpleNamespace(
            inst_id="ETH-USDT-SWAP",
            pos_side="long",
            bill_ts=opened_at + timedelta(hours=8),
            funding_fee=888.0,
        ),
        SimpleNamespace(
            inst_id="BTC-USDT-SWAP",
            pos_side="long",
            bill_ts=opened_at - timedelta(hours=8),
            funding_fee=777.0,
        ),
    ]
    decision = SimpleNamespace(
        id=13,
        symbol="BTC/USDT",
        action="open_long",
        is_paper=True,
        was_executed=True,
        decision_learning_snapshot={"profit_risk_sizing": {"risk_fraction": 0.01}},
    )

    class Result:
        def __init__(self, rows):
            self.rows = rows

        def scalars(self):
            return self

        def all(self):
            return self.rows

    class Session:
        execute_count = 0

        async def execute(self, _statement):
            self.execute_count += 1
            if "FOR UPDATE" in str(_statement):
                return Result(
                    [
                        SimpleNamespace(id=position.id, current_management_contract={}),
                    ]
                )
            return Result(
                [order]
                if self.execute_count == 1
                else [decision]
                if self.execute_count == 2
                else bills
            )

    monkeypatch.setattr(
        sync_module,
        "validate_entry_contract_lineage",
        lambda _decision, _orders: ({"contract_complete": True}, []),
    )

    async def balance(_mode):
        return {"equity": 1_000.0}

    session = Session()
    refreshed = await OkxSyncService(
        account_equity_provider=balance
    )._refresh_current_position_management_contracts(
        session=session,
        positions=[position],
        exchange_positions=[
            {
                "symbol": "BTC/USDT:USDT",
                "side": "long",
                "contracts": 2.0,
                "contractSize": 1.0,
                "entryPrice": 100.0,
                "markPrice": mark_price,
                "notional": mark_price * 2.0,
                "info": {"instId": "BTC-USDT-SWAP", "pos": "2", "posSide": "long"},
            }
        ],
        protection_by_key={
            ("BTC/USDT", "long"): {
                "stop_loss_price": 95.0,
                "take_profit_price": 110.0,
                "protection_orders": [
                    {
                        "algo_id": "oco-funding",
                        "state": "live",
                        "contracts": 2.0,
                        "reduce_only": True,
                        "stop_loss_price": 95.0,
                        "take_profit_price": 110.0,
                    }
                ],
            }
        },
        symbol_normalizer=normalize_trading_symbol,
        float_parser=_float,
    )

    contract = position.current_management_contract
    assert refreshed == 1
    assert session.execute_count == 4
    assert contract["original_entry_contract_status"] == "complete_at_entry"
    assert contract["funding_fee_usdt"] == pytest.approx(12.5)
    assert contract["funding_bill_count"] == 1
    assert contract["funding_fee_source"] == "okx_account_bills"
    assert contract["funding_evidence_complete"] is True
    assert contract["funding_evidence_eligible"] is True
    assert contract["funding_window_opened_at"] == opened_at.isoformat()
    assert contract["current_price"] == pytest.approx(mark_price)


@pytest.mark.asyncio
async def test_confirmed_local_close_order_is_reused_before_remote_fill_lookup() -> None:
    filled_at = datetime.now(UTC)
    order = SimpleNamespace(
        quantity=109.0,
        price=0.81,
        fee=0.04,
        exchange_order_id="kaito-close-1",
        filled_at=filled_at,
        created_at=filled_at,
        okx_fill_contracts=109.0,
        okx_fill_pnl=0.42,
        okx_raw_fills={},
    )

    class ScalarRows:
        def __init__(self, rows):
            self.rows = rows

        def all(self):
            return self.rows

    class Result:
        def __init__(self, rows):
            self.rows = rows

        def scalars(self):
            return ScalarRows(self.rows)

    class Session:
        calls = 0

        @classmethod
        async def execute(cls, _statement):
            cls.calls += 1
            return Result([order] if cls.calls == 1 else [])

    fill = await _confirmed_local_close_fill_for_position(
        Session(),
        SimpleNamespace(
            symbol="KAITO/USDT",
            side="long",
            execution_mode="paper",
            quantity=109.0,
            created_at=filled_at - timedelta(minutes=10),
        ),
    )

    assert fill["source"] == "local_okx_confirmed_close_order"
    assert fill["order_id"] == "kaito-close-1"
    assert fill["quantity"] == pytest.approx(109.0)


@pytest.mark.asyncio
async def test_confirmed_local_close_order_is_not_reused_after_another_position_consumed_it() -> (
    None
):
    filled_at = datetime.now(UTC)
    order = SimpleNamespace(
        quantity=1_000_000.0,
        price=0.000002748,
        fee=0.001374,
        exchange_order_id="pepe-partial-close",
        filled_at=filled_at,
        created_at=filled_at,
        okx_fill_contracts=0.1,
        okx_fill_pnl=-0.003,
        okx_raw_fills={},
    )
    consumed_position = SimpleNamespace(
        id=41,
        close_exchange_order_id="pepe-partial-close",
    )

    class ScalarRows:
        def __init__(self, rows):
            self.rows = rows

        def all(self):
            return self.rows

    class Result:
        def __init__(self, rows):
            self.rows = rows

        def scalars(self):
            return ScalarRows(self.rows)

    class Session:
        calls = 0

        @classmethod
        async def execute(cls, _statement):
            cls.calls += 1
            return Result([order] if cls.calls == 1 else [consumed_position])

    fill = await _confirmed_local_close_fill_for_position(
        Session(),
        SimpleNamespace(
            id=42,
            symbol="PEPE/USDT",
            side="long",
            execution_mode="paper",
            quantity=1_000_000.0,
            created_at=filled_at - timedelta(hours=5),
        ),
    )

    assert fill == {}
