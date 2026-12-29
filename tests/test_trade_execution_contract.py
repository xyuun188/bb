from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from models.decision import _compact_decision_learning_snapshot
from services import trade_execution_contract as trade_execution_contract_module
from services.normal_paper_trade import (
    NORMAL_PAPER_TRADE_SIZING_VERSION,
    build_normal_paper_trade_contract,
)
from services.production_trade_gate import PRODUCTION_TRADE_GATE_VERSION
from services.trade_execution_contract import (
    TradeExecutionContractService,
    _decision_report_projection,
    _is_authoritative_filled_order,
    summarize_trade_execution_contract,
    validate_production_entry_contract,
)
from tests.paper_canary_fixtures import (
    complete_paper_canary_raw,
    historical_fill_drift_raw,
)


def test_execution_policy_separates_normal_paper_trading_from_live_promotion() -> None:
    policy = summarize_trade_execution_contract([])["policy"]

    assert policy["paper_entry_requires_model_promotion"] is False
    assert policy["paper_entry_requires_historical_fee_after_quality_permission"] is True
    assert policy["paper_normal_entry_requires_positive_return_lcb"] is True
    assert policy["paper_validated_entry_requires_positive_return_lcb"] is True
    assert policy["paper_training_entry_authorizes_normal_entry"] is False
    assert policy["paper_training_entry_is_shadow_only"] is True
    assert policy["paper_training_entry_requires_positive_return_lcb"] is True
    assert policy["paper_training_entry_allows_non_positive_return_lcb"] is False
    assert policy["paper_training_entry_requires_finite_downside_stress"] is True
    assert policy["paper_downside_return_is_sizing_stress"] is True
    assert "paper_entry_requires_positive_return_lcb" not in policy
    assert policy["paper_quality_observation_requires_positive_expected_net_return"] is True
    assert policy["paper_quality_observation_requires_positive_return_lcb"] is False
    assert policy["paper_quality_observation_allows_non_positive_return_lcb"] is True
    assert policy["paper_quality_observation_authorizes_normal_entry"] is False
    assert policy["paper_quality_observation_is_shadow_only"] is True
    assert policy["paper_entry_requires_profit_factor"] is True
    assert policy["paper_entry_requires_positive_expected_net_return"] is True
    assert policy["paper_entry_requires_independent_quant_family_count"] == 1
    assert policy["paper_direction_concentration_alert_threshold"] == pytest.approx(0.80)
    assert policy["paper_direction_concentration_is_execution_quota"] is False
    assert policy["live_entry_requires_production_trade_gate"] is True
    assert policy["live_entry_requires_positive_return_lcb"] is True
    assert "paper_exploration_live_permission" not in policy


@pytest.mark.asyncio
async def test_contract_report_marks_bounded_dataset_as_truncated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Result:
        def __init__(self, rows: list[dict[str, int]]) -> None:
            self._rows = rows

        def mappings(self) -> _Result:
            return self

        def all(self) -> list[dict[str, int]]:
            return self._rows

    class _Session:
        def __init__(self) -> None:
            self.calls = 0

        async def execute(self, _statement: object) -> _Result:
            self.calls += 1
            if self.calls == 1:
                return _Result([{"action": "long", "count": 2}])
            if self.calls == 2:
                return _Result([{"id": 1}, {"id": 2}])
            return _Result([])

    @asynccontextmanager
    async def _session_factory():
        yield _Session()

    monkeypatch.setattr(
        trade_execution_contract_module,
        "load_training_epoch_start",
        lambda: datetime(2026, 1, 1, tzinfo=UTC),
    )
    report = await TradeExecutionContractService(_session_factory).report(
        limit=1,
        since=datetime.now(UTC) - timedelta(hours=24),
    )

    assert report["coverage_complete"] is False
    assert report["coverage"]["decision_truncated"] is True


@pytest.mark.asyncio
async def test_market_candidate_volume_does_not_truncate_execution_contract_audit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statements: list[str] = []

    class _Result:
        def __init__(self, rows: list[dict[str, object]]) -> None:
            self._rows = rows

        def mappings(self) -> _Result:
            return self

        def all(self) -> list[dict[str, object]]:
            return self._rows

    class _Session:
        async def execute(self, statement: object) -> _Result:
            statements.append(str(statement))
            if len(statements) == 1:
                return _Result(
                    [
                        {"action": "long", "count": 600},
                        {"action": "short", "count": 450},
                    ]
                )
            return _Result([])

    @asynccontextmanager
    async def _session_factory():
        yield _Session()

    monkeypatch.setattr(
        trade_execution_contract_module,
        "load_training_epoch_start",
        lambda: datetime(2026, 1, 1, tzinfo=UTC),
    )
    report = await TradeExecutionContractService(_session_factory).report(
        hours=24,
        limit=500,
        since=datetime.now(UTC) - timedelta(hours=24),
    )

    assert report["coverage_complete"] is True
    assert report["coverage"]["execution_decision_count"] == 0
    assert report["coverage"]["candidate_entry_decision_count"] == 1050
    assert report["summary"]["decision_count"] == 0
    assert report["summary"]["entry_direction_counts"] == {"long": 600, "short": 450}
    assert "count(*)" in statements[0].lower()
    assert "ai_decisions.is_paper is true" in statements[0].lower()
    assert "ai_decisions.analysis_type" in statements[0].lower()
    assert "ai_decisions.was_executed" in statements[1]


@pytest.mark.asyncio
async def test_contract_report_bounds_decision_ids_before_loading_json_payloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statements: list[str] = []
    monkeypatch.setattr(
        trade_execution_contract_module,
        "load_training_epoch_start",
        lambda: datetime(2026, 1, 1, tzinfo=UTC),
    )

    class _Result:
        def mappings(self) -> _Result:
            return self

        def all(self) -> list[dict[str, object]]:
            return []

    class _Session:
        async def execute(self, statement: object) -> _Result:
            statements.append(str(statement))
            return _Result()

    @asynccontextmanager
    async def _session_factory():
        yield _Session()

    report = await TradeExecutionContractService(_session_factory).report(
        hours=24,
        limit=500,
        since=datetime.now(UTC) - timedelta(hours=24),
    )

    assert report["summary"]["decision_count"] == 0
    assert len(statements) == 4
    assert "count(*)" in statements[0].lower()
    assert "SELECT ai_decisions.id" in statements[1]
    assert " LIMIT " in statements[1]
    assert "raw_llm_response" not in statements[1]
    assert "SELECT orders.id" in statements[2]
    assert "SELECT okx_position_history.id" in statements[3]
    assert "LIMIT" in statements[1]


@pytest.mark.asyncio
async def test_contract_report_batches_exact_entry_evidence_without_reading_exit_payloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy.dialects import postgresql

    statements = []

    class _Result:
        def __init__(self, rows=None):
            self.rows = rows or []

        def mappings(self):
            return self

        def all(self):
            return self.rows

    class _Session:
        async def execute(self, statement):
            statements.append(statement)
            if len(statements) == 2:
                return _Result([{"id": index} for index in range(1, 122)])
            return _Result()

    @asynccontextmanager
    async def session_factory():
        yield _Session()

    monkeypatch.setattr(
        trade_execution_contract_module,
        "load_training_epoch_start",
        lambda: datetime(2026, 1, 1, tzinfo=UTC),
    )
    await TradeExecutionContractService(session_factory).report()

    detail_queries = statements[2:5]
    assert len(statements) == 7
    assert [len(query.compile().params["id_1"]) for query in detail_queries] == [50, 50, 21]
    for query in detail_queries:
        sql = str(query.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))
        assert "CASE WHEN (ai_decisions.action IN" in sql
        assert "'short'" in sql
        assert "'close_short'" not in sql
        assert "execution_reconciliations" in sql
        assert "END AS execution_reconciliations" in sql


def _provenance(*, samples: int = 8, fallback_reason: str = "") -> dict[str, object]:
    return {
        "source": "live_return_distribution",
        "observation_window": "rolling_market_window",
        "sample_count": samples,
        "generated_at": "2026-07-12T08:00:00+00:00",
        "strategy_version": "return-contract-v1",
        "fallback_reason": fallback_reason,
    }


def _entry_raw() -> dict[str, object]:
    provenance = _provenance()
    return {
        "pre_order_execution_facts": {
            "production_eligible": True,
            "input_fingerprint": "test-pre-order-fingerprint",
            "inst_id": "BTC-USDT-SWAP",
            "contract_spec": {
                "ctVal": "0.01",
                "ctMult": "1",
                "source": "okx_public_instruments",
            },
        },
        "live_ml_profit_contract": {
            "eligible": True,
            "expected_net_return_pct": 0.8,
            "return_lcb_pct": 0.2,
            "execution_cost_pct": 0.08,
            "position_size_pct": 0.12,
            "production_source_count": 3,
            "policy_provenance": provenance,
        },
        "opportunity_score": {
            "production_eligible": True,
            "policy_provenance": provenance,
            "funding_cost": {
                "production_eligible": True,
                "adverse_cost_pct": 0.0,
                "reason": "current_direction_funding_cost_ready",
            },
            "execution_cost": {
                "production_eligible": True,
                "total_pct": 0.08,
                "policy_provenance": provenance,
            },
        },
        "profit_risk_sizing": {
            "production_eligible": True,
            "risk_budget_usdt": 3.0,
            "portfolio_risk_limit_applied": False,
            "planned_stressed_loss_usdt": 2.4,
            "stressed_loss_fraction": 0.02,
            "target_notional_usdt": 150.0,
            "final_notional_usdt": 120.0,
            "policy_provenance": provenance,
        },
    }


def _decision(decision_id: int, action: str, raw: dict[str, object]) -> SimpleNamespace:
    return SimpleNamespace(
        id=decision_id,
        symbol="BTC/USDT",
        action=action,
        was_executed=False,
        raw_llm_response=raw,
    )


def test_direction_concentration_audit_warns_without_forcing_opposite_entries() -> None:
    decisions = [
        _decision(index, "short", {})
        for index in range(1, 6)
    ] + [_decision(6, "long", {})]

    report = summarize_trade_execution_contract(
        decisions,
        positions=[
            SimpleNamespace(side="long", realized_pnl=2.5, closed_at="closed"),
            SimpleNamespace(side="short", realized_pnl=-3.0, closed_at="closed"),
        ],
    )
    summary = report["summary"]

    assert summary["entry_direction_counts"] == {"short": 5, "long": 1}
    assert summary["dominant_entry_direction"] == "short"
    assert summary["dominant_entry_direction_share"] == pytest.approx(5 / 6)
    assert summary["direction_concentration_alert"] is True
    assert summary["realized_net_pnl_by_side_usdt"] == {"long": 2.5, "short": -3.0}
    assert summary["closed_position_count_by_side"] == {"long": 1, "short": 1}
    assert report["policy"]["paper_direction_concentration_is_execution_quota"] is False


def _filled_order(
    decision_id: int,
    *,
    quantity: float = 1.2,
    price: float = 100.0,
) -> SimpleNamespace:
    exchange_order_id = f"okx-order-{decision_id}"
    contracts = quantity / 0.01
    return SimpleNamespace(
        decision_id=decision_id,
        execution_mode="paper",
        symbol="BTC/USDT",
        status="filled",
        quantity=quantity,
        price=price,
        exchange_order_id=exchange_order_id,
        okx_fill_contracts=contracts,
        okx_raw_fills={
            "fills_history_confirmed": True,
            "order_id": exchange_order_id,
            "trade_ids": [f"trade-{decision_id}"],
            "inst_id": "BTC-USDT-SWAP",
            "contracts": contracts,
            "contract_size": 0.01,
            "contract_size_verified": True,
            "contract_size_source": "okx_public_instruments",
            "base_quantity": quantity,
            "avg_price": price,
        },
    )


def _rules_canary_raw(
    *,
    final_notional: float = 8.0,
    max_notional: float = 10.0,
    signal_action: str = "long",
) -> dict[str, object]:
    provenance = _provenance()
    stress_fraction = 0.025
    planned_loss = final_notional * stress_fraction
    exchange_minimum = {
        "production_eligible": True,
        "minimum_notional_usdt": 1.0,
    }
    return {
        "pre_order_execution_facts": {
            "production_eligible": True,
            "input_fingerprint": "test-rules-canary-pre-order",
            "inst_id": "BTC-USDT-SWAP",
            "contract_spec": {
                "ctVal": "0.01",
                "ctMult": "1",
                "source": "okx_public_instruments",
            },
        },
        "production_trade_gate": {
            "can_trade": True,
            "mode": "live_rules_canary",
            "decision_authority": "rules",
            "model_can_influence": False,
            "reason": "collecting_authoritative_profit_samples",
            "version": PRODUCTION_TRADE_GATE_VERSION,
            "risk": {
                "max_notional_usdt": max_notional,
                "max_open_positions": 1,
                "max_daily_loss_usdt": 3.0,
            },
        },
        "live_rules_canary_signal": {
            "version": "test-rules-canary-signal",
            "execution_scope": "live_rules_canary",
            "decision_authority": "rules",
            "model_can_influence": False,
            "production_eligible": True,
            "action": signal_action,
            "policy_provenance": provenance,
        },
        "model_shadow_decision": {
            "action": "short",
            "observation_only": True,
            "can_authorize_entry": False,
            "can_change_size_or_leverage": False,
        },
        "live_rules_canary_contract": {
            "execution_scope": "live_rules_canary",
            "production_permission": True,
            "decision_authority": "rules",
            "model_can_influence": False,
            "order_notional_usdt": final_notional,
            "max_notional_usdt": max_notional,
            "exchange_min_notional_usdt": 1.0,
            "gate_version": PRODUCTION_TRADE_GATE_VERSION,
            "gate_reason": "collecting_authoritative_profit_samples",
            "blockers": [],
        },
        "opportunity_score": {
            "production_eligible": False,
            "execution_cost": {
                "production_eligible": True,
                "total_pct": 0.08,
                "order_notional_usdt": final_notional,
                "order_size_complete": True,
                "policy_provenance": provenance,
            },
        },
        "profit_risk_sizing": {
            "contract_version": "test-rules-canary-sizing",
            "contract_lifecycle": "live_rules_canary",
            "production_eligible": True,
            "execution_scope": "live_rules_canary",
            "production_permission": True,
            "decision_authority": "rules",
            "model_can_influence": False,
            "risk_budget_usdt": max(planned_loss, 0.5),
            "planned_stressed_loss_usdt": planned_loss,
            "stressed_loss_fraction": stress_fraction,
            "target_notional_usdt": final_notional,
            "target_inst_id": "BTC-USDT-SWAP",
            "target_price": 100.0,
            "selected_contract_spec": {
                "ctVal": "0.01",
                "ctMult": "1",
                "minSz": "1",
                "lotSz": "1",
            },
            "exchange_minimum_order": exchange_minimum,
            "exchange_min_notional_usdt": 1.0,
            "final_notional_usdt": final_notional,
            "final_margin_usdt": final_notional,
            "final_leverage": 1.0,
            "leverage_tier_selection": {
                "production_eligible": True,
                "max_leverage": 20.0,
            },
            "policy_provenance": provenance,
        },
    }


def test_complete_dynamic_return_entry_contract_is_clean() -> None:
    report = summarize_trade_execution_contract(
        [_decision(1, "long", _entry_raw())],
        orders=[_filled_order(1)],
    )

    assert report["summary"]["executed_entry_count"] == 1
    assert report["summary"]["entry_contract_ready_count"] == 1
    assert report["summary"]["contract_violation_count"] == 0


def _normal_paper_historical_observation_raw() -> dict[str, object]:
    raw = _entry_raw()
    sizing = raw["profit_risk_sizing"]
    sizing.update(
        {
            "contract_version": NORMAL_PAPER_TRADE_SIZING_VERSION,
            "contract_lifecycle": "normal_paper_trade",
            "execution_scope": "paper_only",
            "production_permission": False,
            "account_equity_usdt": 1000.0,
            "risk_budget_usdt": 3.0,
            "planned_stressed_loss_usdt": 2.02,
            "stressed_loss_fraction": 0.02,
            "target_notional_usdt": 100.0,
            "final_notional_usdt": 101.0,
            "fill_notional_ceiling_usdt": 101.5,
            "minimum_order_notional_usdt": 1.0,
            "final_leverage": 3.0,
            "model_requested_leverage": 3.0,
            "model_leverage_is_explicit": True,
            "dynamic_leverage_decision": {
                "version": "dynamic_leverage_allocator_v5",
            },
            "leverage_tier_selection": {
                "production_eligible": True,
                "max_leverage": 20.0,
            },
        }
    )
    sizing["policy_provenance"]["contract_fingerprint"] = "historical-sizing-fingerprint"
    raw["opportunity_score"]["execution_cost"].update(
        {
            "order_size_complete": True,
            "order_notional_usdt": 100.0,
        }
    )
    raw["execution_cost_sizing_pass"] = {"order_size_complete": True}
    raw["normal_paper_trade"] = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support={
            "eligible": True,
            "selected_side": "long",
            "prediction_horizon_minutes": 10.0,
            "expected_net_return_pct": 0.2,
            "objective_net_return_pct": 0.2,
            "raw_expected_return_pct": 0.3,
            "loss_probability": 0.2,
            "current_edge_validated": True,
            "quant_evidence_families": ["local_ml"],
            "quant_quality_permissions": {
                "local_ml": {
                    "paper_execution_permission": True,
                    "paper_execution_evidence": {
                        "sample_count": 10,
                        "average_return": 0.2,
                        "return_lcb": 0.1,
                        "profit_factor": 1.5,
                        "profit_factor_above_break_even": True,
                    },
                    "break_even_contract": {
                        "average_return_above_zero": True,
                        "return_lcb_above_zero": True,
                        "profit_factor_above_one": True,
                    },
                }
            },
        },
    )
    return raw


def test_settled_legacy_notional_drift_is_observation_only() -> None:
    decision_id = 629746
    raw = _normal_paper_historical_observation_raw()
    order = _filled_order(decision_id, quantity=1.01, price=100.0)
    decision = _decision(decision_id, "long", raw)
    decision.was_executed = True

    report = summarize_trade_execution_contract(
        [decision],
        orders=[order],
        authoritative_histories=[
            SimpleNamespace(
                close_status="full",
                mode="paper",
                symbol="BTC/USDT",
                entry_order_ids=[order.exchange_order_id],
                realized_pnl=0.2,
                side="long",
                pos_side="long",
            )
        ],
    )

    assert report["summary"]["contract_violation_count"] == 0
    assert report["summary"]["historical_settlement_observation_count"] == 1
    assert report["summary"]["historical_settlement_observation_reason_counts"] == {
        "normal_paper_execution_cost_notional_too_small": 1,
        "normal_paper_notional_invalid": 1,
    }
    entry = report["entry_contracts"][0]
    assert entry["historical_settlement_observation_only"] is True
    assert entry["contract_status"] == "historical_settlement_observation_only"
    assert set(entry["historical_settlement_observation_reasons"]) == {
        "normal_paper_notional_invalid",
        "normal_paper_execution_cost_notional_too_small",
    }


def test_settled_legacy_notional_drift_stays_blocking_when_risk_exceeds_budget() -> None:
    decision_id = 629747
    raw = _normal_paper_historical_observation_raw()
    raw["profit_risk_sizing"]["risk_budget_usdt"] = 1.0
    order = _filled_order(decision_id, quantity=1.01, price=100.0)
    decision = _decision(decision_id, "long", raw)
    decision.was_executed = True

    report = summarize_trade_execution_contract(
        [decision],
        orders=[order],
        authoritative_histories=[
            SimpleNamespace(
                close_status="full",
                entry_order_ids=[order.exchange_order_id],
                realized_pnl=-3.0,
                side="long",
                pos_side="long",
            )
        ],
    )

    assert report["summary"]["contract_violation_count"] >= 1
    assert report["summary"]["historical_settlement_observation_count"] == 0
    assert "normal_paper_planned_loss_invalid" in report["violation_reason_counts"]


def test_settled_legacy_notional_drift_requires_matching_history_identity() -> None:
    decision_id = 629748
    raw = _normal_paper_historical_observation_raw()
    order = _filled_order(decision_id, quantity=1.01, price=100.0)
    decision = _decision(decision_id, "long", raw)
    decision.was_executed = True

    report = summarize_trade_execution_contract(
        [decision],
        orders=[order],
        authoritative_histories=[
            SimpleNamespace(
                close_status="full",
                mode="live",
                symbol="ETH/USDT",
                entry_order_ids=[order.exchange_order_id],
                realized_pnl=0.2,
                side="long",
                pos_side="long",
            )
        ],
    )

    assert report["summary"]["historical_settlement_observation_count"] == 0
    assert report["summary"]["contract_violation_count"] == 2
    assert report["violation_reason_counts"] == {
        "normal_paper_execution_cost_notional_too_small": 1,
        "normal_paper_notional_invalid": 1,
    }


def test_projected_adverse_funding_cannot_exceed_planned_trade_loss() -> None:
    raw = _entry_raw()
    raw["opportunity_score"]["funding_cost"]["adverse_cost_pct"] = 7.5

    report = summarize_trade_execution_contract(
        [_decision(101, "long", raw)],
        orders=[_filled_order(101)],
    )

    assert report["violation_reason_counts"][
        "projected_adverse_funding_exceeds_planned_stressed_loss"
    ] == 1


def test_production_contract_accepts_persisted_eight_decimal_risk_algebra() -> None:
    raw = _entry_raw()
    raw["profit_risk_sizing"].update(
        {
            "planned_stressed_loss_usdt": 1.28138362,
            "stressed_loss_fraction": 0.0278756,
            "final_notional_usdt": 45.96792255,
        }
    )

    contract, reasons = validate_production_entry_contract(raw)

    assert contract["contract_complete"] is True
    assert reasons == []


def test_non_positive_fee_after_return_cannot_execute() -> None:
    raw = _entry_raw()
    raw["live_ml_profit_contract"]["expected_net_return_pct"] = -0.01
    raw["live_ml_profit_contract"]["return_lcb_pct"] = -0.2

    report = summarize_trade_execution_contract(
        [_decision(2, "short", raw)],
        orders=[_filled_order(2)],
    )

    reasons = report["violation_reason_counts"]
    assert reasons["fee_after_expected_return_not_positive"] == 1
    assert reasons["fee_after_return_lcb_not_positive"] == 1


def test_live_rules_canary_contract_does_not_require_live_ml_profit_contract() -> None:
    report = summarize_trade_execution_contract(
        [_decision(20, "long", _rules_canary_raw())],
        orders=[_filled_order(20, quantity=0.08)],
    )

    assert report["summary"]["executed_entry_count"] == 1
    assert report["summary"]["entry_contract_ready_count"] == 1
    assert report["summary"]["contract_violation_count"] == 0
    assert report["entry_contracts"][0]["contract_lifecycle"] == "live_rules_canary"


def test_entry_notional_uses_okx_contracts_and_public_spec_not_local_quantity() -> None:
    raw = _entry_raw()
    raw["pre_order_execution_facts"].update(
        {
            "inst_id": "ACT-USDT-SWAP",
            "contract_spec": {
                "ctVal": "1",
                "ctMult": "1",
                "source": "okx_public_instruments",
            },
        }
    )
    raw["profit_risk_sizing"].update(
        {
            "target_notional_usdt": 0.0358,
            "final_notional_usdt": 0.0358,
        }
    )
    order = SimpleNamespace(
        decision_id=108685,
        status="filled",
        quantity=40.0,
        price=0.00895,
        exchange_order_id="act-order-4944",
        okx_fill_contracts=4.0,
        okx_raw_fills={
            "fills_history_confirmed": True,
            "order_id": "act-order-4944",
            "trade_ids": ["act-trade-4944"],
            "inst_id": "ACT-USDT-SWAP",
            "contracts": 4.0,
            "contract_size": 1.0,
            "contract_size_verified": True,
            "contract_size_source": "okx_public_instruments",
            "base_quantity": 4.0,
            "avg_price": 0.00895,
        },
    )

    report = summarize_trade_execution_contract(
        [_decision(108685, "long", raw)],
        orders=[order],
    )

    entry = report["entry_contracts"][0]
    assert entry["filled_order_notional_usdt"] == 0.0358
    assert "filled_order_contract_quantity_mismatch" in entry["reasons"]
    assert "filled_order_notional_differs_from_risk_contract" not in entry["reasons"]


def test_entry_contract_accepts_complete_okx_order_detail_fact() -> None:
    order = _filled_order(108686)
    order.okx_raw_fills.update(
        {
            "source": "okx_order_detail",
            "fills_history_confirmed": False,
            "execution_result_confirmed": False,
            "order_detail_confirmed": True,
        }
    )

    report = summarize_trade_execution_contract(
        [_decision(108686, "long", _entry_raw())],
        orders=[order],
    )

    entry = report["entry_contracts"][0]
    assert report["summary"]["entry_contract_ready_count"] == 1
    assert report["summary"]["contract_violation_count"] == 0
    assert entry["filled_order_notional_source"] == (
        "okx_order_detail_contracts_x_pre_order_public_contract_spec_x_fill_price"
    )


def test_recent_okx_fill_identity_gap_is_pending_until_sync_grace_expires() -> None:
    order = _filled_order(108687)
    order.created_at = datetime.now(UTC) - timedelta(minutes=2)
    order.filled_at = order.created_at
    order.okx_raw_fills = {}
    order.okx_fill_contracts = 0.0

    report = summarize_trade_execution_contract(
        [_decision(108687, "long", _entry_raw())],
        orders=[order],
    )

    entry = report["entry_contracts"][0]
    assert report["summary"]["contract_violation_count"] == 0
    assert report["summary"]["entry_authoritative_fill_sync_pending_count"] == 1
    assert entry["contract_status"] == "pending_authoritative_fill_sync"
    assert entry["contract_complete"] is False


def test_recent_okx_contract_size_gap_is_pending_until_sync_grace_expires() -> None:
    order = _filled_order(108689)
    order.created_at = datetime.now(UTC) - timedelta(minutes=2)
    order.filled_at = order.created_at
    order.okx_raw_fills.update(
        {
            "contract_size": None,
            "contract_size_verified": False,
            "contract_size_source": "okx_public_instruments_missing",
            "base_quantity": None,
        }
    )

    report = summarize_trade_execution_contract(
        [_decision(108689, "long", _entry_raw())],
        orders=[order],
    )

    entry = report["entry_contracts"][0]
    assert report["summary"]["contract_violation_count"] == 0
    assert report["summary"]["entry_authoritative_fill_sync_pending_count"] == 1
    assert entry["contract_status"] == "pending_authoritative_fill_sync"
    assert entry["reasons"] == [
        "filled_order_contract_size_not_okx_public_instruments"
    ]


def test_stale_okx_contract_size_gap_remains_a_contract_violation() -> None:
    order = _filled_order(108690)
    order.created_at = datetime.now(UTC) - timedelta(minutes=20)
    order.filled_at = order.created_at
    order.okx_raw_fills.update(
        {
            "contract_size": None,
            "contract_size_verified": False,
            "contract_size_source": "okx_public_instruments_missing",
            "base_quantity": None,
        }
    )

    report = summarize_trade_execution_contract(
        [_decision(108690, "long", _entry_raw())],
        orders=[order],
    )

    assert report["summary"]["contract_violation_count"] == 1
    assert report["summary"]["entry_authoritative_fill_sync_pending_count"] == 0
    assert report["violation_reason_counts"] == {
        "filled_order_contract_size_not_okx_public_instruments": 1
    }


def test_stale_okx_fill_identity_gap_remains_a_contract_violation() -> None:
    order = _filled_order(108688)
    order.created_at = datetime.now(UTC) - timedelta(minutes=20)
    order.filled_at = order.created_at
    order.okx_raw_fills = {}
    order.okx_fill_contracts = 0.0

    report = summarize_trade_execution_contract(
        [_decision(108688, "long", _entry_raw())],
        orders=[order],
    )

    assert report["summary"]["contract_violation_count"] == 1
    assert report["summary"]["entry_authoritative_fill_sync_pending_count"] == 0
    assert report["violation_reason_counts"] == {
        "filled_order_okx_fill_identity_incomplete": 1
    }


def test_live_rules_canary_contract_enforces_gate_notional_limit() -> None:
    report = summarize_trade_execution_contract(
        [
            _decision(
                21,
                "short",
                _rules_canary_raw(
                    final_notional=12.0,
                    max_notional=10.0,
                    signal_action="short",
                ),
            )
        ],
        orders=[_filled_order(21, quantity=0.12)],
    )

    reasons = report["violation_reason_counts"]
    assert reasons == {
        "filled_order_notional_above_rules_canary_limit": 1,
        "rules_canary_order_notional_above_gate_limit": 1,
    }


def test_live_rules_canary_contract_rejects_notional_below_exchange_minimum() -> None:
    raw = _rules_canary_raw(final_notional=0.5)

    report = summarize_trade_execution_contract(
        [_decision(23, "long", raw)],
        orders=[_filled_order(23, quantity=0.005)],
    )

    reasons = report["violation_reason_counts"]
    assert reasons["rules_canary_notional_below_exchange_minimum"] == 1


def test_live_rules_canary_contract_requires_authoritative_rule_signal() -> None:
    raw = _rules_canary_raw()
    raw.pop("live_rules_canary_signal")

    report = summarize_trade_execution_contract(
        [_decision(22, "long", raw)],
        orders=[_filled_order(22, quantity=0.08)],
    )

    reasons = report["violation_reason_counts"]
    assert reasons["rules_canary_signal_missing_or_ineligible"] == 1
    assert reasons["rules_canary_signal_authority_invalid"] == 1
    assert reasons["rules_canary_signal_model_influence_invalid"] == 1
    assert reasons["rules_canary_signal_provenance_incomplete"] == 1


def test_missing_cost_or_provenance_fails_closed() -> None:
    raw = _entry_raw()
    raw["opportunity_score"]["execution_cost"] = {}
    raw["profit_risk_sizing"]["policy_provenance"] = {}

    report = summarize_trade_execution_contract(
        [_decision(3, "long", raw)],
        orders=[_filled_order(3)],
    )

    reasons = report["violation_reason_counts"]
    assert reasons["live_execution_cost_incomplete"] == 1
    assert reasons["execution_cost_provenance_incomplete"] == 1
    assert reasons["dynamic_risk_budget_provenance_incomplete"] == 1


@pytest.mark.parametrize("version", [
    "2026-10-30.normal-paper-strategy-trade.v21",
    "2026-10-31.normal-paper-strategy-trade.v22",
])
def test_historical_training_settlement_uses_persisted_budget_caps(version) -> None:
    raw = _entry_raw()
    raw["normal_paper_trade"] = {
        "version": version,
        "authorized": True,
        "trade_mode": "paper",
        "execution_scope": "paper_only",
        "entry_type": "normal_strategy_trade",
        "trade_kind": "normal_strategy_trade",
        "production_permission": False,
        "selection_reason": "paper_training_entry",
        "symbol": "BTC/USDT",
        "side": "long",
        "single_trade_risk_fraction_cap": 0.0001,
        "portfolio_risk_fraction_cap": 0.0003,
    }
    raw["profit_risk_sizing"].update(
        {
            "contract_version": NORMAL_PAPER_TRADE_SIZING_VERSION,
            "contract_lifecycle": "normal_paper_trade",
            "execution_scope": "paper_only",
            "production_permission": False,
            "production_eligible": True,
            "account_equity_usdt": 1000.0,
            "risk_budget_usdt": 0.1,
            "planned_stressed_loss_usdt": 0.1,
            "stressed_loss_fraction": 0.01,
            "target_notional_usdt": 10.0,
            "final_notional_usdt": 10.0,
            "fill_notional_ceiling_usdt": 10.0,
            "minimum_order_notional_usdt": 1.0,
            "portfolio_risk_limit_applied": True,
            "portfolio_risk_budget_usdt": 0.3,
            "current_training_portfolio_stressed_loss_usdt": 0.0,
        }
    )

    report = summarize_trade_execution_contract(
        [_decision(401, "long", raw)],
        orders=[_filled_order(401, quantity=0.1)],
    )

    assert (
        report["violation_reason_counts"].get(
            "normal_paper_training_portfolio_budget_invalid"
        )
        is None
    )
    assert (
        report["violation_reason_counts"].get(
            "normal_paper_training_portfolio_risk_cap_exceeded"
        )
        is None
    )


def _v23_shared_risk_training_raw() -> dict[str, object]:
    raw = _normal_paper_historical_observation_raw()
    raw["normal_paper_trade"].update({
        "version": "2026-11-14.normal-paper-strategy-trade.v23",
        "selection_reason": "paper_training_entry",
        "paper_training_only": True,
    })
    raw["profit_risk_sizing"].update({
        "production_eligible": True,
        "final_notional_usdt": 100.0,
        "planned_stressed_loss_usdt": 2.0,
        "portfolio_risk_limit_applied": False,
    })
    return raw


@pytest.mark.parametrize("version", [
    "2026-11-14.normal-paper-strategy-trade.v23",
    "2026-11-22.normal-paper-strategy-trade.v26",
    "2026-11-22.normal-paper-strategy-trade.v27",
])
def test_historical_training_fill_retains_normal_budget_after_protocol_migration(version) -> None:
    raw = _v23_shared_risk_training_raw()
    raw["normal_paper_trade"]["version"] = version
    if version.endswith(".v26"):
        raw["profit_risk_sizing"].update({
            "version": "2026-11-22.normal-paper-dynamic-risk.v16",
            "return_lcb_pct": -1.3,
        })
    elif version.endswith(".v27"):
        raw["normal_paper_trade"]["objective_net_return_pct"] = -1.316
        raw["profit_risk_sizing"].update({
            "contract_version": NORMAL_PAPER_TRADE_SIZING_VERSION,
            "return_lcb_pct": -1.316,
        })
    report = summarize_trade_execution_contract(
        [_decision(402, "long", raw)], orders=[_filled_order(402, quantity=1.0)],
    )
    assert report["summary"]["entry_contract_ready_count"] == 1
    assert report["violation_reason_counts"] == {}
    _, reasons = trade_execution_contract_module.validate_normal_paper_entry_contract(raw)
    assert "normal_paper_historical_contract_not_authorized_for_new_entry" in reasons


@pytest.mark.parametrize("mutation, reason", [
    ("exceeded_budget", "normal_paper_single_trade_risk_cap_exceeded"),
    ("changed_cap", "normal_paper_training_shared_risk_policy_invalid"),
    ("unexpected_portfolio_limit", "normal_paper_unexpected_portfolio_risk_limit"),
])
def test_v23_training_settlement_still_checks_its_own_risk_policy(mutation, reason) -> None:
    raw = _v23_shared_risk_training_raw()
    if mutation == "exceeded_budget":
        raw["profit_risk_sizing"]["risk_budget_usdt"] = 6.0
    elif mutation == "changed_cap":
        raw["normal_paper_trade"]["single_trade_risk_fraction_cap"] = 0.01
    else:
        raw["profit_risk_sizing"]["portfolio_risk_limit_applied"] = True
    report = summarize_trade_execution_contract(
        [_decision(403, "long", raw)], orders=[_filled_order(403, quantity=1.0)],
    )
    assert reason in report["violation_reason_counts"]


def test_obsolete_policy_payload_is_rejected_even_when_nested() -> None:
    raw = _entry_raw()
    raw["diagnostics"] = {"profit_first_trade_plan": {"decision_lane": "old"}}

    report = summarize_trade_execution_contract(
        [_decision(4, "long", raw)],
        orders=[_filled_order(4)],
    )

    assert report["summary"]["obsolete_policy_payload_count"] == 1
    assert report["violations"][0]["details"]["fields"] == ["profit_first_trade_plan"]


def test_executed_entry_requires_real_filled_order_link() -> None:
    decision = _decision(5, "long", _entry_raw())
    decision.was_executed = True

    report = summarize_trade_execution_contract([decision], orders=[])

    assert report["violation_reason_counts"]["executed_entry_without_filled_order"] == 1


def test_complete_executed_paper_canary_uses_its_own_entry_contract() -> None:
    report = summarize_trade_execution_contract(
        [_decision(11, "long", complete_paper_canary_raw())],
        orders=[_filled_order(11, quantity=0.5)],
    )

    assert report["summary"]["entry_contract_ready_count"] == 1
    assert report["summary"]["contract_violation_count"] == 0
    assert report["entry_contracts"][0]["contract_lifecycle"] == (
        "paper_bootstrap_canary"
    )
    assert report["entry_contracts"][0]["production_permission"] is False


def test_compact_decision_projection_preserves_paper_canary_contract() -> None:
    compact = _compact_decision_learning_snapshot(complete_paper_canary_raw())

    report = summarize_trade_execution_contract(
        [_decision(13, "long", compact)],
        orders=[_filled_order(13, quantity=0.5)],
    )

    assert report["summary"]["entry_contract_ready_count"] == 1
    assert report["summary"]["contract_violation_count"] == 0


def test_report_projection_restores_only_execution_reconciliations() -> None:
    reconciliations = [
        {
            "source": "okx_pre_submit_order_shape",
            "eligible": True,
            "reasons": [],
        }
    ]

    decision = _decision_report_projection(
        {
            "id": 13,
            "symbol": "BTC/USDT",
            "action": "long",
            "was_executed": True,
            "raw_llm_response": {
                "profit_risk_sizing": {"contract_lifecycle": "paper_training"}
            },
            "execution_reconciliations": reconciliations,
        }
    )

    assert decision.raw_llm_response == {
        "profit_risk_sizing": {
            "contract_lifecycle": "paper_training",
            "execution_reconciliations": reconciliations,
        }
    }
    assert not hasattr(decision, "execution_reconciliations")


def test_compact_decision_projection_retains_large_execution_contract_fields() -> None:
    raw = _rules_canary_raw()
    raw["profit_risk_sizing"]["large_exchange_diagnostics"] = "x" * 20_000
    raw["profit_risk_sizing"]["exchange_contract_specs"] = {
        f"ASSET-{index}-USDT-SWAP": {
            "ctVal": "10",
            "ctMult": "1",
            "source": "okx_public_instruments",
        }
        for index in range(500)
    }
    raw["profit_risk_sizing"]["portfolio_risk_snapshot"] = {
        "scope": "paper_account_positions",
        "current_stressed_loss_usdt": 4.2,
        "positions": [{"symbol": "BTC/USDT", "payload": "x" * 1000}] * 100,
    }
    raw["profit_risk_sizing"]["dynamic_leverage_decision"] = {
        "version": "dynamic_leverage_allocator_v5",
        "adjustments": [{"payload": "x" * 1000}] * 100,
    }
    raw["profit_risk_sizing"]["leverage_tier_selection"]["tiers"] = [
        {"payload": "x" * 1000}
    ] * 100
    raw["opportunity_score"]["large_market_diagnostics"] = "x" * 20_000

    compact = _compact_decision_learning_snapshot(raw)
    compact_sizing = compact["profit_risk_sizing"]
    compact_opportunity = compact["opportunity_score"]

    assert compact_sizing["contract_lifecycle"] == "live_rules_canary"
    assert compact_sizing["final_notional_usdt"] == 8.0
    assert compact_sizing["policy_provenance"]["source"] == "live_return_distribution"
    assert "large_exchange_diagnostics" not in compact_sizing
    assert "exchange_contract_specs" not in compact_sizing
    assert compact_sizing["portfolio_risk_snapshot"] == {
        "scope": "paper_account_positions",
        "current_stressed_loss_usdt": 4.2,
    }
    assert compact_sizing["dynamic_leverage_decision"] == {
        "version": "dynamic_leverage_allocator_v5"
    }
    assert compact_sizing["leverage_tier_selection"] == {
        "production_eligible": True,
        "max_leverage": 20.0,
    }
    assert compact_opportunity["execution_cost"]["order_size_complete"] is True
    assert "large_market_diagnostics" not in compact_opportunity

    report = summarize_trade_execution_contract(
        [_decision(14, "long", compact)],
        orders=[_filled_order(14, quantity=0.08)],
    )

    assert report["summary"]["entry_contract_ready_count"] == 1
    assert report["summary"]["contract_violation_count"] == 0


@pytest.mark.parametrize("downside_return", [-0.6222926, 0.0, 0.4])
def test_learning_projection_preserves_size_aware_downside_return(downside_return) -> None:
    raw = {
        "profit_risk_sizing": {
            "contract_lifecycle": "normal_paper_trade",
            "expected_net_return_pct": 0.2,
            "return_lcb_pct": downside_return,
            "large_market_diagnostics": "x" * 20_000,
        }
    }

    compact = _compact_decision_learning_snapshot(raw)

    assert compact["profit_risk_sizing"]["return_lcb_pct"] == downside_return
    assert compact["profit_risk_sizing"]["expected_net_return_pct"] == 0.2
    assert "large_market_diagnostics" not in compact["profit_risk_sizing"]
    assert raw["profit_risk_sizing"]["return_lcb_pct"] == downside_return


def test_malformed_executed_paper_canary_still_fails_closed() -> None:
    raw = complete_paper_canary_raw()
    raw["paper_bootstrap_canary"]["production_permission"] = True
    raw["profit_risk_sizing"]["planned_stressed_loss_usdt"] = 4.0

    report = summarize_trade_execution_contract(
        [_decision(12, "long", raw)],
        orders=[_filled_order(12, quantity=0.5)],
    )

    assert report["summary"]["entry_contract_ready_count"] == 0
    assert report["violation_reason_counts"][
        "paper_canary_production_permission_invalid"
    ] == 1
    assert report["violation_reason_counts"]["paper_canary_risk_budget_invalid"] == 1


def test_historical_fill_drift_beyond_current_reserve_fails_closed() -> None:
    raw = historical_fill_drift_raw(excess_fraction=0.004)
    final_notional = raw["profit_risk_sizing"]["final_notional_usdt"]
    report = summarize_trade_execution_contract(
        [_decision(13, "long", raw)],
        orders=[_filled_order(13, quantity=final_notional / 100.0)],
    )

    assert report["summary"]["entry_contract_ready_count"] == 0
    assert report["violation_reason_counts"]["paper_canary_risk_contract_ineligible"] == 1


def test_confirmed_canary_fill_within_reserved_ceiling_keeps_contract_complete() -> None:
    raw = complete_paper_canary_raw()
    sizing = raw["profit_risk_sizing"]
    reserve_fraction = 0.0025
    fill_ceiling = 50.0
    target_notional = fill_ceiling / (1.0 + reserve_fraction)
    settled_notional = target_notional * 1.001
    sizing.update(
        {
            "target_notional_usdt": target_notional,
            "fill_notional_ceiling_usdt": fill_ceiling,
            "estimated_fill_drift_reserve_fraction": reserve_fraction,
            "final_notional_usdt": settled_notional,
            "final_margin_usdt": settled_notional,
            "planned_stressed_loss_usdt": settled_notional
            * float(sizing["stressed_loss_fraction"]),
            "position_size_pct": settled_notional
            / float(sizing["available_margin_usdt"]),
            "execution_reconciliations": [
                {
                    "source": "okx_pre_submit_order_shape",
                    "final_notional_usdt": target_notional,
                    "eligible": True,
                    "reasons": [],
                },
                {
                    "source": "okx_confirmed_entry_fill",
                    "final_notional_usdt": settled_notional,
                    "eligible": True,
                    "reasons": [],
                },
            ],
        }
    )

    report = summarize_trade_execution_contract(
        [_decision(15, "long", raw)],
        orders=[_filled_order(15, quantity=settled_notional / 100.0)],
    )

    assert report["summary"]["contract_violation_count"] == 0
    contract = report["entry_contracts"][0]
    assert contract["bounded_fill_drift_accepted"] is True
    assert contract["fill_drift_evidence"]["explicit_reserve_contract"] is True


def test_confirmed_canary_fill_beyond_reserved_ceiling_fails_closed() -> None:
    raw = complete_paper_canary_raw()
    sizing = raw["profit_risk_sizing"]
    reserve_fraction = 0.0025
    fill_ceiling = 50.0
    target_notional = fill_ceiling / (1.0 + reserve_fraction)
    settled_notional = fill_ceiling + 0.01
    drift_reasons = [
        "execution_notional_exceeds_authoritative_target",
        "execution_stressed_loss_exceeds_risk_budget",
    ]
    sizing.update(
        {
            "production_eligible": False,
            "target_notional_usdt": target_notional,
            "fill_notional_ceiling_usdt": fill_ceiling,
            "estimated_fill_drift_reserve_fraction": reserve_fraction,
            "final_notional_usdt": settled_notional,
            "final_margin_usdt": settled_notional,
            "planned_stressed_loss_usdt": settled_notional
            * float(sizing["stressed_loss_fraction"]),
            "position_size_pct": 0.0,
            "execution_reconciliations": [
                {
                    "source": "okx_pre_submit_order_shape",
                    "final_notional_usdt": target_notional,
                    "eligible": True,
                    "reasons": [],
                },
                {
                    "source": "okx_confirmed_entry_fill",
                    "final_notional_usdt": settled_notional,
                    "eligible": False,
                    "reasons": drift_reasons,
                },
            ],
        }
    )
    sizing["policy_provenance"]["fallback_reason"] = ",".join(drift_reasons)

    report = summarize_trade_execution_contract(
        [_decision(16, "long", raw)],
        orders=[_filled_order(16, quantity=settled_notional / 100.0)],
    )

    assert report["summary"]["entry_contract_ready_count"] == 0
    assert report["violation_reason_counts"]["paper_canary_notional_invalid"] == 1


def test_canary_fill_drift_beyond_persisted_cost_evidence_fails_closed() -> None:
    raw = historical_fill_drift_raw(excess_fraction=0.003)
    final_notional = raw["profit_risk_sizing"]["final_notional_usdt"]
    report = summarize_trade_execution_contract(
        [_decision(14, "long", raw)],
        orders=[_filled_order(14, quantity=final_notional / 100.0)],
    )

    assert report["summary"]["entry_contract_ready_count"] == 0
    assert report["violation_reason_counts"]["paper_canary_risk_contract_ineligible"] == 1


def test_dynamic_exit_requires_position_economics_and_filled_order() -> None:
    raw = {
        "dynamic_exit_policy": {
            "eligible": True,
            "close_fraction": 0.35,
            "hard_risk": False,
            "fee_after_unrealized_pnl_usdt": 2.4,
            "policy_provenance": _provenance(samples=1),
        }
    }
    report = summarize_trade_execution_contract(
        [_decision(6, "close_long", raw)],
        orders=[_filled_order(6)],
    )

    assert report["summary"]["exit_contract_ready_count"] == 1
    assert report["summary"]["contract_violation_count"] == 0


def test_system_protection_exit_uses_okx_algo_fill_lifecycle() -> None:
    raw = {
        "system_sync": True,
        "source": "okx_position_reconcile",
        "reconcile_origin": "system_protection",
        "close_fill": {"reconcile_origin": "system_protection"},
    }
    order = _filled_order(7)
    order.exchange_order_id = "okx-close-7"
    order.okx_raw_fills = {
        "protection_execution": {
            "version": "2026-07-15.okx-protection-execution.v1",
            "source_authority": "okx_algo_history_plus_fills_history",
            "lifecycle_complete": True,
            "algo_id": "algo-7",
            "generated_order_id": "okx-close-7",
            "actual_side": "tp",
            "contracts": 1.2,
            "trigger_to_first_fill_ms": 1.0,
        }
    }

    report = summarize_trade_execution_contract(
        [_decision(7, "close_long", raw)],
        orders=[order],
    )

    assert report["summary"]["exit_contract_ready_count"] == 1
    assert report["summary"]["contract_violation_count"] == 0
    assert report["exit_contracts"][0]["contract_kind"] == "okx_exchange_protection"


def test_system_protection_exit_without_authoritative_lifecycle_fails_closed() -> None:
    raw = {
        "system_sync": True,
        "source": "okx_position_reconcile",
        "reconcile_origin": "system_protection",
    }

    report = summarize_trade_execution_contract(
        [_decision(8, "close_short", raw)],
        orders=[_filled_order(8)],
    )

    assert report["summary"]["exit_contract_ready_count"] == 0
    assert report["violation_reason_counts"][
        "exchange_protection_lifecycle_not_unique"
    ] == 1
    assert report["violation_reason_counts"][
        "exchange_protection_lifecycle_incomplete"
    ] == 1


def test_external_okx_reconciliation_uses_exact_fills_history_lifecycle() -> None:
    raw = {
        "system_sync": True,
        "source": "okx_position_reconcile",
        "reconcile_origin": "external_okx_sync",
        "close_fill": {"reconcile_origin": "external_okx_sync"},
    }
    order = _filled_order(9)
    order.exchange_order_id = "okx-external-close-9"
    order.okx_raw_fills = {
        "source": "okx_reconcile_close_fill",
        "fills_history_confirmed": True,
        "order_id": "okx-external-close-9",
        "trade_ids": ["okx-external-trade-9"],
        "inst_id": "BTC-USDT-SWAP",
        "contracts": 2.0,
        "contract_size_verified": True,
        "contract_size_source": "okx_public_instruments",
        "base_quantity": 0.02,
        "avg_price": 100.0,
        "fee_abs": 0.01,
    }

    report = summarize_trade_execution_contract(
        [_decision(9, "close_short", raw)],
        orders=[order],
    )

    assert report["summary"]["exit_contract_ready_count"] == 1
    assert report["summary"]["contract_violation_count"] == 0
    assert report["exit_contracts"][0]["contract_kind"] == "okx_external_reconciliation"


def test_external_okx_reconciliation_without_exact_fill_fact_fails_closed() -> None:
    raw = {
        "system_sync": True,
        "source": "okx_position_reconcile",
        "reconcile_origin": "external_okx_sync",
    }

    report = summarize_trade_execution_contract(
        [_decision(10, "close_short", raw)],
        orders=[_filled_order(10)],
    )

    assert report["violation_reason_counts"][
        "external_okx_close_fill_lifecycle_not_unique"
    ] == 1


def test_external_okx_reconciliation_accepts_complete_embedded_fill_without_local_order() -> None:
    raw = {
        "system_sync": True,
        "source": "okx_position_reconcile",
        "reconcile_origin": "external_okx_sync",
        "close_fill": {
            "reconcile_origin": "external_okx_sync",
            "order_id": "okx-external-only-11",
            "trade_ids": ["okx-external-trade-11"],
            "inst_id": "BTC-USDT-SWAP",
            "contracts": 2.0,
            "contract_size": 0.01,
            "contract_size_verified": True,
            "contract_size_source": "okx_public_instruments",
            "base_quantity": 0.02,
            "avg_price": 100.0,
            "fee_abs": 0.01,
        },
    }

    decision = _decision(11, "close_short", raw)
    decision.was_executed = True
    report = summarize_trade_execution_contract([decision], orders=[])

    assert report["summary"]["exit_contract_ready_count"] == 1
    assert report["summary"]["contract_violation_count"] == 0
    contract = report["exit_contracts"][0]
    assert contract["external_fill_verified"] is True
    assert contract["authoritative_close_order_id"] == "okx-external-only-11"


def test_realized_pnl_summary_uses_closed_positions_only() -> None:
    report = summarize_trade_execution_contract(
        [],
        positions=[
            SimpleNamespace(realized_pnl=3.0, closed_at="2026-07-12T08:00:00Z"),
            SimpleNamespace(realized_pnl=-1.2, closed_at="2026-07-12T09:00:00Z"),
            SimpleNamespace(realized_pnl=99.0, closed_at=None),
        ],
    )

    assert report["summary"]["realized_net_pnl_usdt"] == 1.8
    assert report["summary"]["negative_realized_position_count"] == 1


def test_realized_pnl_summary_prefers_okx_history_over_local_positions() -> None:
    report = summarize_trade_execution_contract(
        [],
        positions=[
            SimpleNamespace(realized_pnl=250.0, closed_at="2026-07-12T08:00:00Z"),
        ],
        authoritative_histories=[
            SimpleNamespace(
                side="short",
                pos_side="short",
                realized_pnl=-173.8893,
                close_status="full",
            ),
            SimpleNamespace(
                side="long",
                pos_side="long",
                realized_pnl=4.25,
                close_status="partial",
            ),
        ],
    )

    summary = report["summary"]
    assert summary["realized_pnl_source"] == "okx_position_history_realized_pnl"
    assert summary["authoritative_history_count"] == 2
    assert summary["local_position_pnl_ignored"] is True
    assert summary["closed_position_count"] == 2
    assert summary["realized_net_pnl_usdt"] == pytest.approx(-169.6393)
    assert summary["realized_net_pnl_by_side_usdt"] == {
        "long": 4.25,
        "short": -173.8893,
    }


def test_empty_okx_history_does_not_fall_back_to_local_positions() -> None:
    report = summarize_trade_execution_contract(
        [],
        positions=[
            SimpleNamespace(realized_pnl=250.0, closed_at="2026-07-12T08:00:00Z"),
        ],
        authoritative_histories=[],
    )

    summary = report["summary"]
    assert summary["realized_pnl_source"] == "okx_position_history_realized_pnl"
    assert summary["authoritative_history_count"] == 0
    assert summary["local_position_pnl_ignored"] is True
    assert summary["closed_position_count"] == 0
    assert summary["realized_net_pnl_usdt"] == 0.0


def test_partial_order_requires_authoritative_fill_evidence() -> None:
    order = SimpleNamespace(
        status="partial",
        exchange_order_id="okx-partial-1",
        okx_sync_status="okx_execution_result_confirmed",
        okx_fill_contracts=4.0,
        quantity=0.04,
        price=100.0,
        filled_at="2026-07-12T08:00:01+00:00",
        okx_raw_fills={
            "source": "okx_execution_result",
            "order_id": "okx-partial-1",
            "execution_result_confirmed": True,
            "contracts": 4.0,
            "base_quantity": 0.04,
            "avg_price": 100.0,
            "trade_ids": ["trade-partial-1"],
        },
    )

    assert _is_authoritative_filled_order(order) is True


def test_partial_order_without_exchange_fill_is_not_counted() -> None:
    order = SimpleNamespace(
        status="partial",
        exchange_order_id="okx-partial-unverified",
        okx_sync_status="unverified",
        okx_fill_contracts=4.0,
        quantity=0.04,
        price=100.0,
        filled_at="2026-07-12T08:00:01+00:00",
        okx_raw_fills={"contracts": 4.0, "base_quantity": 0.04, "avg_price": 100.0},
    )

    assert _is_authoritative_filled_order(order) is False


def test_confirmed_partial_fill_contributes_entry_notional() -> None:
    raw = _entry_raw()
    raw["profit_risk_sizing"]["target_notional_usdt"] = 4.0
    raw["profit_risk_sizing"]["final_notional_usdt"] = 4.0
    raw["profit_risk_sizing"]["planned_stressed_loss_usdt"] = 0.08
    decision = _decision(101, "long", raw)
    decision.was_executed = True
    order = _filled_order(101, quantity=0.04, price=100.0)
    order.status = "partial"
    order.okx_sync_status = "okx_execution_result_confirmed"
    order.filled_at = "2026-07-12T08:00:01+00:00"
    order.okx_raw_fills.update(
        {
            "source": "okx_execution_result",
            "fills_history_confirmed": False,
            "execution_result_confirmed": True,
        }
    )

    report = summarize_trade_execution_contract([decision], orders=[order])

    assert report["summary"]["entry_contract_ready_count"] == 1
    assert report["summary"]["contract_violation_count"] == 0
    assert report["entry_contracts"][0]["filled_order_notional_usdt"] == pytest.approx(4.0)
    assert report["entry_contracts"][0]["filled_order_notional_source"].startswith(
        "okx_execution_result_contracts"
    )
