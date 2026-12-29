from copy import deepcopy

import pytest

from ai_brain.base_model import Action, DecisionOutput
from risk_manager.engine import RiskEngine
from services.entry_price_guard import (
    paper_entry_execution_price_limit,
    paper_entry_price_budget_reason,
)
from services.entry_profit_risk_sizing import (
    EntryProfitRiskSizingPolicy,
    _fingerprint,
    _same_mode_stop_slippage_distribution,
    build_portfolio_correlation_context,
    reconcile_profit_risk_sizing,
    select_okx_leverage_tier,
    solve_size_aware_positive_expected_net,
    uplift_profit_risk_sizing_to_exchange_minimum,
)
from services.execution_cost_model import execution_cost_estimate
from services.execution_service import _return_entry_contract_result
from services.normal_paper_trade import (
    NORMAL_PAPER_TRADE_MAX_SINGLE_TRADE_RISK_FRACTION,
    PAPER_TRAINING_MIN_EXPECTED_PROFIT_USDT,
    PAPER_TRAINING_REVIEW_GROUP_LIMIT,
    PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION,
    PAPER_TRAINING_TAKE_PROFIT_STOP_MULTIPLE,
    _contract_fingerprint_payload,
    build_normal_paper_trade_contract,
)
from services.normal_paper_trade import (
    _fingerprint as normal_paper_fingerprint,
)
from services.okx_native_facts import OKX_STOP_LOSS_SLIPPAGE_SOURCE
from services.production_trade_gate import PRODUCTION_TRADE_GATE_VERSION
from services.return_objective import execution_cost_with_slippage_floor
from services.trade_execution_contract import validate_entry_execution_contract
from tests.normal_paper_test_fixtures import paper_quality_permissions


def _decision() -> DecisionOutput:
    calibration = {
        "source_authority": "okx_position_history",
        "profile_source": "symbol_side",
        "net_return_after_all_cost_pct": {
            "count": 12,
            "expected": 0.7,
            "lower_hinge": 0.5,
        },
        "slippage_pct": {"count": 12, "expected": 0.02, "upper_hinge": 0.03},
        "stop_loss_slippage_pct": {
            "count": 4,
            "expected": 0.03,
            "upper_hinge": 0.05,
        },
    }
    decision = DecisionOutput(
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action=Action.LONG,
        confidence=0.8,
        reasoning="dynamic sizing test",
        position_size_pct=0.07,
        suggested_leverage=8.0,
        stop_loss_pct=0.02,
        take_profit_pct=0.08,
        feature_snapshot={
            "current_price": 100.0,
            "atr_14": 1.5,
            "volatility_20": 0.012,
            "abnormal_wick_max_pct": 1.2,
            "orderbook_ask_depth": 800.0,
            "orderbook_bid_depth": 700.0,
            "close_sequence": [100.0, 101.0, 99.5, 102.0],
        },
        raw_response={
            "strategy_mode": {
                "drawdown_pressure": 0.1,
                "portfolio_correlation": {},
            },
            "exchange_risk_facts": {
                "production_eligible": True,
                "account_equity_usdt": 1000.0,
                "available_margin_usdt": 1000.0,
                "reported_max_leverage": 20.0,
                "target_inst_id": "BTC-USDT-SWAP",
                "contract_specs": {
                    "BTC-USDT-SWAP": {
                        "ctVal": "1",
                        "ctMult": "1",
                        "minSz": "0.01",
                        "lotSz": "0.01",
                    },
                },
                "leverage_tiers": [
                    {"tier": "1", "minSz": "0", "maxSz": "100", "maxLeverage": 20},
                    {
                        "tier": "2",
                        "minSz": "100.01",
                        "maxSz": "1000",
                        "maxLeverage": 10,
                    },
                ],
                "policy_provenance": {
                    "source": "okx_test_facts",
                    "observation_window": "current",
                    "sample_count": 1,
                    "generated_at": "2026-07-15T00:00:00+00:00",
                    "strategy_version": "test",
                    "fallback_reason": "",
                },
            },
            "opportunity_score": {
                "expected_net_return_pct": 0.9,
                "expected_loss_pct": 0.2,
                "server_profit_loss_probability": 0.25,
                "tail_risk_score": 0.2,
                "profit_quality_ratio": 1.6,
                "return_lcb_pct": 0.6,
                "return_distribution_contract": {
                    "raw_expected_return_pct": 0.9,
                    "objective_expected_return_pct": 0.6,
                    "lower_quantile_return_pct": 0.2,
                    "uncertainty_penalty_pct": 0.1,
                    "tail_loss_penalty_pct": 0.2,
                    "tail_loss_probability": 0.25,
                },
                "execution_cost": {
                    "production_eligible": True,
                    "total_pct": 0.08,
                    "slippage_pct": 0.02,
                    "spread_pct": 0.02,
                },
                "expected_net_breakdown": {
                    "components": [
                        {
                            "key": "server_profit",
                            "production_eligible": True,
                            "included_in_return_distribution": True,
                            "raw_return_pct": 1.1,
                            "actual_trade_calibration": calibration,
                        }
                    ]
                },
            },
        },
    )
    decision.raw_response["normal_paper_trade"] = build_normal_paper_trade_contract(
        symbol=decision.symbol,
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support={
            "eligible": True,
            "selected_side": "long",
            "prediction_horizon_minutes": 30.0,
            "expected_net_return_pct": 0.82,
            "objective_net_return_pct": 0.52,
            "loss_probability": 0.25,
            "quant_evidence_families": ["local_ml"],
            "quant_quality_permissions": paper_quality_permissions(),
            "strong_expert_opposition": False,
        },
    )
    return decision


def _quality_observation_decision(*, return_lcb_pct: float = -0.3) -> DecisionOutput:
    decision = _decision()
    decision.feature_snapshot.update(
        {
            "bid": 99.99,
            "ask": 100.01,
            "contract_value_base": 1.0,
            "orderbook_bids": [[99.99, 100.0]],
            "orderbook_asks": [[100.01, 5.0], [100.40, 100.0]],
            "taker_fee_rate": 0.0004,
        }
    )
    permission = paper_quality_permissions()["local_ml"]
    permission.update(
        {
            "paper_execution_permission": False,
            "paper_execution_reason": "average_fee_after_return_not_positive",
            "paper_execution_blockers": ["average_fee_after_return_not_positive"],
            "paper_execution_evidence": {"sample_count": 0},
        }
    )
    decision.raw_response["normal_paper_trade"] = build_normal_paper_trade_contract(
        symbol=decision.symbol,
        side="long",
        selection_reason="paper_quality_observation",
        direction_support={
            "eligible": True,
            "selected_side": "long",
            "prediction_horizon_minutes": 30.0,
            "expected_net_return_pct": 0.82,
            "objective_net_return_pct": return_lcb_pct,
            "loss_probability": 0.30,
            "quant_evidence_families": ["local_ml"],
            "quant_quality_permissions": {"local_ml": permission},
            "paper_quality_observation_only": True,
            "paper_quality_observation_reasons": ["average_fee_after_return_not_positive"],
            "strong_expert_opposition": False,
        },
    )
    opportunity = decision.raw_response["opportunity_score"]
    opportunity["return_lcb_pct"] = return_lcb_pct
    opportunity["return_distribution_contract"]["objective_expected_return_pct"] = return_lcb_pct
    decision.suggested_leverage = 20.0
    return decision


def _use_bounded_training_entry(
    decision: DecisionOutput,
    *,
    raw_return_pct: float = 0.9,
    historical: bool = False,
) -> dict:
    decision.raw_response["opportunity_score"]["return_distribution_contract"][
        "gross_market_distribution"
    ] = {
        "raw_expected_return_pct": raw_return_pct,
    }
    normal_trade = decision.raw_response["normal_paper_trade"]
    normal_trade.update(
        {
            "selection_reason": "paper_training_entry",
            "direction_objective_net_return_pct": 0.52,
            "current_edge_validated": True,
            "paper_quality_observation_only": False,
            "paper_training_only": True,
            "paper_quality_mode": "training",
            "current_raw_expected_return_pct": raw_return_pct,
            "paper_training_reasons": [
                "historical_quality_gate_is_observation_only",
                "current_directional_evidence_is_training_eligible",
            ],
            "authorized": historical,
            "single_trade_risk_fraction_cap": PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION,
        }
    )
    normal_trade["contract_fingerprint"] = normal_paper_fingerprint(
        _contract_fingerprint_payload(normal_trade)
    )
    return normal_trade


async def _balance(_mode: str, _decision: DecisionOutput | None) -> float:
    return 1000.0


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_return_pct", [0.03, 0.09])
async def test_bounded_training_take_profit_is_diagnostic_only(raw_return_pct: float) -> None:
    decision = _decision()
    decision.take_profit_pct = 0.0
    _use_bounded_training_entry(decision, raw_return_pct=raw_return_pct)
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["paper_training_shadow_only"] is True
    assert sizing["production_eligible"] is False
    assert sizing["final_notional_usdt"] == 0.0
    assert decision.position_size_pct == 0.0
    # The proposed risk geometry remains auditable but cannot alter executable
    # protection because this candidate has no order authorization.
    assert sizing["dynamic_take_profit_fraction"] >= (
        sizing["stressed_loss_fraction"] * PAPER_TRAINING_TAKE_PROFIT_STOP_MULTIPLE
    )
    assert decision.take_profit_pct == 0.0


@pytest.mark.asyncio
async def test_ordinary_entry_take_profit_is_not_widened_by_the_training_multiple() -> None:
    decision = _decision()
    decision.take_profit_pct = 0.0
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", [])

    assert decision.raw_response["profit_risk_sizing"]["production_eligible"] is True
    training_target = decision.stop_loss_pct * PAPER_TRAINING_TAKE_PROFIT_STOP_MULTIPLE
    assert decision.take_profit_pct < training_target


def test_stop_slippage_requires_exact_mode_symbol_side_and_okx_stop_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "services.entry_profit_risk_sizing.okx_credential_scope", lambda _: "current"
    )
    calibration = {
        "source_authority": "okx_position_history",
        "profile_source": "symbol_side",
        "execution_mode": "paper",
        "symbol": "BTC/USDT",
        "side": "long",
        "stop_loss_slippage_source": OKX_STOP_LOSS_SLIPPAGE_SOURCE,
        "stop_loss_slippage_credential_scope": "current",
        "stop_loss_slippage_pct": {
            "count": 2,
            "expected": 0.03,
            "upper_hinge": 0.05,
            "maximum": 0.08,
        },
    }
    opportunity = {"stop_loss_slippage_calibration": calibration}

    assert (
        _same_mode_stop_slippage_distribution(
            opportunity, "paper", symbol="BTC-USDT-SWAP", side="long"
        )
        == calibration["stop_loss_slippage_pct"]
    )
    for key, value in (
        ("execution_mode", "live"),
        ("symbol", "ETH/USDT"),
        ("side", "short"),
        ("profile_source", "global_side"),
        ("stop_loss_slippage_source", "unverified"),
        ("stop_loss_slippage_credential_scope", "old"),
        ("stop_loss_slippage_credential_scope", ""),
    ):
        mismatched = deepcopy(opportunity)
        mismatched["stop_loss_slippage_calibration"][key] = value
        assert (
            _same_mode_stop_slippage_distribution(
                mismatched, "paper", symbol="BTC/USDT", side="long"
            )
            == {}
        )


@pytest.mark.asyncio
async def test_verified_stop_slippage_reduces_size_without_widening_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "services.entry_profit_risk_sizing.okx_credential_scope", lambda _: "current"
    )
    without_stop_slippage = _decision()
    with_stop_slippage = deepcopy(without_stop_slippage)
    with_stop_slippage.raw_response["opportunity_score"]["stop_loss_slippage_calibration"] = {
        "source_authority": "okx_position_history",
        "execution_mode": "paper",
        "symbol": "BTC/USDT",
        "side": "long",
        "profile_source": "symbol_side",
        "stop_loss_slippage_source": OKX_STOP_LOSS_SLIPPAGE_SOURCE,
        "stop_loss_slippage_credential_scope": "current",
        "stop_loss_slippage_pct": {
            "count": 2,
            "expected": 0.03,
            "upper_hinge": 0.05,
            "maximum": 0.08,
        },
    }
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(without_stop_slippage, "paper", [])
    await policy.apply(with_stop_slippage, "paper", [])

    baseline = without_stop_slippage.raw_response["profit_risk_sizing"]
    sized = with_stop_slippage.raw_response["profit_risk_sizing"]
    assert sized["production_eligible"] is True
    assert sized["stress_components"]["actual_stop_slippage_tail_fraction"] == pytest.approx(0.0008)
    assert sized["stressed_loss_fraction"] > baseline["stressed_loss_fraction"]
    assert (
        sized["stress_components"]["quote_band_stress_fraction"]
        == (baseline["stress_components"]["quote_band_stress_fraction"])
    )
    assert sized["final_notional_usdt"] < baseline["final_notional_usdt"]
    assert sized["planned_stressed_loss_usdt"] <= sized["risk_budget_usdt"]
    assert with_stop_slippage.stop_loss_pct == pytest.approx(0.02)


@pytest.mark.asyncio
async def test_bounded_training_uses_one_fifth_of_the_ordinary_risk_budget() -> None:
    # Retain the historical training budget only as a comparison baseline.
    ordinary = _decision()
    training = deepcopy(ordinary)
    _use_bounded_training_entry(training)
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(ordinary, "paper", [])
    await policy.apply(training, "paper", [])

    ordinary_sizing = ordinary.raw_response["profit_risk_sizing"]
    training_sizing = training.raw_response["profit_risk_sizing"]
    assert ordinary_sizing["single_trade_risk_fraction_cap"] == pytest.approx(0.005)
    assert ordinary_sizing["risk_budget_usdt"] == pytest.approx(5.0)
    assert training_sizing["single_trade_risk_fraction_cap"] == pytest.approx(
        PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION
    )
    assert training_sizing["risk_budget_usdt"] == pytest.approx(1.0)
    assert (
        training_sizing["risk_limited_target_notional_usdt"]
        < ordinary_sizing["risk_limited_target_notional_usdt"]
    )
    assert (
        training_sizing["planned_stressed_loss_usdt"] <= training_sizing["risk_budget_usdt"] + 1e-8
    )
    # The stop distance is risk policy, but shadow candidates have no
    # executable leverage or notional even when diagnostic risk is calculable.
    assert training_sizing["stressed_loss_fraction"] == pytest.approx(
        ordinary_sizing["stressed_loss_fraction"]
    )
    assert training_sizing["paper_training_shadow_only"] is True
    assert training_sizing["production_eligible"] is False
    assert training_sizing["final_notional_usdt"] == 0.0
    assert training_sizing["final_leverage"] == 1.0
    assert training.position_size_pct == 0.0


@pytest.mark.asyncio
async def test_bounded_training_with_negative_downside_stays_shadow_only() -> None:
    training = _decision()
    _use_bounded_training_entry(training)
    opportunity = training.raw_response["opportunity_score"]
    opportunity["return_distribution_contract"]["lower_quantile_return_pct"] = -3.0
    opportunity["execution_cost"].update(order_size_complete=True, order_notional_usdt=800.0)
    training.raw_response.update(
        pre_order_execution_facts={"production_eligible": True, "input_fingerprint": "test"},
        execution_cost_sizing_pass={"order_size_complete": True},
    )
    await EntryProfitRiskSizingPolicy(allocated_order_balance=_balance).apply(training, "paper", [])

    sizing = training.raw_response["profit_risk_sizing"]
    assert sizing["paper_training_order_economics"]["passed"] is True
    assert sizing["production_eligible"] is False
    assert sizing["paper_training_shadow_only"] is True
    assert sizing["final_notional_usdt"] == 0.0
    assert sizing["return_lcb_pct"] > 0.0
    assert sizing["stressed_loss_fraction"] >= 0.03
    assert training.stop_loss_pct == pytest.approx(0.02)
    assert 0.0 < sizing["planned_stressed_loss_usdt"] <= sizing["risk_budget_usdt"]
    assert RiskEngine().assess(training, [], 1000.0).approved is False
    result = reconcile_profit_risk_sizing(
        training,
        final_notional_usdt=10.0,
        final_leverage=training.suggested_leverage,
        source="okx_pre_submit_order_shape",
    )
    assert result["eligible"] is False
    assert "upstream_sizing_ineligible" in result["reasons"]
    contract, reasons = validate_entry_execution_contract(training.raw_response)
    assert "normal_paper_trade_training_shadow_only" in reasons
    assert contract["execution_scope"] == "paper_only"
    assert contract["production_permission"] is False
    assert _return_entry_contract_result(training, "paper").passed is False
    assert _return_entry_contract_result(training, "live").passed is False

    raw = deepcopy(training.raw_response)
    # Replay the attempted 10 USDT size to isolate each validation error;
    # the rejected decision itself must retain zero executable notional.
    raw["profit_risk_sizing"]["final_notional_usdt"] = 10.0
    for change, expected_reason in (
        ({"return_lcb_pct": None}, "normal_paper_size_aware_downside_return_missing"),
        ({"return_lcb_pct": -50.0}, "paper_training_downside_stress_understated"),
        # A training entry keeps a non-positive bound as sizing evidence, but
        # the bound must still match the quoted risk-adjusted objective.
        ({"return_lcb_pct": 0.0}, "paper_training_risk_adjusted_return_mismatch"),
        ({"return_lcb_pct": 9.0}, "paper_training_risk_adjusted_return_mismatch"),
        # 0.001% on 10 USDT is below the review floor.
        ({"expected_net_return_pct": 0.001}, "paper_training_order_value_below_minimum"),
        ({"risk_budget_usdt": 0.01}, "normal_paper_planned_loss_invalid"),
    ):
        invalid = deepcopy(raw)
        invalid["profit_risk_sizing"].update(change)
        assert expected_reason in validate_entry_execution_contract(invalid)[1]
    invalid = deepcopy(raw)
    invalid["opportunity_score"]["execution_cost"]["order_size_complete"] = False
    assert (
        "normal_paper_order_size_cost_incomplete" in validate_entry_execution_contract(invalid)[1]
    )


@pytest.mark.asyncio
async def test_full_review_roster_routes_training_to_observation_only() -> None:
    ordinary = _decision()
    training = deepcopy(ordinary)
    _use_bounded_training_entry(training)
    # Mixed sides keep the same-side training cap out of this roster test.
    positions = [
        {
            "symbol": f"ASSET{index}/USDT",
            "quantity": 1,
            "side": "long" if index % 2 == 0 else "short",
        }
        for index in range(PAPER_TRAINING_REVIEW_GROUP_LIMIT)
    ]
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)
    await policy.apply(training, "paper", positions)
    await policy.apply(ordinary, "paper", positions)

    sizing = training.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is False
    assert "paper_training_review_capacity_full" in sizing["reason"]
    assert ordinary.raw_response["profit_risk_sizing"]["production_eligible"] is True

    fresh_training = _decision()
    _use_bounded_training_entry(fresh_training)
    await policy.apply(fresh_training, "paper", positions[:-1])
    assert fresh_training.raw_response["profit_risk_sizing"]["production_eligible"] is False
    assert fresh_training.raw_response["profit_risk_sizing"]["paper_training_shadow_only"] is True
    assert fresh_training.position_size_pct == 0.0


@pytest.mark.asyncio
async def test_training_candidates_never_reconcile_into_new_orders() -> None:
    training = _decision()
    _use_bounded_training_entry(training)
    await EntryProfitRiskSizingPolicy(allocated_order_balance=_balance).apply(training, "paper", [])
    sizing = training.raw_response["profit_risk_sizing"]

    assert sizing["paper_training_shadow_only"] is True
    assert sizing["production_eligible"] is False
    assert sizing["final_notional_usdt"] == 0.0
    assert training.position_size_pct == 0.0
    for notional in (1.0, 10.0, sizing["target_notional_usdt"]):
        candidate = deepcopy(training)
        result = reconcile_profit_risk_sizing(
            candidate,
            final_notional_usdt=notional,
            final_leverage=max(candidate.suggested_leverage, 1.0),
            source="okx_pre_submit_order_shape",
            execution_facts={
                "okx_symbol": "BTC/USDT:USDT",
                "order_contracts": notional,
                "contract_size": 1,
            },
        )
        assert result["eligible"] is False
        assert "upstream_sizing_ineligible" in result["reasons"]
        assert candidate.position_size_pct == 0.0
        assert result["sizing"]["final_notional_usdt"] == 0
        if notional == sizing["minimum_order_notional_usdt"]:
            assert "paper_training_order_value_below_minimum" in result["reasons"]
            assert "execution_notional_below_exchange_minimum" not in result["reasons"]

    # Risk calculations for a previously validated ordinary entry remain usable.
    ordinary = _decision()
    await EntryProfitRiskSizingPolicy(allocated_order_balance=_balance).apply(ordinary, "paper", [])
    ordinary_sizing = ordinary.raw_response["profit_risk_sizing"]
    assert ordinary_sizing["production_eligible"] is True
    ordinary_fill = reconcile_profit_risk_sizing(
        ordinary,
        final_notional_usdt=ordinary_sizing["final_notional_usdt"],
        final_leverage=ordinary.suggested_leverage,
        source="okx_pre_submit_order_shape",
        execution_facts={"okx_symbol": "BTC/USDT:USDT", "order_contracts": 1, "contract_size": 1},
    )
    assert ordinary_fill["eligible"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("bound", [None, float("inf"), 0.0, -50.0])
async def test_training_shadow_downside_cannot_restore_permission(bound):
    decision = _decision()
    _use_bounded_training_entry(decision)
    await EntryProfitRiskSizingPolicy(allocated_order_balance=_balance).apply(decision, "paper", [])
    decision.raw_response["profit_risk_sizing"]["return_lcb_pct"] = bound
    result = reconcile_profit_risk_sizing(
        decision, final_notional_usdt=10, final_leverage=1, source="okx_pre_submit_order_shape"
    )
    assert not result["eligible"]
    assert "normal_paper_trade_training_shadow_only" in result["reasons"]
    if bound == -50.0:
        assert "paper_training_downside_stress_understated" in result["reasons"]
    elif bound != 0.0:
        assert "normal_paper_size_aware_downside_return_missing" in result["reasons"]


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", [None, "order_id", "submission", "fingerprint", "symbol"])
async def test_cached_training_order_only_recovers_a_matching_confirmed_fill(missing):
    decision = _decision()
    await EntryProfitRiskSizingPolicy(allocated_order_balance=_balance).apply(decision, "paper", [])
    _use_bounded_training_entry(decision, historical=True)
    sizing = decision.raw_response["profit_risk_sizing"]
    submitted = {"okx_symbol": "BTC/USDT:USDT", "order_contracts": 10, "contract_size": 1}
    pre = {
        "source": "okx_pre_submit_order_shape",
        "eligible": True,
        "final_notional_usdt": 10.0,
        "minimum_order_notional_usdt": 1.0,
        "facts": submitted,
        "facts_fingerprint": _fingerprint(submitted),
    }
    sizing.update(
        paper_training_entry_mode=True,
        production_eligible=True,
        final_notional_usdt=10.0,
        risk_budget_usdt=1.0,
        execution_reconciliations=[] if missing == "submission" else [pre],
    )
    if missing == "fingerprint":
        pre["facts_fingerprint"] = "changed"
    for minimum in (5.0, 11.0):
        uplift = uplift_profit_risk_sizing_to_exchange_minimum(
            deepcopy(decision),
            minimum_notional_usdt=minimum,
            available_margin_usdt=1000,
            leverage=1,
            source="okx_pre_submit_protection_risk",
        )
        assert not uplift["eligible"] and not uplift["changed"]
        assert "normal_paper_trade_training_shadow_only" in uplift["reasons"]
    for source in (
        "okx_pre_submit_order_shape",
        "okx_51004_position_limit_retry",
        "paper_confirmed_entry_fill",
    ):
        retry = reconcile_profit_risk_sizing(
            deepcopy(decision), final_notional_usdt=10, final_leverage=1, source=source
        )
        assert not retry["eligible"] and retry["sizing"]["final_notional_usdt"] == 0
        assert "normal_paper_trade_training_shadow_only" in retry["reasons"]
    recovered = reconcile_profit_risk_sizing(
        decision,
        final_notional_usdt=0.5,
        final_leverage=1,
        source="okx_confirmed_entry_fill",
        execution_facts={
            "okx_symbol": "ETH/USDT:USDT" if missing == "symbol" else submitted["okx_symbol"],
            "order_id": "" if missing == "order_id" else "partial-training",
            "filled_contracts": 1,
            "contract_size": 1,
            "execution_price": 0.5,
        },
    )
    assert recovered["eligible"] is (missing is None)
    assert recovered["sizing"]["final_notional_usdt"] == (0.5 if missing is None else 0)
    assert not _return_entry_contract_result(decision, "paper").passed


def test_okx_leverage_tier_tracks_target_notional_across_contract_size_bounds() -> None:
    tiers = [
        {"tier": "1", "minSz": "0", "maxSz": "100", "maxLeverage": 20},
        {"tier": "2", "minSz": "100.01", "maxSz": "500", "maxLeverage": 8},
    ]
    contract_spec = {"ctVal": "1", "ctMult": "1"}

    first = select_okx_leverage_tier(
        tiers,
        target_notional_usdt=10_000.0,
        mark_price=100.0,
        contract_spec=contract_spec,
    )
    second = select_okx_leverage_tier(
        tiers,
        target_notional_usdt=10_100.0,
        mark_price=100.0,
        contract_spec=contract_spec,
    )

    assert first["production_eligible"] is True
    assert first["selected_tier"]["tier"] == "1"
    assert first["max_leverage"] == 20
    assert second["production_eligible"] is True
    assert second["selected_tier"]["tier"] == "2"
    assert second["max_leverage"] == 8
    assert second["projected_position_contracts"] == pytest.approx(101.0)


def test_okx_leverage_tier_includes_existing_same_side_position() -> None:
    selection = select_okx_leverage_tier(
        [
            {"tier": "1", "maxSz": "100", "maxLeverage": 20},
            {"tier": "2", "maxSz": "500", "maxLeverage": 8},
        ],
        target_notional_usdt=2_000.0,
        mark_price=100.0,
        contract_spec={"ctVal": "1", "ctMult": "1"},
        current_position_notional_usdt=9_000.0,
        current_position_contracts=90.0,
    )

    assert selection["selected_tier"]["tier"] == "2"
    assert selection["projected_position_contracts"] == pytest.approx(110.0)
    assert selection["max_leverage"] == 8


def test_multiple_okx_leverage_tiers_without_bounds_fail_closed() -> None:
    selection = select_okx_leverage_tier(
        [{"maxLeverage": 20}, {"maxLeverage": 8}],
        target_notional_usdt=2_000.0,
        mark_price=100.0,
        contract_spec={"ctVal": "1", "ctMult": "1"},
    )

    assert selection["production_eligible"] is False
    assert selection["reason"] == "okx_leverage_tier_bounds_missing"


def _size_aware_book_snapshot(notional: float) -> dict:
    return {
        "bid": 99.99,
        "ask": 100.01,
        "orderbook_bid_depth": 10_000.0,
        "orderbook_ask_depth": 10_000.0,
        "orderbook_imbalance": 0.0,
        "contract_value_base": 1.0,
        "orderbook_bids": [[99.99, 100.0]],
        "orderbook_asks": [[100.01, 5.0], [100.40, 100.0]],
        "taker_fee_rate": 0.0004,
        "planned_order_notional_usdt": notional,
        "planned_order_side": "long",
    }


async def _sized_training_book(
    side, gross, *, equity=3769.91, floor=0.2, funding=0.0, low_price=False
):
    decision = _decision()
    decision.action = Action.LONG if side == "long" else Action.SHORT
    book = _size_aware_book_snapshot(500.0)
    book.update(contract_value_base=0.1, planned_order_side=side)
    if side == "short":
        book.update(orderbook_bids=[[99.99, 5.0], [99.60, 100.0]], orderbook_asks=[[100.01, 100.0]])
    if low_price:
        book.update(
            bid=0.0276,
            ask=0.0278,
            orderbook_bids=[[0.0276, 1_000_000]],
            orderbook_asks=[[0.0278, 1_000_000]],
        )
    decision.feature_snapshot.update(book)
    raw = decision.raw_response
    facts = raw["exchange_risk_facts"]
    facts["account_equity_usdt"] = equity
    facts["contract_specs"]["BTC-USDT-SWAP"].update(ctVal="0.1", minSz="1", lotSz="1")
    normal = _use_bounded_training_entry(decision, raw_return_pct=gross)
    normal["side"] = side
    normal["contract_fingerprint"] = normal_paper_fingerprint(_contract_fingerprint_payload(normal))
    opp = raw["opportunity_score"]
    cost = execution_cost_estimate(decision.feature_snapshot).to_dict()
    net = (
        gross
        + funding
        - execution_cost_with_slippage_floor(cost["total_pct"], cost["slippage_pct"], floor)
    )
    opp.update(execution_cost=cost, expected_net_return_pct=net, return_lcb_pct=-0.5)
    opp["return_distribution_contract"].update(
        raw_expected_return_pct=net,
        objective_expected_return_pct=-0.5,
        transformations={
            "live_execution_cost_pct": cost["total_pct"],
            "current_funding_cashflow_pct": funding,
            "live_slippage_pct": cost["slippage_pct"],
            "authoritative_slippage_cost_basis": "expected",
            "authoritative_slippage_expected_pct": floor,
        },
    )
    raw.update(
        pre_order_execution_facts={"production_eligible": True, "input_fingerprint": "fixture"},
        execution_cost_sizing_pass={"order_size_complete": True},
    )
    await EntryProfitRiskSizingPolicy(allocated_order_balance=_balance).apply(decision, "paper", [])
    return decision


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("edge", [0.12, 0.31])
async def test_rejected_training_quote_uses_priced_notional(side, edge):
    decision = await _sized_training_book(side, edge, equity=30000, funding=-0.02)
    sizing = decision.raw_response["profit_risk_sizing"]
    quote = sizing["size_aware_profitability"]
    economics = sizing["paper_training_order_economics"]
    assert not quote["production_eligible"] and sizing["final_notional_usdt"] == 0
    assert 0 < quote["selected_notional_usdt"] < quote["original_notional_usdt"]
    expected = quote["selected_notional_usdt"] * quote["expected_net_return_pct"] / 100
    assert sizing["expected_profit_usdt"] == 0
    assert sizing["shadow_expected_profit_usdt"] == pytest.approx(expected, abs=1e-8)
    assert economics["expected_profit_usdt"] == pytest.approx(expected, abs=1e-8)
    assert economics["passed"] is False
    assert economics["minimum_expected_profit_usdt"] == 0.04


@pytest.mark.asyncio
@pytest.mark.parametrize("side,sign", [("long", 1), ("short", -1)])
@pytest.mark.parametrize("move,passes", [(0.15, True), (0.16, False), (0.20, False)])
async def test_training_repriced_move_budget_cannot_create_order(side, sign, move, passes):
    decision = await _sized_training_book(side, 0.55, equity=30000, funding=-0.02)
    result = reconcile_profit_risk_sizing(
        decision,
        final_notional_usdt=40,
        final_leverage=max(decision.suggested_leverage, 1.0),
        source="okx_pre_submit_order_shape",
    )
    assert result["eligible"] is False
    assert "upstream_sizing_ineligible" in result["reasons"]
    assert decision.position_size_pct == 0.0
    assert decision.raw_response["profit_risk_sizing"]["paper_training_shadow_only"] is True
    latest = 100 + sign * move
    decision.raw_response.update(
        pre_execution_analysis_basis={
            "version": "2026-08-19.entry-analysis-basis.v1",
            "validated": True,
            "symbol": decision.symbol,
            "action": decision.action.value,
            "snapshot_price": 100,
        },
        pre_execution_price_check={"snapshot_price": 100, "latest_price": latest},
    )
    # The price guard defers to an existing sizing veto. It must never issue a limit.
    assert paper_entry_price_budget_reason(decision, "paper") is None
    assert not decision.raw_response["pre_execution_price_check"].get("return_budget_verified")
    guard = paper_entry_execution_price_limit(
        decision, "paper", latest_price=latest, tick_size=0.01
    )
    assert not guard["eligible"]
    economics = result["sizing"]["execution_reconciliations"][-1]["shadow_economics"]
    assert economics["expected_profit_usdt"] == pytest.approx(0.10)
    remaining = economics["expected_profit_usdt"] - sign * (latest - 100) * 40 / 100
    assert (remaining + 1e-8 >= economics["minimum_expected_profit_usdt"]) is passes
    assert not _return_entry_contract_result(decision, "paper").passed


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("changed_fee", [False, True])
async def test_training_replay_quote_is_diagnostic_not_submittable(side, changed_fee):
    decision = await _sized_training_book(side, 2.0, equity=30000, low_price=True)
    for source, notional in (
        ("okx_pre_submit_protection_risk", 45.982000000000006),
        ("okx_pre_submit_order_shape", 45.87),
    ):
        changed = changed_fee and source == "okx_pre_submit_order_shape"
        if changed:
            decision.feature_snapshot["taker_fee_rate"] = 0.001
        result = reconcile_profit_risk_sizing(
            decision,
            final_notional_usdt=notional,
            final_leverage=max(decision.suggested_leverage, 1.0),
            source=source,
        )
        assert result["eligible"] is False
        assert "upstream_sizing_ineligible" in result["reasons"]
        assert decision.position_size_pct == 0.0
        assert ("paper_training_execution_quote_mismatch" in result["reasons"]) is changed
        event = result["sizing"]["execution_reconciliations"][-1]
        assert event["final_notional_usdt"] == pytest.approx(notional)
        if not changed:
            assert event["shadow_economics"]["expected_profit_usdt"] >= 0.04
        else:
            assert "shadow_economics" not in event


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["gross", "floor", "funding", "book", "fee"])
async def test_training_shrink_rejects_changed_pricing_inputs(change):
    decision = await _sized_training_book("short", 0.55, equity=30000)
    dist = decision.raw_response["opportunity_score"]["return_distribution_contract"]
    if change == "gross":
        dist["gross_market_distribution"]["raw_expected_return_pct"] = 1.55
    elif change == "floor":
        dist["transformations"]["authoritative_slippage_expected_pct"] = 0
    elif change == "funding":
        dist["transformations"]["current_funding_cashflow_pct"] = 0.2
    elif change == "book":
        decision.feature_snapshot["orderbook_bids"][0][1] = 1
    else:
        decision.feature_snapshot["taker_fee_rate"] = 0.001
    result = reconcile_profit_risk_sizing(
        decision,
        final_notional_usdt=40,
        final_leverage=decision.suggested_leverage,
        source="okx_pre_submit_order_shape",
    )
    assert not result["eligible"] and decision.position_size_pct == 0
    assert "upstream_sizing_ineligible" in result["reasons"]
    assert "paper_training_execution_quote_mismatch" in result["reasons"]
    assert "shadow_economics" not in result["sizing"]["execution_reconciliations"][-1]
    assert decision.raw_response["profit_risk_sizing"]["paper_training_shadow_only"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("floor,expected,passed", [(0.2, 0.1, True), (0.38, 0.028, False)])
async def test_training_shrink_keeps_funding_in_shadow_diagnostics(side, floor, expected, passed):
    decision = await _sized_training_book(side, 0.55, equity=30000, floor=floor, funding=-0.02)
    original_net = decision.raw_response["profit_risk_sizing"]["expected_net_return_pct"]
    for size in (100, 40):
        result = reconcile_profit_risk_sizing(
            decision,
            final_notional_usdt=size,
            final_leverage=max(decision.suggested_leverage, 1.0),
            source="okx_pre_submit_order_shape"
            if size == 100
            else "okx_51004_position_limit_retry",
        )
        assert result["eligible"] is False
        assert "upstream_sizing_ineligible" in result["reasons"]
        sizing = result["sizing"]
        assert sizing["expected_profit_usdt"] == sizing["final_notional_usdt"] == 0
        assert sizing["expected_net_return_pct"] == original_net
        observed = sizing["execution_reconciliations"][-1]["shadow_economics"]
        reference = (0.235 if floor == 0.2 else 0.07) if size == 100 else expected
        assert observed["expected_profit_usdt"] == pytest.approx(reference)
        assert observed["passed"] is (size == 100 or passed)
    assert _return_entry_contract_result(decision, "paper").passed is False


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize(
    "source",
    [
        "okx_pre_submit_order_shape",
        "okx_pre_submit_protection_risk",
        "okx_51004_position_limit_retry",
    ],
)
@pytest.mark.parametrize(
    "floor,profit,eligible", [(0.0, 0.18, True), (0.2, 0.108, True), (0.38, 0.036, False)]
)
async def test_reduced_training_quote_stays_diagnostic_not_executable(
    side, source, floor, profit, eligible
):
    decision = await _sized_training_book(side, 0.55, equity=30000, floor=floor)
    original = decision.raw_response["profit_risk_sizing"]
    assert original["paper_training_shadow_only"] is True
    assert original["production_eligible"] is False
    result = reconcile_profit_risk_sizing(
        decision,
        final_notional_usdt=40,
        final_leverage=max(decision.suggested_leverage, 1.0),
        source=source,
    )
    assert result["eligible"] is False
    assert "upstream_sizing_ineligible" in result["reasons"]
    sizing = result["sizing"]
    assert (
        sizing["expected_profit_usdt"]
        == sizing["final_notional_usdt"]
        == sizing["final_margin_usdt"]
        == 0
    )
    assert sizing["shadow_expected_profit_usdt"] == original["shadow_expected_profit_usdt"]
    event = sizing["execution_reconciliations"][-1]
    assert event["source"] == source and event["eligible"] is False
    assert event["shadow_economics"]["expected_profit_usdt"] == pytest.approx(profit)
    assert event["shadow_economics"]["passed"] is eligible
    assert ("paper_training_order_value_below_minimum" in result["reasons"]) is (not eligible)
    assert result["sizing"]["risk_budget_usdt"] == original["risk_budget_usdt"]
    assert decision.position_size_pct == 0.0
    assert validate_entry_execution_contract(decision.raw_response)[1]
    assert _return_entry_contract_result(decision, "paper").passed is False
    assert _return_entry_contract_result(decision, "live").passed is False


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("gross", [0.32, 0.34])
async def test_slippage_breakpoint_through_paper_pre_submit(side, gross):
    decision = await _sized_training_book(side, gross)
    sizing = decision.raw_response["profit_risk_sizing"]

    # The solver can retain a shadow quote for diagnosis, but training is no
    # longer eligible to create an order even when its diagnostic net return
    # clears the minimum review-value floor.
    assert sizing["paper_training_shadow_only"] is True
    assert sizing["production_eligible"] is False
    assert sizing["final_notional_usdt"] == 0
    assert not RiskEngine().assess(decision, [], 1000.0).approved
    entry_gate = _return_entry_contract_result(decision, "paper")
    assert entry_gate.passed is False
    assert "normal_paper_trade_training_shadow_only" in str(entry_gate.reason)

    assert sizing["expected_profit_usdt"] == 0
    if gross == pytest.approx(0.34):
        assert sizing["target_notional_usdt"] == pytest.approx(90)
        assert sizing["shadow_expected_profit_usdt"] == pytest.approx(0.054)
    else:
        assert "no_training_size_meets_minimum_expected_profit" in sizing["reason"]
        assert sizing["shadow_expected_profit_usdt"] == pytest.approx(0.004)


@pytest.mark.parametrize("side", ["long", "short"])
def test_training_size_checks_contract_steps_at_slippage_floor(side: str) -> None:
    snapshot = _size_aware_book_snapshot(500.0)
    snapshot.update(contract_value_base=0.1, planned_order_side=side)
    if side == "short":
        snapshot.update(
            orderbook_bids=[[99.99, 5.0], [99.60, 100.0]],
            orderbook_asks=[[100.01, 100.0]],
        )
    floor = 0.2
    gross = 0.34

    def net(size: int) -> float:
        cost = execution_cost_estimate(dict(snapshot, planned_order_notional_usdt=size))
        assert cost.order_size_complete
        return gross - execution_cost_with_slippage_floor(cost.total_pct, cost.slippage_pct, floor)

    best_profit, best_size = max((n * net(n) / 100, n) for n in range(10, 501, 10))
    assert best_size == 90 and best_profit == pytest.approx(0.054)
    solved = solve_size_aware_positive_expected_net(
        feature_snapshot=snapshot,
        side=side,
        maximum_notional_usdt=500,
        minimum_notional_usdt=10,
        contract_step_notional_usdt=10,
        expected_net_return_pct=net(500),
        return_lcb_pct=-0.5,
        execution_cost=execution_cost_estimate(snapshot).to_dict(),
        require_positive_lcb=False,
        execution_slippage_floor_pct=floor,
        stressed_loss_fraction=0.02,
        minimum_expected_profit_usdt=0.04,
    )
    assert solved["production_eligible"] is True
    assert solved["selected_notional_usdt"] == best_size
    assert solved["expected_net_profit_usdt"] == pytest.approx(best_profit)
    assert solved["iterations"] < 50


@pytest.mark.parametrize("expected,eligible", [(0.01, False), (0.04, True), (0.05, True)])
def test_training_pre_sizing_quote_respects_fee_after_floor(expected, eligible) -> None:
    solved = solve_size_aware_positive_expected_net(
        feature_snapshot={},
        side="short",
        maximum_notional_usdt=100.99,
        minimum_notional_usdt=1,
        contract_step_notional_usdt=1,
        expected_net_return_pct=expected,
        return_lcb_pct=-0.1,
        execution_cost={"production_eligible": True, "total_pct": 0.14},
        require_positive_lcb=False,
        stressed_loss_fraction=0.02,
        minimum_expected_profit_usdt=0.04,
    )
    assert solved["production_eligible"] is eligible
    assert solved["training_economics_passed"] is eligible
    assert solved["expected_net_profit_usdt"] == pytest.approx(expected)
    assert solved["selected_notional_usdt"] == 100
    if not eligible:
        assert solved["reason"] == "no_training_size_meets_minimum_expected_profit"


def test_size_aware_profit_solver_maximizes_profit_instead_of_breakeven_size() -> None:
    snapshot = _size_aware_book_snapshot(5_000.0)
    original_cost = execution_cost_estimate(snapshot).to_dict()
    gross_expected = 0.35
    gross_lcb = 0.50

    solved = solve_size_aware_positive_expected_net(
        feature_snapshot=snapshot,
        side="long",
        maximum_notional_usdt=5_000.0,
        minimum_notional_usdt=100.0,
        contract_step_notional_usdt=100.0,
        expected_net_return_pct=gross_expected - original_cost["total_pct"],
        return_lcb_pct=gross_lcb - original_cost["total_pct"],
        execution_cost=original_cost,
    )

    assert solved["production_eligible"] is True
    assert solved["reason"] == "positive_fee_after_reduced_risk_size"
    assert 100.0 <= solved["selected_notional_usdt"] < 5_000.0
    assert solved["expected_net_return_pct"] > 0.0
    assert solved["return_lcb_pct"] > 0.0
    assert solved["execution_cost"]["order_size_complete"] is True
    assert solved["reduced"] is True
    profits = []
    for notional in range(100, 5001, 100):
        candidate = dict(snapshot, planned_order_notional_usdt=notional)
        cost = execution_cost_estimate(candidate).total_pct
        profits.append(notional * (gross_expected - cost) / 100.0)
    assert solved["expected_net_profit_usdt"] == pytest.approx(max(profits), abs=1e-5)
    assert solved["selected_notional_usdt"] == pytest.approx(500.0)
    assert solved["expected_net_return_pct"] > 0.2


def test_size_aware_profit_solver_reduces_even_when_full_size_is_positive() -> None:
    snapshot = _size_aware_book_snapshot(5_000.0)
    original_cost = execution_cost_estimate(snapshot).to_dict()
    gross_expected = 0.46
    assert gross_expected - original_cost["total_pct"] > 0.0

    solved = solve_size_aware_positive_expected_net(
        feature_snapshot=snapshot,
        side="long",
        maximum_notional_usdt=5_000.0,
        minimum_notional_usdt=100.0,
        contract_step_notional_usdt=100.0,
        expected_net_return_pct=gross_expected - original_cost["total_pct"],
        return_lcb_pct=0.1,
        execution_cost=original_cost,
    )

    assert solved["production_eligible"] is True
    assert solved["selected_notional_usdt"] == pytest.approx(500.0)
    assert solved["expected_net_profit_usdt"] > (
        5_000.0 * (gross_expected - original_cost["total_pct"]) / 100.0
    )


def test_training_size_solver_only_requires_the_absolute_review_floor() -> None:
    # The profit-to-stress ratio is size invariant (expected_net / stress),
    # so a weak-but-positive signal would be rejected at every size.  Only the
    # absolute review floor constrains the selected size.
    snapshot = _size_aware_book_snapshot(5_000.0)
    original_cost = execution_cost_estimate(snapshot).to_dict()
    gross_expected = 0.55

    solved = solve_size_aware_positive_expected_net(
        feature_snapshot=snapshot,
        side="long",
        maximum_notional_usdt=5_000.0,
        minimum_notional_usdt=100.0,
        contract_step_notional_usdt=100.0,
        expected_net_return_pct=gross_expected - original_cost["total_pct"],
        return_lcb_pct=0.5,
        execution_cost=original_cost,
        require_positive_lcb=False,
        stressed_loss_fraction=0.04,
        minimum_expected_profit_usdt=PAPER_TRAINING_MIN_EXPECTED_PROFIT_USDT,
    )

    assert solved["production_eligible"] is True
    assert solved["training_economics_passed"] is True
    # Without the size-invariant ratio the profit-maximizing full size is
    # selected; the old ratio gate forced it down to 500.
    assert solved["selected_notional_usdt"] == pytest.approx(5000.0)
    assert solved["expected_net_profit_usdt"] == pytest.approx(4.95, abs=1e-6)
    assert solved["minimum_expected_profit_usdt"] == pytest.approx(0.10, abs=1e-6)
    assert solved["minimum_expected_profit_to_stress"] == 0.0


def test_weak_training_signal_is_not_rejected_by_size_invariant_stress_ratio() -> None:
    # Live-shaped case: expected 0.15% against a 3.5% stress fraction.  The
    # old ratio gate needed expected >= 10% of stress and could never pass.
    snapshot = _size_aware_book_snapshot(5_000.0)
    original_cost = execution_cost_estimate(snapshot).to_dict()
    solved = solve_size_aware_positive_expected_net(
        feature_snapshot=snapshot,
        side="long",
        maximum_notional_usdt=5_000.0,
        minimum_notional_usdt=100.0,
        contract_step_notional_usdt=100.0,
        expected_net_return_pct=0.15,
        return_lcb_pct=-2.0,
        execution_cost=original_cost,
        require_positive_lcb=False,
        stressed_loss_fraction=0.035,
        minimum_expected_profit_usdt=PAPER_TRAINING_MIN_EXPECTED_PROFIT_USDT,
    )
    assert solved["production_eligible"] is True
    assert solved["return_lcb_pct"] < 0.0
    assert solved["expected_net_profit_usdt"] + 1e-8 >= PAPER_TRAINING_MIN_EXPECTED_PROFIT_USDT


def test_size_aware_profit_solver_never_rounds_up_past_risk_budget() -> None:
    snapshot = _size_aware_book_snapshot(155.0)
    cost = execution_cost_estimate(snapshot).to_dict()
    solved = solve_size_aware_positive_expected_net(
        feature_snapshot=snapshot,
        side="long",
        maximum_notional_usdt=155.0,
        minimum_notional_usdt=110.0,
        contract_step_notional_usdt=100.0,
        expected_net_return_pct=0.5,
        return_lcb_pct=-0.2,
        execution_cost=cost,
    )
    assert solved["production_eligible"] is False
    assert solved["reason"] == "exchange_step_exceeds_risk_budget"


def test_size_aware_profit_solver_rejects_when_minimum_order_still_loses() -> None:
    snapshot = _size_aware_book_snapshot(5_000.0)
    original_cost = execution_cost_estimate(snapshot).to_dict()
    gross_expected = 0.05

    solved = solve_size_aware_positive_expected_net(
        feature_snapshot=snapshot,
        side="long",
        maximum_notional_usdt=5_000.0,
        minimum_notional_usdt=100.0,
        contract_step_notional_usdt=100.0,
        expected_net_return_pct=gross_expected - original_cost["total_pct"],
        return_lcb_pct=gross_expected - original_cost["total_pct"],
        execution_cost=original_cost,
    )

    assert solved["production_eligible"] is False
    assert solved["reason"] == "no_positive_expected_net_at_exchange_minimum"
    assert solved["selected_notional_usdt"] == pytest.approx(100.0)
    assert solved["expected_net_return_pct"] <= 0.0


@pytest.mark.parametrize("with_book", [True, False])
def test_size_solver_rejects_negative_downside_including_cost_fallback(with_book) -> None:
    snapshot = _size_aware_book_snapshot(400.0)
    cost = execution_cost_estimate(snapshot).to_dict()
    if not with_book:
        snapshot.pop("orderbook_bids")
        snapshot.pop("orderbook_asks")
    solved = solve_size_aware_positive_expected_net(
        feature_snapshot=snapshot,
        side="long",
        maximum_notional_usdt=400.0,
        minimum_notional_usdt=100.0,
        contract_step_notional_usdt=100.0,
        expected_net_return_pct=0.5,
        return_lcb_pct=-0.2,
        execution_cost=cost,
    )
    assert solved["production_eligible"] is False
    assert solved["return_lcb_pct"] < 0.0


def test_training_size_solver_allows_negative_lcb_as_downside_stress() -> None:
    snapshot = _size_aware_book_snapshot(5_000.0)
    cost = execution_cost_estimate(snapshot).to_dict()
    solved = solve_size_aware_positive_expected_net(
        feature_snapshot=snapshot,
        side="long",
        maximum_notional_usdt=5_000.0,
        minimum_notional_usdt=100.0,
        contract_step_notional_usdt=100.0,
        expected_net_return_pct=0.60 - cost["total_pct"],
        return_lcb_pct=-0.20,
        execution_cost=cost,
        require_positive_lcb=False,
    )
    assert solved["production_eligible"] is True
    assert solved["expected_net_return_pct"] > 0.0
    assert solved["return_lcb_pct"] < 0.0
    assert solved["reason"] in {
        "positive_expected_net_with_downside_stress",
        "positive_fee_after_reduced_risk_size",
    }


def test_validated_size_solver_selects_positive_bound_size_instead_of_rejecting_all() -> None:
    snapshot = _size_aware_book_snapshot(5_000.0)
    cost = execution_cost_estimate(snapshot).to_dict()
    solved = solve_size_aware_positive_expected_net(
        feature_snapshot=snapshot,
        side="long",
        maximum_notional_usdt=5_000.0,
        minimum_notional_usdt=100.0,
        contract_step_notional_usdt=100.0,
        expected_net_return_pct=0.46 - cost["total_pct"],
        return_lcb_pct=0.20 - cost["total_pct"],
        execution_cost=cost,
    )
    assert solved["production_eligible"] is True
    assert solved["selected_notional_usdt"] == pytest.approx(500.0)
    assert solved["return_lcb_pct"] > 0.0


@pytest.mark.parametrize("side", ["long", "short"])
def test_size_solver_finds_last_profitable_contract_step_between_book_levels(side: str) -> None:
    snapshot = _size_aware_book_snapshot(5_000.0)
    if side == "short":
        snapshot.update(
            orderbook_bids=[[99.99, 5.0], [99.60, 100.0]],
            orderbook_asks=[[100.01, 100.0]],
            planned_order_side=side,
        )
    original_cost = execution_cost_estimate(snapshot).to_dict()
    gross_expected, gross_lcb = 1.0, 0.22

    solved = solve_size_aware_positive_expected_net(
        feature_snapshot=snapshot,
        side=side,
        maximum_notional_usdt=5_000.0,
        minimum_notional_usdt=100.0,
        contract_step_notional_usdt=100.0,
        expected_net_return_pct=gross_expected - original_cost["total_pct"],
        return_lcb_pct=gross_lcb - original_cost["total_pct"],
        execution_cost=original_cost,
    )

    candidates = [
        (notional, execution_cost_estimate(dict(snapshot, planned_order_notional_usdt=notional)))
        for notional in range(100, 5001, 100)
    ]
    best_notional, best_cost = max(
        ((notional, cost) for notional, cost in candidates if cost.total_pct < gross_lcb),
        key=lambda candidate: candidate[0] * (gross_expected - candidate[1].total_pct),
    )
    assert best_notional == 700.0
    assert solved["production_eligible"] is True
    assert solved["selected_notional_usdt"] == best_notional
    assert solved["execution_cost"]["order_notional_usdt"] == best_notional
    assert solved["return_lcb_pct"] == pytest.approx(gross_lcb - best_cost.total_pct)


def test_size_solver_cannot_remove_measured_execution_slippage_by_shrinking() -> None:
    snapshot = _size_aware_book_snapshot(5_000.0)
    original = execution_cost_estimate(snapshot).to_dict()
    floor = 0.6
    original_total = execution_cost_with_slippage_floor(
        original["total_pct"], original["slippage_pct"], floor
    )
    solved = solve_size_aware_positive_expected_net(
        feature_snapshot=snapshot,
        side="long",
        maximum_notional_usdt=5_000.0,
        minimum_notional_usdt=100.0,
        contract_step_notional_usdt=100.0,
        expected_net_return_pct=0.65 - original_total,
        return_lcb_pct=-0.5,
        execution_cost=original,
        execution_slippage_floor_pct=floor,
    )
    assert solved["production_eligible"] is False
    assert solved["expected_net_return_pct"] < 0.0


def test_size_solver_uses_both_book_boundaries_when_full_close_depth_is_missing() -> None:
    snapshot = _size_aware_book_snapshot(5_000.0)
    snapshot["orderbook_bids"] = [[99.99, 7.0]]
    snapshot["planned_order_notional_usdt"] = 500.0
    cost = execution_cost_estimate(snapshot).to_dict()
    solved = solve_size_aware_positive_expected_net(
        feature_snapshot=snapshot,
        side="long",
        maximum_notional_usdt=5_000.0,
        minimum_notional_usdt=100.0,
        contract_step_notional_usdt=100.0,
        expected_net_return_pct=1.0,
        return_lcb_pct=0.1,
        execution_cost=cost,
    )
    assert solved["production_eligible"] is True
    assert solved["selected_notional_usdt"] <= 700.0
    assert solved["execution_cost"]["order_size_complete"] is True


@pytest.mark.asyncio
async def test_legacy_probe_and_evidence_payload_cannot_change_dynamic_sizing() -> None:
    first = _decision()
    second = deepcopy(first)
    first.raw_response.update(
        {
            "quant_profit_probe": {"triggered": True, "strong_probe": True},
            "evidence_profit_probe": {"triggered": True},
        }
    )
    first.raw_response["opportunity_score"]["evidence_score"] = {
        "tier": "blocked",
        "shadow_only": True,
    }
    second.raw_response["opportunity_score"]["evidence_score"] = {
        "tier": "elite",
        "tradeable_probe": True,
    }
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(first, "paper", [])
    await policy.apply(second, "paper", [])

    assert first.position_size_pct == pytest.approx(second.position_size_pct)
    assert first.suggested_leverage == second.suggested_leverage
    sizing = first.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is True
    assert sizing["risk_budget_usdt"] > 0
    assert sizing["risk_limited_target_notional_usdt"] == pytest.approx(
        sizing["risk_budget_usdt"] / sizing["stressed_loss_fraction"],
        rel=1e-7,
    )
    assert sizing["target_notional_usdt"] == pytest.approx(
        min(
            sizing["risk_limited_target_notional_usdt"],
            sizing["model_requested_notional_cap_usdt"],
        )
        / (1.0 + sizing["estimated_fill_drift_reserve_fraction"])
    )
    assert sizing["planned_stressed_loss_usdt"] <= sizing["risk_budget_usdt"]
    assert "final_position_size" not in sizing["audit_inputs"]
    provenance = sizing["policy_provenance"]
    assert "legacy_evidence_tier_enabled" not in provenance
    assert "legacy_probe_sizing_enabled" not in provenance
    assert {
        "source",
        "observation_window",
        "sample_count",
        "generated_at",
        "strategy_version",
        "fallback_reason",
    }.issubset(provenance)


@pytest.mark.asyncio
async def test_coarse_okx_contract_step_is_reserved_before_market_submit() -> None:
    decision = _decision()
    decision.stop_loss_pct = 0.01
    decision.feature_snapshot["volatility_20"] = 0.003
    decision.feature_snapshot["current_price"] = 46.14
    facts = decision.raw_response["exchange_risk_facts"]
    facts["target_inst_id"] = "BTC-USDT-SWAP"
    facts["contract_specs"]["BTC-USDT-SWAP"] = {
        "ctVal": "1",
        "ctMult": "1",
        "minSz": "0.1",
        "lotSz": "0.1",
    }
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    step_notional = 0.1 * 46.14
    expected_step_reserve = step_notional / sizing["risk_limited_target_notional_usdt"]
    assert sizing["production_eligible"] is True
    assert sizing["contract_step_notional_usdt"] == pytest.approx(step_notional)
    assert sizing["contract_step_fill_reserve_fraction"] == pytest.approx(expected_step_reserve)
    assert sizing["estimated_fill_drift_reserve_fraction"] >= expected_step_reserve
    assert (
        sizing["target_notional_usdt"] * (1.0 + sizing["estimated_fill_drift_reserve_fraction"])
        <= sizing["fill_notional_ceiling_usdt"] + 1e-8
    )


@pytest.mark.asyncio
async def test_model_position_and_leverage_are_strict_upper_bounds() -> None:
    small = _decision()
    large = deepcopy(small)
    small.position_size_pct = 0.01
    small.suggested_leverage = 2.0
    large.position_size_pct = 0.9
    large.suggested_leverage = 12.0
    for decision in (small, large):
        decision.raw_response["multidimensional_recommendation"] = {
            "fallback_fields": [],
            "contributors": {
                "position_size_pct": ["risk_expert"],
                "suggested_leverage": ["risk_expert"],
            },
        }
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(small, "paper", [])
    await policy.apply(large, "paper", [])

    small_sizing = small.raw_response["profit_risk_sizing"]
    assert small.position_size_pct <= 0.01
    assert small.suggested_leverage <= 2.0
    assert large.position_size_pct <= 0.9
    assert large.suggested_leverage <= 12.0
    assert small_sizing["model_position_cap_applied"] is True
    assert small_sizing["model_position_is_explicit"] is True
    assert small_sizing["final_notional_usdt"] <= small_sizing["model_final_notional_cap_usdt"]


@pytest.mark.asyncio
async def test_fallback_position_does_not_cap_authoritative_risk_sizing() -> None:
    decision = _decision()
    decision.position_size_pct = 0.005
    decision.raw_response["multidimensional_recommendation"] = {
        "fallback_fields": ["position_size_pct", "suggested_leverage"],
        "contributors": {
            "position_size_pct": [],
            "suggested_leverage": [],
        },
    }
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is True
    assert sizing["single_trade_risk_fraction_cap"] == pytest.approx(0.005)
    assert sizing["risk_budget_usdt"] == pytest.approx(5.0)
    assert sizing["model_requested_position_fraction"] == pytest.approx(0.005)
    assert sizing["model_position_is_explicit"] is False
    assert sizing["model_position_cap_applied"] is False
    assert sizing["final_notional_usdt"] > 25.0


@pytest.mark.asyncio
async def test_normal_paper_uses_dynamic_leverage_for_positive_edge() -> None:
    decision = _decision()
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is True
    assert decision.suggested_leverage > 1.0
    assert decision.suggested_leverage <= sizing["leverage_tier_selection"]["max_leverage"]
    assert sizing["dynamic_leverage_decision"]["version"] == "dynamic_leverage_allocator_v5"
    assert sizing["dynamic_leverage_decision"]["policy_provenance"]["policy_scope"] == "paper"


@pytest.mark.asyncio
async def test_normal_paper_clamps_to_native_tier_capacity_before_profit_and_leverage() -> None:
    decision = _decision()
    decision.raw_response["exchange_risk_facts"]["leverage_tiers"] = [
        {"tier": "1", "maxSz": "1", "maxLeverage": 5},
    ]
    await EntryProfitRiskSizingPolicy(allocated_order_balance=_balance).apply(decision, "paper", [])
    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is True
    assert 0 < sizing["final_notional_usdt"] <= 100
    assert sizing["fill_notional_ceiling_usdt"] <= 100
    assert sizing["leverage_tier_selection"]["production_eligible"] is True
    assert decision.suggested_leverage <= 5


@pytest.mark.asyncio
async def test_normal_paper_native_tier_capacity_subtracts_current_same_side_exposure() -> None:
    decision = _decision()
    decision.raw_response["exchange_risk_facts"]["leverage_tiers"] = [
        {"tier": "1", "maxSz": "1", "maxLeverage": 5},
    ]
    positions = [
        {
            "symbol": "BTC/USDT",
            "side": "long",
            "contracts": 0.4,
            "quantity": 0.4,
            "entry_price": 100.0,
            "current_price": 100.0,
            "leverage": 1.0,
            "stop_loss_price": 98.0,
            "execution_mode": "paper",
        }
    ]
    await EntryProfitRiskSizingPolicy(allocated_order_balance=_balance).apply(
        decision,
        "paper",
        positions,
    )
    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is True
    assert 0 < sizing["final_notional_usdt"] <= 60
    assert sizing["leverage_tier_selection"]["projected_position_contracts"] <= 1


@pytest.mark.asyncio
async def test_normal_paper_rejects_when_native_tier_has_no_remaining_capacity() -> None:
    decision = _decision()
    decision.raw_response["exchange_risk_facts"]["leverage_tiers"] = [
        {"tier": "1", "maxSz": "0.005", "maxLeverage": 5},
    ]
    await EntryProfitRiskSizingPolicy(allocated_order_balance=_balance).apply(decision, "paper", [])
    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is False
    assert sizing["final_notional_usdt"] == 0


@pytest.mark.asyncio
async def test_training_entry_uses_its_own_bounded_risk_budget() -> None:
    decision = _quality_observation_decision(return_lcb_pct=0.3)
    _use_bounded_training_entry(decision)
    decision.raw_response["opportunity_score"]["return_distribution_contract"][
        "raw_expected_return_pct"
    ] = 0.9
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    dynamic = sizing["dynamic_leverage_decision"]
    assert sizing["production_eligible"] is False
    assert sizing["paper_training_shadow_only"] is True
    assert "normal_paper_trade_training_shadow_only" in sizing["reason"]
    assert sizing["final_notional_usdt"] == sizing["expected_profit_usdt"] == 0.0
    assert sizing["shadow_expected_profit_usdt"] > 0.0
    assert dynamic["policy_provenance"]["policy_scope"] == "paper"
    assert sizing["paper_training_entry_mode"] is True
    assert sizing["return_lcb_pct"] > 0.0
    assert sizing["single_trade_risk_fraction_cap"] == pytest.approx(
        PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION
    )
    assert sizing["risk_budget_usdt"] == pytest.approx(1.0)
    assert sizing["portfolio_risk_limit_applied"] is False
    assert "portfolio_risk_budget_usdt" not in sizing
    assert "remaining_training_portfolio_risk_budget_usdt" not in sizing
    assert sizing["production_permission"] is False
    assert dynamic["policy_provenance"]["effective_return_pct"] > 0.0
    assert sizing["final_leverage"] >= 1.0
    assert sizing["stressed_loss_fraction"] > 0.0
    assert sizing["planned_stressed_loss_usdt"] <= sizing["risk_budget_usdt"] + 1e-8
    assert not RiskEngine().assess(decision, [], 1000.0).approved


@pytest.mark.asyncio
@pytest.mark.parametrize("lifecycle", [{}, {"selection_reason": "paper_training_entry"}])
async def test_training_exposure_is_diagnostic_without_micro_portfolio_veto(lifecycle) -> None:
    decision = _quality_observation_decision(return_lcb_pct=0.3)
    _use_bounded_training_entry(decision)
    positions = [
        {
            "symbol": "BTC/USDT",
            "side": "long",
            "contracts": 1.0,
            "quantity": 1.0,
            "entry_price": 100.0,
            "current_price": 100.0,
            "stop_loss": 98.0,
            "execution_mode": "paper",
            "okx_inst_id": "BTC-USDT-SWAP",
            "normal_paper_lifecycle": lifecycle,
        }
    ]
    await EntryProfitRiskSizingPolicy(allocated_order_balance=_balance).apply(
        decision,
        "paper",
        positions,
    )
    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["current_portfolio_stressed_loss_usdt"] == pytest.approx(2.0)
    assert sizing["risk_budget_usdt"] == pytest.approx(1.0)
    assert sizing["portfolio_risk_limit_applied"] is False
    assert sizing["production_eligible"] is False
    assert sizing["paper_training_shadow_only"] is True
    assert "normal_paper_trade_training_shadow_only" in sizing["reason"]
    assert sizing["final_notional_usdt"] == sizing["expected_profit_usdt"] == 0.0
    assert sizing["shadow_expected_profit_usdt"] > 0.0
    assert "normal_paper_leverage_tier_incomplete" not in sizing["reason"]
    assert "exchange_system_max_leverage_missing" not in sizing["reason"]
    assert "target_notional_missing" not in sizing["reason"]


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["long", "short"])
async def test_native_price_band_blocks_unaffordable_training_minimum_during_sizing(side) -> None:
    decision = _quality_observation_decision(return_lcb_pct=0.3)
    _use_bounded_training_entry(decision)
    decision.action = Action.LONG if side == "long" else Action.SHORT
    normal = decision.raw_response["normal_paper_trade"]
    normal["side"] = side
    normal["contract_fingerprint"] = normal_paper_fingerprint(_contract_fingerprint_payload(normal))
    decision.feature_snapshot.update(buy_price_limit=102.0, sell_price_limit=98.0)
    decision.raw_response["exchange_risk_facts"]["contract_specs"]["BTC-USDT-SWAP"].update(
        minSz="2",
        lotSz="2",
        tickSz="0.01",
    )

    await EntryProfitRiskSizingPolicy(allocated_order_balance=_balance).apply(decision, "paper", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is False
    assert sizing["minimum_order_supported"] is False
    assert sizing["stressed_loss_fraction"] > 0.03
    assert sizing["final_notional_usdt"] == 0.0


@pytest.mark.asyncio
async def test_native_price_band_stress_does_not_compound_on_repeated_sizing() -> None:
    decision = _decision()
    decision.feature_snapshot.update(buy_price_limit=102.0, sell_price_limit=98.0)
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)
    await policy.apply(decision, "paper", [])
    first = deepcopy(decision.raw_response["profit_risk_sizing"])
    assert first["production_eligible"] is True

    await policy.apply(decision, "paper", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is True
    assert sizing["stressed_loss_fraction"] == first["stressed_loss_fraction"]
    assert decision.stop_loss_pct == pytest.approx(0.02)


@pytest.mark.asyncio
async def test_price_band_stress_does_not_widen_the_strategy_take_profit() -> None:
    decision = _decision()
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)
    await policy.apply(decision, "paper", [])
    baseline_take_profit = decision.take_profit_pct
    decision.feature_snapshot.update(buy_price_limit=110.0, sell_price_limit=90.0)

    await policy.apply(decision, "paper", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is True
    assert sizing["stressed_loss_fraction"] > baseline_take_profit
    assert decision.take_profit_pct == baseline_take_profit


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["long", "short"])
async def test_daily_extremes_do_not_expand_entry_protection_risk(side: str) -> None:
    decision = _decision()
    decision.action = Action.LONG if side == "long" else Action.SHORT
    normal = decision.raw_response["normal_paper_trade"]
    normal["side"] = side
    normal["contract_fingerprint"] = normal_paper_fingerprint(_contract_fingerprint_payload(normal))
    decision.feature_snapshot.update(
        last=100.0,
        bid=99.9,
        ask=100.1,
        buy_price_limit=102.0,
        sell_price_limit=98.0,
    )
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)
    await policy.apply(decision, "paper", [])
    baseline = deepcopy(decision.raw_response["profit_risk_sizing"])
    assert baseline["production_eligible"] is True

    decision.feature_snapshot.update(high=180.0, low=20.0)
    await policy.apply(decision, "paper", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is True
    assert sizing["stressed_loss_fraction"] == baseline["stressed_loss_fraction"]
    assert sizing["final_notional_usdt"] == baseline["final_notional_usdt"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("portfolio_risk_limit_applied", True),
        ("risk_budget_usdt", 0.51),
        ("contract_version", "2026-10-30.normal-paper-dynamic-risk.v11"),
    ],
)
async def test_training_risk_contract_tampering_fails_closed(
    key: str,
    value: object,
) -> None:
    decision = _quality_observation_decision(return_lcb_pct=0.3)
    _use_bounded_training_entry(decision)
    decision.raw_response["opportunity_score"]["return_distribution_contract"][
        "raw_expected_return_pct"
    ] = 0.9
    await EntryProfitRiskSizingPolicy(allocated_order_balance=_balance).apply(
        decision,
        "paper",
        [],
    )
    sizing = decision.raw_response["profit_risk_sizing"]
    assert not sizing["production_eligible"]
    # A stale caller tries to reinstate a positive size and a prior approval.
    sizing.update(production_eligible=True, final_notional_usdt=10.0, position_size_pct=0.01)
    decision.position_size_pct = 0.01
    sizing[key] = value
    assert (
        "normal_paper_trade_training_shadow_only"
        in validate_entry_execution_contract(decision.raw_response)[1]
    )

    assert RiskEngine().assess(decision, [], 1000.0).approved is False


@pytest.mark.asyncio
@pytest.mark.parametrize("gross_return", [0.197, 1.2])
async def test_normal_entry_refreshes_all_return_contracts_from_current_cost(
    gross_return: float,
) -> None:
    decision = _decision()
    decision.feature_snapshot.update(_size_aware_book_snapshot(5_000.0))
    opportunity = decision.raw_response["opportunity_score"]
    opportunity["return_distribution_contract"].update(
        {
            "gross_market_distribution": {"raw_expected_return_pct": gross_return},
            "transformations": {
                "live_execution_cost_pct": 0.08,
                "live_slippage_pct": 0.02,
                "current_funding_cashflow_pct": 0.0,
            },
        }
    )
    await EntryProfitRiskSizingPolicy(allocated_order_balance=_balance).apply(decision, "paper", [])
    raw = decision.raw_response
    sizing = raw["profit_risk_sizing"]
    opportunity = raw["opportunity_score"]
    distribution = opportunity["return_distribution_contract"]
    normal = raw["normal_paper_trade"]
    expected = gross_return - opportunity["execution_cost"]["total_pct"]
    assert sizing["expected_net_return_pct"] == pytest.approx(expected)
    assert normal["expected_net_return_pct"] == pytest.approx(expected)
    assert opportunity["expected_realized_net_return_pct"] == pytest.approx(expected)
    assert distribution["raw_expected_return_pct"] == pytest.approx(expected)
    assert opportunity["expected_net_breakdown"]["net_pct"] == pytest.approx(expected)
    assert normal["objective_net_return_pct"] == pytest.approx(sizing["return_lcb_pct"])
    if expected <= 0.0:
        assert sizing["production_eligible"] is False
        assert normal["authorized"] is False
        assert raw["entry_permission"]["granted"] is False
        assert sizing["final_notional_usdt"] == 0.0


@pytest.mark.asyncio
async def test_paper_training_negative_fee_after_return_is_not_executable() -> None:
    decision = _quality_observation_decision(return_lcb_pct=-0.3)
    _use_bounded_training_entry(decision)
    decision.raw_response["opportunity_score"]["return_distribution_contract"][
        "raw_expected_return_pct"
    ] = -0.05
    decision.raw_response["opportunity_score"]["return_distribution_contract"][
        "gross_market_distribution"
    ]["raw_expected_return_pct"] = (
        -0.05 + decision.raw_response["opportunity_score"]["execution_cost"]["total_pct"]
    )
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is False
    assert sizing["final_notional_usdt"] == 0.0
    assert sizing["paper_profitability_gate_applied"] is True
    assert sizing["paper_training_entry_mode"] is True
    assert sizing["paper_training_shadow_only"] is True
    assert (
        "normal_paper_size_aware_no_positive_expected_net_at_exchange_minimum" in (sizing["reason"])
    )


@pytest.mark.asyncio
async def test_paper_training_negative_objective_remains_auditable_but_blocked() -> None:
    decision = _decision()
    _use_bounded_training_entry(decision)
    opportunity = decision.raw_response["opportunity_score"]
    opportunity["return_distribution_contract"].update(
        objective_expected_return_pct=-1.316,
        lower_quantile_return_pct=-1.8,
    )
    opportunity["return_lcb_pct"] = -1.316

    await EntryProfitRiskSizingPolicy(allocated_order_balance=_balance).apply(decision, "paper", [])

    raw = decision.raw_response
    sizing = raw["profit_risk_sizing"]
    assert sizing["expected_net_return_pct"] > 0.0
    assert sizing["paper_training_entry_mode"] is True
    assert not sizing["production_eligible"]
    assert sizing["final_notional_usdt"] == sizing["expected_profit_usdt"] == 0.0
    assert sizing["return_lcb_pct"] == -1.316
    assert "normal_paper_trade_return_lcb_not_positive" in sizing["reason"]
    assert raw["normal_paper_trade"]["authorized"] is False


@pytest.mark.asyncio
async def test_paper_training_reprices_against_distribution_slippage_floor_once() -> None:
    decision = _quality_observation_decision(return_lcb_pct=0.2)
    _use_bounded_training_entry(decision)
    opportunity = decision.raw_response["opportunity_score"]
    opportunity["return_distribution_contract"].update(
        {
            "raw_expected_return_pct": 0.44,
            "objective_expected_return_pct": 0.2,
            "gross_market_distribution": {
                "raw_expected_return_pct": 2.5,
            },
            "transformations": {
                "authoritative_slippage_cost_basis": "expected",
                "authoritative_slippage_expected_pct": 2.0,
            },
        }
    )
    original_execution_cost = dict(opportunity["execution_cost"])
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    opportunity = decision.raw_response["opportunity_score"]
    distribution = opportunity["return_distribution_contract"]
    solution = sizing["size_aware_profitability"]
    final_execution_cost = opportunity["execution_cost"]
    slippage_floor = distribution["transformations"]["authoritative_slippage_expected_pct"]
    expected_net_after_repricing = solution["original_expected_net_return_pct"] - (
        execution_cost_with_slippage_floor(
            final_execution_cost["total_pct"],
            final_execution_cost["slippage_pct"],
            slippage_floor,
        )
        - execution_cost_with_slippage_floor(
            solution["original_execution_cost_pct"],
            original_execution_cost["slippage_pct"],
            slippage_floor,
        )
    )

    assert sizing["production_eligible"] is False
    assert sizing["paper_training_shadow_only"] is True
    assert sizing["expected_net_return_pct"] > 0.0
    assert sizing["expected_net_return_pct"] == pytest.approx(expected_net_after_repricing)
    assert distribution["raw_expected_return_pct"] == pytest.approx(
        sizing["expected_net_return_pct"]
    )
    assert distribution["objective_expected_return_pct"] == pytest.approx(sizing["return_lcb_pct"])
    assert sizing["execution_cost"]["total_pct"] < 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("gross_return", "quote_eligible"),
    [(0.35, True), (0.05, False)],
)
async def test_solved_training_return_never_grants_execution_permission(
    gross_return: float,
    quote_eligible: bool,
) -> None:
    decision = _quality_observation_decision(return_lcb_pct=0.3)
    _use_bounded_training_entry(decision, raw_return_pct=gross_return)
    decision.feature_snapshot.update(_size_aware_book_snapshot(5_000.0))
    opportunity = decision.raw_response["opportunity_score"]
    original_cost = execution_cost_estimate(decision.feature_snapshot).to_dict()
    original_net = gross_return - original_cost["total_pct"]
    assert original_net < 0.0
    opportunity["execution_cost"] = original_cost
    opportunity["return_distribution_contract"].update(
        {
            "raw_expected_return_pct": original_net,
            "objective_expected_return_pct": 0.25,
            "transformations": {
                "live_execution_cost_pct": original_cost["total_pct"],
                "live_slippage_pct": original_cost["slippage_pct"],
                "authoritative_slippage_cost_basis": "expected",
            },
        }
    )
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    solution = sizing["size_aware_profitability"]
    assert solution["production_eligible"] is quote_eligible
    assert not sizing["production_eligible"]
    assert sizing["expected_profit_usdt"] == sizing["final_notional_usdt"] == 0
    assert sizing["paper_training_shadow_only"] is True
    assert sizing["expected_net_return_pct"] == pytest.approx(
        gross_return - sizing["execution_cost"]["total_pct"]
    )
    if quote_eligible:
        assert sizing["expected_net_return_pct"] > 0.0
        assert solution["selected_notional_usdt"] >= sizing["minimum_order_notional_usdt"]
        assert sizing["shadow_expected_profit_usdt"] > 0
        assert sizing["risk_budget_usdt"] == pytest.approx(1.0)
    else:
        assert sizing["expected_net_return_pct"] <= 0.0
        assert sizing["final_notional_usdt"] == 0.0
        assert "normal_paper_expected_net_not_positive_after_size_cost" in sizing["reason"]


@pytest.mark.asyncio
async def test_fallback_one_x_is_not_treated_as_model_leverage_cap() -> None:
    decision = _decision()
    decision.suggested_leverage = 1.0
    decision.raw_response["multidimensional_recommendation"] = {
        "fallback_fields": ["suggested_leverage"],
        "contributors": {"suggested_leverage": []},
    }
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["model_leverage_is_explicit"] is False
    assert sizing["model_requested_leverage"] == 1.0
    assert decision.suggested_leverage > 1.0


@pytest.mark.asyncio
async def test_missing_leverage_recommendation_does_not_cap_dynamic_allocator() -> None:
    decision = _decision()
    decision.suggested_leverage = 1.0
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["model_leverage_is_explicit"] is False
    assert sizing["model_requested_leverage"] == 1.0
    assert decision.suggested_leverage > 1.0


@pytest.mark.asyncio
async def test_sub_minimum_bounded_target_is_not_promoted_to_exchange_minimum() -> None:
    decision = _decision()
    decision.position_size_pct = 1e-9
    decision.raw_response["multidimensional_recommendation"] = {
        "fallback_fields": ["suggested_leverage"],
        "contributors": {
            "position_size_pct": ["risk_expert"],
            "suggested_leverage": [],
        },
    }
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["minimum_order_supported"] is False
    assert sizing["target_notional_usdt"] < sizing["minimum_order_notional_usdt"]
    assert sizing["final_notional_usdt"] == 0.0


@pytest.mark.asyncio
async def test_baseline_one_x_model_recommendation_does_not_cap_dynamic_allocator() -> None:
    decision = _decision()
    decision.suggested_leverage = 1.0
    decision.raw_response["multidimensional_recommendation"] = {
        "fallback_fields": [],
        "contributors": {"suggested_leverage": ["risk_expert"]},
    }
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["model_leverage_is_explicit"] is False
    assert decision.suggested_leverage > 1.0


@pytest.mark.asyncio
async def test_stale_sizing_envelope_cannot_restore_one_x_model_cap() -> None:
    decision = _decision()
    decision.suggested_leverage = 1.0
    decision.raw_response["multidimensional_recommendation"] = {
        "fallback_fields": ["suggested_leverage"],
        "contributors": {"suggested_leverage": []},
    }
    decision.raw_response["profit_risk_sizing"] = {
        "contract_version": "2026-08-25.normal-paper-dynamic-risk.v5",
        "contract_lifecycle": "normal_paper_trade",
        "model_requested_leverage": 1.0,
        "model_leverage_is_explicit": True,
        "model_requested_position_fraction": 0.01,
        "model_position_is_explicit": True,
    }
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["model_leverage_is_explicit"] is False
    assert sizing["model_requested_leverage"] == 1.0
    assert decision.suggested_leverage > 1.0


@pytest.mark.asyncio
async def test_missing_historical_profit_quality_does_not_force_paper_leverage_to_one_x() -> None:
    decision = _decision()
    opportunity = decision.raw_response["opportunity_score"]
    opportunity["profit_quality_ratio"] = 0.0
    decision.raw_response["normal_paper_trade"] = build_normal_paper_trade_contract(
        symbol=decision.symbol,
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support={
            "eligible": True,
            "selected_side": "long",
            "prediction_horizon_minutes": 30.0,
            "expected_net_return_pct": 0.82,
            "objective_net_return_pct": 0.52,
            "loss_probability": 0.25,
            "quant_evidence_families": ["local_ml"],
            "quant_quality_permissions": paper_quality_permissions(),
            "strong_expert_opposition": False,
        },
    )
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", [])

    assert decision.raw_response["profit_risk_sizing"]["production_eligible"] is True
    assert decision.suggested_leverage > 1.0


@pytest.mark.asyncio
async def test_negative_lcb_quality_observation_is_shadow_only() -> None:
    decision = _quality_observation_decision(return_lcb_pct=-0.3)
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is False
    assert "normal_paper_trade_quality_observation_shadow_only" in sizing["reason"]
    assert sizing["final_leverage"] == 1.0
    assert sizing["negative_lcb_stress_fraction"] >= 0.003
    expected_cap = NORMAL_PAPER_TRADE_MAX_SINGLE_TRADE_RISK_FRACTION
    assert sizing["single_trade_risk_fraction_cap"] == pytest.approx(expected_cap)
    assert sizing["risk_budget_usdt"] == pytest.approx(1000.0 * expected_cap)
    assert sizing["risk_budget_usdt"] == pytest.approx(5.0)
    assert 0.0 < sizing["planned_stressed_loss_usdt"] <= sizing["risk_budget_usdt"]
    assert sizing["expected_net_return_pct"] > 0.0
    assert sizing["production_permission"] is False
    assessment = RiskEngine().assess(decision, [], _balance)
    assert assessment.approved is False


@pytest.mark.asyncio
@pytest.mark.parametrize("return_lcb", [0.0, -0.22])
async def test_final_risk_rechecks_entry_return_bound_after_valid_sizing(return_lcb) -> None:
    decision = _decision()
    await EntryProfitRiskSizingPolicy(allocated_order_balance=_balance).apply(decision, "paper", [])
    assert RiskEngine().assess(decision, [], 1000.0).approved is True

    contract = decision.raw_response["normal_paper_trade"]
    contract["objective_net_return_pct"] = return_lcb
    contract["contract_fingerprint"] = normal_paper_fingerprint(
        _contract_fingerprint_payload(contract)
    )

    assessment = RiskEngine().assess(decision, [], 1000.0)

    assert assessment.approved is False
    assert "normal_paper_trade_return_lcb_not_positive" in assessment.rejection_reason


@pytest.mark.asyncio
async def test_normal_paper_negative_downside_is_stressed_but_blocks_entry() -> None:
    decision = _decision()
    raw = decision.raw_response
    raw["normal_paper_trade"] = build_normal_paper_trade_contract(
        symbol=decision.symbol,
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support={
            "eligible": True,
            "selected_side": "long",
            "prediction_horizon_minutes": 30.0,
            "expected_net_return_pct": 0.82,
            "objective_net_return_pct": 0.3,
            "loss_probability": 0.4,
            "quant_evidence_families": ["local_ml"],
            "quant_quality_permissions": paper_quality_permissions(),
            "current_edge_validated": True,
            "strong_expert_opposition": False,
        },
    )
    raw["opportunity_score"]["return_lcb_pct"] = -3.0
    raw["opportunity_score"]["return_distribution_contract"]["objective_expected_return_pct"] = -3.0
    await EntryProfitRiskSizingPolicy(allocated_order_balance=_balance).apply(decision, "paper", [])
    sizing = raw["profit_risk_sizing"]
    assert sizing["production_eligible"] is False
    assert sizing["return_lcb_pct"] < 0.0
    assert sizing["stressed_loss_fraction"] >= abs(sizing["return_lcb_pct"]) / 100.0
    assert 0.0 < sizing["planned_stressed_loss_usdt"] <= sizing["risk_budget_usdt"]
    assert sizing["risk_budget_usdt"] == pytest.approx(5.0)
    assert sizing["final_notional_usdt"] == 0.0
    assert decision.suggested_leverage == 1.0
    assert sizing["production_permission"] is False


@pytest.mark.asyncio
async def test_positive_lcb_unpromoted_observation_is_shadow_only() -> None:
    decision = _quality_observation_decision(return_lcb_pct=0.52)
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is False
    assert "normal_paper_trade_quality_observation_shadow_only" in sizing["reason"]
    expected_cap = NORMAL_PAPER_TRADE_MAX_SINGLE_TRADE_RISK_FRACTION
    assert sizing["single_trade_risk_fraction_cap"] == pytest.approx(expected_cap)
    assert sizing["risk_budget_usdt"] == pytest.approx(1000.0 * expected_cap)
    assert sizing["risk_budget_usdt"] == pytest.approx(5.0)
    assert sizing["final_notional_usdt"] == 0.0
    assert sizing["final_leverage"] == 1.0
    assert RiskEngine().assess(decision, [], _balance).approved is False


@pytest.mark.asyncio
async def test_existing_position_above_dynamic_limit_fails_closed() -> None:
    decision = _decision()
    decision.raw_response["opportunity_score"]["tail_risk_score"] = 0.95
    open_positions = [
        {
            "symbol": "BTC/USDT",
            "side": "long",
            "notional": 10.0,
            "contracts": 0.1,
            "leverage": 20.0,
            "is_open": True,
            "info": {"instId": "BTC-USDT-SWAP"},
        }
    ]
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", open_positions)

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is False
    assert "normal_paper_existing_leverage_exceeds_dynamic_limit" in sizing["reason"]


@pytest.mark.asyncio
async def test_live_rules_canary_sizes_without_profit_distribution_or_model_control() -> None:
    decision = _decision()
    opportunity = decision.raw_response["opportunity_score"]
    opportunity["expected_net_return_pct"] = None
    opportunity["return_lcb_pct"] = None
    opportunity["return_distribution_contract"] = {}
    opportunity["expected_net_breakdown"] = {"components": []}
    decision.raw_response["production_trade_gate"] = {
        "version": PRODUCTION_TRADE_GATE_VERSION,
        "mode": "live_rules_canary",
        "can_trade": True,
        "decision_authority": "rules",
        "model_can_influence": False,
        "risk": {
            "max_notional_usdt": 10.0,
            "max_open_positions": 1,
            "max_daily_loss_usdt": 3.0,
        },
        "evidence": {"risk": {"daily_loss_usdt": 0.5}},
    }
    decision.position_size_pct = 0.9
    decision.suggested_leverage = 20.0
    decision.stop_loss_pct = 0.75
    decision.take_profit_pct = 0.9
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "live", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is True
    assert sizing["contract_lifecycle"] == "live_rules_canary"
    assert sizing["execution_scope"] == "live_rules_canary"
    assert sizing["decision_authority"] == "rules"
    assert sizing["model_can_influence"] is False
    assert sizing["final_notional_usdt"] == pytest.approx(10.0)
    assert sizing["exchange_min_notional_usdt"] == pytest.approx(1.0)
    assert sizing["planned_stressed_loss_usdt"] <= sizing["risk_budget_usdt"]
    assert sizing["expected_net_return_pct"] == 0.0
    assert sizing["model_position_cap_applied"] is False
    assert decision.position_size_pct == pytest.approx(0.01)
    assert decision.suggested_leverage == 1.0
    assert decision.stop_loss_pct == pytest.approx(0.015)
    assert decision.take_profit_pct == pytest.approx(0.0233)
    assert "live_ml_profit_contract" not in decision.raw_response


@pytest.mark.asyncio
async def test_live_rules_canary_blocks_before_submit_when_exchange_minimum_exceeds_cap() -> None:
    decision = _decision()
    decision.feature_snapshot["current_price"] = 100_000.0
    decision.raw_response["exchange_risk_facts"]["contract_specs"] = {
        "BTC-USDT-SWAP": {
            "ctVal": "0.01",
            "ctMult": "1",
            "minSz": "1",
            "lotSz": "1",
        }
    }
    decision.raw_response["production_trade_gate"] = {
        "version": PRODUCTION_TRADE_GATE_VERSION,
        "mode": "live_rules_canary",
        "can_trade": True,
        "decision_authority": "rules",
        "model_can_influence": False,
        "risk": {
            "max_notional_usdt": 10.0,
            "max_open_positions": 1,
            "max_daily_loss_usdt": 3.0,
        },
        "evidence": {"risk": {"daily_loss_usdt": 0.0}},
    }
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "live", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is False
    assert sizing["exchange_min_notional_usdt"] == pytest.approx(1000.0)
    assert "rules_canary_notional_below_exchange_minimum" in sizing["reason"]
    assert sizing["final_notional_usdt"] == 0.0
    assert decision.position_size_pct == 0.0


@pytest.mark.asyncio
async def test_live_rules_canary_fails_closed_when_notional_limit_is_zero() -> None:
    decision = _decision()
    decision.raw_response["production_trade_gate"] = {
        "version": PRODUCTION_TRADE_GATE_VERSION,
        "mode": "live_rules_canary",
        "can_trade": False,
        "decision_authority": "none",
        "model_can_influence": False,
        "risk": {
            "max_notional_usdt": 0.0,
            "max_open_positions": 1,
            "max_daily_loss_usdt": 3.0,
        },
        "evidence": {"risk": {"daily_loss_usdt": 0.0}},
    }
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "live", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is False
    assert "production_trade_gate_closed" in sizing["reason"]
    assert sizing["contract_lifecycle"] != "live_rules_canary"
    assert decision.position_size_pct == 0.0
    assert sizing["final_notional_usdt"] == 0.0


@pytest.mark.asyncio
async def test_missing_production_cost_fails_closed_without_fixed_fallback() -> None:
    decision = _decision()
    decision.raw_response["opportunity_score"]["execution_cost"]["production_eligible"] = False
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", [])

    assert decision.position_size_pct == 0.0
    assert decision.suggested_leverage == 1.0
    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is False
    assert "normal_paper_execution_cost_incomplete" in sizing["reason"]


@pytest.mark.asyncio
async def test_missing_okx_leverage_tiers_fails_closed() -> None:
    decision = _decision()
    decision.raw_response["exchange_risk_facts"]["leverage_tiers"] = []
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", [])

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is False
    assert sizing["leverage_tier_selection"]["production_eligible"] is False
    assert "normal_paper_leverage_tier_incomplete" in sizing["reason"]
    assert decision.position_size_pct == 0.0


@pytest.mark.asyncio
async def test_risk_increase_cannot_increase_position() -> None:
    baseline = _decision()
    wider_stop = deepcopy(baseline)
    worse_tail = deepcopy(baseline)
    wider_stop.stop_loss_pct = 0.05
    worse_tail.raw_response["opportunity_score"]["return_distribution_contract"][
        "tail_loss_penalty_pct"
    ] = 0.6
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(baseline, "paper", [])
    await policy.apply(wider_stop, "paper", [])
    await policy.apply(worse_tail, "paper", [])

    assert (
        wider_stop.raw_response["profit_risk_sizing"]["final_notional_usdt"]
        <= baseline.raw_response["profit_risk_sizing"]["final_notional_usdt"]
    )
    assert (
        worse_tail.raw_response["profit_risk_sizing"]["risk_budget_usdt"]
        <= baseline.raw_response["profit_risk_sizing"]["risk_budget_usdt"]
    )


@pytest.mark.asyncio
async def test_lower_return_lcb_cannot_increase_risk_budget() -> None:
    baseline = _decision()
    lower_lcb = deepcopy(baseline)
    lower_lcb.raw_response["opportunity_score"]["return_distribution_contract"][
        "objective_expected_return_pct"
    ] = 0.3
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(baseline, "paper", [])
    await policy.apply(lower_lcb, "paper", [])

    assert (
        lower_lcb.raw_response["profit_risk_sizing"]["risk_budget_usdt"]
        <= baseline.raw_response["profit_risk_sizing"]["risk_budget_usdt"]
    )


@pytest.mark.asyncio
async def test_drawdown_pressure_is_diagnostic_and_does_not_globally_shrink_paper_risk() -> None:
    baseline = _decision()
    pressured = _decision()
    pressured.raw_response["strategy_mode"]["drawdown_pressure"] = 1.0
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(baseline, "paper", [])
    await policy.apply(pressured, "paper", [])

    baseline_sizing = baseline.raw_response["profit_risk_sizing"]
    pressured_sizing = pressured.raw_response["profit_risk_sizing"]
    assert pressured_sizing["production_eligible"] is True
    assert pressured_sizing["risk_budget_usdt"] == pytest.approx(
        baseline_sizing["risk_budget_usdt"]
    )
    assert pressured_sizing["final_notional_usdt"] == pytest.approx(
        baseline_sizing["final_notional_usdt"]
    )
    assert pressured_sizing["drawdown_pressure"] == 1.0
    assert pressured_sizing["drawdown_capacity_policy"] == "portfolio_diagnostic_only"


@pytest.mark.asyncio
async def test_lower_available_margin_cannot_increase_final_notional() -> None:
    baseline = _decision()
    constrained = deepcopy(baseline)
    constrained.raw_response["exchange_risk_facts"]["available_margin_usdt"] = 100.0
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(baseline, "paper", [])
    await policy.apply(constrained, "paper", [])

    baseline_sizing = baseline.raw_response["profit_risk_sizing"]
    constrained_sizing = constrained.raw_response["profit_risk_sizing"]
    assert constrained_sizing["production_eligible"] is True
    assert constrained_sizing["final_notional_usdt"] <= baseline_sizing["final_notional_usdt"]
    assert constrained_sizing["risk_budget_usdt"] == pytest.approx(
        baseline_sizing["risk_budget_usdt"]
    )


@pytest.mark.asyncio
async def test_existing_portfolio_stress_does_not_reduce_normal_paper_risk_budget() -> None:
    baseline = _decision()
    pressured = _decision()
    pressured.raw_response["strategy_mode"]["portfolio_correlation"] = {
        "BTC/USDT|long": {"weighted_adverse_correlation": 0.8}
    }
    pressured.raw_response["exchange_risk_facts"]["contract_specs"] = {
        "BTC-USDT-SWAP": {
            "ctVal": "1",
            "ctMult": "1",
            "minSz": "0.01",
            "lotSz": "0.01",
        },
        "ETH-USDT-SWAP": {
            "ctVal": "1",
            "ctMult": "1",
            "minSz": "0.01",
            "lotSz": "0.01",
        },
    }
    open_positions = [
        {
            "symbol": "ETH/USDT",
            "side": "long",
            "contracts": 1.0,
            "current_price": 100.0,
            "stop_loss": 95.0,
            "leverage": 5.0,
            "margin": 20.0,
            "notional": 100.0,
            "is_open": True,
            "info": {
                "instId": "ETH-USDT-SWAP",
                "ctVal": "1",
                "ctMult": "1",
                "mgnMode": "cross",
            },
        }
    ]
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(baseline, "paper", [])
    await policy.apply(pressured, "paper", open_positions)

    baseline_budget = baseline.raw_response["profit_risk_sizing"]["risk_budget_usdt"]
    pressured_sizing = pressured.raw_response["profit_risk_sizing"]
    assert pressured_sizing["production_eligible"] is True
    assert pressured_sizing["risk_budget_usdt"] == pytest.approx(baseline_budget)
    assert pressured_sizing["portfolio_risk_limit_applied"] is False
    assert "portfolio_risk_budget_usdt" not in pressured_sizing
    assert "remaining_portfolio_risk_budget_usdt" not in pressured_sizing
    assert pressured_sizing["current_portfolio_stressed_loss_usdt"] == pytest.approx(5.0)
    assessment = RiskEngine().assess(pressured, open_positions, 1000.0)
    assert assessment.approved is True


@pytest.mark.asyncio
async def test_normal_paper_same_side_concentration_is_diagnostic_only() -> None:
    decision = _decision()
    open_positions = [
        {
            "symbol": "ETH/USDT",
            "side": "long",
            "contracts": 1.0,
            "current_price": 100.0,
            "stop_loss": 80.0,
            "leverage": 5.0,
            "notional": 100.0,
            "is_open": True,
            "info": {"instId": "ETH-USDT-SWAP", "ctVal": "1", "ctMult": "1"},
        }
    ]
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", open_positions)

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is True
    assert sizing["direction_concentration_alert"] is True
    assert sizing["direction_concentration_alert_threshold"] == pytest.approx(0.80)
    assert "same_side_concentration" not in sizing["reason"]
    assert decision.position_size_pct > 0.0
    assert RiskEngine().assess(decision, open_positions, 1000.0).approved is True


@pytest.mark.asyncio
async def test_normal_paper_allows_opposite_side_when_concentration_is_high() -> None:
    decision = _decision()
    decision.action = Action.SHORT
    decision.raw_response["normal_paper_trade"] = build_normal_paper_trade_contract(
        symbol=decision.symbol,
        side="short",
        selection_reason="strategy_edge_selected",
        direction_support={
            "eligible": True,
            "selected_side": "short",
            "prediction_horizon_minutes": 30.0,
            "expected_net_return_pct": 0.82,
            "objective_net_return_pct": 0.52,
            "loss_probability": 0.25,
            "quant_evidence_families": ["local_ml"],
            "quant_quality_permissions": paper_quality_permissions(),
            "strong_expert_opposition": False,
        },
    )
    open_positions = [
        {
            "symbol": "ETH/USDT",
            "side": "long",
            "contracts": 1.0,
            "current_price": 100.0,
            "stop_loss": 80.0,
            "leverage": 5.0,
            "notional": 100.0,
            "is_open": True,
            "info": {"instId": "ETH-USDT-SWAP", "ctVal": "1", "ctMult": "1"},
        }
    ]
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)

    await policy.apply(decision, "paper", open_positions)

    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["production_eligible"] is True
    assert sizing["direction_concentration_alert"] is False


@pytest.mark.asyncio
async def test_execution_reconciliation_rebuilds_every_notional_dependent_field() -> None:
    decision = _decision()
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)
    await policy.apply(decision, "paper", [])
    before = decision.raw_response["profit_risk_sizing"]
    reduced_notional = before["final_notional_usdt"] / 2.0
    leverage = decision.suggested_leverage

    result = reconcile_profit_risk_sizing(
        decision,
        final_notional_usdt=reduced_notional,
        final_leverage=leverage,
        source="test_exchange_precision",
        execution_facts={"contracts": 2.0, "price": reduced_notional / 2.0},
    )

    assert result["eligible"] is True
    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["target_notional_usdt"] == before["target_notional_usdt"]
    assert sizing["final_notional_usdt"] == pytest.approx(reduced_notional)
    assert sizing["planned_stressed_loss_usdt"] == pytest.approx(
        reduced_notional * sizing["stressed_loss_fraction"]
    )
    assert sizing["expected_profit_usdt"] == pytest.approx(
        reduced_notional * sizing["expected_net_return_pct"] / 100.0
    )
    assert decision.position_size_pct == pytest.approx(
        reduced_notional / (sizing["available_margin_usdt"] * leverage)
    )
    assert sizing["execution_reconciliations"][-1]["source"] == "test_exchange_precision"
    assert sizing["policy_provenance"]["contract_fingerprint"]


@pytest.mark.asyncio
async def test_pre_submit_protection_pressure_rewrites_single_sizing_contract() -> None:
    decision = _decision()
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)
    await policy.apply(decision, "paper", [])
    sizing = decision.raw_response["profit_risk_sizing"]
    # Simulate the stale target observed in production: the stop formatter
    # later proves that only a smaller notional fits the same risk budget.
    sizing.update(
        {
            "target_notional_usdt": 400.0,
            "fill_notional_ceiling_usdt": 400.0,
            "risk_limited_target_notional_usdt": 400.0,
        }
    )
    decision.raw_response["profit_risk_sizing"] = sizing
    actual_notional = min(float(sizing["final_notional_usdt"]), 40.0)

    result = reconcile_profit_risk_sizing(
        decision,
        final_notional_usdt=actual_notional,
        final_leverage=decision.suggested_leverage,
        source="okx_pre_submit_order_shape",
        execution_facts={
            "okx_order_rules": {"min_notional_usdt": 1.0},
            "protection_risk": {
                "stressed_loss_fraction": 0.10,
                "maximum_notional_usdt": 49.875,
            },
        },
    )

    assert result["eligible"] is True
    sizing = decision.raw_response["profit_risk_sizing"]
    expected_risk_limited = sizing["risk_budget_usdt"] / 0.10
    assert sizing["risk_limited_target_notional_usdt"] == pytest.approx(expected_risk_limited)
    assert sizing["fill_notional_ceiling_usdt"] == pytest.approx(expected_risk_limited)
    assert sizing["target_notional_usdt"] == pytest.approx(
        expected_risk_limited / (1.0 + sizing["estimated_fill_drift_reserve_fraction"])
    )
    assert sizing["target_notional_usdt"] < 400.0
    assert sizing["final_notional_usdt"] == pytest.approx(actual_notional)
    assert sizing["planned_stressed_loss_usdt"] == pytest.approx(actual_notional * 0.10)


@pytest.mark.asyncio
async def test_execution_reconciliation_rejects_rounding_below_exchange_minimum() -> None:
    decision = _decision()
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)
    await policy.apply(decision, "paper", [])
    sizing = decision.raw_response["profit_risk_sizing"]
    final_notional = sizing["final_notional_usdt"]
    sizing["minimum_order_notional_usdt"] = final_notional + 0.001
    decision.raw_response["profit_risk_sizing"] = sizing

    result = reconcile_profit_risk_sizing(
        decision,
        final_notional_usdt=final_notional,
        final_leverage=decision.suggested_leverage,
        source="test_exchange_amount_rounding",
    )

    assert result["eligible"] is False
    assert "execution_notional_below_exchange_minimum" in result["reasons"]
    assert decision.position_size_pct == 0.0


@pytest.mark.asyncio
async def test_execution_minimum_refresh_uplifts_stale_queued_size_within_budget() -> None:
    decision = _decision()
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)
    await policy.apply(decision, "paper", [])
    sizing = decision.raw_response["profit_risk_sizing"]
    sizing["final_notional_usdt"] = 0.9324
    sizing["target_notional_usdt"] = 0.9324
    sizing["minimum_order_notional_usdt"] = 0.9324
    sizing["fill_notional_ceiling_usdt"] = 10.0
    sizing["risk_budget_usdt"] = 10.0
    sizing["stressed_loss_fraction"] = 0.01
    decision.raw_response["profit_risk_sizing"] = sizing

    result = uplift_profit_risk_sizing_to_exchange_minimum(
        decision,
        minimum_notional_usdt=0.9345,
        available_margin_usdt=100.0,
        leverage=2.0,
        source="test_current_okx_minimum",
        execution_facts={"symbol": "DOGE/USDT"},
    )

    assert result["eligible"] is True
    assert result["changed"] is True
    assert result["sizing"]["final_notional_usdt"] == pytest.approx(0.9345)
    assert result["sizing"]["execution_minimum_uplifts"][-1]["facts"] == {"symbol": "DOGE/USDT"}
    assert decision.suggested_leverage == pytest.approx(2.0)


@pytest.mark.asyncio
async def test_execution_minimum_refresh_rejects_when_budget_cannot_cover_minimum() -> None:
    decision = _decision()
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)
    await policy.apply(decision, "paper", [])
    sizing = decision.raw_response["profit_risk_sizing"]
    sizing["final_notional_usdt"] = 0.9324
    sizing["target_notional_usdt"] = 0.9324
    sizing["minimum_order_notional_usdt"] = 0.9324
    sizing["fill_notional_ceiling_usdt"] = 0.933
    sizing["risk_budget_usdt"] = 0.001
    sizing["stressed_loss_fraction"] = 0.02
    decision.raw_response["profit_risk_sizing"] = sizing

    result = uplift_profit_risk_sizing_to_exchange_minimum(
        decision,
        minimum_notional_usdt=0.9345,
        available_margin_usdt=100.0,
        leverage=2.0,
        source="test_current_okx_minimum",
    )

    assert result["eligible"] is False
    assert result["changed"] is False
    assert "exchange_minimum_exceeds_authorized_fill_ceiling" in result["reasons"]
    assert decision.raw_response["profit_risk_sizing"]["final_notional_usdt"] == pytest.approx(
        0.9324
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("valid_submission", [True, False])
async def test_confirmed_partial_fill_requires_valid_submission(valid_submission: bool) -> None:
    decision = _decision()
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)
    await policy.apply(decision, "paper", [])
    sizing = decision.raw_response["profit_risk_sizing"]
    sizing["minimum_order_notional_usdt"] = 1.0
    decision.raw_response["profit_risk_sizing"] = sizing
    if valid_submission:
        submitted = reconcile_profit_risk_sizing(
            decision,
            final_notional_usdt=10.0,
            final_leverage=decision.suggested_leverage,
            source="okx_pre_submit_order_shape",
            execution_facts={
                "okx_symbol": "MINA/USDT:USDT",
                "order_contracts": 10.0,
                "contract_size": 1.0,
            },
        )
        assert submitted["eligible"] is True

    result = reconcile_profit_risk_sizing(
        decision,
        final_notional_usdt=0.15,
        final_leverage=decision.suggested_leverage,
        source="okx_confirmed_entry_fill",
        execution_facts={
            "okx_symbol": "MINA/USDT:USDT",
            "order_id": "partial-1",
            "filled_contracts": 1.0,
            "contract_size": 1.0,
            "execution_price": 0.15,
        },
    )

    assert result["eligible"] is valid_submission
    assert (
        "execution_notional_below_exchange_minimum" in result["reasons"]
    ) is not valid_submission


@pytest.mark.asyncio
async def test_pre_submit_latest_okx_minimum_replaces_stale_analysis_minimum() -> None:
    decision = _decision()
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)
    await policy.apply(decision, "paper", [])
    sizing = decision.raw_response["profit_risk_sizing"]
    sizing["minimum_order_notional_usdt"] = 0.353
    decision.raw_response["profit_risk_sizing"] = sizing

    result = reconcile_profit_risk_sizing(
        decision,
        final_notional_usdt=0.3523,
        final_leverage=decision.suggested_leverage,
        source="okx_pre_submit_order_shape",
        execution_facts={
            "okx_order_rules": {"min_notional_usdt": 0.3523},
        },
    )

    assert result["eligible"] is True
    assert result["sizing"]["minimum_order_notional_usdt"] == pytest.approx(0.3523)
    assert result["sizing"]["execution_reconciliations"][-1][
        "minimum_order_notional_usdt"
    ] == pytest.approx(0.3523)


@pytest.mark.asyncio
async def test_pre_submit_reconciliation_freezes_nested_okx_order_rules() -> None:
    decision = _decision()
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)
    await policy.apply(decision, "paper", [])
    rules = {"min_notional_usdt": 1.0}

    result = reconcile_profit_risk_sizing(
        decision,
        final_notional_usdt=10.0,
        final_leverage=decision.suggested_leverage,
        source="okx_pre_submit_order_shape",
        execution_facts={
            "okx_symbol": "MINA/USDT:USDT",
            "order_contracts": 10.0,
            "contract_size": 1.0,
            "okx_order_rules": rules,
        },
    )
    reconciliation = result["sizing"]["execution_reconciliations"][-1]
    rules["final_balance_recheck"] = {"available_margin_usdt": 0.0}

    assert reconciliation["facts"]["okx_order_rules"] == {"min_notional_usdt": 1.0}
    assert reconciliation["facts_fingerprint"] == _fingerprint(reconciliation["facts"])
    assert reconciliation["eligible"] is True


@pytest.mark.asyncio
async def test_execution_leverage_change_updates_margin_without_changing_notional() -> None:
    decision = _decision()
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)
    await policy.apply(decision, "paper", [])
    before = decision.raw_response["profit_risk_sizing"]
    original_notional = before["final_notional_usdt"]
    lower_leverage = max(1.0, decision.suggested_leverage - 1.0)

    result = reconcile_profit_risk_sizing(
        decision,
        final_notional_usdt=original_notional,
        final_leverage=lower_leverage,
        source="test_okx_actual_leverage_change",
    )

    assert result["eligible"] is True
    sizing = decision.raw_response["profit_risk_sizing"]
    assert sizing["final_notional_usdt"] == pytest.approx(original_notional)
    assert sizing["final_margin_usdt"] == pytest.approx(original_notional / lower_leverage)
    assert sizing["planned_stressed_loss_usdt"] == pytest.approx(
        original_notional * sizing["stressed_loss_fraction"]
    )


@pytest.mark.asyncio
async def test_execution_reconciliation_rejects_notional_enlargement() -> None:
    decision = _decision()
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)
    await policy.apply(decision, "paper", [])
    sizing = decision.raw_response["profit_risk_sizing"]

    result = reconcile_profit_risk_sizing(
        decision,
        final_notional_usdt=sizing["target_notional_usdt"] * 2.0,
        final_leverage=decision.suggested_leverage,
        source="test_forbidden_enlargement",
    )

    assert result["eligible"] is False
    assert "execution_notional_exceeds_authoritative_target" in result["reasons"]
    assert decision.position_size_pct == 0.0


@pytest.mark.asyncio
async def test_confirmed_fill_can_use_reserved_ceiling_but_other_enlargement_cannot() -> None:
    decision = _decision()
    policy = EntryProfitRiskSizingPolicy(allocated_order_balance=_balance)
    await policy.apply(decision, "paper", [])
    sizing = decision.raw_response["profit_risk_sizing"]
    risk_ceiling = sizing["risk_budget_usdt"] / sizing["stressed_loss_fraction"]
    model_ceiling = sizing["model_requested_notional_cap_usdt"]
    reserved_target = min(risk_ceiling, model_ceiling) / 1.002
    sizing["target_notional_usdt"] = reserved_target
    sizing["fill_notional_ceiling_usdt"] = risk_ceiling
    sizing["final_notional_usdt"] = reserved_target
    decision.raw_response["profit_risk_sizing"] = sizing
    confirmed_notional = reserved_target * 1.001

    confirmed = reconcile_profit_risk_sizing(
        decision,
        final_notional_usdt=confirmed_notional,
        final_leverage=decision.suggested_leverage,
        source="okx_confirmed_entry_fill",
    )

    assert confirmed["eligible"] is True

    sizing = decision.raw_response["profit_risk_sizing"]
    sizing["final_notional_usdt"] = reserved_target
    sizing["production_eligible"] = True
    decision.raw_response["profit_risk_sizing"] = sizing
    non_fill = reconcile_profit_risk_sizing(
        decision,
        final_notional_usdt=confirmed_notional,
        final_leverage=decision.suggested_leverage,
        source="test_non_fill_enlargement",
    )

    assert non_fill["eligible"] is False
    assert "execution_notional_exceeds_authoritative_target" in non_fill["reasons"]


def test_portfolio_correlation_is_side_aware() -> None:
    features = {
        "BTC/USDT": {"close_sequence": [100.0, 101.0, 102.0, 103.0]},
        "ETH/USDT": {"close_sequence": [50.0, 50.5, 51.0, 51.5]},
    }
    positions = [
        {
            "symbol": "ETH/USDT",
            "side": "long",
            "notional": 100.0,
            "is_open": True,
        }
    ]

    context = build_portfolio_correlation_context(features, positions)

    assert context["BTC/USDT|long"]["weighted_adverse_correlation"] > 0.0
    assert context["BTC/USDT|short"]["weighted_adverse_correlation"] == 0.0
