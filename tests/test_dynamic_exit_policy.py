from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from ai_brain.base_model import Action, DecisionOutput
from services.current_position_management import build_current_position_management_contract
from services.dynamic_exit_policy import (
    MIN_RESIDUAL_POSITION_NOTIONAL_USDT,
    MIN_TARGET_CLOSE_FRACTION_STEP,
    STANDARD_EXIT_REASSESSMENT_SECONDS,
    apply_dynamic_exit,
    evaluate_dynamic_exit_execution_contract,
)
from services.exit_execution_singleflight import EXIT_INTENT_KEY, PROFIT_LOCK_LEDGER_KEY
from services.normal_paper_trade import (
    build_normal_paper_trade_contract,
    normal_paper_entry_contract_reasons,
    reconcile_normal_paper_trade_contract,
    select_normal_paper_trade_side,
)
from services.paper_bootstrap_canary import PAPER_BOOTSTRAP_POSITION_LIFECYCLE_VERSION
from services.paper_training import PAPER_TRAINING_POSITION_LIFECYCLE_VERSION
from tests.normal_paper_test_fixtures import paper_quality_permissions


def _decision(raw: dict | None = None) -> DecisionOutput:
    return DecisionOutput(
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action=Action.CLOSE_LONG,
        confidence=0.8,
        reasoning="exit test",
        position_size_pct=0.7,
        suggested_leverage=1.0,
        stop_loss_pct=0.0,
        take_profit_pct=0.0,
        raw_response=raw or {},
    )


def _position(**overrides: object) -> dict:
    explicit_contract = "current_management_contract" in overrides
    position = {
        "symbol": "BTC/USDT",
        "side": "long",
        "quantity": 10.0,
        "entry_price": 100.0,
        "current_price": 101.0,
        "notional_usdt": 1010.0,
        "unrealized_pnl": 10.0,
        "peak_unrealized_pnl": 20.0,
        "stop_loss_pct": 0.02,
        "stop_loss": 98.0,
        "take_profit": 110.0,
        "entry_fee_usdt": 0.5,
        "created_at": datetime.now(UTC) - timedelta(minutes=20),
    }
    position.update(overrides)
    if not explicit_contract:
        quantity = float(position["quantity"])
        entry_price = float(position["entry_price"])
        current_price = float(position["current_price"])
        stop_loss = float(position.get("stop_loss") or entry_price * 0.98)
        take_profit = float(position.get("take_profit") or entry_price * 1.1)
        entry_fee = float(position.get("entry_fee_usdt") or 0.0)
        position["current_management_contract"] = build_current_position_management_contract(
            {
                "symbol": position["symbol"],
                "side": position["side"],
                "quantity": quantity,
                "contracts": quantity,
                "entry_price": entry_price,
                "current_price": current_price,
                "entry_fee_usdt": entry_fee,
                "full_entry_fee_usdt": entry_fee,
                "full_entry_notional_usdt": entry_price * quantity,
                "entry_fee_evidence_complete": True,
                "entry_fee_source": "okx_fills_history",
                "stop_loss_price": stop_loss,
                "take_profit_price": take_profit,
                "protection_evidence_complete": True,
                "protection_orders": [
                    {
                        "algo_id": "oco-1",
                        "state": "live",
                        "contracts": quantity,
                        "reduce_only": True,
                        "stop_loss_price": stop_loss,
                        "take_profit_price": take_profit,
                    }
                ],
                "position_stressed_loss_usdt": abs(entry_price - stop_loss) * quantity,
                "portfolio_stressed_loss_usdt": abs(entry_price - stop_loss) * quantity,
                "portfolio_gross_notional_usdt": current_price * quantity,
                "account_equity_usdt": 10_000.0,
                "open_position_count": 1,
                "entry_order_ids": ["entry-1"],
                "entry_decision_ids": [],
                "original_entry_contract_complete": False,
                "original_entry_contract_gaps": ["historical_contract_missing"],
            }
        )
    return position


def test_dynamic_exit_execution_contract_blocks_ordinary_exit_during_observation() -> None:
    contract = evaluate_dynamic_exit_execution_contract(
        SimpleNamespace(
            eligible=True,
            close_fraction=0.25,
            hard_risk=False,
            execution_cost_complete=True,
            current_management_contract_complete=True,
            position_age_evidence_complete=True,
            position_age_minutes=2.0,
            early_exit_observation_active=True,
            economic_exit_evidence_complete=True,
        )
    )

    assert contract["allowed"] is False
    assert "minimum_position_observation_not_elapsed" in contract["block_reasons"]
    assert "early_exit_observation_active" in contract["block_reasons"]


def test_dynamic_exit_execution_contract_allows_explicit_planned_stop() -> None:
    contract = evaluate_dynamic_exit_execution_contract(
        SimpleNamespace(
            eligible=True,
            close_fraction=1.0,
            hard_risk=True,
            planned_stop_crossed=True,
            funding_loss_budget_crossed=False,
            projected_funding_budget_crossed=False,
        )
    )

    assert contract["allowed"] is True
    assert contract["explicit_hard_evidence"]["planned_stop_crossed"] is True


def test_execution_last_crossed_stop_cannot_be_hidden_by_profitable_mark() -> None:
    position = _position(current_price=101.0, unrealized_pnl=10.0, protection_trigger_price=97.0)
    result = apply_dynamic_exit(_decision(), [position])
    assert result.planned_stop_crossed is True
    assert result.hard_risk is True
    assert result.close_fraction == 1.0


def test_current_taker_exit_fee_prevents_false_profit_after_discounted_entry() -> None:
    position = _position(
        current_price=100.05,
        notional_usdt=1000.5,
        unrealized_pnl=0.5,
        peak_unrealized_pnl=0.5,
        entry_fee_usdt=0.2,
        exit_fee_rate=0.0005,
    )

    result = apply_dynamic_exit(_decision(), [position])

    assert result.fee_after_unrealized_pnl_usdt == pytest.approx(-0.20025)
    assert result.profit_lock_pressure == 0.0
    assert result.eligible is False
    assert "fee_after_profit_not_positive" in result.reason


def test_missing_account_exit_fee_cannot_block_a_crossed_planned_stop() -> None:
    position = _position(
        current_price=97.0,
        notional_usdt=970.0,
        unrealized_pnl=-30.0,
        peak_unrealized_pnl=0.0,
    )
    position["current_management_contract"]["management_eligible"] = False
    position["current_management_contract"]["blockers"] = ["current_account_exit_fee_missing"]

    result = apply_dynamic_exit(_decision(), [position])

    assert result.hard_risk is True
    assert result.eligible is True
    assert result.close_fraction == 1.0


def test_dynamic_exit_execution_contract_rejects_unexplained_hard_risk() -> None:
    contract = evaluate_dynamic_exit_execution_contract(
        SimpleNamespace(
            eligible=True,
            close_fraction=1.0,
            hard_risk=True,
            planned_stop_crossed=False,
            funding_loss_budget_crossed=False,
            projected_funding_budget_crossed=False,
        )
    )

    assert contract["allowed"] is False
    assert contract["block_reasons"] == ["hard_risk_evidence_missing"]


def test_profit_retrace_generates_continuous_fraction_and_overrides_legacy_size() -> None:
    decision = _decision()

    result = apply_dynamic_exit(decision, [_position()])

    assert result.eligible is True
    assert result.profit_retrace_ratio == pytest.approx(0.5)
    assert result.close_fraction == pytest.approx(0.5)
    assert decision.position_size_pct == pytest.approx(0.5)
    assert decision.raw_response["close_fraction"] == pytest.approx(0.5)
    assert result.policy_provenance["source"] == (
        "current_position_takeover_lifecycle_pnl_funding_peak_planned_stop_market_portfolio_and_replacement_facts"
    )
    assert result.policy_provenance["fallback_reason"] == ""
    assert result.execution_cost_complete is True
    assert result.current_management_contract_complete is True


def test_profit_lock_scales_from_one_r_to_take_profit_distance() -> None:
    # The default fixture declares a 100 USDT take-profit distance against a
    # 20 USDT planned risk (5R).  Locking must stay at zero through 1R and
    # then rise gradually instead of harvesting the whole gain at 1R.
    def assessment_at(net_pnl_ratio: float):
        position = _position(
            current_price=100.0 + 2.0 * net_pnl_ratio,
            notional_usdt=1000.0 * (1 + 0.02 * net_pnl_ratio),
            unrealized_pnl=20.0 * net_pnl_ratio,
            peak_unrealized_pnl=20.0 * net_pnl_ratio,
        )
        return apply_dynamic_exit(_decision(), [position])

    below_trigger = assessment_at(0.5)
    assert below_trigger.lifecycle_net_pnl_usdt > 0.0
    assert below_trigger.profit_lock_pressure == 0.0
    assert below_trigger.eligible is False

    at_one_r = assessment_at(1.0)
    assert at_one_r.profit_lock_pressure == 0.0

    partial = assessment_at(2.0)
    assert 0.0 < partial.profit_lock_pressure < 0.5
    assert partial.eligible is True
    assert partial.close_fraction == pytest.approx(partial.profit_lock_pressure)

    large = assessment_at(4.5)
    assert 0.8 < large.profit_lock_pressure < 1.0
    assert large.close_fraction == pytest.approx(large.profit_lock_pressure)

    # Once the fee-after profit reaches the take-profit distance the lock is
    # complete.  (The fixture's management contract turns incomplete once the
    # price passes the take-profit price, so only pressure is asserted here.)
    full = assessment_at(5.5)
    assert full.profit_lock_pressure == 1.0


def test_recent_confirmed_partial_exit_waits_for_a_new_observation_window() -> None:
    position = _position()
    contract = dict(position["current_management_contract"])
    contract[EXIT_INTENT_KEY] = {
        "state": "exchange_progress_confirmed",
        "updated_at": (datetime.now(UTC) - timedelta(minutes=2)).isoformat(),
        "target_close_fraction": 0.45,
    }
    position["current_management_contract"] = contract

    result = apply_dynamic_exit(_decision(), [position])

    assert result.eligible is False
    assert result.reason == "dynamic_exit_observation_interval_active"
    assert result.exit_reassessment_ready is False
    assert result.seconds_since_last_confirmed_exit < STANDARD_EXIT_REASSESSMENT_SECONDS
    assert result.target_close_fraction_step < MIN_TARGET_CLOSE_FRACTION_STEP


def test_materially_higher_exit_target_can_reduce_again_before_interval_elapsed() -> None:
    position = _position()
    contract = dict(position["current_management_contract"])
    contract[EXIT_INTENT_KEY] = {
        "state": "exchange_progress_confirmed",
        "updated_at": (datetime.now(UTC) - timedelta(minutes=2)).isoformat(),
        "target_close_fraction": 0.30,
    }
    position["current_management_contract"] = contract

    result = apply_dynamic_exit(_decision(), [position])

    assert result.eligible is True
    assert result.exit_reassessment_ready is True
    assert result.target_close_fraction_step >= MIN_TARGET_CLOSE_FRACTION_STEP


def test_hard_risk_exit_bypasses_recent_partial_exit_observation_window() -> None:
    position = _position(
        current_price=97.0,
        notional_usdt=970.0,
        unrealized_pnl=-30.0,
        peak_unrealized_pnl=0.0,
    )
    contract = dict(position["current_management_contract"])
    contract[EXIT_INTENT_KEY] = {
        "state": "exchange_progress_confirmed",
        "updated_at": (datetime.now(UTC) - timedelta(seconds=30)).isoformat(),
        "target_close_fraction": 0.9,
    }
    position["current_management_contract"] = contract

    result = apply_dynamic_exit(_decision(), [position])

    assert result.hard_risk is True
    assert result.eligible is True
    assert result.close_fraction == 1.0
    assert result.exit_reassessment_ready is True


def test_complete_paper_replacement_adds_exit_pressure_without_creating_order() -> None:
    decision = _decision(
        {
            "execution_mode": "paper",
            "stronger_opportunity": {
                "available": True,
                "production_eligible": True,
                "execution_scope": "paper_only",
                "production_permission": False,
                "creates_order": False,
                "can_increase_leverage": False,
                "symbol": "ETH/USDT",
                "side": "short",
                "expected_net_return_pct": 0.6,
                "return_lcb_pct": 0.4,
                "expected_loss_pct": 0.2,
                "execution_cost": {"production_eligible": True},
            },
        }
    )
    position = _position(
        current_price=100.0,
        notional_usdt=1000.0,
        unrealized_pnl=0.0,
        peak_unrealized_pnl=0.0,
    )

    baseline = apply_dynamic_exit(_decision({"execution_mode": "paper"}), [position])
    result = apply_dynamic_exit(decision, [position])

    assert result.eligible is True
    assert result.replacement_opportunity_eligible is True
    assert result.replacement_symbol == "ETH/USDT"
    assert result.replacement_pressure > 0.0
    assert result.close_fraction > baseline.close_fraction
    assert decision.raw_response["dynamic_exit_policy"]["replacement_pressure"] > 0.0


@pytest.mark.parametrize(
    "raw_overrides",
    [
        {"execution_mode": "live"},
        {"stronger_opportunity": {"creates_order": True}},
        {"stronger_opportunity": {"execution_cost": {}}},
        {"stronger_opportunity": {"expected_loss_pct": None}},
    ],
)
def test_ineligible_replacement_evidence_cannot_create_exit_pressure(
    raw_overrides: dict,
) -> None:
    replacement = {
        "available": True,
        "production_eligible": True,
        "execution_scope": "paper_only",
        "production_permission": False,
        "creates_order": False,
        "can_increase_leverage": False,
        "symbol": "ETH/USDT",
        "side": "long",
        "expected_net_return_pct": 0.6,
        "return_lcb_pct": 0.4,
        "expected_loss_pct": 0.2,
        "execution_cost": {"production_eligible": True},
    }
    replacement.update(raw_overrides.get("stronger_opportunity", {}))
    raw = {
        "execution_mode": raw_overrides.get("execution_mode", "paper"),
        "stronger_opportunity": replacement,
    }
    position = _position(
        current_price=100.0,
        notional_usdt=1000.0,
        unrealized_pnl=0.0,
        peak_unrealized_pnl=0.0,
    )

    baseline = apply_dynamic_exit(
        _decision({"execution_mode": raw["execution_mode"]}),
        [position],
    )
    result = apply_dynamic_exit(_decision(raw), [position])

    assert result.replacement_opportunity_eligible is False
    assert result.replacement_pressure == 0.0
    assert result.close_fraction == baseline.close_fraction


def test_explicit_model_close_recommendation_enters_risk_comparison() -> None:
    decision = _decision()
    decision.suggested_close_fraction = 0.25
    position = _position(peak_unrealized_pnl=10.0)

    result = apply_dynamic_exit(decision, [position])

    assert result.eligible is True
    assert result.model_requested_close_fraction == pytest.approx(0.25)
    assert result.model_exit_confidence == pytest.approx(0.8)
    assert result.model_exit_pressure == pytest.approx(0.2)
    # A 0.5R fee-after gain is below the 1R profit-lock trigger, so the exit
    # comes from the model's explicit close request rather than the lock.
    assert result.profit_lock_pressure == 0.0
    assert result.close_fraction == pytest.approx(0.2)
    assert result.close_fraction < 1.0


def test_repeated_dynamic_exit_evaluation_reuses_original_model_request() -> None:
    decision = _decision(
        {
            "model_exit_recommendation": {
                "requested_close_fraction": 1.0,
                "confidence": 0.72,
            }
        }
    )
    position = _position(
        current_price=99.916,
        notional_usdt=999.16,
        unrealized_pnl=-0.84,
        peak_unrealized_pnl=0.0,
    )

    first = apply_dynamic_exit(decision, [position])
    second = apply_dynamic_exit(decision, [position])

    assert second.model_requested_close_fraction == pytest.approx(1.0)
    assert second.model_exit_confidence == pytest.approx(0.72)
    assert second.close_fraction == pytest.approx(first.close_fraction)
    assert second.target_close_fraction == pytest.approx(first.target_close_fraction)


def test_repeated_evaluation_recovers_model_request_from_close_evidence() -> None:
    decision = _decision(
        {
            "close_evidence": {
                "model_exit_recommendation": {
                    "requested_close_fraction": 1.0,
                    "confidence": 0.72,
                }
            }
        }
    )
    # This is the policy-authorized fraction written by the first pass.  It
    # must not replace the original model request on the execution pass.
    decision.suggested_close_fraction = 0.74591851
    position = _position(
        current_price=99.916,
        notional_usdt=999.16,
        unrealized_pnl=-0.84,
        peak_unrealized_pnl=0.0,
    )

    first = apply_dynamic_exit(decision, [position])
    second = apply_dynamic_exit(decision, [position])

    assert first.model_requested_close_fraction == pytest.approx(1.0)
    assert second.model_requested_close_fraction == pytest.approx(1.0)
    assert second.model_exit_confidence == pytest.approx(0.72)
    assert second.close_fraction == pytest.approx(first.close_fraction)


def test_profitable_exit_without_execution_cost_fails_closed() -> None:
    result = apply_dynamic_exit(
        _decision(),
        [_position(entry_fee_usdt=0.0, exit_fee_rate=0.0)],
    )

    assert result.eligible is False
    assert result.execution_cost_complete is False
    assert "exit_execution_cost_missing" in result.reason


def test_loss_alone_cannot_trigger_system_reduction_before_planned_stop() -> None:
    decision = _decision()
    position = _position(
        current_price=99.0,
        notional_usdt=990.0,
        unrealized_pnl=-10.0,
        peak_unrealized_pnl=0.0,
    )

    result = apply_dynamic_exit(decision, [position])

    assert result.eligible is False
    assert result.funding_loss_budget_crossed is False
    assert 0.0 < result.stop_risk_usage < 1.0
    assert result.loss_reduction_evidence_complete is False
    assert result.close_fraction == 0.0
    assert "loss_reduction_evidence_insufficient" in result.reason


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("concentration", [1e-8, 0.01, 0.5, 1.0])
def test_concentration_cannot_authorize_loss_reduction_from_its_own_pressure(
    side: str,
    concentration: float,
) -> None:
    decision = _decision()
    decision.action = Action.CLOSE_LONG if side == "long" else Action.CLOSE_SHORT
    sign = -1.0 if side == "long" else 1.0
    decision.feature_snapshot = {
        "returns_1": sign * 0.0002,
        "returns_5": sign * 0.0004,
        "returns_20": sign * 0.0008,
    }
    position = _position(
        side=side,
        current_price=100.0 + sign * 0.3,
        notional_usdt=(100.0 + sign * 0.3) * 10.0,
        unrealized_pnl=-3.0,
        peak_unrealized_pnl=0.0,
        stop_loss=98.0 if side == "long" else 102.0,
        take_profit=110.0 if side == "long" else 90.0,
    )
    position["current_management_contract"]["portfolio_concentration_pressure"] = concentration

    first = apply_dynamic_exit(decision, [position])
    second = apply_dynamic_exit(decision, [position])

    assert first.current_management_contract_complete is True
    assert first.stop_risk_usage < 0.5
    assert first.continuation_deterioration < 0.25
    if concentration >= 0.01:
        assert first.portfolio_exposure_pressure > 0.0
    assert first.model_exit_pressure == 0.0
    assert first.replacement_pressure == 0.0
    for result in (first, second):
        assert result.hard_risk is False
        assert result.loss_reduction_evidence_complete is False
        assert result.eligible is False
        assert result.close_fraction == 0.0
        assert "loss_reduction_evidence_insufficient" in result.reason
    assert decision.raw_response["dynamic_exit_execution_contract"]["allowed"] is False


@pytest.mark.parametrize("authority", ["market", "model", "hard_stop"])
def test_concentration_still_amplifies_independently_authorized_loss_exit(
    authority: str,
) -> None:
    decision = _decision()
    decision.feature_snapshot = {"returns_1": -0.001, "returns_5": -0.002}
    if authority == "model":
        decision.raw_response["model_exit_recommendation"] = {
            "requested_close_fraction": 0.4,
            "confidence": 0.8,
        }
    price = {"market": 98.9, "model": 99.7, "hard_stop": 97.0}[authority]
    position = _position(
        current_price=price,
        notional_usdt=price * 10,
        unrealized_pnl=(price - 100) * 10,
        peak_unrealized_pnl=0.0,
    )
    baseline = apply_dynamic_exit(decision, [position])
    position["current_management_contract"]["portfolio_concentration_pressure"] = 0.5
    concentrated = apply_dynamic_exit(decision, [position])

    assert baseline.eligible is True
    assert concentrated.eligible is True
    assert concentrated.loss_reduction_evidence_complete is True
    assert concentrated.close_fraction >= baseline.close_fraction
    assert decision.raw_response["dynamic_exit_execution_contract"]["allowed"] is True
    if authority == "hard_stop":
        assert concentrated.hard_risk is True
        assert concentrated.close_fraction == 1.0


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("historical_quality_ready", [True, False])
def test_paper_entry_hold_profit_and_stop_contracts_remain_compatible(
    side: str,
    historical_quality_ready: bool,
) -> None:
    permissions = paper_quality_permissions()
    permissions["local_ml"]["paper_execution_permission"] = historical_quality_ready
    support = {
        "eligible": True,
        "selected_side": side,
        "prediction_horizon_minutes": 240,
        "expected_net_return_pct": 0.4,
        "raw_expected_return_pct": 0.5,
        "objective_net_return_pct": 0.1,
        "loss_probability": 0.4,
        "quant_evidence_families": ["local_ml"],
        "quant_quality_permissions": permissions,
        "current_edge_validated": True,
        "strong_expert_opposition": False,
    }
    selection = select_normal_paper_trade_side({side: support})
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side=side,
        selection_reason=selection["selection_reason"],
        direction_support=selection["selected_support"],
    )
    assert selection["selected"] is True
    assert contract["paper_training_only"] is (not historical_quality_ready)
    assert contract["authorized"] is historical_quality_ready
    reasons = normal_paper_entry_contract_reasons(contract)
    if historical_quality_ready:
        assert reasons == []
    else:
        assert "normal_paper_trade_training_shadow_only" in reasons
        assert selection["diagnostic_status"] == "shadow_training"

    lost_edge = reconcile_normal_paper_trade_contract(
        contract,
        {"expected_net_return_pct": -0.1, "return_lcb_pct": -0.2},
    )
    assert lost_edge["authorized"] is False
    assert normal_paper_entry_contract_reasons(lost_edge)

    sign = -1.0 if side == "long" else 1.0
    for stage, move in (("noise", 0.3), ("profit", -1.0), ("stop", 3.0)):
        price = 100 + sign * move
        position = _position(
            side=side,
            current_price=price,
            notional_usdt=price * 10,
            unrealized_pnl=-move * 10,
            peak_unrealized_pnl=0.0,
            stop_loss=98.0 if side == "long" else 102.0,
            take_profit=110.0 if side == "long" else 90.0,
        )
        position["current_management_contract"]["portfolio_concentration_pressure"] = 0.1
        decision = _decision()
        decision.action = Action.CLOSE_LONG if side == "long" else Action.CLOSE_SHORT
        decision.feature_snapshot = {"returns_1": sign * 0.0002}
        assessment = apply_dynamic_exit(decision, [position])
        allowed = decision.raw_response["dynamic_exit_execution_contract"]["allowed"]
        if stage == "noise":
            assert assessment.eligible is False
            assert allowed is False
        elif stage == "profit":
            assert assessment.lifecycle_net_pnl_usdt > 0
            # Profit locking starts only after the fee-after profit covers the
            # planned risk; a sub-1R gain alone must not be harvested.
            assert assessment.profit_lock_pressure == 0.0
            assert allowed is False
        else:
            assert assessment.hard_risk is True
            assert assessment.close_fraction == 1.0
            assert allowed is True
    assert normal_paper_entry_contract_reasons(contract) == reasons


def test_fee_only_loss_does_not_consume_planned_stop_budget() -> None:
    position = _position(
        created_at=datetime.now(UTC) - timedelta(minutes=2),
        current_price=100.0,
        notional_usdt=1000.0,
        unrealized_pnl=0.0,
        peak_unrealized_pnl=0.0,
    )

    result = apply_dynamic_exit(_decision(), [position])

    assert result.fee_after_unrealized_pnl_usdt < 0.0
    assert result.stop_risk_usage == 0.0
    assert result.close_fraction == 0.0
    assert result.eligible is False
    assert "dynamic_exit_pressure_zero" in result.reason


def test_trusted_funding_profit_adds_lifecycle_profit_lock_pressure() -> None:
    position = _position(
        current_price=100.0,
        notional_usdt=1000.0,
        unrealized_pnl=0.0,
        peak_unrealized_pnl=0.0,
    )
    position["current_management_contract"] = {
        **position["current_management_contract"],
        "funding_fee_usdt": 10.0,
        "settled_funding_fee": 10.0,
        "funding_bill_count": 2,
        "funding_fee_source": "okx_account_bills",
        "funding_evidence_complete": True,
        "funding_evidence_eligible": True,
        "funding_evidence_gaps": [],
    }

    result = apply_dynamic_exit(_decision(), [position])

    assert result.funding_fee_usdt == pytest.approx(10.0)
    assert result.funding_fee_included is True
    assert result.settled_funding_fee == pytest.approx(10.0)
    assert result.current_lifecycle_net_pnl > 0.0
    assert result.projected_hold_net_pnl == pytest.approx(
        result.current_lifecycle_net_pnl + result.expected_future_funding_cashflow
    )
    assert result.funding_evidence_eligible is True
    assert result.lifecycle_net_pnl_usdt == pytest.approx(9.0)
    # 9 USDT of trusted funding income is below the 20 USDT planned risk, so
    # it is tracked but does not yet trigger profit locking.
    assert result.profit_lock_pressure == 0.0
    assert result.eligible is False
    assert result.close_fraction == 0.0


def test_fee_after_price_profit_adds_profit_lock_without_funding_income() -> None:
    position = _position(
        current_price=100.5,
        notional_usdt=1005.0,
        unrealized_pnl=5.0,
        peak_unrealized_pnl=5.0,
    )

    result = apply_dynamic_exit(_decision(), [position])

    assert result.funding_fee_usdt == 0.0
    assert result.settled_funding_fee == 0.0
    assert result.current_lifecycle_net_pnl > 0.0
    assert result.profit_retrace_ratio == 0.0
    # A 4 USDT fee-after gain is below the 1R profit-lock trigger; it must be
    # left running instead of being harvested as a ~1:1 payoff.
    assert result.profit_lock_pressure == 0.0
    assert result.eligible is False
    assert result.close_fraction == 0.0


def test_untrusted_funding_is_audited_but_cannot_drive_exit() -> None:
    position = _position(
        current_price=100.0,
        notional_usdt=1000.0,
        unrealized_pnl=0.0,
        peak_unrealized_pnl=0.0,
    )
    position["current_management_contract"] = {
        **position["current_management_contract"],
        "funding_fee_usdt": 2030.93,
        "settled_funding_fee": 2030.93,
        "funding_bill_count": 4,
        "funding_fee_source": "okx_account_bills",
        "funding_evidence_complete": True,
        "funding_evidence_eligible": False,
        "funding_evidence_gaps": ["exchange_position_notional_mismatch"],
    }

    result = apply_dynamic_exit(_decision(), [position])

    assert result.funding_fee_usdt == pytest.approx(2030.93)
    assert result.funding_fee_included is False
    assert result.funding_evidence_eligible is False
    assert result.lifecycle_net_pnl_usdt == pytest.approx(-1.0)
    assert result.profit_lock_pressure == 0.0
    assert result.close_fraction == 0.0
    assert result.eligible is False
    assert "dynamic_exit_pressure_zero" in result.reason


def test_trusted_adverse_funding_loss_consumes_planned_risk_and_forces_exit() -> None:
    position = _position(
        current_price=100.0,
        notional_usdt=1000.0,
        unrealized_pnl=0.0,
        peak_unrealized_pnl=0.0,
    )
    position["current_management_contract"] = {
        **position["current_management_contract"],
        "funding_fee_usdt": -25.0,
        "settled_funding_fee": -25.0,
        "funding_bill_count": 1,
        "funding_fee_source": "okx_account_bills",
        "funding_evidence_complete": True,
        "funding_evidence_eligible": True,
        "funding_evidence_gaps": [],
    }

    result = apply_dynamic_exit(_decision(), [position])

    assert result.funding_loss_budget_crossed is True
    assert result.hard_risk is True
    assert result.stop_risk_usage == 1.0
    assert result.close_fraction == 1.0
    assert result.eligible is True


def test_next_adverse_funding_charge_cannot_exceed_remaining_risk_budget() -> None:
    decision = _decision()
    decision.feature_snapshot = {
        "funding_rate": 0.15,
        "funding_data_available": True,
        "funding_interval_minutes": 60.0,
        "funding_rate_observed_at": "2026-08-16T08:00:00+00:00",
    }
    position = _position(
        current_price=100.0,
        notional_usdt=1000.0,
        unrealized_pnl=0.0,
        peak_unrealized_pnl=0.0,
    )

    result = apply_dynamic_exit(decision, [position])

    assert result.funding_cost_projection_eligible is True
    assert result.projected_funding_cost_usdt == pytest.approx(150.0)
    assert result.projected_funding_budget_crossed is True
    assert result.hard_risk is True
    assert result.close_fraction == 1.0
    assert result.eligible is True


def test_early_non_hard_partial_exit_requires_price_move_to_cover_exit_cost() -> None:
    position = _position(
        created_at=datetime.now(UTC) - timedelta(minutes=2),
        current_price=99.99,
        notional_usdt=999.9,
        unrealized_pnl=-0.1,
        peak_unrealized_pnl=0.0,
    )

    result = apply_dynamic_exit(_decision(), [position])

    assert result.hard_risk is False
    assert result.planned_stop_crossed is False
    assert result.early_exit_observation_active is True
    assert result.estimated_exit_cost_usdt > abs(result.gross_unrealized_pnl_usdt)
    assert result.economic_exit_evidence_complete is False
    assert result.close_fraction == 0.0
    assert "minimum_position_observation_not_elapsed" in result.reason


def test_early_loss_magnitude_does_not_count_as_exit_cost_coverage() -> None:
    position = _position(
        created_at=datetime.now(UTC) - timedelta(minutes=2),
        current_price=99.9,
        notional_usdt=99.9,
        quantity=1.0,
        entry_fee_usdt=0.05,
        unrealized_pnl=-0.1,
        peak_unrealized_pnl=0.0,
    )

    result = apply_dynamic_exit(_decision(), [position])

    assert result.hard_risk is False
    assert result.early_exit_observation_active is True
    assert abs(result.gross_unrealized_pnl_usdt) > result.estimated_exit_cost_usdt
    assert result.economic_exit_evidence_complete is False
    assert result.close_fraction == 0.0
    assert "minimum_position_observation_not_elapsed" in result.reason


@pytest.mark.parametrize("requested_fraction", [0.00449424, 0.06770709])
def test_early_small_model_exit_cannot_bypass_economic_debounce(
    requested_fraction: float,
) -> None:
    decision = _decision()
    decision.suggested_close_fraction = requested_fraction
    position = _position(
        created_at=datetime.now(UTC) - timedelta(minutes=2),
        current_price=100.0,
        notional_usdt=1000.0,
        unrealized_pnl=0.0,
        peak_unrealized_pnl=0.0,
    )

    result = apply_dynamic_exit(decision, [position])

    assert result.hard_risk is False
    assert result.early_exit_observation_active is True
    assert result.model_requested_close_fraction == pytest.approx(requested_fraction)
    assert result.model_exit_pressure < 0.1
    assert result.economic_exit_evidence_complete is False
    assert result.close_fraction == 0.0
    assert "minimum_position_observation_not_elapsed" in result.reason


def test_early_significant_model_exit_cannot_bypass_lifecycle_guard() -> None:
    decision = _decision()
    decision.suggested_close_fraction = 0.25
    position = _position(
        created_at=datetime.now(UTC) - timedelta(minutes=2),
        current_price=100.0,
        notional_usdt=1000.0,
        unrealized_pnl=0.0,
        peak_unrealized_pnl=0.0,
    )

    result = apply_dynamic_exit(decision, [position])

    assert result.hard_risk is False
    assert result.early_exit_observation_active is True
    assert result.model_exit_pressure == pytest.approx(0.2)
    assert result.economic_exit_evidence_complete is False
    assert result.eligible is False
    assert result.close_fraction == 0.0
    assert "minimum_position_observation_not_elapsed" in result.reason


def test_missing_position_age_fails_closed_for_non_hard_exit() -> None:
    position = _position(current_price=99.0, unrealized_pnl=-10.0)
    position.pop("created_at")

    result = apply_dynamic_exit(_decision(), [position])

    assert result.hard_risk is False
    assert result.position_age_evidence_complete is False
    assert result.eligible is False
    assert result.close_fraction == 0.0
    assert "position_age_evidence_missing" in result.reason


def test_post_observation_subminimum_exit_fraction_fails_closed() -> None:
    position = _position(
        created_at=datetime.now(UTC) - timedelta(minutes=20),
        current_price=99.98,
        notional_usdt=999.8,
        unrealized_pnl=-0.2,
        peak_unrealized_pnl=0.0,
    )

    result = apply_dynamic_exit(_decision(), [position])

    assert result.hard_risk is False
    assert result.early_exit_observation_active is False
    assert 0.0 < result.stop_risk_usage < 0.05
    assert result.economic_exit_evidence_complete is True
    assert result.close_fraction == 0.0
    assert "dynamic_exit_fraction_below_execution_minimum" in result.reason


def test_early_observation_never_blocks_planned_stop_crossing() -> None:
    position = _position(
        created_at=datetime.now(UTC) - timedelta(minutes=2),
        current_price=97.9,
        notional_usdt=979.0,
        unrealized_pnl=-21.0,
        peak_unrealized_pnl=0.0,
    )

    result = apply_dynamic_exit(_decision(), [position])

    assert result.hard_risk is True
    assert result.planned_stop_crossed is True
    assert result.early_exit_observation_active is False
    assert result.economic_exit_evidence_complete is True
    assert result.close_fraction == 1.0


def test_adverse_return_alignment_is_scaled_by_consumed_stop_budget() -> None:
    decision = _decision()
    decision.feature_snapshot = {
        "returns_1": -0.0002,
        "returns_5": -0.0004,
        "returns_20": -0.0008,
    }
    position = _position(
        current_price=99.0,
        notional_usdt=990.0,
        unrealized_pnl=-10.0,
        peak_unrealized_pnl=0.0,
    )

    result = apply_dynamic_exit(decision, [position])

    assert result.eligible is True
    assert 0.0 < result.stop_risk_usage < 1.0
    assert result.continuation_deterioration == pytest.approx(result.stop_risk_usage)
    assert result.loss_reduction_evidence_complete is True
    assert result.close_fraction > result.stop_risk_usage
    assert result.close_fraction < 1.0
    assert result.policy_provenance["strategy_version"] == (
        "2026-11-16.execution-price-protection.v21"
    )


def test_confirmed_profit_lock_target_is_not_reapplied_to_remaining_position() -> None:
    position = _position(
        quantity=5.0,
        current_price=101.0,
        notional_usdt=505.0,
        unrealized_pnl=5.0,
        peak_unrealized_pnl=10.0,
    )
    position["current_management_contract"]["lifecycle_entry_quantity"] = 10.0
    position["current_management_contract"][PROFIT_LOCK_LEDGER_KEY] = {
        "realized_quantity": 5.0,
        "realized_fraction": 0.5,
    }

    result = apply_dynamic_exit(_decision(), [position])

    assert result.target_close_fraction == pytest.approx(0.5)
    assert result.lifecycle_closed_fraction == pytest.approx(0.5)
    assert result.profit_lock_realized_fraction == pytest.approx(0.5)
    assert result.profit_lock_target_gap == 0.0
    assert result.incremental_close_fraction == 0.0
    assert result.close_fraction == 0.0
    assert result.eligible is False
    assert "profit_lock_target_already_filled" in result.reason


def test_partial_slice_keeps_a_reviewable_residual_position() -> None:
    # A ~50 USDT position: the fractional slice leaves ~half behind, which is
    # still large enough to review, so the slice is kept as computed.
    position = _position(
        quantity=0.5,
        current_price=101.0,
        notional_usdt=50.5,
        unrealized_pnl=0.5,
        peak_unrealized_pnl=1.0,
        entry_fee_usdt=0.05,
    )

    result = apply_dynamic_exit(_decision(), [position])

    assert result.eligible is True
    assert 0.0 < result.close_fraction < 1.0
    assert result.residual_position_too_small is False


def test_partial_slice_closes_whole_residual_position_below_review_floor() -> None:
    # The same proportional slice on a ~10 USDT remnant leaves less than the
    # review floor, so the whole remainder is closed instead of leaving a
    # residual position that still occupies a bounded review slot.
    position = _position(
        quantity=0.1,
        current_price=101.0,
        notional_usdt=10.1,
        unrealized_pnl=0.1,
        peak_unrealized_pnl=0.2,
        entry_fee_usdt=0.01,
    )

    result = apply_dynamic_exit(_decision(), [position])

    assert result.eligible is True
    assert result.residual_position_too_small is True
    assert result.close_fraction == 1.0
    assert (
        result.policy_provenance["minimum_residual_position_notional_usdt"]
        == MIN_RESIDUAL_POSITION_NOTIONAL_USDT
    )


def test_higher_lifecycle_exit_target_submits_only_new_increment() -> None:
    position = _position(
        quantity=5.0,
        current_price=101.0,
        notional_usdt=505.0,
        unrealized_pnl=5.0,
        peak_unrealized_pnl=20.0,
    )
    position["current_management_contract"]["lifecycle_entry_quantity"] = 10.0
    position["current_management_contract"][PROFIT_LOCK_LEDGER_KEY] = {
        "realized_quantity": 5.0,
        "realized_fraction": 0.5,
    }

    result = apply_dynamic_exit(_decision(), [position])

    assert result.target_close_fraction == pytest.approx(0.75)
    assert result.lifecycle_closed_fraction == pytest.approx(0.5)
    assert result.incremental_close_fraction == pytest.approx(0.5)
    assert result.close_fraction == pytest.approx(0.5)
    assert result.eligible is True


def test_hard_risk_closes_all_remaining_quantity_after_prior_partial_exit() -> None:
    position = _position(
        quantity=5.0,
        current_price=97.0,
        notional_usdt=485.0,
        unrealized_pnl=-15.0,
        peak_unrealized_pnl=0.0,
    )
    position["current_management_contract"]["lifecycle_entry_quantity"] = 10.0

    result = apply_dynamic_exit(_decision(), [position])

    assert result.hard_risk is True
    assert result.target_close_fraction == 1.0
    assert result.lifecycle_closed_fraction == pytest.approx(0.5)
    assert result.close_fraction == 1.0
    assert result.eligible is True


def test_legacy_hard_risk_flag_without_position_economics_fails_closed() -> None:
    decision = _decision({"close_evidence": {"hard_risk": True}, "fast_risk_trigger": "stop_loss"})

    result = apply_dynamic_exit(decision, [])

    assert result.eligible is False
    assert result.hard_risk is False
    assert result.close_fraction == 0.0
    assert "position_economics_missing" in result.reason


def test_ordinary_exit_without_position_economics_fails_closed() -> None:
    decision = _decision()

    result = apply_dynamic_exit(decision, [])

    assert result.eligible is False
    assert result.close_fraction == 0.0
    assert "position_economics_missing" in result.reason


def test_low_priced_asset_stop_is_absolute_price_not_legacy_percent_guess() -> None:
    decision = _decision()
    position = _position(
        entry_price=0.5,
        current_price=0.39,
        stop_loss=0.4,
        stop_loss_pct=0.0,
        quantity=1_000.0,
        notional_usdt=390.0,
        unrealized_pnl=-110.0,
        peak_unrealized_pnl=0.0,
    )

    result = apply_dynamic_exit(decision, [position])

    assert result.eligible is True
    assert result.hard_risk is True
    assert result.planned_stop_crossed is True
    assert result.close_fraction == 1.0


def test_portfolio_concentration_continuously_amplifies_existing_exit_pressure() -> None:
    baseline = apply_dynamic_exit(_decision(), [_position()])
    concentrated = apply_dynamic_exit(
        _decision(),
        [
            _position(
                current_management_contract={
                    **_position()["current_management_contract"],
                    "portfolio_concentration_pressure": 0.5,
                }
            )
        ],
    )

    assert concentrated.portfolio_exposure_pressure == pytest.approx(0.25)
    assert concentrated.close_fraction > baseline.close_fraction


def test_non_hard_exit_fails_closed_without_current_management_contract() -> None:
    result = apply_dynamic_exit(
        _decision(),
        [_position(current_management_contract={})],
    )

    assert result.eligible is False
    assert result.current_management_contract_complete is False
    assert "current_position_management_contract_incomplete" in result.reason


def test_non_hard_exit_fails_closed_when_position_changed_after_contract_refresh() -> None:
    position = _position()
    position["quantity"] = 5.0
    position["notional_usdt"] = 505.0

    result = apply_dynamic_exit(_decision(), [position])

    assert result.eligible is False
    assert result.current_management_contract_complete is False
    assert "current_position_management_contract_incomplete" in result.reason


def test_expired_paper_canary_horizon_does_not_force_full_close() -> None:
    position = _position(
        execution_mode="paper",
        peak_unrealized_pnl=10.0,
        paper_canary_lifecycle={
            "version": PAPER_BOOTSTRAP_POSITION_LIFECYCLE_VERSION,
            "kind": "paper_bootstrap_canary_position",
            "authorized": True,
            "execution_scope": "paper_only",
            "production_permission": False,
            "symbol": "BTC/USDT",
            "side": "long",
            "horizon_minutes": 10,
            "expires_at": (datetime.now(UTC) - timedelta(minutes=1)).isoformat(),
        },
    )

    result = apply_dynamic_exit(_decision(), [position])

    # Canary expiry is audit-only; there is no independent forced-exit path,
    # and a 0.5R peak gain no longer drives profit locking.  The position is
    # only flagged, not closed.
    assert result.paper_canary_horizon_elapsed is True
    assert result.eligible is False
    assert result.close_fraction == 0.0


def test_prior_loss_reduction_does_not_consume_later_profit_lock_target() -> None:
    position = _position(
        quantity=5.0,
        current_price=101.0,
        notional_usdt=505.0,
        unrealized_pnl=5.0,
        peak_unrealized_pnl=10.0,
    )
    position["current_management_contract"]["lifecycle_entry_quantity"] = 10.0

    result = apply_dynamic_exit(_decision(), [position])

    assert result.lifecycle_closed_fraction == pytest.approx(0.5)
    assert result.profit_lock_realized_fraction == 0.0
    assert result.target_close_fraction == pytest.approx(0.5)
    assert result.profit_lock_target_fraction == pytest.approx(0.5)
    assert result.lifecycle_target_gap == 0.0
    assert result.profit_lock_target_gap == pytest.approx(0.5)
    assert result.required_incremental_lifecycle_fraction == pytest.approx(0.5)
    assert result.close_fraction == 1.0
    assert result.eligible is True
    assert result.policy_provenance["close_fraction_basis"] == (
        "max_of_total_lifecycle_target_gap_and_confirmed_profit_lock_target_gap"
    )


def test_expired_paper_training_horizon_cannot_bypass_incomplete_takeover_evidence() -> None:
    position = _position(
        execution_mode="paper",
        current_management_contract={
            "kind": "current_position_takeover",
            "management_eligible": False,
            "blockers": ["okx_protection_evidence_incomplete"],
        },
        paper_training_lifecycle={
            "version": PAPER_TRAINING_POSITION_LIFECYCLE_VERSION,
            "kind": "normal_paper_training_position",
            "authorized": True,
            "execution_scope": "paper_only",
            "production_permission": False,
            "symbol": "BTC/USDT",
            "side": "long",
            "horizon_minutes": 10.0,
            "expires_at": (datetime.now(UTC) - timedelta(minutes=1)).isoformat(),
            "continuous_training_after_settlement": True,
            "loss_tolerant_for_training": True,
        },
    )

    result = apply_dynamic_exit(_decision(), [position])

    assert result.eligible is False
    assert result.paper_training_horizon_elapsed is True
    assert result.paper_training_horizon_minutes == 10.0
    assert result.current_management_contract_complete is False
    assert result.close_fraction == 0.0
    assert "current_position_management_contract_incomplete" in result.reason


def test_expired_paper_training_horizon_is_observation_only() -> None:
    baseline = apply_dynamic_exit(
        _decision(),
        [
            _position(
                execution_mode="paper",
                current_price=100.0,
                notional_usdt=1000.0,
                unrealized_pnl=0.0,
                peak_unrealized_pnl=0.0,
            )
        ],
    )
    position = _position(
        execution_mode="paper",
        current_price=100.0,
        notional_usdt=1000.0,
        unrealized_pnl=0.0,
        peak_unrealized_pnl=0.0,
        paper_training_lifecycle={
            "version": PAPER_TRAINING_POSITION_LIFECYCLE_VERSION,
            "kind": "normal_paper_training_position",
            "authorized": True,
            "execution_scope": "paper_only",
            "production_permission": False,
            "symbol": "BTC/USDT",
            "side": "long",
            "horizon_minutes": 10.0,
            "expires_at": (datetime.now(UTC) - timedelta(minutes=1)).isoformat(),
            "continuous_training_after_settlement": True,
            "loss_tolerant_for_training": True,
        },
    )

    result = apply_dynamic_exit(_decision(), [position])

    assert result.eligible is baseline.eligible
    assert result.current_management_contract_complete is True
    assert result.paper_training_horizon_elapsed is True
    assert result.close_fraction == baseline.close_fraction
    assert result.reason == baseline.reason


def test_expired_paper_canary_horizon_cannot_bypass_incomplete_takeover_contract() -> None:
    position = _position(
        execution_mode="paper",
        current_management_contract={
            "kind": "current_position_takeover",
            "management_eligible": False,
            "blockers": ["okx_protection_evidence_incomplete"],
        },
        paper_canary_lifecycle={
            "version": PAPER_BOOTSTRAP_POSITION_LIFECYCLE_VERSION,
            "kind": "paper_bootstrap_canary_position",
            "authorized": True,
            "execution_scope": "paper_only",
            "production_permission": False,
            "symbol": "BTC/USDT",
            "side": "long",
            "horizon_minutes": 10,
            "expires_at": (datetime.now(UTC) - timedelta(minutes=1)).isoformat(),
        },
    )

    result = apply_dynamic_exit(_decision(), [position])

    assert result.eligible is False
    assert result.paper_canary_horizon_elapsed is True
    assert result.current_management_contract_complete is False
    assert result.close_fraction == 0.0
    assert "current_position_management_contract_incomplete" in result.reason


def test_ordinary_position_is_not_closed_only_because_it_is_old() -> None:
    result = apply_dynamic_exit(
        _decision(),
        [
            _position(
                execution_mode="paper",
                created_at=datetime.now(UTC) - timedelta(days=1),
                current_price=100.0,
                notional_usdt=1000.0,
                unrealized_pnl=0.0,
                peak_unrealized_pnl=0.0,
            )
        ],
    )

    assert result.paper_canary_horizon_elapsed is False
    assert result.close_fraction == 0.0
