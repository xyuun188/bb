from __future__ import annotations

import pytest

from ai_brain.base_model import Action, DecisionOutput
from models.decision import _compact_decision_learning_snapshot
from services.normal_paper_trade import (
    HISTORICAL_NORMAL_PAPER_TRADE_VERSIONS,
    NORMAL_PAPER_ORDER_IDENTITY_VERSION,
    NORMAL_PAPER_TRADE_MAX_SINGLE_TRADE_RISK_FRACTION,
    NORMAL_PAPER_TRADE_VERSION,
    PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION,
    _contract_fingerprint_payload,
    _fingerprint,
    attach_normal_paper_order_identity,
    build_normal_paper_trade_contract,
    ensure_normal_paper_trade_contract,
    normal_paper_decision_id_from_client_order_id,
    normal_paper_entry_contract_reasons,
    normal_paper_order_identity_reasons,
    normal_paper_settlement_contract_reasons,
    normal_paper_trade_contract_reasons,
    normal_paper_trade_observation_contract_reasons,
    normalize_normal_paper_contract,
    reconcile_normal_paper_trade_contract,
    select_normal_paper_trade_side,
)
from tests.legacy_paper_contract_fixtures import (
    build_legacy_normal_paper_v4_trade_contract,
)


def _support(
    side: str,
    *,
    expected_net: float,
    objective_net: float | None = None,
) -> dict:
    return {
        "eligible": True,
        "selected_side": side,
        "prediction_horizon_minutes": 30.0,
        "expected_net_return_pct": expected_net,
        "raw_expected_return_pct": expected_net + 0.1,
        "objective_net_return_pct": (
            expected_net - 0.1 if objective_net is None else objective_net
        ),
        "loss_probability": 0.4,
        "quant_evidence_families": ["local_ml"],
        "quant_quality_permissions": {
            "local_ml": {
                "paper_execution_permission": True,
                "paper_execution_reason": ("authoritative_fee_after_quality_above_break_even"),
                "paper_execution_evidence_source": "test_authoritative_trade",
                "paper_execution_evidence": {
                    "sample_count": 20,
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
        "strong_expert_opposition": False,
        "current_edge_validated": True,
    }


def _quality_observation_support(
    side: str,
    *,
    expected_net: float = 0.4,
    objective_net: float = 0.2,
    loss_probability: float = 0.4,
) -> dict:
    support = _support(
        side,
        expected_net=expected_net,
        objective_net=objective_net,
    )
    permission = support["quant_quality_permissions"]["local_ml"]
    permission.update(
        {
            "paper_execution_permission": False,
            "paper_execution_reason": "fee_after_return_lcb_not_positive",
            "paper_execution_blockers": ["fee_after_return_lcb_not_positive"],
            "paper_execution_evidence": {"sample_count": 0},
        }
    )
    support["loss_probability"] = loss_probability
    support["paper_quality_observation_only"] = True
    support["current_edge_validated"] = False
    support["paper_quality_observation_reasons"] = ["fee_after_return_lcb_not_positive"]
    return support


def _decision(raw: dict, *, action: Action = Action.LONG) -> DecisionOutput:
    return DecisionOutput(
        model_name="ensemble_trader",
        symbol="BTC/USDT",
        action=action,
        confidence=0.5,
        reasoning="test",
        position_size_pct=0.0,
        suggested_leverage=2.0,
        stop_loss_pct=0.01,
        take_profit_pct=0.02,
        raw_response=raw,
        feature_snapshot={"current_price": 100.0},
    )


def test_reconcile_normal_trade_uses_current_execution_return_and_blocks_stale_positive_edge() -> (
    None
):
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support=_support("long", expected_net=0.2, objective_net=0.1),
    )
    reconciled = reconcile_normal_paper_trade_contract(
        contract,
        {
            "expected_net_return_pct": -0.12,
            "return_lcb_pct": -0.55,
            "execution_cost": {"total_pct": 0.31},
            "return_distribution_contract": {
                "gross_market_distribution": {"raw_expected_return_pct": 0.19}
            },
        },
    )

    assert reconciled["authorized"] is False
    assert reconciled["expected_net_return_pct"] == pytest.approx(-0.12)
    assert reconciled["current_raw_expected_return_pct"] == pytest.approx(0.19)
    assert reconciled["reconciliation"]["status"] == ("blocked_current_execution_return")
    assert "normal_paper_trade_expected_net_not_positive" in (
        normal_paper_trade_contract_reasons(reconciled)
    )


def test_reconcile_normal_trade_keeps_positive_current_execution_edge_authorized() -> None:
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support=_support("long", expected_net=0.2, objective_net=0.1),
    )
    reconciled = reconcile_normal_paper_trade_contract(
        contract,
        {
            "expected_net_return_pct": 0.08,
            "return_lcb_pct": 0.02,
            "execution_cost": {"total_pct": 0.19},
            "return_distribution_contract": {
                "gross_market_distribution": {"raw_expected_return_pct": 0.27}
            },
        },
    )

    assert reconciled["authorized"] is True
    assert reconciled["current_edge_validated"] is True
    assert reconciled["expected_net_return_pct"] == pytest.approx(0.08)
    assert reconciled["current_raw_expected_return_pct"] == pytest.approx(0.27)
    assert normal_paper_trade_contract_reasons(reconciled) == []
    assert normal_paper_entry_contract_reasons(reconciled) == []


@pytest.mark.parametrize(
    "opportunity, missing_field",
    [
        ({"return_lcb_pct": 0.02}, "expected_net_return_pct"),
        ({"expected_net_return_pct": 0.08}, "objective_net_return_pct"),
        ({}, "expected_net_return_pct"),
    ],
)
def test_reconcile_revokes_authorization_when_current_execution_evidence_is_missing(
    opportunity: dict[str, float],
    missing_field: str,
) -> None:
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support=_support("long", expected_net=0.2, objective_net=0.1),
    )

    reconciled = reconcile_normal_paper_trade_contract(contract, opportunity)

    assert reconciled["authorized"] is False
    assert reconciled[missing_field] is None
    assert reconciled["current_raw_expected_return_pct"] is None
    assert reconciled["reconciliation"]["reason"] in {
        "current_execution_expected_return_missing",
        "current_execution_return_lcb_missing",
    }
    assert reconciled["reconciliation"]["blocking_reasons"]
    assert normal_paper_entry_contract_reasons(reconciled)


def test_reconcile_records_non_positive_current_lower_bound_as_blocker() -> None:
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support=_support("long", expected_net=0.2, objective_net=0.1),
    )

    reconciled = reconcile_normal_paper_trade_contract(
        contract,
        {
            "expected_net_return_pct": 0.08,
            "return_lcb_pct": -0.22,
        },
    )

    assert reconciled["reconciliation"]["reason"] == ("current_execution_return_lcb_not_positive")
    assert (
        "normal_paper_trade_return_lcb_not_positive"
        in (reconciled["reconciliation"]["blocking_reasons"])
    )
    assert reconciled["reconciliation"]["status"] == ("blocked_current_execution_return")


def test_reconcile_does_not_authorize_validated_entry_with_non_positive_lcb() -> None:
    support = _support("long", expected_net=0.2, objective_net=0.1)
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support=support,
    )
    assert contract

    reconciled = reconcile_normal_paper_trade_contract(
        contract,
        {
            "expected_net_return_pct": 0.08,
            "return_lcb_pct": -0.22,
            "execution_cost": {"total_pct": 0.19},
            "return_distribution_contract": {
                "gross_market_distribution": {"raw_expected_return_pct": 0.27}
            },
        },
    )

    assert reconciled["authorized"] is False
    assert reconciled["reconciliation"]["status"] == ("blocked_current_execution_return")
    assert reconciled["reconciliation"]["current"]["new_entry_return_ready"] is False
    assert "normal_paper_trade_return_lcb_not_positive" in (
        normal_paper_entry_contract_reasons(reconciled)
    )


@pytest.mark.parametrize("objective", [0.02])
def test_positive_quote_keeps_training_observable_but_never_authorized(
    objective: float,
) -> None:
    support = _quality_observation_support(
        "long",
        expected_net=0.2,
        objective_net=0.1,
    )
    support["current_edge_validated"] = True
    support["raw_expected_return_pct"] = 0.3
    selection = select_normal_paper_trade_side({"long": support})
    assert selection["selection_reason"] == "paper_training_entry"

    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason=selection["selection_reason"],
        direction_support=selection["selected_support"],
    )
    reconciled = reconcile_normal_paper_trade_contract(
        contract,
        {
            "expected_net_return_pct": 0.331,
            "return_lcb_pct": objective,
            "server_profit_loss_probability": 0.4,
            "execution_cost": {"total_pct": 0.19},
            "return_distribution_contract": {
                "gross_market_distribution": {"raw_expected_return_pct": 0.521},
                "objective_expected_return_pct": objective,
                "lower_quantile_return_pct": -1.8,
            },
        },
    )

    # The tail loss is a stress input, distinct from the executable return bound.
    reconciliation = reconciled["reconciliation"]
    assert reconciled["authorized"] is False
    assert reconciliation["status"] == "blocked_current_execution_return"
    assert reconciliation["reason"] == "normal_paper_trade_training_shadow_only"
    assert reconciliation["current"]["new_entry_return_ready"] is False
    assert reconciliation["current"]["positive_return_lcb_required"] is True
    assert reconciliation["current"]["return_lcb_pct"] == objective
    assert reconciliation["current"]["lower_quantile_net_return_pct"] == -1.8
    assert normal_paper_trade_observation_contract_reasons(reconciled) == []
    assert "normal_paper_trade_training_shadow_only" in normal_paper_entry_contract_reasons(reconciled)


@pytest.mark.parametrize("objective", [0.0, -1.316])
def test_training_reconciliation_blocks_nonpositive_lower_bound(objective: float) -> None:
    support = _quality_observation_support("long", expected_net=0.2, objective_net=0.1)
    support["current_edge_validated"] = True
    support["raw_expected_return_pct"] = 0.3
    selection = select_normal_paper_trade_side({"long": support})
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason=selection["selection_reason"],
        direction_support=selection["selected_support"],
    )
    reconciled = reconcile_normal_paper_trade_contract(
        contract,
        {
            "expected_net_return_pct": 0.331,
            "return_lcb_pct": objective,
            "server_profit_loss_probability": 0.4,
            "execution_cost": {"total_pct": 0.19},
            "return_distribution_contract": {
                "gross_market_distribution": {"raw_expected_return_pct": 0.521},
                "objective_expected_return_pct": objective,
                "lower_quantile_return_pct": -1.8,
            },
        },
    )

    assert reconciled["authorized"] is False
    assert reconciled["reconciliation"]["reason"] == "current_execution_return_lcb_not_positive"
    assert reconciled["reconciliation"]["current"]["new_entry_return_ready"] is False
    assert reconciled["reconciliation"]["current"]["positive_return_lcb_required"] is True
    assert (
        "normal_paper_trade_return_lcb_not_positive"
        in (reconciled["reconciliation"]["blocking_reasons"])
    )
    assert normal_paper_trade_observation_contract_reasons(reconciled) == []


@pytest.mark.parametrize("mismatch", [0.3, None])
def test_training_reconciliation_still_requires_consistent_present_objective(mismatch) -> None:
    support = _quality_observation_support("long", expected_net=0.2, objective_net=0.1)
    support["current_edge_validated"] = True
    support["raw_expected_return_pct"] = 0.3
    selection = select_normal_paper_trade_side({"long": support})
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason=selection["selection_reason"],
        direction_support=selection["selected_support"],
    )
    quote = {
        "expected_net_return_pct": 0.331,
        "server_profit_loss_probability": 0.4,
        "execution_cost": {"total_pct": 0.19},
        "return_distribution_contract": {
            "gross_market_distribution": {"raw_expected_return_pct": 0.521},
            "objective_expected_return_pct": -1.316,
            "lower_quantile_return_pct": -1.8,
        },
    }
    if mismatch is None:
        quote.pop("return_lcb_pct", None)
    else:
        quote["return_lcb_pct"] = mismatch
    reconciled = reconcile_normal_paper_trade_contract(contract, quote)
    assert reconciled["authorized"] is False
    assert reconciled["reconciliation"]["reason"] == (
        "current_execution_direction_objective_mismatch"
        if mismatch is not None
        else "current_execution_return_lcb_missing"
    )
    assert normal_paper_entry_contract_reasons(reconciled)


def test_training_entry_requires_present_lcb_and_positive_current_raw_return() -> None:
    support = _quality_observation_support(
        "long",
        expected_net=0.2,
        objective_net=0.1,
    )
    support["current_edge_validated"] = True
    support["raw_expected_return_pct"] = 0.3
    selection = select_normal_paper_trade_side({"long": support})
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason=selection["selection_reason"],
        direction_support=selection["selected_support"],
    )

    missing_lcb = reconcile_normal_paper_trade_contract(
        contract,
        {
            "expected_net_return_pct": 0.08,
            "return_distribution_contract": {
                "gross_market_distribution": {"raw_expected_return_pct": 0.27}
            },
        },
    )
    non_positive_raw = reconcile_normal_paper_trade_contract(
        contract,
        {
            "expected_net_return_pct": 0.08,
            "return_lcb_pct": -0.22,
            "server_profit_loss_probability": 0.4,
            "return_distribution_contract": {
                "gross_market_distribution": {"raw_expected_return_pct": -0.01}
            },
        },
    )

    assert missing_lcb["authorized"] is False
    assert "normal_paper_trade_return_lcb_not_positive" in (
        normal_paper_entry_contract_reasons(missing_lcb)
    )
    assert non_positive_raw["authorized"] is False


def test_negative_return_lcb_remains_sizing_evidence_but_cannot_submit_entry() -> None:
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="short",
        selection_reason="strategy_edge_selected",
        direction_support=_support("short", expected_net=0.2, objective_net=-0.22),
    )

    assert contract == {}


def test_reconcile_cannot_restore_entry_after_historical_quality_permission_is_denied() -> None:
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support=_support("long", expected_net=0.2, objective_net=0.1),
    )
    contract["quant_quality_permissions"]["local_ml"]["paper_execution_permission"] = False
    contract["contract_fingerprint"] = _fingerprint(_contract_fingerprint_payload(contract))

    reconciled = reconcile_normal_paper_trade_contract(
        contract,
        {
            "expected_net_return_pct": 0.08,
            "return_lcb_pct": -0.22,
            "execution_cost": {"total_pct": 0.19},
        },
    )

    assert reconciled["authorized"] is False
    assert "normal_paper_trade_quality_permission_not_profit_validated" in (
        normal_paper_trade_contract_reasons(reconciled)
    )


def test_positive_net_direction_builds_normal_policy_trade() -> None:
    selection = select_normal_paper_trade_side({"long": _support("long", expected_net=0.2)})
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side=selection["selected_side"],
        selection_reason=selection["selection_reason"],
        direction_support=selection["selected_support"],
    )

    assert normal_paper_trade_contract_reasons(contract) == []
    assert contract["entry_type"] == "normal_strategy_trade"
    assert contract["trade_kind"] == "normal_strategy_trade"
    assert contract["selection_reason"] == "strategy_edge_selected"
    assert (
        contract["single_trade_risk_fraction_cap"]
        == NORMAL_PAPER_TRADE_MAX_SINGLE_TRADE_RISK_FRACTION
    )
    assert contract["production_permission"] is False
    assert "portfolio_risk_fraction_cap" not in contract
    assert contract["leverage_policy"] == "dynamic_risk_and_okx_tier"
    assert contract["model_leverage_role"] == "upper_bound_when_explicit"
    assert "leverage_cap" not in contract


def test_normal_paper_contract_keeps_an_immutable_quality_evidence_snapshot() -> None:
    support = _support("long", expected_net=0.2)
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support=support,
    )

    support_permission = support["quant_quality_permissions"]["local_ml"]
    support_permission["paper_execution_reason"] = "mutated_after_contract_build"
    support_permission["paper_execution_evidence"]["sample_count"] = 999
    support_permission["paper_execution_blockers"] = ["late_mutation"]

    contract_permission = contract["quant_quality_permissions"]["local_ml"]
    assert contract_permission["paper_execution_reason"] == (
        "authoritative_fee_after_quality_above_break_even"
    )
    assert contract_permission["paper_execution_evidence"]["sample_count"] == 20
    assert "paper_execution_blockers" not in contract_permission
    assert normal_paper_trade_contract_reasons(contract) == []


def test_learning_snapshot_preserves_exact_fingerprinted_normal_paper_contract() -> None:
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="short",
        selection_reason="paper_quality_observation",
        direction_support=_quality_observation_support(
            "short",
            expected_net=0.2,
            objective_net=-0.3,
        ),
    )

    compact = _compact_decision_learning_snapshot({"normal_paper_trade": contract})

    assert compact["normal_paper_trade"] == contract
    assert normal_paper_trade_observation_contract_reasons(compact["normal_paper_trade"]) == []


def test_learning_snapshot_preserves_training_risk_audit_fields() -> None:
    raw = {
        "normal_paper_trade": {"selection_reason": "paper_training_entry"},
        "profit_risk_sizing": {
            "portfolio_risk_limit_applied": True,
            "portfolio_risk_budget_usdt": 1.2,
            "remaining_training_portfolio_risk_budget_usdt": 0.4,
            "current_training_portfolio_stressed_loss_usdt": 0.8,
        },
    }

    compact = _compact_decision_learning_snapshot(raw)

    assert compact["profit_risk_sizing"] == raw["profit_risk_sizing"]


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize(
    ("blocker", "status"),
    [
        ("direction_support_recent_side_loss", "profit_gate_blocked"),
        ("direction_support_quality_observation_loss_probability_too_high", "profit_gate_blocked"),
        ("direction_support_execution_cost_incomplete", "evidence_blocked"),
    ],
)
def test_early_profit_rejection_preserves_other_side_diagnosis(
    side: str,
    blocker: str,
    status: str,
) -> None:
    other = "short" if side == "long" else "long"
    rejection = "model_fee_after_objective_not_positive"
    support = _support(side, expected_net=0.4)
    support.update(eligible=False, reason=blocker, blocking_reasons=[blocker])
    result = select_normal_paper_trade_side(
        {
            side: support,
            other: {
                "eligible": False,
                "reason": rejection,
                "blocking_reasons": [rejection, "direction_support_loss_probability_missing"],
            },
        }
    )
    assert result["selected"] is False
    assert result["selected_side"] == "neutral"
    assert result["blocking_reasons_by_side"][side] == [blocker]
    assert rejection in result["blocking_reasons_by_side"][other]
    assert result["diagnostic_status"] == status


@pytest.mark.parametrize("selected_side", ["long", "short"])
def test_selected_direction_does_not_inherit_opposite_side_blockers(
    selected_side: str,
) -> None:
    opposite_side = "short" if selected_side == "long" else "long"
    selection = select_normal_paper_trade_side(
        {
            selected_side: _support(selected_side, expected_net=0.4),
            opposite_side: _support(opposite_side, expected_net=-0.2),
        }
    )

    assert selection["selected"] is True
    assert selection["selected_side"] == selected_side
    assert selection["diagnostic_status"] == "selected"
    assert selection["blocking_reasons"] == []
    assert (
        "direction_support_expected_net_not_positive"
        in (selection["blocking_reasons_by_side"][opposite_side])
    )
    assert selection["by_side"][opposite_side]["expected_net_return_pct"] == -0.2
    assert (
        build_normal_paper_trade_contract(
            symbol="BTC/USDT",
            side=selected_side,
            selection_reason=selection["selection_reason"],
            direction_support=selection["selected_support"],
        )["authorized"]
        is True
    )


def test_negative_net_direction_cannot_authorize_a_paper_order() -> None:
    selection = select_normal_paper_trade_side({"short": _support("short", expected_net=-0.05)})
    contract = build_normal_paper_trade_contract(
        symbol="ETH/USDT",
        side=selection["selected_side"],
        selection_reason=selection["selection_reason"],
        direction_support=selection["selected_support"],
    )

    assert selection["selected"] is False
    assert selection["selected_side"] == "neutral"
    assert selection["diagnostic_status"] == "evidence_blocked"
    assert "direction_support_expected_net_not_positive" in selection["blocking_reasons"]
    assert selection["blocking_reasons_by_side"]["short"]
    assert contract == {}


def test_positive_direction_without_quality_permission_cannot_authorize_order() -> None:
    support = _support("long", expected_net=0.2)
    support.pop("quant_quality_permissions")

    assert (
        build_normal_paper_trade_contract(
            symbol="BTC/USDT",
            side="long",
            selection_reason="strategy_edge_selected",
            direction_support=support,
        )
        == {}
    )


def test_current_positive_edge_with_denied_historical_quality_is_training_only() -> None:
    support = _support("long", expected_net=0.2)
    support["quant_quality_permissions"]["local_ml"]["paper_execution_permission"] = False

    selection = select_normal_paper_trade_side({"long": support})
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason=selection["selection_reason"],
        direction_support=selection["selected_support"],
    )

    assert selection["selection_reason"] == "paper_training_entry"
    assert contract["authorized"] is False
    assert "normal_paper_trade_training_shadow_only" in normal_paper_entry_contract_reasons(contract)
    assert contract["paper_training_only"] is True
    assert contract["production_permission"] is False
    assert contract["single_trade_risk_fraction_cap"] == (PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION)
    assert "portfolio_risk_fraction_cap" not in contract
    assert normal_paper_trade_contract_reasons(contract)
    assert normal_paper_trade_observation_contract_reasons(contract) == []
    assert selection["diagnostic_status"] == "shadow_training"
    assert selection["blocking_reasons"] == ["normal_paper_trade_training_shadow_only"]


def test_strategy_entry_contract_cannot_bypass_denied_historical_quality() -> None:
    support = _support("long", expected_net=0.2)
    support["quant_quality_permissions"]["local_ml"]["paper_execution_permission"] = False

    assert (
        build_normal_paper_trade_contract(
            symbol="BTC/USDT",
            side="long",
            selection_reason="strategy_edge_selected",
            direction_support=support,
        )
        == {}
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sample_count", 0),
        ("sample_count", float("nan")),
        ("average_return", 0.0),
        ("average_return", -0.01),
        ("average_return", None),
        ("return_lcb", 0.0),
        ("return_lcb", -0.1),
        ("return_lcb", None),
        ("profit_factor", 1.0),
        ("profit_factor", 0.9),
        ("profit_factor", float("inf")),
        ("profit_factor", "invalid"),
        ("profit_factor_above_break_even", False),
        ("profit_factor_above_break_even", None),
    ],
)
def test_positive_permission_cannot_override_invalid_fee_after_evidence(
    field: str,
    value: object,
) -> None:
    support = _support("long", expected_net=0.2)
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support=support,
    )
    permission = support["quant_quality_permissions"]["local_ml"]
    permission["paper_execution_evidence"][field] = value

    selection = select_normal_paper_trade_side({"long": support})
    assert selection["selection_reason"] == "paper_training_entry"
    assert (
        build_normal_paper_trade_contract(
            symbol="BTC/USDT",
            side="long",
            selection_reason="strategy_edge_selected",
            direction_support=support,
        )
        == {}
    )

    contract["quant_quality_permissions"]["local_ml"] = permission
    contract["contract_fingerprint"] = _fingerprint(_contract_fingerprint_payload(contract))
    assert "normal_paper_trade_quality_permission_not_profit_validated" in (
        normal_paper_trade_contract_reasons(contract)
    )
    reconciled = reconcile_normal_paper_trade_contract(
        contract,
        {"expected_net_return_pct": 0.2, "return_lcb_pct": -0.1},
    )
    assert reconciled["authorized"] is False


def test_all_winning_historical_evidence_does_not_require_a_finite_profit_factor() -> None:
    support = _support("long", expected_net=0.2)
    permission = support["quant_quality_permissions"]["local_ml"]
    permission["paper_execution_evidence"]["profit_factor"] = None
    permission["break_even_contract"]["additional_diagnostic"] = True

    selection = select_normal_paper_trade_side({"long": support})
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason=selection["selection_reason"],
        direction_support=selection["selected_support"],
    )

    assert selection["selection_reason"] == "strategy_edge_selected"
    assert contract["authorized"] is True
    assert normal_paper_trade_contract_reasons(contract) == []


def test_malformed_quality_source_cannot_be_filtered_into_entry_permission() -> None:
    support = _support("long", expected_net=0.2)
    support["quant_quality_permissions"]["unverified_source"] = None

    assert (
        build_normal_paper_trade_contract(
            symbol="BTC/USDT",
            side="long",
            selection_reason="strategy_edge_selected",
            direction_support=support,
        )
        == {}
    )


def test_historical_quality_permission_cannot_replace_invalid_current_edge() -> None:
    support = _quality_observation_support(
        "long",
        expected_net=0.2,
        objective_net=0.1,
    )
    support["current_edge_validated"] = False

    assert (
        build_normal_paper_trade_contract(
            symbol="BTC/USDT",
            side="long",
            selection_reason="strategy_edge_selected",
            direction_support=support,
        )
        == {}
    )


def test_unpromoted_quality_model_stays_shadow_only() -> None:
    support = _quality_observation_support("short")

    selection = select_normal_paper_trade_side({"short": support})
    assert selection["selected"] is False
    assert selection["selected_side"] == "neutral"
    assert selection["selection_reason"] == "no_direction"


def test_positive_mean_cannot_override_negative_direction_score() -> None:
    support = _quality_observation_support(
        "short",
        expected_net=0.08,
        objective_net=-0.45,
    )
    support["current_edge_validated"] = True
    support["raw_expected_return_pct"] = 0.22

    selection = select_normal_paper_trade_side({"short": support})

    assert selection["selected"] is False
    assert selection["selected_side"] == "neutral"
    assert "direction_support_risk_adjusted_return_not_positive" in selection["blocking_reasons"]


def test_denied_history_does_not_override_negative_direction_score() -> None:
    support = _support(
        "short",
        expected_net=0.08,
        objective_net=-0.45,
    )
    support["raw_expected_return_pct"] = 0.22
    permission = support["quant_quality_permissions"]["local_ml"]
    permission["paper_execution_permission"] = False
    permission["paper_execution_reason"] = "fee_after_return_lcb_not_positive"
    permission["paper_execution_blockers"] = ["fee_after_return_lcb_not_positive"]

    selection = select_normal_paper_trade_side({"short": support})

    assert selection["selected"] is False
    assert selection["selected_side"] == "neutral"
    assert "direction_support_risk_adjusted_return_not_positive" in selection["blocking_reasons"]


def test_current_positive_edge_does_not_override_denied_quality_permission() -> None:
    support = _quality_observation_support(
        "long",
        expected_net=0.12,
        objective_net=0.04,
    )
    support["current_edge_validated"] = True
    support["raw_expected_return_pct"] = 0.28
    support["aligned_expert_count"] = 3
    support["opposition_expert_count"] = 0

    selection = select_normal_paper_trade_side({"long": support})

    assert selection["selected"] is True
    assert selection["selection_reason"] == "paper_training_entry"

    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason=selection["selection_reason"],
        direction_support=selection["selected_support"],
    )
    assert contract["authorized"] is False
    assert "normal_paper_trade_training_shadow_only" in normal_paper_trade_contract_reasons(contract)
    assert normal_paper_trade_observation_contract_reasons(contract) == []


def test_negative_lcb_quality_observation_cannot_authorize_a_paper_entry() -> None:
    support = _quality_observation_support(
        "long",
        expected_net=0.35,
        objective_net=-3.2,
    )

    selection = select_normal_paper_trade_side({"long": support})
    assert selection["selected"] is False
    assert selection["selected_side"] == "neutral"
    assert selection["selection_reason"] == "no_direction"


def test_unauthorized_shadow_observation_cannot_be_reused_as_entry_permission() -> None:
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason="paper_quality_observation",
        direction_support=_quality_observation_support("long", objective_net=-0.3),
    )
    contract["authorized"] = False
    contract["contract_fingerprint"] = _fingerprint(_contract_fingerprint_payload(contract))

    assert normal_paper_trade_observation_contract_reasons(contract) == []
    assert "normal_paper_trade_not_authorized" in normal_paper_trade_contract_reasons(contract)


def test_negative_lcb_cannot_authorize_positive_mean_normal_paper_entry() -> None:
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support=_support("long", expected_net=0.2, objective_net=-0.3),
    )
    assert contract == {}


def test_current_positive_edge_does_not_inherit_historical_quality_observation_cap() -> None:
    support = _quality_observation_support(
        "long",
        expected_net=0.8,
        objective_net=0.3,
    )
    support["current_edge_validated"] = True
    support["paper_quality_observation_only"] = False
    support["quant_quality_permissions"]["local_ml"].update(
        {
            "paper_execution_permission": True,
            "paper_execution_reason": ("authoritative_fee_after_quality_above_break_even"),
            "paper_execution_blockers": [],
            "paper_execution_evidence": {
                "sample_count": 20,
                "average_return": 0.2,
                "return_lcb": 0.1,
                "profit_factor": 1.5,
                "profit_factor_above_break_even": True,
            },
        }
    )

    selection = select_normal_paper_trade_side({"long": support})
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side=selection["selected_side"],
        selection_reason=selection["selection_reason"],
        direction_support=support,
    )

    assert selection["selection_reason"] == "strategy_edge_selected"
    assert contract["paper_quality_observation_only"] is False
    assert (
        contract["single_trade_risk_fraction_cap"]
        == NORMAL_PAPER_TRADE_MAX_SINGLE_TRADE_RISK_FRACTION
    )
    assert normal_paper_trade_contract_reasons(contract) == []


@pytest.mark.parametrize("legacy_version", sorted(HISTORICAL_NORMAL_PAPER_TRADE_VERSIONS))
def test_every_historical_contract_uses_one_read_only_normalization_path(
    legacy_version: str,
) -> None:
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="short",
        selection_reason="paper_quality_observation",
        direction_support=_quality_observation_support(
            "short",
            expected_net=0.8,
            objective_net=0.3,
        ),
    )
    source_cap = 0.00015
    contract["version"] = legacy_version
    contract["single_trade_risk_fraction_cap"] = source_cap
    contract["contract_fingerprint"] = _fingerprint(_contract_fingerprint_payload(contract))

    normalized = normalize_normal_paper_contract(contract)

    assert normalized["protocol_state"] == "historical_normalized"
    assert normalized["source_version"] == legacy_version
    assert normalized["version"] == NORMAL_PAPER_TRADE_VERSION
    assert normalized["single_trade_risk_fraction_cap"] == (
        NORMAL_PAPER_TRADE_MAX_SINGLE_TRADE_RISK_FRACTION
    )
    assert normalized["source_contract"]["single_trade_risk_fraction_cap"] == source_cap
    assert normal_paper_settlement_contract_reasons(contract) == []
    assert "normal_paper_trade_version_invalid" in normal_paper_trade_contract_reasons(contract)


def test_unknown_contract_version_is_not_migrated_or_authorized() -> None:
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support=_support("long", expected_net=0.2),
    )
    contract["version"] = "unregistered.normal-paper-contract"

    assert normalize_normal_paper_contract(contract) == {}
    assert normal_paper_settlement_contract_reasons(contract)
    assert normal_paper_trade_contract_reasons(contract)


def test_validated_strategy_candidate_precedes_quality_observation_candidate() -> None:
    selection = select_normal_paper_trade_side(
        {
            "long": _support("long", expected_net=0.15, objective_net=0.05),
            "short": _quality_observation_support(
                "short",
                expected_net=1.5,
                objective_net=-0.1,
            ),
        }
    )

    assert selection["selected_side"] == "long"
    assert selection["selection_reason"] == "strategy_edge_selected"


@pytest.mark.parametrize("preferred_side", ["long", "short"])
@pytest.mark.parametrize("unverified_expected", [0.35, 1.5])
def test_training_selection_prefers_verified_quality_in_either_direction(
    preferred_side: str,
    unverified_expected: float,
) -> None:
    other_side = "short" if preferred_side == "long" else "long"
    verified = _support(preferred_side, expected_net=0.35, objective_net=0.2)
    verified["paper_training_only"] = True
    unverified = _support(
        other_side,
        expected_net=unverified_expected,
        objective_net=0.1,
    )
    unverified["quant_quality_permissions"]["local_ml"]["paper_execution_permission"] = False

    selection = select_normal_paper_trade_side(
        {preferred_side: verified, other_side: unverified},
    )

    assert selection["selected_side"] == preferred_side
    assert selection["selection_reason"] == "paper_training_entry"
    contract = build_normal_paper_trade_contract(
        symbol="LIT/USDT",
        side=preferred_side,
        selection_reason=selection["selection_reason"],
        direction_support=selection["selected_support"],
    )
    assert contract["authorized"] is False
    assert "normal_paper_trade_training_shadow_only" in normal_paper_entry_contract_reasons(contract)
    assert contract["paper_training_only"] is True
    assert contract["production_permission"] is False


@pytest.mark.parametrize("quality_ready", [True, False])
@pytest.mark.parametrize("preferred_side", ["long", "short"])
def test_training_same_quality_tier_preserves_return_ranking(
    quality_ready: bool,
    preferred_side: str,
) -> None:
    other_side = "short" if preferred_side == "long" else "long"
    supports = {
        preferred_side: _support(preferred_side, expected_net=0.5, objective_net=0.1),
        other_side: _support(other_side, expected_net=0.2, objective_net=0.1),
    }
    for support in supports.values():
        support["paper_training_only"] = True
        support["quant_quality_permissions"]["local_ml"]["paper_execution_permission"] = (
            quality_ready
        )

    assert select_normal_paper_trade_side(supports)["selected_side"] == preferred_side


@pytest.mark.parametrize("preferred_side", ["long", "short"])
def test_quality_permission_flag_alone_cannot_gain_training_priority(
    preferred_side: str,
) -> None:
    other_side = "short" if preferred_side == "long" else "long"
    unverified = _support(other_side, expected_net=0.2, objective_net=0.1)
    unverified["quant_quality_permissions"]["local_ml"]["paper_execution_evidence"] = {
        "sample_count": 0
    }
    other = _support(preferred_side, expected_net=0.5, objective_net=0.1)
    other["quant_quality_permissions"]["local_ml"]["paper_execution_permission"] = False

    assert (
        select_normal_paper_trade_side(
            {preferred_side: other, other_side: unverified},
        )["selected_side"]
        == preferred_side
    )


def test_equal_training_returns_and_quality_remain_neutral() -> None:
    selection = select_normal_paper_trade_side(
        {
            side: {
                **_support(side, expected_net=0.35, objective_net=0.1),
                "paper_training_only": True,
            }
            for side in ("long", "short")
        }
    )

    assert selection["selected"] is False
    assert selection["selected_side"] == "neutral"


def test_equal_returns_do_not_erase_ordinary_entry_priority() -> None:
    restricted = _support("short", expected_net=0.35, objective_net=0.1)
    restricted["paper_training_only"] = True
    selection = select_normal_paper_trade_side(
        {
            "long": _support("long", expected_net=0.35, objective_net=0.1),
            "short": restricted,
        }
    )

    assert selection["selected_side"] == "long"
    assert selection["selection_reason"] == "strategy_edge_selected"


def test_quality_observation_rejects_excessive_loss_probability() -> None:
    support = _quality_observation_support("long", loss_probability=0.61)
    selection = select_normal_paper_trade_side({"long": support})

    assert selection["selected"] is False
    assert selection["selected_side"] == "neutral"
    assert (
        build_normal_paper_trade_contract(
            symbol="BTC/USDT",
            side="long",
            selection_reason="paper_quality_observation",
            direction_support=support,
        )
        == {}
    )


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("objective", [0.0, -0.8251118651])
def test_positive_mean_nonpositive_direction_score_cannot_create_training_order(
    side: str,
    objective: float,
) -> None:
    support = _quality_observation_support(
        side,
        expected_net=0.2665481857,
        objective_net=objective,
    )
    support["current_edge_validated"] = True
    support["loss_probability"] = 0.549535456
    selection = select_normal_paper_trade_side({side: support})

    assert selection["selected"] is False
    assert selection["selected_side"] == "neutral"
    assert "direction_support_risk_adjusted_return_not_positive" in selection["blocking_reasons"]
    contract = build_normal_paper_trade_contract(
        symbol="ALGO/USDT",
        side=side,
        selection_reason="paper_training_entry",
        direction_support={**support, "paper_training_only": True},
    )
    assert contract == {}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("expected_net_return_pct", 0.0),
        ("expected_net_return_pct", -0.01),
        ("expected_net_return_pct", float("nan")),
        ("objective_net_return_pct", None),
        ("objective_net_return_pct", float("inf")),
        ("loss_probability", 0.60001),
        ("loss_probability", -0.01),
        ("loss_probability", None),
        ("execution_cost_complete", False),
        ("strong_expert_opposition", True),
        ("prediction_horizon_minutes", 0),
        ("quant_quality_permissions", {}),
        ("quant_evidence_families", []),
    ],
)
def test_training_policy_keeps_other_entry_guards(field: str, value: object) -> None:
    support = {
        **_support("short", expected_net=0.2, objective_net=0.1),
        "paper_training_only": True,
    }
    support[field] = value
    assert select_normal_paper_trade_side({"short": support})["selected"] is False


@pytest.mark.parametrize("field", ["expected_net_return_pct", "return_lcb_pct", "loss_probability"])
@pytest.mark.parametrize("value", [None, float("nan"), float("inf")])
def test_training_rechecks_current_execution_evidence(field: str, value: object) -> None:
    selection = select_normal_paper_trade_side(
        {
            "short": {
                **_support("short", expected_net=0.2, objective_net=0.1),
                "paper_training_only": True,
            }
        },
    )
    contract = build_normal_paper_trade_contract(
        symbol="ALGO/USDT",
        side="short",
        selection_reason=selection["selection_reason"],
        direction_support=selection["selected_support"],
    )
    opportunity = {
        "expected_net_return_pct": 0.1,
        "return_lcb_pct": 0.05,
        "loss_probability": 0.5,
        "return_distribution_contract": {
            "gross_market_distribution": {"raw_expected_return_pct": 0.3},
            "objective_expected_return_pct": 0.05,
            "lower_quantile_return_pct": -0.9,
        },
    }
    opportunity[field] = value
    reconciled = reconcile_normal_paper_trade_contract(contract, opportunity)
    assert reconciled["authorized"] is False
    assert normal_paper_entry_contract_reasons(reconciled)


def test_quote_cannot_replace_frozen_direction_or_resign_invalid_permission() -> None:
    support = {
        **_support("long", expected_net=0.3, objective_net=0.15),
        "paper_training_only": True,
    }
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason="paper_training_entry",
        direction_support=support,
    )
    quote = {
        "expected_net_return_pct": 0.22,
        "return_lcb_pct": 0.04,
        "loss_probability": 0.3,
        "return_distribution_contract": {
            "gross_market_distribution": {"raw_expected_return_pct": 0.35},
            "objective_expected_return_pct": 0.04,
            "lower_quantile_return_pct": -0.1,
        },
    }
    first = reconcile_normal_paper_trade_contract(contract, quote)
    second = reconcile_normal_paper_trade_contract(first, quote)
    assert not second["authorized"]
    assert second["direction_objective_net_return_pct"] == 0.15
    assert second["reconciliation"]["reason"] == "normal_paper_trade_training_shadow_only"
    for score in (0, -0.01, 0.06):
        bad_quote = {
            **quote,
            "return_distribution_contract": {
                **quote["return_distribution_contract"],
                "objective_expected_return_pct": score,
            },
        }
        denied = reconcile_normal_paper_trade_contract(first, bad_quote)
        assert not denied["authorized"]
        assert (
            denied["reconciliation"]["reason"] == "current_execution_direction_objective_mismatch"
        )
        assert not reconcile_normal_paper_trade_contract(denied, quote)["authorized"]

    missing_objective = {
        **quote,
        "return_distribution_contract": {
            **quote["return_distribution_contract"],
            "objective_expected_return_pct": None,
        },
    }
    denied = reconcile_normal_paper_trade_contract(first, missing_objective)
    assert not denied["authorized"]
    assert not reconcile_normal_paper_trade_contract(denied, quote)["authorized"]
    for score in (-0.01, None, 0.9):
        assert not reconcile_normal_paper_trade_contract(
            {**first, "direction_objective_net_return_pct": score},
            quote,
        )["authorized"]
    historical = {**contract, "version": "2026-11-22.normal-paper-strategy-trade.v27"}
    assert normal_paper_entry_contract_reasons(historical)
    assert not normal_paper_settlement_contract_reasons(historical)


def test_previously_authorized_training_fill_can_settle_but_not_create_another_order():
    from services.normal_paper_trade import build_normal_paper_position_lifecycle

    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT", side="long", selection_reason="paper_training_entry",
        direction_support={**_support("long", expected_net=0.45), "paper_training_only": True},
    )
    assert contract["authorized"] is False
    assert not build_normal_paper_position_lifecycle(_decision({"normal_paper_trade": contract}))
    # Replay the previously signed shape, not just a corrupt fingerprint.
    contract["authorized"] = True
    contract["contract_fingerprint"] = _fingerprint(_contract_fingerprint_payload(contract))
    decision = _decision({"normal_paper_trade": contract})
    assert normal_paper_settlement_contract_reasons(contract) == []
    assert build_normal_paper_position_lifecycle(decision)["selection_reason"] == "paper_training_entry"
    assert "normal_paper_trade_training_shadow_only" in normal_paper_entry_contract_reasons(contract)
    assert attach_normal_paper_order_identity(decision, model_mode="paper", decision_id=99) == {}
    assert "normal_paper_order_identity" not in decision.raw_response


def test_existing_signed_contract_can_be_attached_to_paper_decision() -> None:
    support = _support("long", expected_net=0.2)
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support=support,
    )
    decision = _decision(
        {
            "paper_trade_selection": {
                "selection_reason": "strategy_edge_selected",
                "decision_authority": "ensemble",
            },
            "independent_direction_support": support,
            "normal_paper_trade": contract,
        }
    )

    assert ensure_normal_paper_trade_contract(decision, "paper") == contract


def test_invalid_current_contract_is_retained_as_auditable_evidence() -> None:
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="short",
        selection_reason="strategy_edge_selected",
        direction_support=_support("short", expected_net=0.2),
    )
    contract["authorized"] = False
    contract["contract_fingerprint"] = _fingerprint(_contract_fingerprint_payload(contract))
    decision = _decision(
        {
            "normal_paper_trade": contract,
            "paper_trade_selection": {},
        },
        action=Action.SHORT,
    )

    retained = ensure_normal_paper_trade_contract(decision, "paper")

    assert retained == contract
    assert decision.raw_response["normal_paper_trade"] == contract
    assert "normal_paper_trade_not_authorized" in (normal_paper_trade_contract_reasons(retained))


def test_legacy_v4_contract_is_removed_before_new_entry_authorization() -> None:
    support = _support("long", expected_net=0.2, objective_net=-0.01)
    decision = _decision(
        {
            "paper_trade_selection": {
                "selection_reason": "strategy_edge_selected",
                "decision_authority": "ensemble",
            },
            "independent_direction_support": support,
            "normal_paper_trade": build_legacy_normal_paper_v4_trade_contract(
                symbol="BTC/USDT",
                side="long",
                objective_net_return_pct=-0.01,
            ),
        }
    )

    assert ensure_normal_paper_trade_contract(decision, "paper") == {}
    assert "normal_paper_trade" not in decision.raw_response


def test_v19_entry_can_settle_but_cannot_be_retried_as_a_new_order() -> None:
    support = _support("short", expected_net=0.2, objective_net=0.1)
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="short",
        selection_reason="strategy_edge_selected",
        direction_support=support,
    )
    contract["version"] = "2026-10-21.normal-paper-strategy-trade.v19"
    contract["quant_quality_permissions"]["local_ml"]["paper_execution_permission"] = False
    contract["contract_fingerprint"] = _fingerprint(_contract_fingerprint_payload(contract))
    decision = _decision(
        {
            "normal_paper_trade": contract,
            "paper_trade_selection": {"selection_reason": "strategy_edge_selected"},
            "independent_direction_support": support,
        },
        action=Action.SHORT,
    )

    assert normal_paper_settlement_contract_reasons(contract) == []
    assert normal_paper_trade_contract_reasons(contract)
    assert ensure_normal_paper_trade_contract(decision, "paper") == {}
    assert "normal_paper_trade" not in decision.raw_response


def test_legacy_paper_identities_cannot_authorize_a_new_trade() -> None:
    for raw in (
        {"paper_training": {"authorized": True}},
        {"paper_exploration": {"authorized": True}},
        {"paper_bootstrap_canary": {"authorized": True}},
    ):
        decision = _decision(raw)
        assert ensure_normal_paper_trade_contract(decision, "paper") == {}
        assert "normal_paper_trade" not in decision.raw_response


def test_normal_paper_contract_never_attaches_to_live() -> None:
    decision = _decision(
        {
            "paper_trade_selection": {"selection_reason": "strategy_edge_selected"},
            "independent_direction_support": _support("long", expected_net=0.2),
        }
    )

    assert ensure_normal_paper_trade_contract(decision, "live") == {}
    assert "normal_paper_trade" not in decision.raw_response


def test_normal_paper_order_identity_round_trips_exact_decision() -> None:
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support=_support("long", expected_net=0.2),
    )
    decision = _decision({"normal_paper_trade": contract})

    identity = attach_normal_paper_order_identity(
        decision,
        model_mode="paper",
        decision_id=137947,
    )

    assert identity["client_order_id"] == "BBNP137947"
    assert normal_paper_decision_id_from_client_order_id("BBNP137947") == 137947
    assert normal_paper_decision_id_from_client_order_id("BBNP137947P") == 137947
    for invalid in ("BBNP137947PP", "BBNP137947X", "BBNPP", "BBNP0P"):
        assert normal_paper_decision_id_from_client_order_id(invalid) is None
    assert (
        normal_paper_order_identity_reasons(
            identity,
            decision_id=137947,
            contract=contract,
        )
        == []
    )


def test_confirmed_fill_recovery_identity_ignores_repriced_contract_but_keeps_decision_binding() -> (
    None
):
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support=_support("long", expected_net=0.2),
    )
    decision = _decision({"normal_paper_trade": contract})
    identity = attach_normal_paper_order_identity(
        decision,
        model_mode="paper",
        decision_id=137947,
    )
    repriced = reconcile_normal_paper_trade_contract(
        contract, {"expected_net_return_pct": 0.35, "return_lcb_pct": 0.3}
    )
    for invalid in (
        {},
        {**repriced, "contract_fingerprint": "invalid"},
        {**repriced, "side": "short"},
    ):
        assert normal_paper_order_identity_reasons(
            identity, decision_id=137947, contract=invalid, allow_confirmed_fill_recovery=True
        )
    assert "normal_paper_order_identity_contract_mismatch" in (
        normal_paper_order_identity_reasons(
            identity,
            decision_id=137947,
            contract=repriced,
        )
    )
    assert (
        normal_paper_order_identity_reasons(
            identity,
            decision_id=137947,
            contract=repriced,
            allow_confirmed_fill_recovery=True,
        )
        == []
    )
    assert "normal_paper_order_identity_decision_mismatch" in (
        normal_paper_order_identity_reasons(
            identity,
            decision_id=137948,
            contract=repriced,
            allow_confirmed_fill_recovery=True,
        )
    )


def test_normal_paper_order_identity_rejects_cross_decision_reuse() -> None:
    contract = build_normal_paper_trade_contract(
        symbol="BTC/USDT",
        side="long",
        selection_reason="strategy_edge_selected",
        direction_support=_support("long", expected_net=0.2),
    )
    decision = _decision({"normal_paper_trade": contract})
    identity = attach_normal_paper_order_identity(
        decision,
        model_mode="paper",
        decision_id=11,
    )

    assert "normal_paper_order_identity_decision_mismatch" in normal_paper_order_identity_reasons(
        identity,
        decision_id=12,
        contract=contract,
    )


def test_v4_contract_is_recovery_eligible_but_cannot_authorize_new_entry() -> None:
    contract = build_legacy_normal_paper_v4_trade_contract(
        symbol="BTC/USDT",
        side="long",
        objective_net_return_pct=-0.2,
    )
    identity = {
        "version": NORMAL_PAPER_ORDER_IDENTITY_VERSION,
        "decision_id": 23,
        "client_order_id": "BBNP23",
        "execution_scope": "paper_only",
        "entry_type": "normal_strategy_trade",
        "production_permission": False,
        "normal_trade_contract_fingerprint": contract["contract_fingerprint"],
    }

    assert normal_paper_settlement_contract_reasons(contract) == []
    assert "normal_paper_trade_version_invalid" in normal_paper_trade_contract_reasons(contract)
    assert (
        normal_paper_order_identity_reasons(
            identity,
            decision_id=23,
            contract=contract,
        )
        == []
    )


@pytest.mark.parametrize(
    "field", ["direction_objective_net_return_pct", "objective_net_return_pct"]
)
def test_historical_training_can_settle_but_cannot_resubmit_negative_bound(field):
    support = {**_support("short", expected_net=0.4), "paper_training_only": True}
    contract = build_normal_paper_trade_contract(
        symbol="AAVE/USDT",
        side="short",
        selection_reason="paper_training_entry",
        direction_support=support,
    )
    contract[field] = -2.3715
    contract["reconciliation"] = {
        "current": {
            "return_lcb_pct": contract["objective_net_return_pct"],
            "risk_adjusted_net_return_pct": contract["objective_net_return_pct"],
            "lower_quantile_net_return_pct": -3.0,
        }
    }
    contract["contract_fingerprint"] = _fingerprint(_contract_fingerprint_payload(contract))
    assert not normal_paper_settlement_contract_reasons(contract)
    assert normal_paper_trade_contract_reasons(contract)
    assert normal_paper_entry_contract_reasons(contract)
