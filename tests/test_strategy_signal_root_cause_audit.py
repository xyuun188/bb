from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

import services.strategy_signal_root_cause_audit as root_cause_module
from services.production_trade_gate import PRODUCTION_TRADE_GATE_VERSION
from services.strategy_signal_root_cause_audit import StrategySignalRootCauseAuditService
from services.trade_execution_contract import build_live_rules_canary_entry_contract
from tests.paper_canary_fixtures import complete_paper_canary_raw


def _provenance() -> dict[str, object]:
    return {
        "source": "test_distribution",
        "observation_window": "test_window",
        "sample_count": 3,
        "generated_at": "2026-07-12T00:00:00+00:00",
        "strategy_version": "test-v1",
        "fallback_reason": "",
    }


def _decision(*, complete: bool) -> SimpleNamespace:
    provenance = _provenance()
    return SimpleNamespace(
        action="long",
        symbol="BTC/USDT",
        created_at=datetime(2026, 7, 12, tzinfo=UTC),
        raw_llm_response={
            "live_ml_profit_contract": {
                "eligible": complete,
                "expected_net_return_pct": 0.8,
                "return_lcb_pct": 0.2,
                "production_source_count": 3,
                "position_size_pct": 0.12,
                "policy_provenance": provenance,
            },
            "opportunity_score": {
                "production_eligible": complete,
                "policy_provenance": provenance,
                "execution_cost": {
                    "production_eligible": complete,
                    "total_pct": 0.08,
                    "policy_provenance": provenance,
                },
            },
            "profit_risk_sizing": {
                "production_eligible": complete,
                "risk_budget_usdt": 3.0,
                "planned_stressed_loss_usdt": 2.4,
                "stressed_loss_fraction": 0.02,
                "target_notional_usdt": 150.0,
                "final_notional_usdt": 120.0,
                "policy_provenance": provenance,
            },
        },
    )


def test_complete_return_contract_has_no_root_cause() -> None:
    report = StrategySignalRootCauseAuditService().summarize(
        decisions=[_decision(complete=True)],
        shadows=[],
        ml_status={"status": "ready", "live_ml_ready": True},
    )

    assert report["status"] == "ok"
    assert report["live_ml_ready_count"] == 1
    assert report["root_causes"] == []


def test_incomplete_cost_and_risk_budget_are_reported_without_mutation() -> None:
    decision = _decision(complete=True)
    decision.raw_llm_response["opportunity_score"]["execution_cost"] = {}
    decision.raw_llm_response["profit_risk_sizing"] = {}
    report = StrategySignalRootCauseAuditService().summarize(
        decisions=[decision],
        shadows=[SimpleNamespace(missed_opportunity=True)],
        ml_status={"status": "degraded", "live_ml_ready": False},
    )

    assert report["status"] == "warning"
    assert report["can_force_open"] is False
    assert report["can_override_thresholds"] is False
    assert report["contract_blocker_counts"]["live_execution_cost_incomplete"] == 1
    assert report["contract_blocker_counts"]["dynamic_risk_budget_ineligible"] == 1
    assert report["shadow_missed_opportunity"]["can_authorize_entry"] is False


def test_positive_expectation_without_provenance_fails_closed() -> None:
    decision = _decision(complete=True)
    decision.raw_llm_response["live_ml_profit_contract"]["policy_provenance"] = {}
    report = StrategySignalRootCauseAuditService().summarize(
        decisions=[decision], shadows=[], ml_status={}
    )

    assert report["live_ml_ready_count"] == 0
    assert report["contract_blocker_counts"]["live_ml_profit_contract_provenance_incomplete"] == 1


def _live_rules_canary_decision() -> SimpleNamespace:
    provenance = _provenance()
    raw = {
        "production_trade_gate": {
            "version": PRODUCTION_TRADE_GATE_VERSION,
            "mode": "live_rules_canary",
            "can_trade": True,
            "decision_authority": "rules",
            "model_can_influence": False,
            "risk": {"max_notional_usdt": 10.0},
        },
        "live_rules_canary_signal": {
            "version": "test-rules-canary-signal",
            "execution_scope": "live_rules_canary",
            "decision_authority": "rules",
            "model_can_influence": False,
            "production_eligible": True,
            "action": "long",
            "policy_provenance": provenance,
        },
        "model_shadow_decision": {
            "action": "short",
            "observation_only": True,
            "can_authorize_entry": False,
            "can_change_size_or_leverage": False,
        },
        "opportunity_score": {
            "production_eligible": False,
            "execution_cost": {
                "production_eligible": True,
                "order_size_complete": True,
                "order_notional_usdt": 8.0,
                "total_pct": 0.08,
                "policy_provenance": provenance,
            },
        },
        "profit_risk_sizing": {
            "contract_version": "test-rules-canary-sizing",
            "contract_lifecycle": "live_rules_canary",
            "execution_scope": "live_rules_canary",
            "production_permission": True,
            "decision_authority": "rules",
            "model_can_influence": False,
            "production_eligible": True,
            "risk_budget_usdt": 0.5,
            "planned_stressed_loss_usdt": 0.16,
            "stressed_loss_fraction": 0.02,
            "target_notional_usdt": 8.0,
            "target_inst_id": "BTC-USDT-SWAP",
            "target_price": 100.0,
            "selected_contract_spec": {
                "ctVal": "0.01",
                "ctMult": "1",
                "minSz": "1",
                "lotSz": "1",
            },
            "exchange_minimum_order": {
                "production_eligible": True,
                "minimum_notional_usdt": 1.0,
            },
            "exchange_min_notional_usdt": 1.0,
            "final_notional_usdt": 8.0,
            "final_margin_usdt": 8.0,
            "final_leverage": 1.0,
            "leverage_tier_selection": {"production_eligible": True},
            "policy_provenance": provenance,
        },
    }
    contract, reasons = build_live_rules_canary_entry_contract(raw)
    assert reasons == []
    raw["live_rules_canary_contract"] = contract
    return SimpleNamespace(
        action="long",
        symbol="BTC/USDT",
        created_at=datetime(2026, 7, 23, tzinfo=UTC),
        raw_llm_response=raw,
    )


def test_complete_paper_canary_is_a_ready_entry_not_a_production_gap() -> None:
    decision = SimpleNamespace(
        action="long",
        symbol="BTC/USDT",
        created_at=datetime(2026, 7, 17, tzinfo=UTC),
        raw_llm_response=complete_paper_canary_raw(),
    )

    report = StrategySignalRootCauseAuditService().summarize(
        decisions=[decision],
        shadows=[],
        ml_status={"status": "canary"},
    )

    assert report["status"] == "ok"
    assert report["entry_contract_ready_count"] == 1
    assert report["historical_entry_contracts"]["paper_bootstrap_canary"]["ready_count"] == 1
    assert report["live_ml_ready_count"] == 0
    assert report["contract_blocker_counts"] == {}


def test_complete_live_rules_canary_is_reported_in_its_own_lifecycle() -> None:
    report = StrategySignalRootCauseAuditService().summarize(
        decisions=[_live_rules_canary_decision()],
        shadows=[],
        ml_status={"status": "shadow", "live_ml_ready": False},
    )

    assert report["status"] == "ok"
    assert report["entry_contract_ready_count"] == 1
    assert report["live_rules_canary_entry_count"] == 1
    assert report["live_rules_canary_ready_count"] == 1
    assert report["live_rules_canary_blocked_count"] == 0
    assert report["live_ml_ready_count"] == 0
    assert report["contract_blocker_counts"] == {}


def test_root_cause_display_is_bounded_but_raw_counts_are_preserved(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        root_cause_module,
        "validate_entry_execution_contract",
        lambda _raw, **_kwargs: (None, [f"reason_{index}" for index in range(20)]),
    )
    report = StrategySignalRootCauseAuditService().summarize(
        decisions=[_decision(complete=True)],
        shadows=[],
        ml_status={},
    )

    assert len(report["root_causes"]) == root_cause_module.ROOT_CAUSE_DISPLAY_LIMIT
    assert report["root_cause_total_count"] == 20
    assert report["root_cause_overflow_count"] == 8
    assert len(report["contract_blocker_counts"]) == 20


def test_pre_sizing_native_fact_block_is_not_reported_as_sizing_contract_failure() -> None:
    decision = SimpleNamespace(
        action="short",
        symbol="F/USDT",
        created_at=datetime(2026, 9, 20, tzinfo=UTC),
        was_executed=False,
        execution_reason=(
            "Authoritative pre-order execution facts are incomplete; entry fails closed: "
            "okx_private_entry_instrument_unavailable"
        ),
        raw_llm_response={
            "normal_paper_trade": {"version": "incomplete-before-sizing"},
            "profit_risk_sizing": {},
        },
    )

    report = StrategySignalRootCauseAuditService().summarize(
        decisions=[decision],
        shadows=[],
        ml_status={},
    )

    assert report["status"] == "warning"
    assert report["contract_validation_entry_count"] == 0
    assert report["pre_sizing_guard_blocked_count"] == 1
    assert report["pre_sizing_blocker_counts"] == {"okx_private_entry_instrument_unavailable": 1}
    assert report["contract_blocker_counts"] == {}
    assert report["normal_paper_blocked_count"] == 0


def _economic_rejection() -> SimpleNamespace:
    reason = (
        "positive_fee_after_return_missing,"
        "normal_paper_size_aware_no_positive_expected_net_at_exchange_minimum,"
        "normal_paper_expected_net_not_positive_after_size_cost"
    )
    return SimpleNamespace(
        action="short",
        was_executed=False,
        execution_reason=f"Normal paper risk budget is not eligible: {reason}.",
        raw_llm_response={
            "normal_paper_trade": {"version": "normal-paper"},
            "profit_risk_sizing": {
                "contract_lifecycle": "normal_paper_trade",
                "production_eligible": False,
                "final_notional_usdt": 0.0,
                "expected_net_return_pct": -0.08,
                "reason": reason,
            },
        },
    )


def test_nonpositive_economic_refusal_is_not_an_execution_contract_gap() -> None:
    report = StrategySignalRootCauseAuditService().summarize(
        decisions=[_economic_rejection()],
        shadows=[],
        ml_status={},
    )
    assert report["status"] == "ok"
    assert report["contract_validation_entry_count"] == 0
    assert report["economic_guard_blocked_count"] == 1
    assert report["normal_paper_blocked_count"] == 1
    assert report["entry_contract_ready_count"] == 0
    assert report["contract_blocker_counts"] == {}


@pytest.mark.parametrize(
    "field,value",
    [
        ("was_executed", True),
        ("expected_net_return_pct", 0.1),
        ("expected_net_return_pct", float("nan")),
        ("final_notional_usdt", 1.0),
        ("reason", "native_exchange_contract_missing"),
    ],
)
def test_economic_refusal_never_masks_execution_or_incomplete_evidence(field, value) -> None:
    decision = _economic_rejection()
    if field == "was_executed":
        decision.was_executed = value
    else:
        decision.raw_llm_response["profit_risk_sizing"][field] = value
    report = StrategySignalRootCauseAuditService().summarize(
        decisions=[decision],
        shadows=[],
        ml_status={},
    )
    assert report["status"] == "warning"
    assert report["economic_guard_blocked_count"] == 0
    assert report["contract_validation_entry_count"] == 1
    assert report["contract_blocker_counts"]


def _observation_only_rejection() -> SimpleNamespace:
    return SimpleNamespace(
        action="short",
        was_executed=False,
        execution_reason=(
            "该币种仅用于扩大市场观察覆盖，未通过交易候选质量层；分析结果不能进入开仓执行链路。"
        ),
        raw_llm_response={
            "market_analysis_only": True,
            "market_analysis_only_contract": {
                "selected_for_market_analysis": True,
                "entry_permission": False,
                "reason": "okx_private_entry_instrument_probe_deferred",
            },
            "entry_permission": {"granted": False},
            "normal_paper_trade": {"authorized": False},
        },
    )


def test_observation_veto_is_counted_separately_from_execution_contract_gaps() -> None:
    decision = _observation_only_rejection()
    report = StrategySignalRootCauseAuditService().summarize(
        decisions=[decision, _decision(complete=True)],
        shadows=[],
        ml_status={},
    )

    assert report["status"] == "ok"
    assert report["entry_decision_count"] == 2
    assert report["observation_only_entry_count"] == 1
    assert report["observation_only_reason_counts"] == {
        "okx_private_entry_instrument_probe_deferred": 1
    }
    assert report["contract_validation_entry_count"] == 1
    assert report["entry_contract_ready_count"] == 1
    assert report["normal_paper_entry_count"] == 0
    assert report["contract_blocker_counts"] == {}
    assert decision.raw_llm_response["entry_permission"]["granted"] is False


@pytest.mark.parametrize(
    "path,value",
    [
        (("was_executed",), True),
        (("was_executed",), None),
        (("execution_reason",), "Normal paper trade contract is invalid."),
        (("market_analysis_only",), False),
        (("market_analysis_only_contract",), {}),
        (("market_analysis_only_contract", "selected_for_market_analysis"), False),
        (("market_analysis_only_contract", "entry_permission"), True),
        (("market_analysis_only_contract", "promoted_for_execution"), True),
        (("market_analysis_only_contract", "reason"), ""),
        (("market_analysis_only_contract", "reason"), {}),
        (("entry_permission",), {}),
        (("entry_permission", "granted"), True),
        (("profit_risk_sizing",), {"final_notional_usdt": 15.0}),
        (("profit_risk_sizing",), False),
        (("profit_risk_sizing",), []),
    ],
)
def test_observation_veto_never_masks_executed_promoted_or_unproven_entries(path, value):
    decision = _observation_only_rejection()
    if path[0] in {"was_executed", "execution_reason"}:
        setattr(decision, path[0], value)
    elif len(path) == 1:
        decision.raw_llm_response[path[0]] = value
    else:
        decision.raw_llm_response[path[0]][path[1]] = value

    report = StrategySignalRootCauseAuditService().summarize(
        decisions=[decision],
        shadows=[],
        ml_status={},
    )

    assert report["status"] == "warning"
    assert report["observation_only_entry_count"] == 0
    assert report["contract_validation_entry_count"] == 1
    assert report["entry_contract_ready_count"] == 0
    assert report["contract_blocker_counts"]


_TRAINING_REFUSALS = [
    (
        "paper_training_same_side_capacity_full",
        "同方向训练仓位已达上限，本次模拟训练信号继续用于观察。",
    ),
    ("paper_training_review_capacity_full", "持仓复盘名额已满，本次模拟训练信号继续用于观察。"),
    (
        "paper_training_order_value_below_minimum",
        "模拟训练单的预计费后收益未达到最低价值，本次信号保留为观察。",
    ),
]


def _training_refusal(code, reason):
    capacity_block = code != "paper_training_order_value_below_minimum"
    return SimpleNamespace(
        action="short",
        was_executed=False,
        execution_reason=reason,
        raw_llm_response={
            "normal_paper_trade": {"version": "normal-paper"},
            "profit_risk_sizing": {
                "contract_lifecycle": "normal_paper_trade",
                "execution_scope": "paper_only",
                "production_eligible": False,
                "final_notional_usdt": 0.0,
                "position_size_pct": 0.0,
                "reason": code,
                "paper_training_order_economics": {"passed": capacity_block},
                "paper_training_review_capacity": {
                    "passed": not capacity_block,
                    "block_reason": code if capacity_block else None,
                },
            },
            "decision_state_machine": {
                "current_stage": "risk_check",
                "current_status": "skipped",
                "last_reason": reason,
                "stages": [{"stage": "risk_check", "status": "skipped", "reason": reason}],
            },
        },
    )


def test_local_rejected_execution_placeholder_stays_a_normal_refusal():
    decision = _training_refusal(*_TRAINING_REFUSALS[0])
    decision.raw_llm_response["execution_result"] = {
        "order_id": "rejected",
        "status": "rejected",
        "exchange_confirmed": False,
        "quantity": 0.0,
        "price": 0.0,
        "raw_response": {"error": "blocked before submit"},
    }

    report = StrategySignalRootCauseAuditService().summarize(
        decisions=[decision], shadows=[], ml_status={}
    )

    assert report["status"] == "ok"
    assert report["training_guard_blocked_count"] == 1
    assert report["contract_validation_entry_count"] == 0
    assert report["contract_blocker_counts"] == {}


@pytest.mark.parametrize(
    "refusal_factory",
    [
        lambda: _economic_rejection(),
        lambda: _training_refusal(*_TRAINING_REFUSALS[0]),
        lambda: _exchange_capacity_refusal(),
        lambda: _environment_recheck_refusal(),
        lambda: _observation_only_rejection(),
    ],
    ids=["economics", "training", "zero-capacity", "environment", "observation"],
)
@pytest.mark.parametrize(
    "execution_evidence",
    [
        {"status": "submitted"},
        {"order_id": "local-1", "status": "rejected"},
        {"exchange_order_id": "exchange-1", "status": "rejected"},
        {"status": "filled", "quantity": 0.0},
        {"status": "rejected", "filled": 1.0},
        {"status": "rejected", "exchange_confirmed": True},
    ],
    ids=["submitted", "local-id", "exchange-id", "filled-status", "fill-quantity", "confirmed"],
)
def test_refusal_classification_never_hides_conflicting_execution_evidence(
    refusal_factory, execution_evidence
):
    decision = refusal_factory()
    decision.raw_llm_response["execution_result"] = execution_evidence
    report = StrategySignalRootCauseAuditService().summarize(
        decisions=[decision], shadows=[], ml_status={}
    )

    assert report["status"] == "warning"
    assert report["contract_validation_entry_count"] == 1
    assert report["contract_blocker_counts"] == {"execution_result_conflicts_with_refusal": 1}
    assert report["normal_paper_blocked_count"] == 0
    assert report["training_guard_blocked_count"] == 0
    assert report["economic_guard_blocked_count"] == 0
    assert report["observation_only_entry_count"] == 0


@pytest.mark.parametrize("code,reason", _TRAINING_REFUSALS)
def test_training_refusals_are_counted_without_execution_contract_gaps(code, reason):
    decision = _training_refusal(code, reason)
    report = StrategySignalRootCauseAuditService().summarize(
        decisions=[decision], shadows=[], ml_status={}
    )
    assert report["status"] == "ok"
    assert report["training_guard_blocked_count"] == 1
    assert report["training_guard_blocker_counts"] == {code: 1}
    assert report["contract_validation_entry_count"] == 0
    assert report["entry_contract_ready_count"] == 0
    assert report["normal_paper_blocked_count"] == 1
    assert report["contract_blocker_counts"] == {}
    assert decision.was_executed is False


@pytest.mark.parametrize("code,reason", _TRAINING_REFUSALS)
@pytest.mark.parametrize(
    "corruption",
    [
        "executed",
        "unknown_execution",
        "positive_notional",
        "missing_notional",
        "positive_position",
        "eligible",
        "live",
        "other_lifecycle",
        "wrong_reason",
        "wrong_stage",
        "stage_reason",
        "submitted",
        "missing_declared",
        "guard_passed",
    ],
)
def test_training_refusal_does_not_hide_execution_or_conflicting_evidence(code, reason, corruption):
    decision = _training_refusal(code, reason)
    raw = decision.raw_llm_response
    sizing = raw["profit_risk_sizing"]
    machine = raw["decision_state_machine"]
    if corruption == "executed":
        decision.was_executed = True
    elif corruption == "unknown_execution":
        decision.was_executed = None
    elif corruption == "positive_notional":
        sizing["final_notional_usdt"] = 1.0
    elif corruption == "missing_notional":
        sizing.pop("final_notional_usdt")
    elif corruption == "positive_position":
        sizing["position_size_pct"] = 0.01
    elif corruption == "eligible":
        sizing["production_eligible"] = True
    elif corruption == "live":
        sizing["execution_scope"] = "live"
    elif corruption == "other_lifecycle":
        sizing["contract_lifecycle"] = "live_ml"
    elif corruption == "wrong_reason":
        decision.execution_reason = "Order submitted"
    elif corruption == "wrong_stage":
        machine["current_stage"] = "exchange_submit"
    elif corruption == "stage_reason":
        machine["last_reason"] = "different reason"
    elif corruption == "submitted":
        machine["stages"].append({"stage": "exchange_submit", "status": "completed"})
    elif corruption == "missing_declared":
        sizing["reason"] = "native_exchange_contract_missing"
    elif code == "paper_training_order_value_below_minimum":
        sizing["paper_training_order_economics"]["passed"] = True
    else:
        sizing["paper_training_review_capacity"]["passed"] = True
    report = StrategySignalRootCauseAuditService().summarize(
        decisions=[decision], shadows=[], ml_status={}
    )
    assert report["status"] == "warning"
    assert report["training_guard_blocked_count"] == 0
    assert report["contract_validation_entry_count"] == 1
    assert report["contract_blocker_counts"]


def _exchange_capacity_refusal():
    reason = (
        "动态费后收益风险预算生成失败，本次 entry 失败关闭："
        "OKX 账户当前该合约方向最大可开数量为 0 张，未提交订单；"
        "系统将自动复查额度，不影响其他合约或方向。"
    )
    return SimpleNamespace(
        action="long",
        was_executed=False,
        execution_reason=reason,
        raw_llm_response={
            "decision_state_machine": {
                "current_stage": "risk_check",
                "current_status": "failed",
                "last_reason": reason,
                "last_reason_code": "RISK_CAPACITY",
                "stages": [{"stage": "risk_check", "status": "failed", "reason": reason}],
            }
        },
    )


def test_exchange_zero_capacity_is_reported_as_pre_sizing_refusal():
    report = StrategySignalRootCauseAuditService().summarize(
        decisions=[_exchange_capacity_refusal()],
        shadows=[],
        ml_status={},
    )
    assert report["status"] == "warning"
    assert report["pre_sizing_blocker_counts"] == {"okx_account_max_open_zero": 1}
    assert report["contract_validation_entry_count"] == 0
    assert report["contract_blocker_counts"] == {}


@pytest.mark.parametrize(
    "corruption",
    [
        "executed",
        "unknown",
        "sizing",
        "wrong_stage",
        "reason",
        "code",
        "submitted",
    ],
)
def test_exchange_zero_capacity_classification_requires_terminal_unsubmitted_record(corruption):
    decision = _exchange_capacity_refusal()
    raw = decision.raw_llm_response
    machine = raw["decision_state_machine"]
    if corruption == "executed":
        decision.was_executed = True
    elif corruption == "unknown":
        decision.was_executed = None
    elif corruption == "sizing":
        raw["profit_risk_sizing"] = {"final_notional_usdt": 100}
    elif corruption == "wrong_stage":
        machine["current_stage"] = "exchange_submit"
    elif corruption == "reason":
        machine["last_reason"] = "different reason"
    elif corruption == "code":
        machine["last_reason_code"] = "SIGNAL_ENTRY"
    elif corruption == "submitted":
        machine["stages"].append({"stage": "exchange_submit"})
    report = StrategySignalRootCauseAuditService().summarize(
        decisions=[decision],
        shadows=[],
        ml_status={},
    )
    assert report["pre_sizing_guard_blocked_count"] == 0
    assert report["contract_validation_entry_count"] == 1
    assert report["contract_blocker_counts"]


def _environment_recheck_refusal():
    reason = (
        "OKX 模拟合约复核未通过（okx_entry_live_execution_environment_incompatible: "
        "environment_price_missing, execution_ticker_quote_incomplete），本次未提交订单。"
    )
    return SimpleNamespace(
        action="long",
        was_executed=False,
        execution_reason=reason,
        raw_llm_response={
            "market_entry_instrument_recheck": {
                "mode": "paper",
                "available": False,
                "source": "okx_private_account_and_live_execution_environment",
                "reason": "okx_entry_live_execution_environment_incompatible",
                "environment_compatibility_blockers": [
                    "environment_price_missing",
                    "execution_ticker_quote_incomplete",
                ],
            },
            "decision_state_machine": {
                "current_stage": "risk_check",
                "current_status": "skipped",
                "last_reason": reason,
                "stages": [{"stage": "risk_check", "status": "skipped", "reason": reason}],
            },
        },
    )


def test_environment_recheck_refusal_keeps_market_evidence_warning():
    report = StrategySignalRootCauseAuditService().summarize(
        decisions=[_environment_recheck_refusal()],
        shadows=[],
        ml_status={},
    )
    assert report["status"] == "warning"
    assert report["pre_sizing_blocker_counts"] == {
        "okx_entry_live_execution_environment_incompatible": 1,
    }
    assert report["contract_validation_entry_count"] == 0
    assert report["contract_blocker_counts"] == {}
    assert report["can_force_open"] is False


@pytest.mark.parametrize(
    "corruption",
    [
        "executed",
        "unknown",
        "sizing",
        "stage",
        "reason",
        "submitted",
        "missing_probe",
        "available",
        "mode",
        "source",
        "probe_reason",
        "blockers",
    ],
)
def test_environment_recheck_never_masks_execution_or_unproven_refusal(corruption):
    decision = _environment_recheck_refusal()
    raw = decision.raw_llm_response
    machine = raw["decision_state_machine"]
    probe = raw["market_entry_instrument_recheck"]
    if corruption == "executed":
        decision.was_executed = True
    elif corruption == "unknown":
        decision.was_executed = None
    elif corruption == "sizing":
        raw["profit_risk_sizing"] = {"final_notional_usdt": 100}
    elif corruption == "stage":
        machine["current_stage"] = "exchange_submit"
    elif corruption == "reason":
        machine["last_reason"] = "different reason"
    elif corruption == "submitted":
        machine["stages"].append({"stage": "exchange_submit"})
    elif corruption == "missing_probe":
        raw.pop("market_entry_instrument_recheck")
    elif corruption == "available":
        probe["available"] = True
    elif corruption == "mode":
        probe["mode"] = "live"
    elif corruption == "source":
        probe["source"] = "unverified"
    elif corruption == "probe_reason":
        probe["reason"] = "unknown"
    elif corruption == "blockers":
        probe["environment_compatibility_blockers"] = []
    report = StrategySignalRootCauseAuditService().summarize(
        decisions=[decision],
        shadows=[],
        ml_status={},
    )
    assert report["pre_sizing_guard_blocked_count"] == 0
    assert report["contract_validation_entry_count"] == 1
    assert report["contract_blocker_counts"]
