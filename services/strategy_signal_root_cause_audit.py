"""Read-only root-cause audit for lifecycle-specific entry contracts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from math import isfinite
from types import SimpleNamespace
from typing import Any

from sqlalchemy import select

from db.session import get_session_ctx
from models.decision import AIDecision
from models.learning import ShadowBacktest
from services.ml_signal_service import MLSignalService
from services.trade_execution_contract import (
    entry_contract_lifecycle,
    validate_entry_execution_contract,
)

ENTRY_ACTIONS = {"long", "short", "open_long", "open_short", "buy", "sell"}
ROOT_CAUSE_DISPLAY_LIMIT = 12


class StrategySignalRootCauseAuditService:
    """Explain return, cost, risk-budget and provenance gaps without mutation."""

    def __init__(
        self,
        *,
        lookback_hours: int = 24,
        limit: int = 500,
        ml_status_provider: Callable[[], dict[str, Any]] | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.lookback_hours = max(1, int(lookback_hours or 24))
        self.limit = max(1, min(int(limit or 500), 2000))
        self._ml_status_provider = ml_status_provider or MLSignalService().status
        self._now = now or (lambda: datetime.now(UTC))

    async def report(self) -> dict[str, Any]:
        since = self._now()
        if since.tzinfo is None:
            since = since.replace(tzinfo=UTC)
        since = (since.astimezone(UTC) - timedelta(hours=self.lookback_hours)).replace(tzinfo=None)
        async with get_session_ctx() as session:
            decision_result = await session.execute(
                select(
                    AIDecision.id,
                    AIDecision.symbol,
                    AIDecision.action,
                    AIDecision.created_at,
                    AIDecision.was_executed,
                    AIDecision.execution_reason,
                    AIDecision.decision_learning_snapshot.label("raw_llm_response"),
                )
                .where(
                    AIDecision.created_at >= since,
                    AIDecision.decision_learning_snapshot_version >= 1,
                )
                .order_by(AIDecision.created_at.desc())
                .limit(self.limit)
            )
            shadow_result = await session.execute(
                select(
                    ShadowBacktest.id,
                    ShadowBacktest.missed_opportunity,
                )
                .where(
                    ShadowBacktest.created_at >= since,
                    ShadowBacktest.status == "completed",
                    ShadowBacktest.training_feature_snapshot_version >= 1,
                )
                .order_by(ShadowBacktest.created_at.desc())
                .limit(self.limit)
            )
            decisions = [SimpleNamespace(**dict(row)) for row in decision_result.mappings().all()]
            shadows = [SimpleNamespace(**dict(row)) for row in shadow_result.mappings().all()]
        try:
            ml_status = self._ml_status_provider()
        except Exception as exc:  # pragma: no cover
            ml_status = {"available": False, "status": "error", "error": str(exc)[:180]}
        return self.summarize(decisions=decisions, shadows=shadows, ml_status=ml_status)

    def summarize(
        self,
        *,
        decisions: list[AIDecision],
        shadows: list[ShadowBacktest],
        ml_status: dict[str, Any],
    ) -> dict[str, Any]:
        entries = [row for row in decisions if str(row.action or "").lower() in ENTRY_ACTIONS]
        blocker_counts: Counter[str] = Counter()
        lifecycle_blocker_counts: Counter[tuple[str, str]] = Counter()
        observation_only_counts: Counter[str] = Counter()
        pre_sizing_blocker_counts: Counter[str] = Counter()
        economic_blocker_counts: Counter[str] = Counter()
        training_guard_counts: Counter[str] = Counter()
        expected_returns: list[float] = []
        return_lcbs: list[float] = []
        ready_count = 0
        lifecycle_counts: Counter[str] = Counter()
        lifecycle_ready_counts: Counter[str] = Counter()
        for row in entries:
            raw = _safe_dict(getattr(row, "raw_llm_response", None))
            execution_conflict = _execution_evidence_conflict(row, raw)
            if execution_conflict is not None:
                lifecycle = entry_contract_lifecycle(raw)
                blocker_counts[execution_conflict] += 1
                lifecycle_blocker_counts[(lifecycle, execution_conflict)] += 1
                continue
            observation_only_reason = _observation_only_guard_blocker(row, raw)
            if observation_only_reason is not None:
                observation_only_counts[observation_only_reason] += 1
                continue
            pre_sizing_blocker = _pre_sizing_guard_blocker(row, raw)
            if pre_sizing_blocker is not None:
                pre_sizing_blocker_counts[pre_sizing_blocker] += 1
                continue
            lifecycle = entry_contract_lifecycle(raw)
            lifecycle_counts[lifecycle] += 1
            training_guard = _training_sizing_guard_blocker(row, raw)
            if training_guard is not None:
                training_guard_counts[training_guard] += 1
                continue
            economic_blocker = _economic_sizing_guard_blocker(row, raw)
            if economic_blocker is not None:
                economic_blocker_counts[economic_blocker] += 1
                continue
            if lifecycle == "live_ml":
                policy = _safe_dict(raw.get("live_ml_profit_contract"))
                expected = _maybe_float(policy.get("expected_net_return_pct"))
                lcb = _maybe_float(policy.get("return_lcb_pct"))
                if expected is not None:
                    expected_returns.append(expected)
                if lcb is not None:
                    return_lcbs.append(lcb)
            _, reasons = validate_entry_execution_contract(
                raw,
                allow_historical_settlement=True,
            )
            blocker_counts.update(reasons)
            for reason in reasons:
                lifecycle_blocker_counts[(lifecycle, reason)] += 1
            if not reasons:
                ready_count += 1
                lifecycle_ready_counts[lifecycle] += 1

        causes = []
        for code, count in blocker_counts.most_common(ROOT_CAUSE_DISPLAY_LIMIT):
            lifecycle_scope = {
                lifecycle: scoped_count
                for (lifecycle, reason), scoped_count in lifecycle_blocker_counts.items()
                if reason == code
            }
            causes.append(
                {
                    "code": code,
                    "severity": "warning",
                    "count": count,
                    "message": _cause_message(code),
                    "lifecycle_scope": lifecycle_scope,
                }
            )
        ml_readiness = _safe_dict(ml_status.get("readiness"))
        shadow_missed_count = sum(
            bool(getattr(row, "missed_opportunity", False)) for row in shadows
        )
        return {
            "status": "warning" if causes or pre_sizing_blocker_counts else "ok",
            "summary": (
                "交易执行契约存在缺陷。"
                if causes
                else "开仓在仓位计算前被权威事实校验阻断。"
                if pre_sizing_blocker_counts
                else "模拟训练候选因容量或最低费后收益限制保留观察，未提交订单。"
                if training_guard_counts
                else "扣费后预期收益不为正，已拒绝开仓。"
                if economic_blocker_counts
                else "执行契约检查通过；仅观察记录已单独统计，未进入下单。"
                if observation_only_counts
                else "审计窗口内的交易执行契约完整。"
            ),
            "audit_only": True,
            "read_only": True,
            "live_entry_mutation": False,
            "live_sizing_mutation": False,
            "live_leverage_mutation": False,
            "can_force_open": False,
            "can_override_thresholds": False,
            "can_change_ml_readiness": False,
            "can_bypass_risk_controls": False,
            "entry_decision_count": len(entries),
            "contract_validation_entry_count": (
                len(entries)
                - sum(observation_only_counts.values())
                - sum(pre_sizing_blocker_counts.values())
                - sum(economic_blocker_counts.values())
                - sum(training_guard_counts.values())
            ),
            "observation_only_entry_count": sum(observation_only_counts.values()),
            "observation_only_reason_counts": dict(observation_only_counts),
            "pre_sizing_guard_blocked_count": sum(pre_sizing_blocker_counts.values()),
            "pre_sizing_blocker_counts": dict(pre_sizing_blocker_counts),
            "economic_guard_blocked_count": sum(economic_blocker_counts.values()),
            "economic_guard_blocker_counts": dict(economic_blocker_counts),
            "training_guard_blocked_count": sum(training_guard_counts.values()),
            "training_guard_blocker_counts": dict(training_guard_counts),
            "entry_contract_ready_count": ready_count,
            "high_quality_entry_count": lifecycle_ready_counts["live_ml"],
            "live_ml_ready_count": lifecycle_ready_counts["live_ml"],
            "live_ml_blocked_count": (
                lifecycle_counts["live_ml"] - lifecycle_ready_counts["live_ml"]
            ),
            "live_rules_canary_entry_count": lifecycle_counts["live_rules_canary"],
            "live_rules_canary_ready_count": lifecycle_ready_counts["live_rules_canary"],
            "live_rules_canary_blocked_count": (
                lifecycle_counts["live_rules_canary"] - lifecycle_ready_counts["live_rules_canary"]
            ),
            "normal_paper_entry_count": lifecycle_counts["normal_paper_trade"],
            "normal_paper_ready_count": lifecycle_ready_counts["normal_paper_trade"],
            "normal_paper_blocked_count": (
                lifecycle_counts["normal_paper_trade"]
                - lifecycle_ready_counts["normal_paper_trade"]
            ),
            "historical_entry_contracts": {
                lifecycle: {
                    "entry_count": lifecycle_counts[lifecycle],
                    "ready_count": lifecycle_ready_counts[lifecycle],
                    "blocked_count": (
                        lifecycle_counts[lifecycle] - lifecycle_ready_counts[lifecycle]
                    ),
                }
                for lifecycle in (
                    "paper_bootstrap_canary",
                    "paper_training",
                    "paper_exploration",
                )
            },
            "entry_contract_lifecycle_counts": dict(lifecycle_counts),
            "contract_blocker_counts": dict(blocker_counts),
            "root_cause_display_limit": ROOT_CAUSE_DISPLAY_LIMIT,
            "root_cause_total_count": len(blocker_counts),
            "root_cause_overflow_count": max(
                len(blocker_counts) - ROOT_CAUSE_DISPLAY_LIMIT,
                0,
            ),
            "lifecycle_blocker_counts": {
                lifecycle: {
                    reason: count
                    for (scoped_lifecycle, reason), count in lifecycle_blocker_counts.items()
                    if scoped_lifecycle == lifecycle
                }
                for lifecycle in sorted(
                    {scoped_lifecycle for scoped_lifecycle, _ in lifecycle_blocker_counts}
                )
            },
            "expected_net_return_distribution": _distribution(expected_returns),
            "return_lcb_distribution": _distribution(return_lcbs),
            "ml": {
                "status": ml_status.get("status") or "unknown",
                "live_ml_ready": bool(ml_status.get("live_ml_ready")),
                "readiness": ml_readiness,
            },
            "server_profit": {"diagnostic_only": True},
            "shadow_missed_opportunity": {
                "missed_count": shadow_missed_count,
                "observation_only": True,
                "can_authorize_entry": False,
            },
            "expected_net_component_stats": {},
            "scheduler": {
                "read_only": True,
                "audit_only": True,
                "sample_count": len(decisions),
                "can_force_open": False,
                "can_override_thresholds": False,
                "can_bypass_risk_controls": False,
            },
            "root_causes": causes,
            "next_actions": [
                "Restore authoritative fee-after return, live cost, risk-budget and provenance inputs before production execution."
            ]
            if causes
            else ["继续观察已实现费后收益和左尾表现。"],
        }


def _distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "min": round(ordered[0], 8),
        "median": round(ordered[len(ordered) // 2], 8),
        "max": round(ordered[-1], 8),
        "avg": round(sum(ordered) / len(ordered), 8),
    }


def _execution_evidence_conflict(row: Any, raw: dict[str, Any]) -> str | None:
    """Do not classify an unsubmitted refusal when persisted execution evidence disagrees."""

    if getattr(row, "was_executed", None) is not False:
        return None
    execution = _safe_dict(raw.get("execution_result"))
    machine = _safe_dict(raw.get("decision_state_machine"))
    stages = [stage for stage in machine.get("stages") or [] if isinstance(stage, dict)]
    submitted = any(
        stage.get("stage") in {"exchange_submit", "exchange_confirm", "local_sync"}
        for stage in stages
    )
    order_id = str(execution.get("order_id") or "").strip().lower()
    exchange_order_id = str(execution.get("exchange_order_id") or "").strip()
    filled = _maybe_float(execution.get("filled"))
    quantity = _maybe_float(execution.get("quantity"))
    exchange_confirmed = execution.get("exchange_confirmed") is True
    execution_status = str(execution.get("status") or "").strip().lower()
    failed_statuses = {"rejected", "failed", "error", "canceled", "cancelled", "expired"}
    nonzero_fill = (filled is not None and filled > 0.0) or (
        quantity is not None and quantity > 0.0
    )
    local_rejection_placeholder = (
        order_id == "rejected"
        and not exchange_order_id
        and execution_status in failed_statuses
        and not exchange_confirmed
        and not nonzero_fill
    )
    if (
        submitted
        or (order_id and not local_rejection_placeholder)
        or exchange_order_id
        or exchange_confirmed
        or nonzero_fill
        or (execution_status and execution_status not in failed_statuses)
    ):
        return "execution_result_conflicts_with_refusal"
    return None


def _append_execution_conflict_blocker(
    row: Any,
    raw: dict[str, Any],
    blockers: Counter[str],
    lifecycle_blockers: Counter[tuple[str, str]],
    lifecycle: str = "unproven_refusal",
) -> bool:
    conflict = _execution_evidence_conflict(row, raw)
    if conflict is None:
        return False
    blockers[conflict] += 1
    lifecycle_blockers[(lifecycle, conflict)] += 1
    return True


def _observation_only_guard_blocker(row: Any, raw: dict[str, Any]) -> str | None:
    """Recognize a persisted final observation veto before execution sizing."""

    if getattr(row, "was_executed", None) is not False:
        return None
    sizing = raw.get("profit_risk_sizing")
    if raw.get("market_analysis_only") is not True or (sizing is not None and sizing != {}):
        return None
    contract = _safe_dict(raw.get("market_analysis_only_contract"))
    if (
        contract.get("selected_for_market_analysis") is not True
        or contract.get("entry_permission") is not False
        or contract.get("promoted_for_execution") not in (None, False)
        or _safe_dict(raw.get("entry_permission")).get("granted") is not False
    ):
        return None
    if str(getattr(row, "execution_reason", None) or "").strip() != (
        "该币种仅用于扩大市场观察覆盖，未通过交易候选质量层；分析结果不能进入开仓执行链路。"
    ):
        return None
    reason = contract.get("reason")
    return reason.strip() or None if isinstance(reason, str) else None


def _pre_sizing_guard_blocker(row: Any, raw: dict[str, Any] | None = None) -> str | None:
    """Classify terminal guards that ran before any sizing contract existed."""

    if bool(getattr(row, "was_executed", False)):
        return None
    reason = str(getattr(row, "execution_reason", None) or "").strip()
    lowered = reason.lower()
    if not lowered:
        return None
    if "OKX 账户当前该合约方向最大可开数量为 0 张，未提交订单" in reason:
        data = _safe_dict(raw)
        machine = _safe_dict(data.get("decision_state_machine"))
        if (
            getattr(row, "was_executed", None) is False
            and data.get("profit_risk_sizing") in (None, {})
            and machine.get("current_stage") == "risk_check"
            and machine.get("current_status") == "failed"
            and machine.get("last_reason_code") == "RISK_CAPACITY"
            and machine.get("last_reason") == reason
            and not any(
                isinstance(stage, dict)
                and stage.get("stage") in {"exchange_submit", "exchange_confirm", "local_sync"}
                for stage in machine.get("stages") or []
            )
        ):
            return "okx_account_max_open_zero"
        return None
    if reason.startswith("OKX 模拟合约复核未通过（"):
        from services.entry_price_guard import entry_environment_reason

        data = _safe_dict(raw)
        probe = _safe_dict(data.get("market_entry_instrument_recheck"))
        machine = _safe_dict(data.get("decision_state_machine"))
        code = "okx_entry_live_execution_environment_incompatible"
        blockers = probe.get("environment_compatibility_blockers")
        detail = entry_environment_reason(code, blockers)
        if (
            getattr(row, "was_executed", None) is False
            and data.get("profit_risk_sizing") in (None, {})
            and probe.get("mode") == "paper"
            and probe.get("available") is False
            and probe.get("source") == "okx_private_account_and_live_execution_environment"
            and probe.get("reason") == code
            and isinstance(blockers, list)
            and detail != code
            and reason == f"OKX 模拟合约复核未通过（{detail}），本次未提交订单。"
            and machine.get("current_stage") == "risk_check"
            and machine.get("current_status") == "skipped"
            and machine.get("last_reason") == reason
            and not any(
                isinstance(stage, dict)
                and stage.get("stage") in {"exchange_submit", "exchange_confirm", "local_sync"}
                for stage in machine.get("stages") or []
            )
        ):
            return code
        return None
    markers = (
        (
            "authoritative pre-order execution facts are incomplete",
            "pre_order_execution_facts_incomplete",
        ),
        (
            "authoritative pre-order execution facts are unavailable",
            "pre_order_execution_facts_unavailable",
        ),
        (
            "authoritative pre-order execution snapshot is missing",
            "pre_order_execution_snapshot_missing",
        ),
        ("pre-order analysis market fact is invalid", "pre_order_analysis_market_fact_invalid"),
        (
            "pre-order market fact and execution fact instrument mismatch",
            "pre_order_instrument_mismatch",
        ),
        (
            "fresh pre-order native market fact is incomplete",
            "pre_order_native_market_fact_incomplete",
        ),
        ("fresh pre-order native price is unavailable", "pre_order_native_price_unavailable"),
        ("pre-order analysis price is missing", "pre_order_analysis_price_missing"),
    )
    for marker, fallback in markers:
        if marker not in lowered:
            continue
        if marker == "authoritative pre-order execution facts are incomplete":
            detail = reason.rsplit(":", 1)[-1].strip() if ":" in reason else ""
            native_reasons = [
                item.strip()
                for item in detail.split(",")
                if item.strip().lower().startswith("okx_")
            ]
            if native_reasons:
                return native_reasons[0]
        return fallback
    return None


def _training_sizing_guard_blocker(row: Any, raw: dict[str, Any]) -> str | None:
    """Identify a completed paper refusal using its recorded sizing and risk stage."""

    if getattr(row, "was_executed", None) is not False:
        return None
    sizing = _safe_dict(raw.get("profit_risk_sizing"))
    if (
        sizing.get("contract_lifecycle") != "normal_paper_trade"
        or sizing.get("execution_scope") != "paper_only"
        or sizing.get("production_eligible") is not False
        or _maybe_float(sizing.get("final_notional_usdt")) != 0.0
        or _maybe_float(sizing.get("position_size_pct")) != 0.0
    ):
        return None
    reason = str(getattr(row, "execution_reason", None) or "").strip()
    machine = _safe_dict(raw.get("decision_state_machine"))
    if (
        machine.get("current_stage") != "risk_check"
        or machine.get("current_status") != "skipped"
        or machine.get("last_reason") != reason
    ):
        return None
    for stage in machine.get("stages") or []:
        if isinstance(stage, dict) and stage.get("stage") in {
            "exchange_submit",
            "exchange_confirm",
            "local_sync",
        }:
            return None
    declared = {item.strip() for item in str(sizing.get("reason") or "").split(",") if item.strip()}
    capacity = _safe_dict(sizing.get("paper_training_review_capacity"))
    capacity_messages = {
        "同方向训练仓位已达上限，本次模拟训练信号继续用于观察。": "paper_training_same_side_capacity_full",
        "持仓复盘名额已满，本次模拟训练信号继续用于观察。": "paper_training_review_capacity_full",
    }
    code = capacity_messages.get(reason)
    if code is not None:
        if (
            capacity.get("passed") is False
            and capacity.get("block_reason") == code
            and code in declared
        ):
            return code
        return None
    if reason == "模拟训练单的预计费后收益未达到最低价值，本次信号保留为观察。":
        code = "paper_training_order_value_below_minimum"
        economics = _safe_dict(sizing.get("paper_training_order_economics"))
        if capacity.get("passed") is True and economics.get("passed") is False and code in declared:
            return code
    return None


def _economic_sizing_guard_blocker(row: Any, raw: dict[str, Any]) -> str | None:
    """Recognize a proven refusal, without excusing an executed or malformed entry."""

    if bool(getattr(row, "was_executed", False)):
        return None
    reason = str(getattr(row, "execution_reason", None) or "").strip()
    if not reason.startswith("Normal paper risk budget is not eligible:"):
        return None
    sizing = _safe_dict(raw.get("profit_risk_sizing"))
    if sizing.get("production_eligible") is not False:
        return None
    if sizing.get("contract_lifecycle") != "normal_paper_trade":
        return None
    expected_net = _maybe_float(sizing.get("expected_net_return_pct"))
    if expected_net is None or expected_net > 0:
        return None
    if _maybe_float(sizing.get("final_notional_usdt")) != 0:
        return None
    economic_reasons = {
        "positive_fee_after_return_missing",
        "normal_paper_size_aware_no_positive_expected_net_at_exchange_minimum",
        "normal_paper_expected_net_not_positive_after_size_cost",
    }
    declared = {item.strip() for item in str(sizing.get("reason") or "").split(",") if item.strip()}
    recorded = {item.strip().rstrip(".") for item in reason.split(":", 1)[1].split(",")}
    if not declared or not declared <= economic_reasons or declared != recorded:
        return None
    return "normal_paper_expected_net_not_positive_after_size_cost"


def _cause_message(code: str) -> str:
    return {
        "live_ml_profit_contract_missing_or_ineligible": "The live-ML profit contract is absent or ineligible.",
        "fee_after_expected_return_not_positive": "Fee-after expected return is not positive.",
        "fee_after_return_lcb_not_positive": "Fee-after return lower confidence bound is not positive.",
        "live_ml_return_distribution_missing": "No live-ML profit observations are available.",
        "live_ml_profit_contract_provenance_incomplete": "Live-ML profit-contract provenance is incomplete.",
        "opportunity_profit_distribution_ineligible": "The opportunity profit distribution is not eligible for live ML.",
        "production_trade_gate_missing": "The authoritative production trade gate is missing.",
        "production_trade_gate_version_invalid": "The production trade gate version is invalid.",
        "production_trade_gate_closed": "The production trade gate is closed.",
        "production_trade_gate_mode_invalid": "The production trade gate mode is invalid.",
        "production_trade_gate_mode_mismatch": "The production trade gate mode does not match this contract.",
        "production_trade_gate_authority_invalid": "The production trade gate authority contract is invalid.",
        "rules_canary_signal_missing_or_ineligible": "The authoritative rules-canary direction signal is missing or ineligible.",
        "rules_canary_signal_authority_invalid": "Rules do not own the canary direction signal.",
        "rules_canary_signal_model_influence_invalid": "Model influence is enabled in the canary direction signal.",
        "rules_canary_signal_provenance_incomplete": "Rules-canary signal provenance is incomplete.",
        "rules_canary_signal_action_mismatch": "The submitted action differs from the authoritative rules signal.",
        "rules_canary_model_shadow_contract_missing": "The observation-only model shadow contract is missing.",
        "rules_canary_max_notional_missing": "The rules-canary notional limit is missing.",
        "rules_canary_daily_loss_budget_exhausted": "The rules-canary daily loss budget is exhausted.",
        "rules_canary_max_open_positions_missing": "The rules-canary concurrent-position limit is missing.",
        "rules_canary_exchange_minimum_incomplete": "The OKX minimum-order contract facts are incomplete.",
        "rules_canary_notional_below_exchange_minimum": "The bounded rules-canary notional is below the OKX minimum order.",
        "rules_canary_exchange_minimum_contract_mismatch": "The persisted OKX minimum-order contract does not match its source facts.",
        "rules_canary_order_notional_missing": "The rules-canary order notional is missing.",
        "rules_canary_order_notional_above_gate_limit": "The rules-canary order exceeds the trade-gate limit.",
        "rules_canary_execution_cost_incomplete": "The rules-canary execution-cost contract is incomplete.",
        "rules_canary_risk_sizing_ineligible": "The rules-canary risk sizing is ineligible.",
        "rules_canary_risk_budget_algebra_invalid": "The rules-canary risk-budget algebra is invalid.",
        "rules_canary_stressed_loss_algebra_invalid": "The rules-canary stressed-loss algebra is invalid.",
        "rules_canary_leverage_not_one": "The rules-canary leverage is not one.",
        "live_execution_cost_incomplete": "Live execution cost is unavailable or incomplete.",
        "execution_cost_provenance_incomplete": "Execution-cost provenance is incomplete.",
        "dynamic_risk_budget_ineligible": "The dynamic risk budget is ineligible.",
        "dynamic_risk_budget_provenance_incomplete": "Risk-budget provenance is incomplete.",
        "dynamic_risk_budget_algebra_invalid": "The independent risk-budget algebra is invalid.",
        "dynamic_stressed_loss_algebra_invalid": "The stressed-loss algebra is invalid.",
        "dynamic_notional_target_invalid": "The final notional exceeds its dynamic target.",
    }.get(code, code)


def _safe_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_float(value: Any, default: float = 0.0) -> float:
    result = _maybe_float(value)
    return default if result is None else result


def _maybe_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if isfinite(result) else None
