"""Read-only audit of the dynamic return execution contract."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from math import isclose, isfinite
from types import SimpleNamespace
from typing import Any

from core.contract_math import persisted_product_isclose
from core.symbols import normalize_trading_symbol
from services.entry_profit_risk_sizing import confirmed_fill_has_valid_submission
from services.exchange_exit_decision_lineage import decision_exit_exchange_order_ids
from services.normal_paper_trade import (
    HISTORICAL_NORMAL_PAPER_TRADE_SIZING_VERSIONS,
    HISTORICAL_PAPER_TRAINING_PORTFOLIO_RISK_FRACTION,
    HISTORICAL_PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION,
    HISTORICAL_SHARED_RISK_PAPER_TRAINING_VERSIONS,
    NORMAL_PAPER_TRADE_DIRECTION_CONCENTRATION_ALERT_THRESHOLD,
    NORMAL_PAPER_TRADE_MAX_SINGLE_TRADE_RISK_FRACTION,
    NORMAL_PAPER_TRADE_MIN_FILL_DRIFT_RESERVE_FRACTION,
    NORMAL_PAPER_TRADE_SIZING_VERSION,
    PAPER_TRAINING_BOUNDED_MIN_EXPECTED_PROFIT_USDT,
    PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION,
    historical_normalized_contract_reasons,
    normal_paper_entry_contract_reasons,
    normal_paper_trade_observation_contract_reasons,
    normalize_normal_paper_contract,
    paper_training_order_economics,
)
from services.okx_native_facts import (
    OKX_PROTECTION_EXECUTION_VERSION,
    okx_minimum_order_notional_usdt,
)
from services.okx_sync_policy import AUTHORITATIVE_FILL_SYNC_GRACE_SECONDS
from services.paper_bootstrap_canary import (
    PAPER_BOOTSTRAP_CANARY_VERSION,
    PAPER_BOOTSTRAP_MIN_FILL_DRIFT_RESERVE_FRACTION,
    PAPER_BOOTSTRAP_SIZING_VERSION,
)
from services.paper_exploration import (
    PAPER_EXPLORATION_MAX_PORTFOLIO_RISK_FRACTION,
    PAPER_EXPLORATION_MAX_SINGLE_TRADE_RISK_FRACTION,
    PAPER_EXPLORATION_SIZING_VERSION,
    PAPER_EXPLORATION_VERSION,
    paper_exploration_contract_reasons,
)
from services.paper_training import (
    PAPER_TRAINING_MAX_PORTFOLIO_RISK_FRACTION,
    PAPER_TRAINING_MAX_SINGLE_TRADE_RISK_FRACTION,
    PAPER_TRAINING_MIN_FILL_DRIFT_RESERVE_FRACTION,
    PAPER_TRAINING_SIZING_VERSION,
    PAPER_TRAINING_VERSION,
    paper_training_contract_reasons,
)
from services.production_trade_gate import validate_production_trade_gate
from services.profit_training_contract import PROFIT_TRAINING_TARGET
from services.training_epoch import load_training_epoch_start

ENTRY_ACTIONS = {"long", "short", "open_long", "open_short", "buy", "sell"}
EXIT_ACTIONS = {"close_long", "close_short", "exit_long", "exit_short"}
FILLED_STATUSES = {"filled", "closed"}
PARTIAL_FILLED_STATUSES = {"partial", "partially_filled"}
PARTIAL_FILL_SYNC_STATUSES = {
    "okx_confirmed",
    "okx_execution_result_confirmed",
    "okx_fills_history_confirmed",
    "okx_order_detail_confirmed",
}
AUTHORITATIVE_FILL_SYNC_PENDING_REASONS = {
    "filled_order_okx_fill_identity_incomplete",
    "filled_order_contract_size_not_okx_public_instruments",
}
OBSOLETE_POLICY_FIELDS = {
    "entry_evidence",
    "entry_evidence_probe",
    "profit_first_trade_plan",
    "profit_first_exit_plan",
    "profit_first_position_ladder",
    "quant_profit_probe",
    "tradeable_probe",
    "probe_fraction",
    "full_position_release",
}
PROVENANCE_FIELDS = (
    "source",
    "observation_window",
    "sample_count",
    "generated_at",
    "strategy_version",
    "fallback_reason",
)


class TradeExecutionContractService:
    def __init__(self, session_context_factory: Any | None = None) -> None:
        self._session_context_factory = session_context_factory

    async def report(
        self,
        *,
        hours: int = 24,
        limit: int = 500,
        since: datetime | None = None,
    ) -> dict[str, Any]:
        from sqlalchemy import case, func, or_, select

        from db.session import get_read_session_ctx
        from models.decision import AIDecision
        from models.trade import OkxPositionHistory, Order

        capped_hours = max(1, min(int(hours or 24), 168))
        capped_limit = max(1, min(int(limit or 500), 5000))
        requested_since = _as_utc(since) or datetime.now(UTC) - timedelta(
            hours=capped_hours
        )
        epoch_start = load_training_epoch_start()
        since_utc = max(requested_since, epoch_start)
        since_naive = since_utc.replace(tzinfo=None)
        session_factory = self._session_context_factory or get_read_session_ctx
        async with session_factory() as session:
            candidate_direction_rows = (
                await session.execute(
                    select(AIDecision.action, func.count().label("count"))
                    .where(
                        AIDecision.created_at >= since_naive,
                        AIDecision.decision_learning_snapshot_version >= 1,
                        AIDecision.is_paper.is_(True),
                        AIDecision.analysis_type == "market",
                        AIDecision.action.in_(ENTRY_ACTIONS),
                    )
                    .group_by(AIDecision.action)
                )
            ).mappings().all()
            candidate_direction_counts = {
                str(row["action"]): int(row["count"] or 0)
                for row in candidate_direction_rows
                if row.get("action") is not None
            }

            # Only executed decisions or decisions with persisted orders need
            # full contract validation. Market-analysis candidates are counted
            # above with a cheap aggregate; letting them consume this bounded
            # detail window made a busy scanner mark the execution audit
            # incomplete and could block every later entry.
            decision_id_rows = [
                row["id"]
                for row in (
                    await session.execute(
                        select(AIDecision.id)
                        .where(
                            AIDecision.created_at >= since_naive,
                            AIDecision.decision_learning_snapshot_version >= 1,
                            AIDecision.action.in_(ENTRY_ACTIONS | EXIT_ACTIONS),
                            or_(
                                AIDecision.was_executed.is_(True),
                                AIDecision.action.in_(EXIT_ACTIONS),
                                AIDecision.id.in_(
                                    select(Order.decision_id).where(
                                        Order.created_at >= since_naive,
                                        Order.decision_id.is_not(None),
                                    )
                                ),
                            ),
                        )
                        .order_by(AIDecision.id.desc())
                        # Keep one sentinel row so a bounded execution audit
                        # cannot be mistaken for a complete contract window.
                        .limit(capped_limit + 1)
                    )
                )
                .mappings()
                .all()
            ]
            decision_truncated = len(decision_id_rows) > capped_limit
            decision_ids = decision_id_rows[:capped_limit]
            decisions = []
            # Exact reconciliation fingerprints belong to entry sizing. Exit
            # audits use the learning snapshot and must not detoast the original
            # model payload just to retrieve an unrelated entry field.
            for offset in range(0, len(decision_ids), 50):
                decisions.extend(
                    _decision_report_projection(row)
                    for row in (
                        await session.execute(
                            select(
                                AIDecision.id,
                                AIDecision.symbol,
                                AIDecision.action,
                                AIDecision.was_executed,
                                AIDecision.decision_learning_snapshot.label(
                                    "raw_llm_response"
                                ),
                                case(
                                    (
                                        AIDecision.action.in_(ENTRY_ACTIONS),
                                        AIDecision.raw_llm_response["profit_risk_sizing"][
                                            "execution_reconciliations"
                                        ],
                                    ),
                                    else_=None,
                                ).label("execution_reconciliations"),
                            )
                            .where(AIDecision.id.in_(decision_ids[offset : offset + 50]))
                            .order_by(AIDecision.id.desc())
                        )
                    )
                    .mappings()
                    .all()
                )
            # The contract validator only needs a narrow, immutable projection.
            # Loading full ORM rows (especially JSON blobs) made this read-only
            # audit contend with the trading loop and occasionally exceed its
            # section deadline.
            decision_exchange_order_ids = {
                exchange_order_id
                for decision in decisions
                if _action(decision) in EXIT_ACTIONS
                for exchange_order_id in decision_exit_exchange_order_ids(decision)
            }
            order_id_rows = [
                row["id"]
                for row in (
                    await session.execute(
                        select(Order.id)
                        .where(Order.created_at >= since_naive)
                        .where(
                            or_(
                                Order.decision_id.in_(decision_ids)
                                if decision_ids
                                else False,
                                Order.exchange_order_id.in_(sorted(decision_exchange_order_ids))
                                if decision_exchange_order_ids
                                else False,
                            )
                        )
                        .order_by(Order.id.desc())
                        .limit(capped_limit + 1)
                    )
                )
                .mappings()
                .all()
            ]
            order_truncated = len(order_id_rows) > capped_limit
            order_ids = order_id_rows[:capped_limit]
            orders = []
            if order_ids:
                orders = [
                    dict(row)
                    for row in (
                        await session.execute(
                            select(
                                Order.execution_mode,
                                Order.symbol,
                                Order.decision_id,
                                Order.status,
                                Order.quantity,
                                Order.price,
                                Order.exchange_order_id,
                                Order.filled_at,
                                Order.created_at,
                                Order.okx_fill_contracts,
                                Order.okx_sync_status,
                                Order.okx_raw_fills,
                            )
                            .where(Order.id.in_(order_ids))
                            .order_by(Order.id.desc())
                        )
                    )
                    .mappings()
                    .all()
                ]
            # OKX position history is the only authoritative source for
            # realized PnL.  Local Position.realized_pnl is an execution
            # bookkeeping field and can diverge after exchange-side partial
            # fills, funding, or reconciliation repairs.
            history_rows = [
                dict(row)
                for row in (
                    await session.execute(
                        select(
                            OkxPositionHistory.id,
                            OkxPositionHistory.mode,
                            OkxPositionHistory.symbol,
                            OkxPositionHistory.side,
                            OkxPositionHistory.pos_side,
                            OkxPositionHistory.realized_pnl,
                            OkxPositionHistory.close_status,
                            OkxPositionHistory.entry_order_ids,
                            OkxPositionHistory.updated_at_okx,
                        )
                        .where(
                            or_(
                                OkxPositionHistory.updated_at_okx >= since_naive,
                                OkxPositionHistory.opened_at >= since_naive,
                            )
                        )
                        .order_by(
                            OkxPositionHistory.updated_at_okx.desc().nullslast(),
                            OkxPositionHistory.id.desc(),
                        )
                        .limit(capped_limit + 1)
                    )
                )
                .mappings()
                .all()
            ]
            history_truncated = len(history_rows) > capped_limit
            histories = history_rows[:capped_limit]
        report = summarize_trade_execution_contract(
            decisions,
            orders=orders,
            authoritative_histories=histories,
        )
        summary = report["summary"]
        summary["candidate_entry_decision_count"] = sum(
            candidate_direction_counts.values()
        )
        summary["entry_direction_counts"] = candidate_direction_counts
        dominant_side = "neutral"
        dominant_share = 0.0
        if candidate_direction_counts:
            dominant_side, dominant_count = max(
                candidate_direction_counts.items(),
                key=lambda item: (item[1], item[0]),
            )
            dominant_share = dominant_count / sum(candidate_direction_counts.values())
        summary["dominant_entry_direction"] = dominant_side
        summary["dominant_entry_direction_share"] = round(dominant_share, 8)
        summary["direction_concentration_alert"] = bool(
            candidate_direction_counts
            and dominant_share > NORMAL_PAPER_TRADE_DIRECTION_CONCENTRATION_ALERT_THRESHOLD
        )
        report["window_start"] = since_utc.isoformat()
        report["training_epoch_started_at"] = epoch_start.isoformat()
        report["pre_epoch_contracts_can_block_entries"] = False
        report["coverage"] = {
            "complete": not (decision_truncated or order_truncated or history_truncated),
            "truncated": bool(decision_truncated or order_truncated or history_truncated),
            "decision_truncated": decision_truncated,
            "order_truncated": order_truncated,
            "history_truncated": history_truncated,
            "position_truncated": False,
            "candidate_direction_counts_complete": True,
            "execution_decision_count": len(decisions),
            "candidate_entry_decision_count": sum(candidate_direction_counts.values()),
            "requested_limit": capped_limit,
            "window_hours": capped_hours,
        }
        report["coverage_complete"] = report["coverage"]["complete"]
        return report


def _decision_report_projection(row: Any) -> SimpleNamespace:
    payload = dict(row)
    reconciliations = payload.pop("execution_reconciliations", None)
    raw = dict(_safe_dict(payload.get("raw_llm_response")))
    if isinstance(reconciliations, list):
        sizing = dict(_safe_dict(raw.get("profit_risk_sizing")))
        sizing["execution_reconciliations"] = [
            dict(item) for item in reconciliations if isinstance(item, dict)
        ]
        raw["profit_risk_sizing"] = sizing
    payload["raw_llm_response"] = raw
    return SimpleNamespace(**payload)


def summarize_trade_execution_contract(
    decisions: Sequence[Any],
    *,
    orders: Sequence[Any] | None = None,
    positions: Sequence[Any] | None = None,
    authoritative_histories: Sequence[Any] | None = None,
) -> dict[str, Any]:
    checked_at = datetime.now(UTC)
    orders_by_decision = _orders_by_decision(orders or [])
    violations: list[dict[str, Any]] = []
    entry_rows: list[dict[str, Any]] = []
    exit_rows: list[dict[str, Any]] = []
    executed_entry_count = 0
    executed_exit_count = 0
    historical_settlement_observation_count = 0
    historical_settlement_observation_reason_counts: Counter[str] = Counter()

    for decision in decisions:
        action = _action(decision)
        if action not in ENTRY_ACTIONS | EXIT_ACTIONS:
            continue
        raw = _safe_dict(_row_get(decision, "raw_llm_response"))
        decision_orders = orders_by_decision.get(_safe_int(_row_get(decision, "id")), [])
        executed = _was_executed(decision, decision_orders)
        obsolete = sorted(_obsolete_fields(raw))
        if obsolete:
            violations.append(
                _violation(decision, "obsolete_policy_payload_present", {"fields": obsolete})
            )

        if action in ENTRY_ACTIONS:
            row, reasons = _entry_contract_row(decision, raw, decision_orders, executed)
            historical_observation_reasons = _historical_settlement_observation_reasons(
                decision,
                raw,
                decision_orders,
                reasons,
                authoritative_histories=authoritative_histories,
            )
            effective_reasons = [
                reason for reason in reasons if reason not in historical_observation_reasons
            ]
            if historical_observation_reasons:
                historical_settlement_observation_count += 1
                historical_settlement_observation_reason_counts.update(
                    historical_observation_reasons
                )
            row["historical_settlement_observation_only"] = bool(
                historical_observation_reasons and not effective_reasons
            )
            row["historical_settlement_observation_reasons"] = (
                historical_observation_reasons
            )
            row["effective_reasons"] = effective_reasons
            if row["historical_settlement_observation_only"]:
                row["contract_status"] = "historical_settlement_observation_only"
            pending_deadline = _authoritative_fill_sync_pending_deadline(
                decision_orders,
                effective_reasons,
                now=checked_at,
            )
            row["authoritative_fill_sync_pending"] = pending_deadline is not None
            row["authoritative_fill_sync_deadline_at"] = (
                pending_deadline.isoformat() if pending_deadline is not None else None
            )
            if not row["historical_settlement_observation_only"]:
                row["contract_status"] = (
                    "pending_authoritative_fill_sync"
                    if pending_deadline is not None
                    else "complete"
                    if not effective_reasons
                    else "violation"
                )
            entry_rows.append(row)
            if executed:
                executed_entry_count += 1
                if pending_deadline is None:
                    violations.extend(
                        _violation(decision, reason, row) for reason in effective_reasons
                    )
        else:
            row, reasons = _exit_contract_row(decision, raw, decision_orders, executed)
            exit_rows.append(row)
            if executed:
                executed_exit_count += 1
                violations.extend(_violation(decision, reason, row) for reason in reasons)

    reason_counts = Counter(str(row["reason"]) for row in violations)
    entry_direction_counts = Counter(str(row.get("action") or "") for row in entry_rows)
    executed_entry_direction_counts = Counter(
        str(row.get("action") or "") for row in entry_rows if row.get("executed") is True
    )
    dominant_side = "neutral"
    dominant_share = 0.0
    if entry_rows:
        dominant_side, dominant_count = max(
            entry_direction_counts.items(),
            key=lambda item: (item[1], item[0]),
        )
        dominant_share = dominant_count / len(entry_rows)
    single_family_authorized_entry_count = sum(
        1
        for row in entry_rows
        if row.get("executed") is True
        and row.get("contract_lifecycle") == "normal_paper_trade"
        and len(row.get("quant_evidence_families") or []) < 2
    )
    # ``authoritative_histories`` deliberately distinguishes "no authoritative
    # rows found" (an empty sequence) from the legacy test-only ``positions``
    # argument being omitted.  Production callers always pass the sequence,
    # so local Position PnL can never silently override exchange facts.
    pnl_rows = (
        list(authoritative_histories)
        if authoritative_histories is not None
        else [
            position
            for position in positions or []
            if _row_get(position, "closed_at") is not None
        ]
    )
    authoritative_pnl = authoritative_histories is not None
    realized_values = [
        _safe_float(_row_get(row, "realized_pnl"), 0.0)
        for row in pnl_rows
        if (
            _is_closed_history_row(row)
            if authoritative_pnl
            else True
        )
    ]
    realized_by_side: dict[str, list[float]] = {"long": [], "short": []}
    for row in pnl_rows:
        side = str(
            _row_get(row, "side") or _row_get(row, "pos_side") or ""
        ).lower()
        if (
            side in realized_by_side
            and (
                _is_closed_history_row(row)
                if authoritative_pnl
                else True
            )
        ):
            realized_by_side[side].append(_safe_float(_row_get(row, "realized_pnl"), 0.0))
    summary = {
        "decision_count": len(decisions),
        "executed_entry_count": executed_entry_count,
        "executed_exit_count": executed_exit_count,
        "entry_contract_ready_count": sum(
            1 for row in entry_rows if row["executed"] and row["contract_complete"]
        ),
        "entry_authoritative_fill_sync_pending_count": sum(
            1
            for row in entry_rows
            if row["executed"] and row.get("authoritative_fill_sync_pending") is True
        ),
        "exit_contract_ready_count": sum(
            1 for row in exit_rows if row["executed"] and row["contract_complete"]
        ),
        "contract_violation_count": len(violations),
        "historical_settlement_observation_count": historical_settlement_observation_count,
        "historical_settlement_observation_reason_counts": dict(
            historical_settlement_observation_reason_counts
        ),
        "obsolete_policy_payload_count": reason_counts["obsolete_policy_payload_present"],
        "closed_position_count": len(realized_values),
        "realized_net_pnl_usdt": round(sum(realized_values), 8),
        "negative_realized_position_count": sum(value < 0 for value in realized_values),
        "realized_net_pnl_by_side_usdt": {
            side: round(sum(values), 8) for side, values in realized_by_side.items()
        },
        "closed_position_count_by_side": {
            side: len(values) for side, values in realized_by_side.items()
        },
        "entry_direction_counts": dict(entry_direction_counts),
        "executed_entry_direction_counts": dict(executed_entry_direction_counts),
        "dominant_entry_direction": dominant_side,
        "dominant_entry_direction_share": round(dominant_share, 8),
        "direction_concentration_alert": bool(entry_rows and dominant_share > 0.80),
        "direction_concentration_alert_threshold": (
            NORMAL_PAPER_TRADE_DIRECTION_CONCENTRATION_ALERT_THRESHOLD
        ),
        "single_family_authorized_entry_count": single_family_authorized_entry_count,
        "realized_pnl_source": (
            "okx_position_history_realized_pnl"
            if authoritative_pnl
            else "local_position_realized_pnl_test_fallback"
        ),
        "authoritative_history_count": len(authoritative_histories or [])
        if authoritative_pnl
        else 0,
        "local_position_pnl_ignored": authoritative_pnl,
    }
    return {
        "audit_only": True,
        "live_entry_mutation": False,
        "live_exit_mutation": False,
        "can_bypass_risk_controls": False,
        "summary": summary,
        "violation_reason_counts": dict(reason_counts),
        "entry_contracts": entry_rows[:50],
        "exit_contracts": exit_rows[:50],
        "violations": violations[:100],
        "policy": trade_execution_policy(),
    }


def trade_execution_policy() -> dict[str, Any]:
    """Share the execution invariants with every audit projection."""

    return {
        "optimization_target": PROFIT_TRAINING_TARGET,
        "paper_entry_requires_model_promotion": False,
        "paper_entry_requires_historical_fee_after_quality_permission": True,
        "paper_normal_entry_requires_positive_return_lcb": True,
        "paper_validated_entry_requires_positive_return_lcb": True,
        "paper_downside_return_is_sizing_stress": True,
        "paper_quality_observation_requires_positive_expected_net_return": True,
        "paper_quality_observation_requires_positive_return_lcb": False,
        "paper_quality_observation_allows_non_positive_return_lcb": True,
        "paper_quality_observation_is_shadow_only": True,
        "paper_quality_observation_authorizes_normal_entry": False,
        "paper_quality_observation_max_loss_probability": 0.60,
        "paper_training_entry_requires_current_raw_return": True,
        "paper_training_entry_requires_positive_size_aware_net_return": True,
        "paper_training_entry_requires_positive_return_lcb": True,
        "paper_training_entry_allows_non_positive_return_lcb": False,
        "paper_training_entry_requires_finite_downside_stress": True,
        "paper_validated_entry_requires_positive_fee_after_return": True,
        "paper_training_entry_allows_non_positive_fee_after_return": False,
        "paper_training_entry_is_shadow_only": False,
        "paper_training_entry_authorizes_normal_entry": True,
        "paper_training_entry_is_bounded_paper_only": True,
        "paper_training_entry_production_permission": False,
        "paper_training_entry_single_trade_risk_fraction": (
            PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION
        ),
        "paper_training_entry_uses_normal_paper_risk_budget": False,
        "paper_training_entry_portfolio_risk_limit_applied": False,
        "paper_training_entry_portfolio_risk_fraction": None,
        "paper_entry_requires_profit_factor": True,
        "paper_entry_requires_positive_expected_net_return": True,
        "paper_entry_requires_current_execution_cost": True,
        "paper_entry_requires_independent_quant_family_count": 1,
        "paper_direction_concentration_alert_threshold": (
            NORMAL_PAPER_TRADE_DIRECTION_CONCENTRATION_ALERT_THRESHOLD
        ),
        "paper_direction_concentration_is_execution_quota": False,
        "live_entry_requires_production_trade_gate": True,
        "live_entry_requires_positive_fee_after_return": True,
        "live_entry_requires_positive_return_lcb": True,
        "live_entry_requires_current_execution_cost": True,
        "entry_requires_dynamic_risk_budget": True,
        "entry_requires_complete_provenance": True,
        "exit_requires_position_economics": True,
        "exit_requires_dynamic_close_fraction": True,
        "filled_order_link_required": True,
        "authoritative_fill_sync_grace_seconds": AUTHORITATIVE_FILL_SYNC_GRACE_SECONDS,
        "obsolete_policy_payload_forbidden": sorted(OBSOLETE_POLICY_FIELDS),
    }


def _authoritative_fill_sync_pending_deadline(
    orders: Sequence[Any],
    reasons: Sequence[str],
    *,
    now: datetime,
) -> datetime | None:
    reason_set = {str(reason or "").strip() for reason in reasons if str(reason or "").strip()}
    if not reason_set or not reason_set.issubset(AUTHORITATIVE_FILL_SYNC_PENDING_REASONS):
        return None
    filled_orders = [order for order in orders if _is_authoritative_filled_order(order)]
    if not filled_orders or any(
        not str(_row_get(order, "exchange_order_id") or "").strip()
        for order in filled_orders
    ):
        return None
    observed_at = max(
        (
            timestamp
            for order in filled_orders
            if (
                timestamp := _as_utc(
                    _row_get(order, "filled_at")
                    or _row_get(order, "created_at")
                )
            )
            is not None
        ),
        default=None,
    )
    if observed_at is None:
        return None
    deadline = observed_at + timedelta(seconds=AUTHORITATIVE_FILL_SYNC_GRACE_SECONDS)
    return deadline if now <= deadline else None


def _entry_contract_row(
    decision: Any,
    raw: dict[str, Any],
    orders: list[Any],
    executed: bool,
) -> tuple[dict[str, Any], list[str]]:
    (
        filled_notional,
        fill_fact_reasons,
        filled_notional_source,
    ) = _okx_filled_order_notional_usdt(
        raw,
        orders,
    )
    filled_order_present = _has_filled_order(orders)
    contract, reasons = validate_entry_execution_contract(
        raw,
        entry_action=_action(decision),
        filled_notional_usdt=filled_notional,
        executed=executed,
        filled_order_present=filled_order_present,
        authoritative_fill_complete=bool(
            filled_order_present
            and filled_notional > 0.0
            and filled_notional_source
            and not fill_fact_reasons
        ),
        allow_historical_settlement=True,
    )
    reasons = list(dict.fromkeys([*reasons, *fill_fact_reasons]))
    contract["contract_complete"] = not reasons
    contract["filled_order_notional_usdt"] = filled_notional
    contract["filled_order_notional_source"] = filled_notional_source
    row = {
        "decision_id": _row_get(decision, "id"),
        "symbol": _row_get(decision, "symbol"),
        "action": _action(decision),
        "executed": executed,
        "filled_order_count": sum(
            _is_authoritative_filled_order(order) for order in orders
        ),
        **contract,
        "reasons": reasons,
    }
    return row, reasons


def _historical_settlement_observation_reasons(
    decision: Any,
    raw: dict[str, Any],
    orders: Sequence[Any],
    reasons: Sequence[str],
    *,
    authoritative_histories: Sequence[Any] | None,
) -> list[str]:
    """Classify bounded legacy field drift on an already-settled OKX fill.

    This is an audit projection only.  It never authorizes a new entry and it
    only suppresses the two legacy notional observations when the exchange
    identity, entry-order link, closed history, and stressed-loss budget are
    all independently proven.
    """

    observation_reasons = {
        "normal_paper_notional_invalid",
        "normal_paper_execution_cost_notional_too_small",
    }
    reason_set = {str(reason or "").strip() for reason in reasons if str(reason or "").strip()}
    if not reason_set or not reason_set.issubset(observation_reasons):
        return []
    if authoritative_histories is None:
        return []

    filled_notional, fill_fact_reasons, fill_source = _okx_filled_order_notional_usdt(
        raw,
        list(orders),
    )
    if filled_notional <= 0.0 or fill_fact_reasons or not fill_source:
        return []
    filled_orders = [
        order for order in orders if _is_authoritative_filled_order(order)
    ]
    if not filled_orders:
        return []
    decision_symbol = normalize_trading_symbol(_row_get(decision, "symbol"))
    if not decision_symbol:
        return []
    for order in filled_orders:
        order_id = str(_row_get(order, "exchange_order_id") or "").strip()
        order_mode = str(_row_get(order, "execution_mode") or "").strip().lower()
        order_symbol = normalize_trading_symbol(_row_get(order, "symbol"))
        if (
            not order_id
            or not order_mode
            or not order_symbol
            or order_symbol != decision_symbol
        ):
            return []
        linked_to_closed_history = False
        for history in authoritative_histories:
            if str(_row_get(history, "close_status") or "").strip().lower() not in {
                "full",
                "closed",
                "complete",
            }:
                continue
            if str(_row_get(history, "mode") or "").strip().lower() != order_mode:
                continue
            if normalize_trading_symbol(_row_get(history, "symbol")) != order_symbol:
                continue
            raw_entry_ids = _row_get(history, "entry_order_ids")
            if isinstance(raw_entry_ids, (list, tuple, set)) and order_id in {
                str(value).strip() for value in raw_entry_ids if str(value).strip()
            }:
                linked_to_closed_history = True
                break
        if not linked_to_closed_history:
            return []

    sizing = _safe_dict(raw.get("profit_risk_sizing"))
    risk_budget = _safe_float(sizing.get("risk_budget_usdt"), 0.0)
    stressed_loss_fraction = _safe_float(sizing.get("stressed_loss_fraction"), 0.0)
    planned_loss = _safe_float(sizing.get("planned_stressed_loss_usdt"), 0.0)
    filled_stressed_loss = filled_notional * stressed_loss_fraction
    if (
        risk_budget <= 0.0
        or stressed_loss_fraction <= 0.0
        or planned_loss <= 0.0
        or planned_loss > risk_budget + 1e-8
        or filled_stressed_loss > risk_budget + 1e-8
    ):
        return []
    return sorted(reason_set)


def validate_entry_contract_lineage(
    decision: Any,
    orders: Sequence[Any],
) -> tuple[dict[str, Any], list[str]]:
    """Validate one persisted entry decision against its authoritative fills."""

    raw = _safe_dict(_row_get(decision, "raw_llm_response"))
    if not raw:
        return (
            {
                "decision_id": _row_get(decision, "id"),
                "symbol": _row_get(decision, "symbol"),
                "action": _action(decision),
                "executed": _was_executed(decision, list(orders)),
                "contract_complete": False,
                "reasons": ["entry_decision_risk_contract_missing"],
            },
            ["entry_decision_risk_contract_missing"],
        )
    return _entry_contract_row(
        decision,
        raw,
        list(orders),
        _was_executed(decision, list(orders)),
    )


def _okx_filled_order_notional_usdt(
    raw: dict[str, Any],
    orders: list[Any],
) -> tuple[float, list[str], str | None]:
    filled_orders = [order for order in orders if _is_authoritative_filled_order(order)]
    if not filled_orders:
        return 0.0, [], None

    pre_order = _safe_dict(raw.get("pre_order_execution_facts"))
    spec = _safe_dict(pre_order.get("contract_spec"))
    spec_source = str(spec.get("source") or "").strip()
    ct_val = _safe_float(spec.get("ctVal"), 0.0)
    ct_mult = _safe_float(spec.get("ctMult"), 0.0)
    contract_value_base = ct_val * ct_mult
    pre_order_inst_id = str(pre_order.get("inst_id") or "").strip().upper()
    reasons: list[str] = []
    if spec_source != "okx_public_instruments":
        reasons.append("filled_order_contract_spec_source_not_okx_public_instruments")
    if contract_value_base <= 0:
        reasons.append("filled_order_public_contract_spec_incomplete")
    if not pre_order_inst_id:
        reasons.append("filled_order_pre_order_instrument_missing")
    if reasons:
        return 0.0, reasons, None

    total = 0.0
    execution_sources: set[str] = set()
    for order in filled_orders:
        fact = _safe_dict(_row_get(order, "okx_raw_fills"))
        exchange_order_id = str(_row_get(order, "exchange_order_id") or "").strip()
        fact_order_id = str(fact.get("order_id") or "").strip()
        fact_inst_id = str(fact.get("inst_id") or "").strip().upper()
        contracts = _safe_float(fact.get("contracts"), 0.0)
        stored_contracts = _safe_float(_row_get(order, "okx_fill_contracts"), 0.0)
        fill_price = _safe_float(fact.get("avg_price"), 0.0)
        fact_contract_size = _safe_float(fact.get("contract_size"), 0.0)
        expected_base_quantity = contracts * contract_value_base
        fact_base_quantity = _safe_float(fact.get("base_quantity"), 0.0)
        stored_base_quantity = _safe_float(_row_get(order, "quantity"), 0.0)
        trade_ids = _safe_list(fact.get("trade_ids"))
        execution_source = _okx_execution_confirmation_source(fact)

        identity_complete = bool(
            execution_source
            and exchange_order_id
            and fact_order_id == exchange_order_id
            and fact_inst_id
            and fact_inst_id == pre_order_inst_id
            and any(str(trade_id or "").strip() for trade_id in trade_ids)
            and contracts > 0
            and fill_price > 0
        )
        if not identity_complete:
            reasons.append("filled_order_okx_fill_identity_incomplete")
            continue
        execution_sources.add(execution_source)
        if (
            fact.get("contract_size_verified") is not True
            or str(fact.get("contract_size_source") or "").strip()
            != "okx_public_instruments"
        ):
            reasons.append("filled_order_contract_size_not_okx_public_instruments")
            continue
        if not isclose(
            fact_contract_size,
            contract_value_base,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            reasons.append("filled_order_contract_size_differs_from_pre_order_spec")
        if (
            stored_contracts <= 0
            or not isclose(
                stored_contracts,
                contracts,
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
        ):
            reasons.append("filled_order_contract_count_mismatch")
        if (
            fact_base_quantity <= 0
            or stored_base_quantity <= 0
            or not isclose(
                fact_base_quantity,
                expected_base_quantity,
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
            or not isclose(
                stored_base_quantity,
                expected_base_quantity,
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
        ):
            reasons.append("filled_order_contract_quantity_mismatch")
        total += abs(contracts * contract_value_base * fill_price)
    notional_source = None
    if total > 0 and execution_sources == {"okx_fills_history"}:
        notional_source = "okx_fill_contracts_x_pre_order_public_contract_spec_x_fill_price"
    elif total > 0 and execution_sources == {"okx_order_detail"}:
        notional_source = "okx_order_detail_contracts_x_pre_order_public_contract_spec_x_fill_price"
    elif total > 0 and execution_sources == {"okx_execution_result"}:
        notional_source = (
            "okx_execution_result_contracts_x_pre_order_public_contract_spec_x_fill_price"
        )
    elif total > 0:
        notional_source = "okx_official_execution_contracts_x_pre_order_public_contract_spec_x_fill_price"
    return total, list(dict.fromkeys(reasons)), notional_source


def _okx_execution_confirmation_source(fact: dict[str, Any]) -> str | None:
    if fact.get("fills_history_confirmed") is True:
        return "okx_fills_history"
    if (
        fact.get("order_detail_confirmed") is True
        and fact.get("fills_history_confirmed") is False
        and fact.get("execution_result_confirmed") is False
        and str(fact.get("source") or "").strip() == "okx_order_detail"
    ):
        return "okx_order_detail"
    if (
        fact.get("execution_result_confirmed") is True
        and str(fact.get("source") or "").strip() == "okx_execution_result"
        and str(fact.get("order_id") or "").strip()
        and _safe_float(fact.get("contracts"), 0.0) > 0
        and _safe_float(fact.get("avg_price"), 0.0) > 0
        and any(str(item or "").strip() for item in _safe_list(fact.get("trade_ids")))
    ):
        return "okx_execution_result"
    return None


def entry_contract_lifecycle(raw: dict[str, Any]) -> str:
    """Classify an entry contract before validating lifecycle-specific invariants."""

    normal_paper = _safe_dict(raw.get("normal_paper_trade"))
    exploration = _safe_dict(raw.get("paper_exploration"))
    training = _safe_dict(raw.get("paper_training"))
    canary = _safe_dict(raw.get("paper_bootstrap_canary"))
    rules_canary_contract = _safe_dict(raw.get("live_rules_canary_contract"))
    sizing = _safe_dict(raw.get("profit_risk_sizing"))
    opportunity = _safe_dict(raw.get("opportunity_score"))
    if normal_paper or sizing.get("contract_lifecycle") == "normal_paper_trade":
        return "normal_paper_trade"
    if (
        training
        or sizing.get("contract_lifecycle") == "paper_training"
    ):
        return "paper_training"
    if (
        exploration
        or sizing.get("contract_lifecycle") == "paper_exploration"
    ):
        return "paper_exploration"
    if (
        any(
            key in canary
            for key in (
                "version",
                "authorized",
                "requested",
                "selected_observation",
            )
        )
        or sizing.get("contract_lifecycle") == "paper_bootstrap_canary"
        or opportunity.get("contract_lifecycle") == "paper_bootstrap_canary"
    ):
        return "paper_bootstrap_canary"
    if (
        validate_production_trade_gate(
            raw.get("production_trade_gate"),
            required_mode="live_rules_canary",
        ).valid
        or rules_canary_contract.get("execution_scope") == "live_rules_canary"
        or sizing.get("execution_scope") == "live_rules_canary"
    ):
        return "live_rules_canary"
    return "live_ml"


def entry_opportunity_evidence_score(raw: dict[str, Any]) -> float | None:
    """Return a finite lifecycle-specific score for self-check coverage."""

    if entry_contract_lifecycle(raw) == "paper_bootstrap_canary":
        canary = _safe_dict(raw.get("paper_bootstrap_canary"))
        if _paper_canary_observation_reasons(canary):
            return None
        return _finite_value(
            _safe_dict(canary.get("selected_observation")).get(
                "objective_expected_return_pct"
            )
        )
    if entry_contract_lifecycle(raw) == "paper_exploration":
        return _finite_value(
            _safe_dict(raw.get("paper_exploration")).get("information_value_score")
        )
    if entry_contract_lifecycle(raw) == "normal_paper_trade":
        return _finite_value(
            _safe_dict(raw.get("normal_paper_trade")).get(
                "expected_net_return_pct"
            )
        )
    return _finite_value(_safe_dict(raw.get("opportunity_score")).get("score"))


def _entry_funding_risk_reasons(raw: dict[str, Any]) -> list[str]:
    """Reject new contracts whose projected funding loss exceeds planned risk."""

    opportunity = _safe_dict(raw.get("opportunity_score"))
    if "funding_cost" not in opportunity:
        return []
    funding = _safe_dict(opportunity.get("funding_cost"))
    sizing = _safe_dict(raw.get("profit_risk_sizing"))
    reasons: list[str] = []
    if funding.get("production_eligible") is not True:
        reasons.append("entry_funding_cost_incomplete")
        return reasons
    adverse_cost_pct = _finite_value(funding.get("adverse_cost_pct"))
    if adverse_cost_pct is None or adverse_cost_pct < 0.0:
        reasons.append("entry_funding_cost_invalid")
        return reasons
    final_notional = _safe_float(sizing.get("final_notional_usdt"), 0.0)
    planned_loss = _safe_float(sizing.get("planned_stressed_loss_usdt"), 0.0)
    if final_notional <= 0.0 or planned_loss <= 0.0:
        return reasons
    projected_funding_loss = final_notional * adverse_cost_pct / 100.0
    if projected_funding_loss > planned_loss + 1e-8:
        reasons.append("projected_adverse_funding_exceeds_planned_stressed_loss")
    return reasons


def validate_entry_execution_contract(
    raw: dict[str, Any],
    *,
    entry_action: Any | None = None,
    filled_notional_usdt: float = 0.0,
    executed: bool = False,
    filled_order_present: bool | None = None,
    authoritative_fill_complete: bool = False,
    allow_historical_settlement: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Validate the persisted contract for its declared execution lifecycle."""

    lifecycle = entry_contract_lifecycle(raw)
    if lifecycle == "normal_paper_trade":
        return validate_normal_paper_entry_contract(
            raw,
            filled_notional_usdt=filled_notional_usdt,
            executed=executed,
            filled_order_present=filled_order_present,
            authoritative_fill_complete=authoritative_fill_complete,
            allow_historical_settlement=allow_historical_settlement,
        )
    if lifecycle == "paper_bootstrap_canary":
        return validate_paper_canary_entry_contract(
            raw,
            filled_notional_usdt=filled_notional_usdt,
            executed=executed,
            filled_order_present=filled_order_present,
        )
    if lifecycle == "paper_training":
        return validate_paper_training_entry_contract(
            raw,
            filled_notional_usdt=filled_notional_usdt,
            executed=executed,
            filled_order_present=filled_order_present,
        )
    if lifecycle == "paper_exploration":
        return validate_paper_exploration_entry_contract(
            raw,
            filled_notional_usdt=filled_notional_usdt,
            executed=executed,
            filled_order_present=filled_order_present,
        )
    if lifecycle == "live_rules_canary":
        return validate_live_rules_canary_entry_contract(
            raw,
            entry_action=entry_action,
            filled_notional_usdt=filled_notional_usdt,
            executed=executed,
            filled_order_present=filled_order_present,
        )
    return validate_production_entry_contract(
        raw,
        filled_notional_usdt=filled_notional_usdt,
        executed=executed,
        filled_order_present=filled_order_present,
    )


def validate_paper_canary_entry_contract(
    raw: dict[str, Any],
    *,
    filled_notional_usdt: float = 0.0,
    executed: bool = False,
    filled_order_present: bool | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Validate a paper-only canary without applying production-return rules."""

    canary = _safe_dict(raw.get("paper_bootstrap_canary"))
    opportunity = _safe_dict(raw.get("opportunity_score"))
    observation = _safe_dict(canary.get("selected_observation"))
    sizing = _safe_dict(raw.get("profit_risk_sizing"))
    reasons = _paper_canary_observation_reasons(canary)
    bounded_fill_drift = _bounded_confirmed_fill_drift(
        observation=observation,
        opportunity=opportunity,
        sizing=sizing,
        minimum_reserve_fraction=PAPER_BOOTSTRAP_MIN_FILL_DRIFT_RESERVE_FRACTION,
    )
    bounded_fill_drift_accepted = bounded_fill_drift["accepted"] is True

    if canary.get("runtime_authorized") is not True:
        reasons.append("paper_canary_runtime_guard_not_authorized")
    runtime_guard = _safe_dict(canary.get("runtime_guard"))
    if not runtime_guard or _safe_list(runtime_guard.get("blocking_reasons")):
        reasons.append("paper_canary_runtime_guard_incomplete")

    if sizing.get("contract_version") != PAPER_BOOTSTRAP_SIZING_VERSION:
        reasons.append("paper_canary_sizing_version_invalid")
    if sizing.get("contract_lifecycle") != "paper_bootstrap_canary":
        reasons.append("paper_canary_sizing_lifecycle_mismatch")
    if sizing.get("execution_scope") != "paper_only":
        reasons.append("paper_canary_sizing_scope_invalid")
    if sizing.get("production_permission") is not False:
        reasons.append("paper_canary_sizing_production_permission_invalid")
    if (
        sizing.get("production_eligible") is not True
        and not bounded_fill_drift_accepted
    ):
        reasons.append("paper_canary_risk_contract_ineligible")
    sizing_provenance = _safe_dict(sizing.get("policy_provenance"))
    if (
        (
            not _provenance_complete(sizing_provenance)
            and not (
                bounded_fill_drift_accepted
                and _provenance_core_complete(sizing_provenance)
                and set(
                    filter(
                        None,
                        str(sizing_provenance.get("fallback_reason") or "").split(","),
                    )
                )
                == set(bounded_fill_drift["reasons"])
            )
        )
        or sizing_provenance.get("strategy_version") != PAPER_BOOTSTRAP_SIZING_VERSION
        or not str(sizing_provenance.get("contract_fingerprint") or "").strip()
    ):
        reasons.append("paper_canary_sizing_provenance_incomplete")

    risk_budget = _safe_float(sizing.get("risk_budget_usdt"))
    portfolio_budget = _safe_float(sizing.get("portfolio_risk_budget_usdt"))
    planned_loss = _safe_float(sizing.get("planned_stressed_loss_usdt"))
    stress_fraction = _safe_float(sizing.get("stressed_loss_fraction"))
    target_notional = _safe_float(sizing.get("target_notional_usdt"))
    final_notional = _safe_float(sizing.get("final_notional_usdt"))
    final_margin = _safe_float(sizing.get("final_margin_usdt"))
    available_margin = _safe_float(sizing.get("available_margin_usdt"))
    position_size = _safe_float(sizing.get("position_size_pct"))
    if (
        risk_budget <= 0
        or portfolio_budget <= 0
        or risk_budget > portfolio_budget + 1e-8
        or planned_loss <= 0
        or (
            planned_loss > risk_budget + 1e-8
            and not bounded_fill_drift_accepted
        )
    ):
        reasons.append("paper_canary_risk_budget_invalid")
    if stress_fraction <= 0 or not persisted_product_isclose(
        planned_loss,
        final_notional,
        stress_fraction,
    ):
        reasons.append("paper_canary_stressed_loss_algebra_mismatch")
    if final_notional <= 0 or (
        final_notional > target_notional + 1e-8
        and not bounded_fill_drift_accepted
    ):
        reasons.append("paper_canary_notional_invalid")
    effective_position_size = (
        final_margin / available_margin
        if final_margin > 0 and available_margin > 0
        else 0.0
    )
    if (
        final_margin <= 0
        or available_margin <= 0
        or (
            not bounded_fill_drift_accepted
            and (
                position_size <= 0
                or not isclose(
                    position_size,
                    effective_position_size,
                    rel_tol=1e-7,
                    abs_tol=1e-8,
                )
            )
        )
    ):
        reasons.append("paper_canary_sizing_identity_incomplete")

    portfolio = _safe_dict(sizing.get("portfolio_risk_snapshot"))
    if (
        portfolio.get("scope")
        not in {"paper_bootstrap_canary_positions_only", "paper_account_positions"}
        or _safe_float(portfolio.get("current_stressed_loss_usdt")) < 0
    ):
        reasons.append("paper_canary_portfolio_snapshot_incomplete")
    availability = _safe_dict(sizing.get("entry_instrument_availability"))
    leverage_tier = _safe_dict(sizing.get("leverage_tier_selection"))
    if availability.get("available") is not True:
        reasons.append("paper_canary_instrument_availability_unconfirmed")
    if leverage_tier.get("production_eligible") is not True:
        reasons.append("paper_canary_leverage_tier_ineligible")

    if opportunity.get("contract_lifecycle") == "paper_bootstrap_canary":
        annotated_score = _finite_value(opportunity.get("score"))
        normal_trade = canary.get("trade_kind") == "normal_strategy_trade"
        expected_score = _finite_value(
            observation.get(
                "observed_net_return_pct"
                if normal_trade
                else "objective_expected_return_pct"
            )
        )
        if (
            opportunity.get("score_kind")
            != (
                "paper_normal_expected_net_return"
                if normal_trade
                else "paper_canary_objective_expected_return"
            )
            or annotated_score is None
            or expected_score is None
            or not isclose(annotated_score, expected_score, abs_tol=1e-8)
            or opportunity.get("production_eligible") is not False
            or opportunity.get("production_permission") is not False
            or opportunity.get("observation_only") is not (not normal_trade)
            or opportunity.get("execution_scope") != "paper_only"
        ):
            reasons.append("paper_canary_opportunity_annotation_invalid")

    filled_notional = max(_safe_float(filled_notional_usdt), 0.0)
    if executed and filled_notional > 0 and not isclose(
        final_notional,
        filled_notional,
        rel_tol=1e-9,
        abs_tol=1e-8,
    ):
        reasons.append("filled_order_notional_differs_from_risk_contract")
    if executed and filled_order_present is not True:
        reasons.append("executed_entry_without_filled_order")

    reasons.extend(_entry_funding_risk_reasons(raw))
    reasons = list(dict.fromkeys(reasons))
    contract = {
        "contract_lifecycle": "paper_bootstrap_canary",
        "contract_complete": not reasons,
        "execution_scope": canary.get("execution_scope"),
        "production_permission": False,
        "observation_only": canary.get("trade_kind") != "normal_strategy_trade",
        "normal_strategy_trade": canary.get("trade_kind") == "normal_strategy_trade",
        "training_after_settlement": bool(
            canary.get("continuous_training_after_settlement")
        ),
        "artifact_version": canary.get("artifact_version"),
        "selected_side": canary.get("selected_side"),
        "opportunity_score": _finite_value(
            observation.get(
                "observed_net_return_pct"
                if canary.get("trade_kind") == "normal_strategy_trade"
                else "objective_expected_return_pct"
            )
        ),
        "observed_net_return_pct": _finite_value(
            observation.get("observed_net_return_pct")
        ),
        "risk_budget_usdt": risk_budget,
        "planned_stressed_loss_usdt": planned_loss,
        "final_notional_usdt": final_notional,
        "filled_order_notional_usdt": filled_notional,
        "production_source_count": 0,
        "bounded_fill_drift_accepted": bounded_fill_drift_accepted,
        "fill_drift_evidence": bounded_fill_drift,
        "effective_position_size_pct": effective_position_size,
    }
    return contract, reasons


def _bounded_confirmed_fill_drift(
    *,
    observation: dict[str, Any],
    opportunity: dict[str, Any],
    sizing: dict[str, Any],
    minimum_reserve_fraction: float,
) -> dict[str, Any]:
    """Validate a confirmed fill against its reserved risk ceiling."""

    rejected = {
        "accepted": False,
        "reasons": [],
        "reserve_fraction": 0.0,
        "notional_excess_fraction": 0.0,
        "risk_excess_fraction": 0.0,
    }
    reconciliations = [
        _safe_dict(item) for item in _safe_list(sizing.get("execution_reconciliations"))
    ]
    pre_submit = next(
        (
            item
            for item in reversed(reconciliations)
            if item.get("source") == "okx_pre_submit_order_shape"
            and item.get("eligible") is True
            and not _safe_list(item.get("reasons"))
        ),
        None,
    )
    confirmed_fill = next(
        (
            item
            for item in reversed(reconciliations)
            if item.get("source") == "okx_confirmed_entry_fill"
        ),
        None,
    )
    if not pre_submit or not confirmed_fill:
        return rejected

    fill_reasons = {
        str(reason) for reason in _safe_list(confirmed_fill.get("reasons")) if reason
    }
    allowed_reasons = {
        "execution_notional_exceeds_authoritative_target",
        "execution_position_exceeds_model_request",
        "execution_stressed_loss_exceeds_risk_budget",
    }
    confirmed_fill_eligible = confirmed_fill.get("eligible") is True
    if (
        not fill_reasons.issubset(allowed_reasons)
        or (confirmed_fill_eligible and fill_reasons)
        or (not confirmed_fill_eligible and not fill_reasons)
    ):
        return rejected

    target_notional = _safe_float(sizing.get("target_notional_usdt"))
    settled_notional = _safe_float(confirmed_fill.get("final_notional_usdt"))
    final_notional = _safe_float(sizing.get("final_notional_usdt"))
    risk_budget = _safe_float(sizing.get("risk_budget_usdt"))
    planned_loss = _safe_float(sizing.get("planned_stressed_loss_usdt"))
    declared_reserve_fraction = _safe_float(
        sizing.get("estimated_fill_drift_reserve_fraction")
    )


    declared_fill_ceiling = _safe_float(sizing.get("fill_notional_ceiling_usdt"))
    observation_cost_pct = _safe_float(
        observation.get("current_execution_cost_pct")
    )
    opportunity_cost_pct = _safe_float(
        _safe_dict(opportunity.get("execution_cost")).get("total_pct")
    )
    observed_reserve_fraction = max(
        max(observation_cost_pct, opportunity_cost_pct) / 100.0,
        minimum_reserve_fraction,
    )
    explicit_reserve_contract = bool(
        declared_reserve_fraction > 0
        and declared_fill_ceiling > 0
        and isclose(
            target_notional * (1.0 + declared_reserve_fraction),
            declared_fill_ceiling,
            rel_tol=1e-7,
            abs_tol=1e-8,
        )
        and declared_reserve_fraction + 1e-8 >= observed_reserve_fraction
    )
    reserve_fraction = (
        declared_reserve_fraction
        if explicit_reserve_contract
        else observed_reserve_fraction
    )
    fill_ceiling = (
        declared_fill_ceiling
        if explicit_reserve_contract
        else target_notional * (1.0 + reserve_fraction)
    )
    if (
        target_notional <= 0
        or settled_notional <= 0
        or risk_budget <= 0
        or planned_loss <= 0
        or reserve_fraction <= 0
        or not isclose(final_notional, settled_notional, rel_tol=1e-9, abs_tol=1e-8)
    ):
        return rejected
    notional_excess = max(settled_notional / target_notional - 1.0, 0.0)
    risk_excess = max(planned_loss / risk_budget - 1.0, 0.0)
    strict_accepted = bool(
        notional_excess <= reserve_fraction + 1e-8
        and settled_notional <= fill_ceiling + 1e-8
        and (
            planned_loss <= risk_budget + 1e-8
            if explicit_reserve_contract
            else risk_excess <= reserve_fraction + 1e-8
        )
    )
    # A fill is accepted only when the current persisted reserve contract
    # covers both notional and stressed-loss drift. Historical tolerance
    # thresholds are intentionally not part of the execution protocol.
    accepted = strict_accepted
    return {
        "accepted": accepted,
        "reasons": sorted(fill_reasons),
        "reserve_fraction": reserve_fraction,
        "notional_excess_fraction": notional_excess,
        "risk_excess_fraction": risk_excess,
        "fill_notional_ceiling_usdt": fill_ceiling,
        "explicit_reserve_contract": explicit_reserve_contract,
        "pre_submit_notional_usdt": _safe_float(
            pre_submit.get("final_notional_usdt")
        ),
        "settled_notional_usdt": settled_notional,
        "source": (
            "persisted_canary_fill_reserve_and_okx_reconciliations"
            if explicit_reserve_contract
            else "cost_bound_and_okx_reconciliations"
        ),
    }


def _authoritative_minimum_fill_settlement(
    *,
    sizing: dict[str, Any],
    filled_notional_usdt: float,
    executed: bool,
    filled_order_present: bool | None,
    authoritative_fill_complete: bool,
) -> dict[str, Any]:
    """Accept a historical below-minimum plan only from a bounded OKX fill."""

    final_notional = _safe_float(sizing.get("final_notional_usdt"), 0.0)
    minimum_notional = _safe_float(sizing.get("minimum_order_notional_usdt"), 0.0)
    filled_notional = max(_safe_float(filled_notional_usdt, 0.0), 0.0)
    fill_ceiling = _safe_float(sizing.get("fill_notional_ceiling_usdt"), 0.0)
    risk_budget = _safe_float(sizing.get("risk_budget_usdt"), 0.0)
    stress_fraction = _safe_float(sizing.get("stressed_loss_fraction"), 0.0)
    reserve_fraction = max(
        _safe_float(sizing.get("estimated_fill_drift_reserve_fraction"), 0.0),
        NORMAL_PAPER_TRADE_MIN_FILL_DRIFT_RESERVE_FRACTION,
    )
    notional_excess_fraction = (
        max(filled_notional / final_notional - 1.0, 0.0)
        if final_notional > 0.0
        else 0.0
    )
    filled_stressed_loss = filled_notional * stress_fraction
    accepted = bool(
        executed
        and filled_order_present is True
        and authoritative_fill_complete
        and final_notional > 0.0
        and minimum_notional > 0.0
        and final_notional + 1e-8 < minimum_notional
        and filled_notional + 1e-8 >= minimum_notional
        and fill_ceiling > 0.0
        and filled_notional <= fill_ceiling + 1e-8
        and notional_excess_fraction <= reserve_fraction + 1e-8
        and risk_budget > 0.0
        and stress_fraction > 0.0
        and filled_stressed_loss <= risk_budget + 1e-8
    )
    return {
        "accepted": accepted,
        "source": "authoritative_okx_historical_fill" if accepted else None,
        "final_notional_usdt": final_notional,
        "minimum_order_notional_usdt": minimum_notional,
        "filled_notional_usdt": filled_notional,
        "fill_notional_ceiling_usdt": fill_ceiling,
        "reserve_fraction": reserve_fraction,
        "notional_excess_fraction": notional_excess_fraction,
        "filled_stressed_loss_usdt": filled_stressed_loss,
        "risk_budget_usdt": risk_budget,
        "authoritative_fill_complete": authoritative_fill_complete,
    }


def _confirmed_partial_fill_settlement(
    sizing: dict[str, Any],
    *,
    filled_notional: float,
    executed: bool,
    filled_order_present: bool | None,
    authoritative_fill_complete: bool,
) -> bool:
    history = [row for row in _safe_list(sizing.get("execution_reconciliations")) if isinstance(row, dict)]
    confirmed = history[-1] if history else {}
    only_minimum_failure = {"execution_notional_below_exchange_minimum"}
    recorded_reasons = set(_safe_list(confirmed.get("reasons")))
    sizing_reasons = set(filter(None, str(sizing.get("reason") or "").split(",")))
    provenance_reasons = set(
        filter(None, str(_safe_dict(sizing.get("policy_provenance")).get("fallback_reason") or "").split(","))
    )
    return bool(
        executed
        and filled_order_present is True
        and authoritative_fill_complete
        and confirmed.get("source") == "okx_confirmed_entry_fill"
        and recorded_reasons <= only_minimum_failure
        and (
            sizing.get("production_eligible") is True
            or (sizing_reasons == only_minimum_failure and provenance_reasons == only_minimum_failure)
        )
        and isclose(
            filled_notional, _safe_float(sizing.get("final_notional_usdt")), rel_tol=1e-7, abs_tol=1e-8
        )
        and confirmed_fill_has_valid_submission(sizing, _safe_dict(confirmed.get("facts")), filled_notional)
    )


def validate_normal_paper_entry_contract(
    raw: dict[str, Any],
    *,
    filled_notional_usdt: float = 0.0,
    executed: bool = False,
    filled_order_present: bool | None = None,
    authoritative_fill_complete: bool = False,
    allow_historical_settlement: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Validate one canonical normal-paper contract.

    Historical envelopes are normalized before validation. The normalized
    object can support settlement/recovery of an existing fill, but it never
    becomes an authorization envelope for a new submission.
    """

    source_normal_trade = _safe_dict(raw.get("normal_paper_trade"))
    normalized_normal_trade = normalize_normal_paper_contract(source_normal_trade)
    historical_normal_trade = bool(
        normalized_normal_trade
        and normalized_normal_trade.get("protocol_state") == "historical_normalized"
    )
    normal_trade = normalized_normal_trade or source_normal_trade
    training_entry = (
        str(normal_trade.get("selection_reason") or "").strip()
        == "paper_training_entry"
    )
    # v23 and later used the normal risk budget. Validate their settled fills
    # against the caps in effect at submission.
    historical_shared_risk_training = bool(
        historical_normal_trade
        and training_entry
        and source_normal_trade.get("version") in HISTORICAL_SHARED_RISK_PAPER_TRAINING_VERSIONS
    )
    if historical_normal_trade:
        raw = dict(raw)
        raw["normal_paper_trade"] = normal_trade
    sizing = _safe_dict(raw.get("profit_risk_sizing"))
    opportunity = _safe_dict(raw.get("opportunity_score"))
    execution_cost = _safe_dict(opportunity.get("execution_cost"))
    pre_order = _safe_dict(raw.get("pre_order_execution_facts"))
    sizing_pass = _safe_dict(raw.get("execution_cost_sizing_pass"))
    filled_notional = max(_safe_float(filled_notional_usdt, 0.0), 0.0)
    confirmed_partial_fill = _confirmed_partial_fill_settlement(
        sizing,
        filled_notional=filled_notional,
        executed=executed,
        filled_order_present=filled_order_present,
        authoritative_fill_complete=authoritative_fill_complete,
    )
    confirmed_observation_settlement = bool(
        confirmed_partial_fill
        and normal_trade.get("selection_reason")
        in {"paper_quality_observation", "paper_training_entry"}
    )
    # A historical training fill may still need settlement/replay validation,
    # but a new training decision must not bypass the current fee-after-return
    # and sizing contract.  The old unconditional training bypass was the
    # path that allowed a negative-net sample to become a real minimum order.
    training_settlement = bool(
        training_entry
        and executed
        and filled_order_present is True
        and authoritative_fill_complete
    )
    reasons = (
        historical_normalized_contract_reasons(source_normal_trade)
        if historical_normal_trade
        else normal_paper_trade_observation_contract_reasons(normal_trade)
        if confirmed_observation_settlement
        else normal_paper_entry_contract_reasons(normal_trade)
    )
    if historical_normal_trade and not allow_historical_settlement:
        reasons.append("normal_paper_historical_contract_not_authorized_for_new_entry")

    risk_budget = _safe_float(sizing.get("risk_budget_usdt"), 0.0)
    planned_loss = _safe_float(sizing.get("planned_stressed_loss_usdt"), 0.0)
    stress = _safe_float(sizing.get("stressed_loss_fraction"), 0.0)
    final_notional = _safe_float(sizing.get("final_notional_usdt"), 0.0)
    target_notional = _safe_float(sizing.get("target_notional_usdt"), 0.0)
    fill_ceiling = _safe_float(sizing.get("fill_notional_ceiling_usdt"), 0.0)
    minimum_notional = _safe_float(sizing.get("minimum_order_notional_usdt"), 0.0)
    equity = _safe_float(sizing.get("account_equity_usdt"), 0.0)
    leverage = _safe_float(sizing.get("final_leverage"), 0.0)
    single_cap = _safe_float(
        normal_trade.get("single_trade_risk_fraction_cap"), 0.0
    )
    # Historical settlement must validate the cap that was actually persisted
    # with the filled order.  The normalized projection intentionally carries
    # current semantics for analysis/training, but replacing the source cap
    # here would turn valid old fills into false execution violations.
    settlement_single_cap = (
        _safe_float(source_normal_trade.get("single_trade_risk_fraction_cap"), 0.0)
        if historical_normal_trade
        else single_cap
    )
    # Historical normalization intentionally projects current semantics for
    # analysis/training. Execution settlement must instead use the immutable
    # caps persisted in the source envelope, including the training portfolio
    # cap and the training single-trade cap.
    settlement_portfolio_cap = (
        _safe_float(source_normal_trade.get("portfolio_risk_fraction_cap"), float("nan"))
        if historical_normal_trade
        else _safe_float(normal_trade.get("portfolio_risk_fraction_cap"), float("nan"))
    )
    bounded_fill_drift = _bounded_confirmed_fill_drift(
        observation={
            "current_execution_cost_pct": execution_cost.get("total_pct"),
        },
        opportunity=opportunity,
        sizing=sizing,
        minimum_reserve_fraction=(
            NORMAL_PAPER_TRADE_MIN_FILL_DRIFT_RESERVE_FRACTION
        ),
    )
    bounded_fill_drift_accepted = bool(
        executed and bounded_fill_drift.get("accepted") is True
    )
    confirmed_drift_settlement = bool(
        executed and filled_order_present is True and authoritative_fill_complete
        and bounded_fill_drift_accepted
    )
    minimum_fill_settlement = _authoritative_minimum_fill_settlement(
        sizing=sizing,
        filled_notional_usdt=filled_notional,
        executed=executed,
        filled_order_present=filled_order_present,
        authoritative_fill_complete=authoritative_fill_complete,
    )
    minimum_fill_settlement_accepted = bool(
        minimum_fill_settlement.get("accepted") is True
    )
    historical_sizing_settlement = bool(
        allow_historical_settlement
        and executed
        and filled_order_present is True
        and sizing.get("contract_version")
        in HISTORICAL_NORMAL_PAPER_TRADE_SIZING_VERSIONS
    )
    if (
        sizing.get("contract_version") != NORMAL_PAPER_TRADE_SIZING_VERSION
        and not historical_sizing_settlement
    ):
        reasons.append("normal_paper_sizing_version_invalid")
    if sizing.get("contract_lifecycle") != "normal_paper_trade":
        reasons.append("normal_paper_sizing_lifecycle_invalid")
    if sizing.get("execution_scope") != "paper_only":
        reasons.append("normal_paper_sizing_scope_invalid")
    if sizing.get("production_permission") is not False:
        reasons.append("normal_paper_sizing_production_permission_invalid")
    if (
        sizing.get("production_eligible") is not True
        and not training_settlement
        and not confirmed_partial_fill
        and not confirmed_drift_settlement
    ):
        reasons.append("normal_paper_sizing_ineligible")
    if (
        not historical_normal_trade
        and not training_settlement
        and not confirmed_observation_settlement
        and not (
            allow_historical_settlement
            and executed
            and filled_order_present is True
        )
        and _safe_float(sizing.get("expected_net_return_pct"), 0.0) <= 0.0
    ):
        reasons.append("normal_paper_size_aware_expected_net_not_positive")
    sizing_return_lcb = _finite_value(sizing.get("return_lcb_pct"))
    if (
        not historical_normal_trade
        and not confirmed_observation_settlement
        and not (allow_historical_settlement and executed and filled_order_present is True)
        and sizing_return_lcb is None
    ):
        reasons.append("normal_paper_size_aware_downside_return_missing")
    if (
        not executed
        # A bounded training entry samples at a positive fee-after mean; its
        # conservative bound is expected to be negative and only sizes the
        # stop and stress budget.  Ordinary entries still require it positive.
        and not training_entry
        and sizing_return_lcb is not None
        and sizing_return_lcb <= 0.0
    ):
        reasons.append("normal_paper_size_aware_return_lcb_not_positive")
    if training_entry and not executed:
        distribution = _safe_dict(opportunity.get("return_distribution_contract"))
        objective = _finite_value(distribution.get("objective_expected_return_pct"))
        quoted_lcb = _finite_value(opportunity.get("return_lcb_pct"))
        contract_objective = _finite_value(normal_trade.get("objective_net_return_pct"))
        if objective is None or any(
            value is None or not isclose(value, objective, rel_tol=0.0, abs_tol=1e-8)
            for value in (quoted_lcb, sizing_return_lcb, contract_objective)
        ):
            reasons.append("paper_training_risk_adjusted_return_mismatch")
        # The three quotes must still agree and be present.  The sign of the
        # conservative bound is audited for a bounded training entry rather
        # than required to be positive: the bound already sizes the stressed
        # loss and the stop, and demanding it positive means demanding an
        # ~84% win probability, which starves the training channel.
        if objective is None:
            reasons.append("paper_training_risk_adjusted_return_mismatch")
    if training_entry and not historical_normal_trade:
        if (not executed or not historical_sizing_settlement) and (
            sizing_return_lcb is not None
            and stress + 1e-8 < -sizing_return_lcb / 100.0
        ):
            reasons.append("paper_training_downside_stress_understated")
        if executed and not historical_sizing_settlement and sizing_return_lcb is None:
            reasons.append("normal_paper_size_aware_downside_return_missing")
        if not executed and not paper_training_order_economics(
            final_notional,
            _safe_float(sizing.get("expected_net_return_pct")),
            stress,
            # The review floor scales with the bounded training budget.
            minimum_profit_usdt=(
                PAPER_TRAINING_BOUNDED_MIN_EXPECTED_PROFIT_USDT
                if historical_sizing_settlement is False
                else None
            ),
        )["passed"]:
            reasons.append("paper_training_order_value_below_minimum")
    if not (
        _provenance_complete(sizing.get("policy_provenance"))
        or (
            (confirmed_partial_fill or confirmed_drift_settlement)
            and _provenance_core_complete(sizing.get("policy_provenance"))
        )
    ):
        reasons.append("normal_paper_sizing_provenance_incomplete")
    if not str(
        _safe_dict(sizing.get("policy_provenance")).get("contract_fingerprint")
        or ""
    ):
        reasons.append("normal_paper_sizing_fingerprint_missing")
    if equity <= 0.0 or risk_budget <= 0.0:
        reasons.append("normal_paper_account_risk_budget_incomplete")
    if (
        (planned_loss <= 0.0 or planned_loss > risk_budget + 1e-8)
        and not confirmed_drift_settlement
        and not training_settlement
    ):
        reasons.append("normal_paper_planned_loss_invalid")
    if (
        settlement_single_cap <= 0.0
        or risk_budget > equity * settlement_single_cap + 1e-8
    ):
        reasons.append("normal_paper_single_trade_risk_cap_exceeded")
    if historical_shared_risk_training and not isclose(
        settlement_single_cap,
        NORMAL_PAPER_TRADE_MAX_SINGLE_TRADE_RISK_FRACTION,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        reasons.append("normal_paper_training_shared_risk_policy_invalid")
    if historical_normal_trade and training_entry and not historical_shared_risk_training:
        portfolio_cap = settlement_portfolio_cap
        training_single_cap = settlement_single_cap
        portfolio_budget = _safe_float(
            sizing.get("portfolio_risk_budget_usdt"),
            float("nan"),
        )
        current_portfolio_risk = _safe_float(
            sizing.get("current_training_portfolio_stressed_loss_usdt"),
            float("nan"),
        )
        expected_portfolio_budget = (
            equity * HISTORICAL_PAPER_TRAINING_PORTFOLIO_RISK_FRACTION
        )
        if (
            sizing.get("portfolio_risk_limit_applied") is not True
            or not isclose(
                portfolio_cap,
                HISTORICAL_PAPER_TRAINING_PORTFOLIO_RISK_FRACTION,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            or not isclose(
                portfolio_budget,
                expected_portfolio_budget,
                rel_tol=1e-8,
                abs_tol=1e-8,
            )
            or not isfinite(current_portfolio_risk)
            or current_portfolio_risk < 0.0
            or not isclose(
                training_single_cap,
                HISTORICAL_PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        ):
            reasons.append("normal_paper_training_portfolio_budget_invalid")
        if (
            current_portfolio_risk + planned_loss > portfolio_budget + 1e-8
            or risk_budget
            > portfolio_budget - current_portfolio_risk + 1e-8
        ):
            reasons.append("normal_paper_training_portfolio_risk_cap_exceeded")
    elif (
        (not historical_normal_trade or historical_shared_risk_training)
        and sizing.get("portfolio_risk_limit_applied") is not False
    ):
        reasons.append("normal_paper_unexpected_portfolio_risk_limit")
    if stress <= 0.0 or not persisted_product_isclose(
        planned_loss,
        final_notional,
        stress,
    ):
        reasons.append("normal_paper_stressed_loss_algebra_mismatch")
    if (
        final_notional <= 0.0
        or target_notional <= 0.0
        or (
            final_notional > target_notional + 1e-8
            and not bounded_fill_drift_accepted
        )
    ):
        reasons.append("normal_paper_notional_invalid")
    if (
        fill_ceiling <= 0.0
        or (
            final_notional > fill_ceiling + 1e-8
            and not bounded_fill_drift_accepted
        )
    ):
        reasons.append("normal_paper_fill_ceiling_invalid")
    if minimum_notional <= 0.0 or (
        final_notional + 1e-8 < minimum_notional
        and not minimum_fill_settlement_accepted
        and not confirmed_partial_fill
    ):
        reasons.append("normal_paper_minimum_order_invalid")
    tier_max_leverage = _safe_float(
        _safe_dict(sizing.get("leverage_tier_selection")).get("max_leverage"),
        0.0,
    )
    if not historical_normal_trade:
        dynamic_leverage = _safe_dict(sizing.get("dynamic_leverage_decision"))
        model_requested_leverage = _safe_float(
            sizing.get("model_requested_leverage"),
            0.0,
        )
        if leverage < 1.0 or not isclose(leverage, float(int(leverage)), abs_tol=1e-8):
            reasons.append("normal_paper_leverage_invalid")
        if tier_max_leverage < 1.0 or leverage > tier_max_leverage + 1e-8:
            reasons.append("normal_paper_leverage_exceeds_okx_tier")
        if dynamic_leverage.get("version") != "dynamic_leverage_allocator_v5":
            reasons.append("normal_paper_dynamic_leverage_contract_missing")
        if (
            model_requested_leverage > 1.0
            and sizing.get("model_leverage_is_explicit") is True
            and leverage > model_requested_leverage + 1e-8
        ):
            reasons.append("normal_paper_leverage_exceeds_model_request")
    elif leverage < 1.0 or not isclose(leverage, float(int(leverage)), abs_tol=1e-8):
        reasons.append("normal_paper_leverage_invalid")
    if execution_cost.get("production_eligible") is not True or (
        _safe_float(execution_cost.get("total_pct"), 0.0) <= 0.0
    ):
        reasons.append("normal_paper_execution_cost_incomplete")
    if execution_cost.get("order_size_complete") is not True:
        reasons.append("normal_paper_order_size_cost_incomplete")
    if (
        _safe_float(execution_cost.get("order_notional_usdt"), 0.0) + 1e-8
        < final_notional
        and not bounded_fill_drift_accepted
    ):
        reasons.append("normal_paper_execution_cost_notional_too_small")
    if pre_order.get("production_eligible") is not True or not str(
        pre_order.get("input_fingerprint") or ""
    ).strip():
        reasons.append("normal_paper_pre_order_facts_incomplete")
    if sizing_pass.get("order_size_complete") is not True:
        reasons.append("normal_paper_size_aware_cost_incomplete")
    if (
        executed
        and filled_notional > fill_ceiling + 1e-8
        and not bounded_fill_drift_accepted
    ):
        reasons.append("normal_paper_filled_notional_exceeds_risk_budget")
    if executed and filled_order_present is False:
        reasons.append("executed_entry_without_filled_order")

    reasons.extend(_entry_funding_risk_reasons(raw))
    reasons = list(dict.fromkeys(reasons))
    return (
        {
            "contract_lifecycle": "normal_paper_trade",
            "contract_complete": not reasons,
            "execution_scope": normal_trade.get("execution_scope"),
            "production_permission": normal_trade.get("production_permission"),
            "entry_type": normal_trade.get("entry_type"),
            "selection_reason": normal_trade.get("selection_reason"),
            "decision_authority": normal_trade.get("decision_authority"),
            "quant_evidence_families": list(
                normal_trade.get("quant_evidence_families") or []
            ),
            "expected_net_return_pct": _finite_value(
                normal_trade.get("expected_net_return_pct")
            ),
            "objective_net_return_pct": _finite_value(
                normal_trade.get("objective_net_return_pct")
            ),
            "planned_stressed_loss_usdt": planned_loss,
            "final_notional_usdt": final_notional,
            "minimum_order_notional_usdt": minimum_notional,
            "filled_notional_usdt": filled_notional,
        "bounded_fill_drift_accepted": bounded_fill_drift_accepted,
            "fill_drift_evidence": bounded_fill_drift,
            "historical_minimum_fill_settlement_accepted": (
                minimum_fill_settlement_accepted
            ),
            "historical_minimum_fill_settlement_evidence": (
                minimum_fill_settlement
            ),
            "confirmed_partial_fill_settlement_accepted": confirmed_partial_fill,
        },
        reasons,
    )


def validate_paper_training_entry_contract(
    raw: dict[str, Any],
    *,
    filled_notional_usdt: float = 0.0,
    executed: bool = False,
    filled_order_present: bool | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Validate a loss-tolerant paper bootstrap entry without profit gates."""

    training = _safe_dict(raw.get("paper_training"))
    sizing = _safe_dict(raw.get("profit_risk_sizing"))
    opportunity = _safe_dict(raw.get("opportunity_score"))
    execution_cost = _safe_dict(opportunity.get("execution_cost"))
    pre_order = _safe_dict(raw.get("pre_order_execution_facts"))
    sizing_pass = _safe_dict(raw.get("execution_cost_sizing_pass"))
    reasons = paper_training_contract_reasons(training)
    bounded_fill_drift = _bounded_confirmed_fill_drift(
        observation={},
        opportunity=opportunity,
        sizing=sizing,
        minimum_reserve_fraction=PAPER_TRAINING_MIN_FILL_DRIFT_RESERVE_FRACTION,
    )
    bounded_fill_drift_accepted = bounded_fill_drift["accepted"] is True
    if training.get("version") != PAPER_TRAINING_VERSION:
        reasons.append("paper_training_version_invalid")
    if sizing.get("contract_version") != PAPER_TRAINING_SIZING_VERSION:
        reasons.append("paper_training_sizing_version_invalid")
    if sizing.get("contract_lifecycle") != "paper_training":
        reasons.append("paper_training_sizing_lifecycle_invalid")
    if sizing.get("execution_scope") != "paper_only":
        reasons.append("paper_training_sizing_scope_invalid")
    if sizing.get("production_permission") is not False:
        reasons.append("paper_training_sizing_production_permission_invalid")
    if (
        sizing.get("production_eligible") is not True
        and not bounded_fill_drift_accepted
    ):
        reasons.append("paper_training_sizing_ineligible")
    sizing_provenance = _safe_dict(sizing.get("policy_provenance"))
    if not (
        _provenance_complete(sizing_provenance)
        or (
            bounded_fill_drift_accepted
            and _provenance_core_complete(sizing_provenance)
            and set(
                filter(
                    None,
                    str(sizing_provenance.get("fallback_reason") or "").split(","),
                )
            )
            == set(bounded_fill_drift["reasons"])
        )
    ):
        reasons.append("paper_training_sizing_provenance_incomplete")
    if not str(sizing_provenance.get("contract_fingerprint") or ""):
        reasons.append("paper_training_sizing_fingerprint_missing")

    stress = _safe_float(sizing.get("stressed_loss_fraction"))
    planned_loss = _safe_float(sizing.get("planned_stressed_loss_usdt"))
    target_notional = _safe_float(sizing.get("target_notional_usdt"))
    final_notional = _safe_float(sizing.get("final_notional_usdt"))
    final_leverage = _safe_float(sizing.get("final_leverage"))
    equity = _safe_float(sizing.get("account_equity_usdt"))
    risk_budget = _safe_float(sizing.get("risk_budget_usdt"))
    portfolio_budget = _safe_float(sizing.get("portfolio_risk_budget_usdt"))
    if stress <= 0 or not persisted_product_isclose(
        planned_loss,
        final_notional,
        stress,
    ):
        reasons.append("paper_training_stressed_loss_algebra_mismatch")
    if (
        final_notional <= 0
        or target_notional <= 0
        or (
            final_notional > target_notional + 1e-8
            and not bounded_fill_drift_accepted
        )
    ):
        reasons.append("paper_training_notional_invalid")
    if final_leverage < 1:
        reasons.append("paper_training_leverage_invalid")
    if equity <= 0 or risk_budget > (
        equity * PAPER_TRAINING_MAX_SINGLE_TRADE_RISK_FRACTION + 1e-8
    ):
        reasons.append("paper_training_single_trade_risk_cap_exceeded")
    if portfolio_budget > (
        equity * PAPER_TRAINING_MAX_PORTFOLIO_RISK_FRACTION + 1e-8
    ):
        reasons.append("paper_training_portfolio_risk_cap_exceeded")
    if execution_cost.get("production_eligible") is not True:
        reasons.append("paper_training_execution_cost_incomplete")
    if execution_cost.get("order_size_complete") is not True:
        reasons.append("paper_training_order_size_cost_incomplete")
    if (
        _safe_float(execution_cost.get("order_notional_usdt")) + 1e-8
        < final_notional
        and not bounded_fill_drift_accepted
    ):
        reasons.append("paper_training_execution_cost_notional_too_small")
    if pre_order.get("production_eligible") is not True or not str(
        pre_order.get("input_fingerprint") or ""
    ).strip():
        reasons.append("paper_training_pre_order_facts_incomplete")
    if sizing_pass.get("order_size_complete") is not True:
        reasons.append("paper_training_size_aware_cost_incomplete")
    filled_notional = max(_safe_float(filled_notional_usdt), 0.0)
    if (
        executed
        and filled_notional > target_notional + 1e-8
        and not bounded_fill_drift_accepted
    ):
        reasons.append("paper_training_filled_notional_exceeds_target")
    if executed and filled_order_present is False:
        reasons.append("executed_entry_without_filled_order")
    reasons.extend(_entry_funding_risk_reasons(raw))
    reasons = list(dict.fromkeys(reasons))
    return (
        {
            "contract_lifecycle": "paper_training",
            "contract_complete": not reasons,
            "execution_scope": training.get("execution_scope"),
            "production_permission": training.get("production_permission"),
            "trade_is_normal": training.get("trade_is_normal"),
            "loss_tolerant_for_training": training.get("loss_tolerant_for_training"),
            "expected_net_return_pct": _safe_float(
                training.get("expected_net_return_pct")
            ),
            "return_lcb_pct": _safe_float(training.get("return_lcb_pct")),
            "planned_stressed_loss_usdt": planned_loss,
            "final_notional_usdt": final_notional,
            "final_leverage": final_leverage,
            "filled_notional_usdt": filled_notional,
            "bounded_fill_drift_accepted": bounded_fill_drift_accepted,
            "fill_drift_evidence": bounded_fill_drift,
        },
        reasons,
    )


def validate_paper_exploration_entry_contract(
    raw: dict[str, Any],
    *,
    filled_notional_usdt: float = 0.0,
    executed: bool = False,
    filled_order_present: bool | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Validate a real paper trade with a bounded exploration risk profile."""

    exploration = _safe_dict(raw.get("paper_exploration"))
    sizing = _safe_dict(raw.get("profit_risk_sizing"))
    opportunity = _safe_dict(raw.get("opportunity_score"))
    execution_cost = _safe_dict(opportunity.get("execution_cost"))
    pre_order = _safe_dict(raw.get("pre_order_execution_facts"))
    sizing_pass = _safe_dict(raw.get("execution_cost_sizing_pass"))
    reasons = paper_exploration_contract_reasons(exploration)
    risk_budget = _safe_float(sizing.get("risk_budget_usdt"), 0.0)
    portfolio_budget = _safe_float(sizing.get("portfolio_risk_budget_usdt"), 0.0)
    planned_loss = _safe_float(sizing.get("planned_stressed_loss_usdt"), 0.0)
    stress = _safe_float(sizing.get("stressed_loss_fraction"), 0.0)
    final_notional = _safe_float(sizing.get("final_notional_usdt"), 0.0)
    target_notional = _safe_float(sizing.get("target_notional_usdt"), 0.0)
    equity = _safe_float(sizing.get("account_equity_usdt"), 0.0)
    final_leverage = _safe_float(sizing.get("final_leverage"), 0.0)
    single_cap = _safe_float(
        exploration.get("single_trade_risk_fraction_cap"),
        0.0,
    )
    portfolio_cap = _safe_float(
        exploration.get("portfolio_risk_fraction_cap"),
        0.0,
    )

    if exploration.get("version") != PAPER_EXPLORATION_VERSION:
        reasons.append("paper_exploration_version_invalid")
    if sizing.get("contract_version") != PAPER_EXPLORATION_SIZING_VERSION:
        reasons.append("paper_exploration_sizing_version_invalid")
    if sizing.get("contract_lifecycle") != "paper_exploration":
        reasons.append("paper_exploration_sizing_lifecycle_invalid")
    if sizing.get("execution_scope") != "paper_only":
        reasons.append("paper_exploration_sizing_scope_invalid")
    if sizing.get("production_permission") is not False:
        reasons.append("paper_exploration_sizing_production_permission_invalid")
    if sizing.get("production_eligible") is not True:
        reasons.append("paper_exploration_sizing_ineligible")
    if not _provenance_complete(sizing.get("policy_provenance")):
        reasons.append("paper_exploration_sizing_provenance_incomplete")
    if not str(_safe_dict(sizing.get("policy_provenance")).get("contract_fingerprint") or ""):
        reasons.append("paper_exploration_sizing_fingerprint_missing")
    if equity <= 0 or risk_budget <= 0 or portfolio_budget <= 0:
        reasons.append("paper_exploration_account_risk_budget_incomplete")
    if planned_loss <= 0 or planned_loss > risk_budget + 1e-8:
        reasons.append("paper_exploration_planned_loss_invalid")
    if (
        single_cap <= 0
        or single_cap > PAPER_EXPLORATION_MAX_SINGLE_TRADE_RISK_FRACTION
        or risk_budget > equity * single_cap + 1e-8
    ):
        reasons.append("paper_exploration_single_trade_risk_cap_exceeded")
    if (
        portfolio_cap <= 0
        or portfolio_cap > PAPER_EXPLORATION_MAX_PORTFOLIO_RISK_FRACTION
        or portfolio_budget > equity * portfolio_cap + 1e-8
    ):
        reasons.append("paper_exploration_portfolio_risk_cap_exceeded")
    if stress <= 0 or not persisted_product_isclose(
        planned_loss,
        final_notional,
        stress,
    ):
        reasons.append("paper_exploration_stressed_loss_algebra_mismatch")
    if final_notional <= 0 or final_notional > target_notional + 1e-8:
        reasons.append("paper_exploration_notional_invalid")
    if not isclose(final_leverage, 1.0, abs_tol=1e-8):
        reasons.append("paper_exploration_leverage_must_be_one")
    if execution_cost.get("production_eligible") is not True:
        reasons.append("paper_exploration_execution_cost_incomplete")
    if execution_cost.get("order_size_complete") is not True:
        reasons.append("paper_exploration_order_size_cost_incomplete")
    if _safe_float(execution_cost.get("order_notional_usdt"), 0.0) + 1e-8 < final_notional:
        reasons.append("paper_exploration_execution_cost_notional_too_small")
    if pre_order.get("production_eligible") is not True or not str(
        pre_order.get("input_fingerprint") or ""
    ).strip():
        reasons.append("paper_exploration_pre_order_facts_incomplete")
    if sizing_pass.get("order_size_complete") is not True:
        reasons.append("paper_exploration_size_aware_cost_incomplete")
    filled_notional = max(_safe_float(filled_notional_usdt, 0.0), 0.0)
    risk_notional_ceiling = risk_budget / stress if risk_budget > 0 and stress > 0 else 0.0
    if executed and filled_notional > risk_notional_ceiling + 1e-8:
        reasons.append("paper_exploration_filled_notional_exceeds_risk_budget")
    if executed and filled_order_present is False:
        reasons.append("executed_entry_without_filled_order")
    reasons.extend(_entry_funding_risk_reasons(raw))
    reasons = list(dict.fromkeys(reasons))
    return (
        {
            "contract_lifecycle": "paper_exploration",
            "contract_complete": not reasons,
            "execution_scope": exploration.get("execution_scope"),
            "production_permission": exploration.get("production_permission"),
            "trade_is_normal": exploration.get("trade_is_normal"),
            "expected_net_return_pct": _safe_float(
                exploration.get("expected_net_return_pct"),
                0.0,
            ),
            "return_lcb_pct": _safe_float(exploration.get("return_lcb_pct"), 0.0),
            "information_value_score": _safe_float(
                exploration.get("information_value_score"),
                0.0,
            ),
            "risk_budget_usdt": risk_budget,
            "planned_stressed_loss_usdt": planned_loss,
            "final_notional_usdt": final_notional,
            "final_leverage": final_leverage,
            "filled_notional_usdt": filled_notional,
        },
        reasons,
    )


def _paper_canary_observation_reasons(canary: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if canary.get("version") != PAPER_BOOTSTRAP_CANARY_VERSION:
        reasons.append("paper_canary_version_invalid")
    if canary.get("authorized") is not True or canary.get("requested") is not True:
        reasons.append("paper_canary_not_authorized")
    if canary.get("execution_scope") != "paper_only":
        reasons.append("paper_canary_scope_invalid")
    if canary.get("production_permission") is not False:
        reasons.append("paper_canary_production_permission_invalid")
    if canary.get("artifact_lifecycle") != "canary":
        reasons.append("paper_canary_artifact_lifecycle_invalid")
    normal_trade = canary.get("trade_kind") == "normal_strategy_trade"
    if normal_trade:
        if canary.get("purpose") != (
            "execute_normal_paper_strategy_and_learn_after_settlement"
        ):
            reasons.append("paper_normal_trade_purpose_invalid")
        if canary.get("position_exit_policy") != (
            "dynamic_strategy_risk_and_position_review"
        ):
            reasons.append("paper_normal_position_exit_policy_invalid")

    observation = _safe_dict(canary.get("selected_observation"))
    side = str(canary.get("selected_side") or "").lower()
    observation_side = str(observation.get("side") or "").lower()
    required_finite = (
        "raw_expected_return_pct",
        "objective_expected_return_pct",
        "lower_quantile_return_pct",
        "dispersion_pct",
        "observed_net_return_pct",
    )
    if (
        side not in {"long", "short"}
        or observation_side != side
        or any(_finite_value(observation.get(key)) is None for key in required_finite)
        or _safe_int(observation.get("horizon_minutes")) <= 0
        or _safe_int(observation.get("distribution_member_count")) <= 0
        or not str(observation.get("source_authority") or "").strip()
    ):
        reasons.append("paper_canary_selected_observation_incomplete")
    if normal_trade and _safe_float(observation.get("observed_net_return_pct")) <= 0:
        reasons.append("paper_normal_expected_net_return_not_positive")
    direction_gap = _finite_value(canary.get("direction_score_gap"))
    confidence = _finite_value(canary.get("confidence"))
    if (
        direction_gap is None
        or direction_gap < 0
        or confidence is None
        or not 0 <= confidence <= 1
    ):
        reasons.append("paper_canary_direction_evidence_incomplete")
    provenance = _safe_dict(canary.get("policy_provenance"))
    if (
        not _provenance_complete(provenance)
        or provenance.get("strategy_version") != PAPER_BOOTSTRAP_CANARY_VERSION
    ):
        reasons.append("paper_canary_provenance_incomplete")
    return reasons


def build_live_rules_canary_entry_contract(
    raw: dict[str, Any],
    *,
    entry_action: Any | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Build the one pre-submit contract for bounded rules-led live entries."""

    gate_validation = validate_production_trade_gate(
        raw.get("production_trade_gate"),
        required_mode="live_rules_canary",
    )
    gate = gate_validation.gate
    signal = _safe_dict(raw.get("live_rules_canary_signal"))
    model_shadow = _safe_dict(raw.get("model_shadow_decision"))
    opportunity = _safe_dict(raw.get("opportunity_score"))
    cost = _safe_dict(opportunity.get("execution_cost"))
    sizing = _safe_dict(raw.get("profit_risk_sizing"))
    risk = _safe_dict(gate.get("risk"))
    reasons: list[str] = []

    max_notional = _safe_float(risk.get("max_notional_usdt"))
    final_notional = _safe_float(sizing.get("final_notional_usdt"))
    execution_notional = _safe_float(cost.get("order_notional_usdt"))
    order_notional = max(final_notional, execution_notional)
    risk_budget = _safe_float(sizing.get("risk_budget_usdt"))
    planned_loss = _safe_float(sizing.get("planned_stressed_loss_usdt"))
    stress_fraction = _safe_float(sizing.get("stressed_loss_fraction"))
    target_notional = _safe_float(sizing.get("target_notional_usdt"))
    final_margin = _safe_float(sizing.get("final_margin_usdt"))
    final_leverage = _safe_float(sizing.get("final_leverage"))
    leverage_tier = _safe_dict(sizing.get("leverage_tier_selection"))
    declared_exchange_minimum = _safe_dict(sizing.get("exchange_minimum_order"))
    exchange_minimum = okx_minimum_order_notional_usdt(
        _safe_dict(sizing.get("selected_contract_spec")),
        sizing.get("target_price"),
    )
    exchange_min_notional = _safe_float(
        exchange_minimum.get("minimum_notional_usdt")
    )

    if not gate_validation.valid:
        reasons.append(gate_validation.reason)
    if (
        signal.get("production_eligible") is not True
        or signal.get("action") not in {"long", "short"}
        or signal.get("execution_scope") != "live_rules_canary"
    ):
        reasons.append("rules_canary_signal_missing_or_ineligible")
    if signal.get("decision_authority") != "rules":
        reasons.append("rules_canary_signal_authority_invalid")
    if signal.get("model_can_influence") is not False:
        reasons.append("rules_canary_signal_model_influence_invalid")
    normalized_action = str(getattr(entry_action, "value", entry_action) or "").lower()
    normalized_action = {
        "buy": "long",
        "open_long": "long",
        "sell": "short",
        "open_short": "short",
    }.get(normalized_action, normalized_action)
    if normalized_action and signal.get("action") != normalized_action:
        reasons.append("rules_canary_signal_action_mismatch")
    if not _provenance_complete(signal.get("policy_provenance")):
        reasons.append("rules_canary_signal_provenance_incomplete")
    if (
        model_shadow.get("observation_only") is not True
        or model_shadow.get("can_authorize_entry") is not False
        or model_shadow.get("can_change_size_or_leverage") is not False
    ):
        reasons.append("rules_canary_model_shadow_contract_missing")
    if max_notional <= 0:
        reasons.append("rules_canary_max_notional_missing")
    if order_notional <= 0:
        reasons.append("rules_canary_order_notional_missing")
    elif max_notional > 0 and order_notional > max_notional + 1e-8:
        reasons.append("rules_canary_order_notional_above_gate_limit")
    if (
        cost.get("production_eligible") is not True
        or cost.get("order_size_complete") is not True
        or _safe_float(cost.get("total_pct")) <= 0
    ):
        reasons.append("rules_canary_execution_cost_incomplete")
    if not _provenance_complete(cost.get("policy_provenance")):
        reasons.append("rules_canary_execution_cost_provenance_incomplete")
    if execution_notional <= 0 or not isclose(
        execution_notional,
        final_notional,
        rel_tol=1e-9,
        abs_tol=1e-8,
    ):
        reasons.append("rules_canary_execution_cost_notional_mismatch")
    if sizing.get("production_eligible") is not True:
        reasons.append("rules_canary_risk_sizing_ineligible")
    if sizing.get("contract_lifecycle") != "live_rules_canary":
        reasons.append("rules_canary_sizing_lifecycle_invalid")
    if sizing.get("execution_scope") != "live_rules_canary":
        reasons.append("rules_canary_sizing_scope_invalid")
    if sizing.get("production_permission") is not True:
        reasons.append("rules_canary_sizing_permission_missing")
    if sizing.get("decision_authority") != "rules":
        reasons.append("rules_canary_sizing_authority_invalid")
    if sizing.get("model_can_influence") is not False:
        reasons.append("rules_canary_sizing_model_influence_invalid")
    if not _provenance_complete(sizing.get("policy_provenance")):
        reasons.append("rules_canary_sizing_provenance_incomplete")
    if risk_budget <= 0 or planned_loss <= 0 or planned_loss > risk_budget + 1e-8:
        reasons.append("rules_canary_risk_budget_algebra_invalid")
    if stress_fraction <= 0 or not persisted_product_isclose(
        planned_loss,
        final_notional,
        stress_fraction,
    ):
        reasons.append("rules_canary_stressed_loss_algebra_invalid")
    if final_notional <= 0 or final_notional > target_notional + 1e-8:
        reasons.append("rules_canary_notional_target_invalid")
    if (
        not str(sizing.get("target_inst_id") or "").strip()
        or exchange_minimum.get("production_eligible") is not True
    ):
        reasons.append("rules_canary_exchange_minimum_incomplete")
    elif final_notional + 1e-8 < exchange_min_notional:
        reasons.append("rules_canary_notional_below_exchange_minimum")
    if (
        declared_exchange_minimum.get("production_eligible") is not True
        or not isclose(
            _safe_float(declared_exchange_minimum.get("minimum_notional_usdt")),
            exchange_min_notional,
            rel_tol=1e-9,
            abs_tol=1e-8,
        )
        or not isclose(
            _safe_float(sizing.get("exchange_min_notional_usdt")),
            exchange_min_notional,
            rel_tol=1e-9,
            abs_tol=1e-8,
        )
    ):
        reasons.append("rules_canary_exchange_minimum_contract_mismatch")
    if not isclose(final_leverage, 1.0, rel_tol=0.0, abs_tol=1e-8):
        reasons.append("rules_canary_leverage_not_one")
    if not isclose(final_margin, final_notional, rel_tol=1e-9, abs_tol=1e-8):
        reasons.append("rules_canary_margin_algebra_invalid")
    if leverage_tier.get("production_eligible") is not True:
        reasons.append("rules_canary_leverage_tier_ineligible")

    reasons.extend(_entry_funding_risk_reasons(raw))
    reasons = list(dict.fromkeys(reasons))
    contract = {
        "contract_lifecycle": "live_rules_canary",
        "contract_complete": not reasons,
        "execution_scope": sizing.get("execution_scope"),
        "production_permission": sizing.get("production_permission"),
        "decision_authority": sizing.get("decision_authority"),
        "model_can_influence": sizing.get("model_can_influence"),
        "max_notional_usdt": max_notional,
        "risk_budget_usdt": risk_budget,
        "final_notional_usdt": final_notional,
        "order_notional_usdt": order_notional,
        "exchange_min_notional_usdt": exchange_min_notional,
        "execution_cost_pct": _safe_float(cost.get("total_pct")),
        "planned_stressed_loss_usdt": planned_loss,
        "stressed_loss_fraction": stress_fraction,
        "final_leverage": final_leverage,
        "gate_version": gate.get("version"),
        "gate_reason": gate.get("reason"),
        "signal_version": signal.get("version"),
        "signal_action": signal.get("action"),
        "sizing_contract_version": sizing.get("contract_version"),
        "blockers": reasons,
    }
    return contract, reasons


def validate_live_rules_canary_entry_contract(
    raw: dict[str, Any],
    *,
    entry_action: Any | None = None,
    filled_notional_usdt: float = 0.0,
    executed: bool = False,
    filled_order_present: bool | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Validate persisted rules-canary lineage and any resulting fill."""

    rules_contract = _safe_dict(raw.get("live_rules_canary_contract"))
    contract, reasons = build_live_rules_canary_entry_contract(
        raw,
        entry_action=entry_action,
    )
    if rules_contract.get("execution_scope") != "live_rules_canary":
        reasons.append("live_rules_canary_contract_missing")
    if rules_contract.get("production_permission") is not True:
        reasons.append("live_rules_canary_permission_missing")
    if rules_contract.get("decision_authority") != "rules":
        reasons.append("live_rules_canary_contract_authority_invalid")
    if rules_contract.get("model_can_influence") is not False:
        reasons.append("live_rules_canary_contract_model_influence_invalid")
    if _safe_list(rules_contract.get("blockers")):
        reasons.append("live_rules_canary_contract_persisted_with_blockers")
    if any(
        not isclose(
            _safe_float(rules_contract.get(key)),
            _safe_float(contract.get(key)),
            rel_tol=1e-9,
            abs_tol=1e-8,
        )
        for key in (
            "max_notional_usdt",
            "order_notional_usdt",
            "exchange_min_notional_usdt",
        )
    ):
        reasons.append("live_rules_canary_contract_notional_mismatch")
    if rules_contract.get("gate_version") != contract.get("gate_version"):
        reasons.append("live_rules_canary_contract_gate_version_mismatch")
    if executed and filled_order_present is not True:
        reasons.append("executed_entry_without_filled_order")

    filled_notional = max(_safe_float(filled_notional_usdt), 0.0)
    if (
        executed
        and filled_notional > 0
        and _safe_float(contract.get("max_notional_usdt")) > 0
        and filled_notional > _safe_float(contract.get("max_notional_usdt")) + 1e-8
    ):
        reasons.append("filled_order_notional_above_rules_canary_limit")

    reasons.extend(_entry_funding_risk_reasons(raw))
    reasons = list(dict.fromkeys(reasons))
    contract["contract_complete"] = not reasons
    contract["filled_order_notional_usdt"] = filled_notional
    contract["blockers"] = reasons
    return contract, reasons


def validate_production_entry_contract(
    raw: dict[str, Any],
    *,
    filled_notional_usdt: float = 0.0,
    executed: bool = False,
    filled_order_present: bool | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Validate the persisted production-entry contract without mutating it."""

    policy = _safe_dict(raw.get("live_ml_profit_contract"))
    opportunity = _safe_dict(raw.get("opportunity_score"))
    cost = _safe_dict(opportunity.get("execution_cost"))
    sizing = _safe_dict(raw.get("profit_risk_sizing"))
    reasons: list[str] = []
    if not policy or policy.get("eligible") is not True:
        reasons.append("live_ml_profit_contract_missing_or_ineligible")
    if _safe_float(policy.get("expected_net_return_pct"), 0.0) <= 0:
        reasons.append("fee_after_expected_return_not_positive")
    if _safe_float(policy.get("return_lcb_pct"), 0.0) <= 0:
        reasons.append("fee_after_return_lcb_not_positive")
    if _safe_int(policy.get("production_source_count")) <= 0:
        reasons.append("live_ml_return_distribution_missing")
    if _safe_float(policy.get("position_size_pct"), 0.0) <= 0:
        reasons.append("dynamic_position_budget_zero")
    if not _provenance_complete(policy.get("policy_provenance")):
        reasons.append("live_ml_profit_contract_provenance_incomplete")
    if opportunity.get("production_eligible") is not True:
        reasons.append("opportunity_profit_distribution_ineligible")
    if not _provenance_complete(opportunity.get("policy_provenance")):
        reasons.append("opportunity_return_provenance_incomplete")
    if cost.get("production_eligible") is not True or _safe_float(cost.get("total_pct")) <= 0:
        reasons.append("live_execution_cost_incomplete")
    if not _provenance_complete(cost.get("policy_provenance")):
        reasons.append("execution_cost_provenance_incomplete")
    if sizing.get("production_eligible") is not True:
        reasons.append("dynamic_risk_budget_ineligible")
    if not _provenance_complete(sizing.get("policy_provenance")):
        reasons.append("dynamic_risk_budget_provenance_incomplete")
    risk_budget = _safe_float(sizing.get("risk_budget_usdt"))
    planned_loss = _safe_float(sizing.get("planned_stressed_loss_usdt"))
    stress_fraction = _safe_float(sizing.get("stressed_loss_fraction"))
    target_notional = _safe_float(sizing.get("target_notional_usdt"))
    final_notional = _safe_float(sizing.get("final_notional_usdt"))
    if risk_budget <= 0 or planned_loss <= 0 or planned_loss > risk_budget + 1e-8:
        reasons.append("dynamic_risk_budget_algebra_invalid")
    if stress_fraction <= 0 or not persisted_product_isclose(
        planned_loss,
        final_notional,
        stress_fraction,
    ):
        reasons.append("dynamic_stressed_loss_algebra_invalid")
    if final_notional <= 0 or final_notional > target_notional + 1e-8:
        reasons.append("dynamic_notional_target_invalid")
    filled_notional = max(_safe_float(filled_notional_usdt), 0.0)
    if executed and filled_notional > 0 and not isclose(
        final_notional,
        filled_notional,
        rel_tol=1e-9,
        abs_tol=1e-8,
    ):
        reasons.append("filled_order_notional_differs_from_risk_contract")
    if executed and filled_order_present is not True:
        reasons.append("executed_entry_without_filled_order")
    reasons.extend(_entry_funding_risk_reasons(raw))
    reasons = list(dict.fromkeys(reasons))
    contract = {
        "contract_lifecycle": "live_ml",
        "contract_complete": not reasons,
        "expected_net_return_pct": _safe_float(policy.get("expected_net_return_pct")),
        "return_lcb_pct": _safe_float(policy.get("return_lcb_pct")),
        "execution_cost_pct": _safe_float(policy.get("execution_cost_pct")),
        "position_size_pct": _safe_float(policy.get("position_size_pct")),
        "risk_budget_usdt": risk_budget,
        "planned_stressed_loss_usdt": planned_loss,
        "final_notional_usdt": final_notional,
        "filled_order_notional_usdt": filled_notional,
        "production_source_count": _safe_int(policy.get("production_source_count")),
    }
    return contract, reasons


def _exit_contract_row(
    decision: Any,
    raw: dict[str, Any],
    orders: list[Any],
    executed: bool,
) -> tuple[dict[str, Any], list[str]]:
    protection_contract = _system_protection_exit_contract(raw, orders)
    if protection_contract is not None:
        reasons = list(protection_contract.pop("reasons"))
        if executed and not _has_filled_order(orders):
            reasons.append("executed_exit_without_filled_order")
        row = {
            "decision_id": _row_get(decision, "id"),
            "symbol": _row_get(decision, "symbol"),
            "action": _action(decision),
            "executed": executed,
            "filled_order_count": sum(
                _is_authoritative_filled_order(order) for order in orders
            ),
            "contract_complete": not reasons,
            **protection_contract,
            "reasons": reasons,
        }
        return row, reasons

    external_reconcile_contract = _external_okx_reconcile_exit_contract(raw, orders)
    if external_reconcile_contract is not None:
        reasons = list(external_reconcile_contract.pop("reasons"))
        if (
            executed
            and not _has_filled_order(orders)
            and not external_reconcile_contract.get("external_fill_verified")
        ):
            reasons.append("executed_exit_without_filled_order")
        row = {
            "decision_id": _row_get(decision, "id"),
            "symbol": _row_get(decision, "symbol"),
            "action": _action(decision),
            "executed": executed,
            "filled_order_count": sum(
                _is_authoritative_filled_order(order) for order in orders
            ),
            "contract_complete": not reasons,
            **external_reconcile_contract,
            "reasons": reasons,
        }
        return row, reasons

    policy = _safe_dict(raw.get("dynamic_exit_policy"))
    reasons: list[str] = []
    if not policy or policy.get("eligible") is not True:
        reasons.append("dynamic_exit_policy_missing_or_ineligible")
    if _safe_float(policy.get("close_fraction"), 0.0) <= 0:
        reasons.append("dynamic_exit_fraction_zero")
    if _safe_int(_safe_dict(policy.get("policy_provenance")).get("sample_count")) <= 0:
        reasons.append("exit_position_economics_missing")
    if not _provenance_complete(policy.get("policy_provenance")):
        reasons.append("dynamic_exit_provenance_incomplete")
    if executed and not _has_filled_order(orders):
        reasons.append("executed_exit_without_filled_order")
    row = {
        "decision_id": _row_get(decision, "id"),
        "symbol": _row_get(decision, "symbol"),
        "action": _action(decision),
        "executed": executed,
        "filled_order_count": sum(_is_authoritative_filled_order(order) for order in orders),
        "contract_complete": not reasons,
        "close_fraction": _safe_float(policy.get("close_fraction")),
        "hard_risk": bool(policy.get("hard_risk")),
        "fee_after_unrealized_pnl_usdt": _safe_float(
            policy.get("fee_after_unrealized_pnl_usdt")
        ),
        "reasons": reasons,
    }
    return row, reasons


def classify_exit_execution_contract(
    decision: Any,
    orders: Sequence[Any],
) -> dict[str, Any]:
    """Classify an exit through the same contract owner used by the global audit."""

    raw = _safe_dict(_row_get(decision, "raw_llm_response"))
    executed = _was_executed(decision, list(orders))
    row, _ = _exit_contract_row(decision, raw, list(orders), executed)
    if not row.get("contract_kind"):
        row["contract_kind"] = "dynamic_exit"
    return row


def _system_protection_exit_contract(
    raw: dict[str, Any],
    orders: list[Any],
) -> dict[str, Any] | None:
    close_fill = _safe_dict(raw.get("close_fill"))
    identified = bool(
        raw.get("system_sync") is True
        and raw.get("source") == "okx_position_reconcile"
        and (
            raw.get("reconcile_origin") == "system_protection"
            or close_fill.get("reconcile_origin") == "system_protection"
        )
    )
    if not identified:
        return None

    lifecycles = [
        _safe_dict(_safe_dict(_row_get(order, "okx_raw_fills")).get("protection_execution"))
        for order in orders
        if _safe_dict(_safe_dict(_row_get(order, "okx_raw_fills")).get("protection_execution"))
    ]
    lifecycle = lifecycles[0] if len(lifecycles) == 1 else {}
    generated_order_id = str(lifecycle.get("generated_order_id") or "").strip()
    filled_order_ids = {
        str(_row_get(order, "exchange_order_id") or "").strip()
        for order in orders
        if _is_authoritative_filled_order(order)
        and str(_row_get(order, "exchange_order_id") or "").strip()
    }
    reasons: list[str] = []
    if len(lifecycles) != 1:
        reasons.append("exchange_protection_lifecycle_not_unique")
    if lifecycle.get("version") != OKX_PROTECTION_EXECUTION_VERSION:
        reasons.append("exchange_protection_version_mismatch")
    if lifecycle.get("source_authority") != "okx_algo_history_plus_fills_history":
        reasons.append("exchange_protection_source_not_authoritative")
    if lifecycle.get("lifecycle_complete") is not True:
        reasons.append("exchange_protection_lifecycle_incomplete")
    if str(lifecycle.get("actual_side") or "").lower() not in {"sl", "tp"}:
        reasons.append("exchange_protection_trigger_side_missing")
    if _safe_float(lifecycle.get("contracts"), 0.0) <= 0:
        reasons.append("exchange_protection_fill_contracts_missing")
    if not generated_order_id or generated_order_id not in filled_order_ids:
        reasons.append("exchange_protection_generated_order_mismatch")
    return {
        "contract_kind": "okx_exchange_protection",
        "close_fraction": None,
        "close_contracts": _safe_float(lifecycle.get("contracts"), 0.0),
        "hard_risk": str(lifecycle.get("actual_side") or "").lower() == "sl",
        "fee_after_unrealized_pnl_usdt": None,
        "protection_execution_version": lifecycle.get("version"),
        "protection_algo_id": lifecycle.get("algo_id"),
        "protection_actual_side": lifecycle.get("actual_side"),
        "protection_trigger_to_first_fill_ms": lifecycle.get(
            "trigger_to_first_fill_ms"
        ),
        "reasons": reasons,
    }


def _external_okx_reconcile_exit_contract(
    raw: dict[str, Any],
    orders: list[Any],
) -> dict[str, Any] | None:
    close_fill = _safe_dict(raw.get("close_fill"))
    identified = bool(
        raw.get("system_sync") is True
        and raw.get("source") == "okx_position_reconcile"
        and (
            raw.get("reconcile_origin") == "external_okx_sync"
            or close_fill.get("reconcile_origin") == "external_okx_sync"
        )
    )
    if not identified:
        return None

    authoritative_orders = []
    for order in orders:
        fact = _safe_dict(_row_get(order, "okx_raw_fills"))
        exchange_order_id = str(_row_get(order, "exchange_order_id") or "").strip()
        fact_order_id = str(fact.get("order_id") or "").strip()
        complete = bool(
            _is_authoritative_filled_order(order)
            and _okx_execution_confirmation_source(fact)
            and exchange_order_id
            and fact_order_id == exchange_order_id
            and str(fact.get("inst_id") or "").strip()
            and any(
                str(trade_id or "").strip()
                for trade_id in _safe_list(fact.get("trade_ids"))
            )
            and _safe_float(fact.get("contracts"), 0.0) > 0
            and fact.get("contract_size_verified") is True
            and fact.get("contract_size_source") == "okx_public_instruments"
            and _safe_float(fact.get("base_quantity"), 0.0) > 0
            and _safe_float(fact.get("avg_price"), 0.0) > 0
            and fact.get("fee_abs") is not None
        )
        if complete:
            authoritative_orders.append(order)
    reasons: list[str] = []
    close_fill_fact = _external_close_fill_fact(close_fill)
    if len(authoritative_orders) == 1:
        authoritative = authoritative_orders[0]
    elif close_fill_fact is not None:
        # A reconciliation decision may be the only local row for an exchange
        # close. The OKX fills-history identity is still authoritative when the
        # decision carries a complete, uniquely identified close fill.
        authoritative = None
    else:
        authoritative = None
        reasons.append("external_okx_close_fill_lifecycle_not_unique")
    fact = _safe_dict(_row_get(authoritative, "okx_raw_fills")) if authoritative else {}
    if close_fill_fact is not None:
        fact = close_fill_fact
    return {
        "contract_kind": "okx_external_reconciliation",
        "close_fraction": _safe_float(_safe_dict(raw.get("close_fill")).get("close_fraction")),
        "close_contracts": _safe_float(fact.get("contracts"), 0.0),
        "hard_risk": None,
        "fee_after_unrealized_pnl_usdt": None,
        "authoritative_close_order_id": (
            str(_row_get(authoritative, "exchange_order_id") or "")
            if authoritative is not None
            else close_fill_fact.get("order_id") if close_fill_fact else None
        ),
        "authoritative_close_trade_ids": (
            list(close_fill_fact.get("trade_ids") or []) if close_fill_fact else []
        ),
        "external_fill_verified": close_fill_fact is not None,
        "reasons": reasons,
    }


def _external_close_fill_fact(close_fill: dict[str, Any]) -> dict[str, Any] | None:
    """Extract a complete OKX fill fact embedded in a reconciliation decision."""

    info = _safe_dict(close_fill.get("order_info"))
    order_id = str(
        close_fill.get("order_id")
        or close_fill.get("ordId")
        or info.get("order_id")
        or info.get("ordId")
        or ""
    ).strip()
    inst_id = str(
        close_fill.get("inst_id")
        or close_fill.get("instId")
        or info.get("instId")
        or ""
    ).strip().upper()
    contracts = _safe_float(
        close_fill.get("contracts")
        or close_fill.get("fillSz")
        or info.get("fillSz")
        or info.get("accFillSz"),
        0.0,
    )
    avg_price = _safe_float(
        close_fill.get("avg_price")
        or close_fill.get("price")
        or info.get("fillPx")
        or info.get("avgPx"),
        0.0,
    )
    trade_ids = [
        str(value).strip()
        for value in (
            *_safe_list(close_fill.get("trade_ids")),
            close_fill.get("trade_id"),
            close_fill.get("tradeId"),
            info.get("tradeId"),
        )
        if str(value or "").strip()
    ]
    contract_size = _safe_float(close_fill.get("contract_size"), 0.0)
    contract_size_source = str(close_fill.get("contract_size_source") or "").strip()
    base_quantity = _safe_float(
        close_fill.get("base_quantity")
        or close_fill.get("quantity")
        or (contracts * contract_size if contracts > 0 and contract_size > 0 else 0.0),
        0.0,
    )
    fee = close_fill.get("fee_abs")
    if fee is None:
        fee = close_fill.get("fee") if close_fill.get("fee") is not None else info.get("fee")
    complete = bool(
        order_id
        and inst_id.endswith("-SWAP")
        and contracts > 0
        and avg_price > 0
        and trade_ids
        and base_quantity > 0
        and close_fill.get("contract_size_verified") is True
        and contract_size_source == "okx_public_instruments"
        and fee is not None
    )
    if not complete:
        return None
    return {
        "source": "okx_fills_history",
        "order_id": order_id,
        "trade_ids": list(dict.fromkeys(trade_ids)),
        "inst_id": inst_id,
        "contracts": contracts,
        "contract_size": contract_size,
        "base_quantity": base_quantity,
        "avg_price": avg_price,
        "fee_abs": abs(_safe_float(fee)),
    }


def _obsolete_fields(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key) in OBSOLETE_POLICY_FIELDS:
                found.add(str(key))
            found.update(_obsolete_fields(child))
    elif isinstance(value, list):
        for child in value:
            found.update(_obsolete_fields(child))
    return found


def _provenance_complete(value: Any) -> bool:
    provenance = _safe_dict(value)
    return bool(
        _provenance_core_complete(provenance)
        and not str(provenance.get("fallback_reason") or "").strip()
    )


def _provenance_core_complete(value: Any) -> bool:
    provenance = _safe_dict(value)
    if any(key not in provenance for key in PROVENANCE_FIELDS):
        return False
    return bool(
        str(provenance.get("source") or "").strip()
        and str(provenance.get("observation_window") or "").strip()
        and _safe_int(provenance.get("sample_count")) > 0
        and str(provenance.get("generated_at") or "").strip()
        and str(provenance.get("strategy_version") or "").strip()
    )


def _orders_by_decision(orders: Sequence[Any]) -> dict[int, list[Any]]:
    grouped: dict[int, list[Any]] = {}
    for order in orders:
        decision_id = _safe_int(_row_get(order, "decision_id"))
        if decision_id:
            grouped.setdefault(decision_id, []).append(order)
    return grouped


def _is_closed_history_row(row: Any) -> bool:
    """Return whether an OKX history row represents a realized lifecycle."""

    status = str(_row_get(row, "close_status") or "").strip().lower()
    return status in {"full", "partial", "closed", "complete", ""}


def _was_executed(decision: Any, orders: list[Any]) -> bool:
    return bool(_row_get(decision, "was_executed")) or _has_filled_order(orders)


def _has_filled_order(orders: Sequence[Any]) -> bool:
    return any(_is_authoritative_filled_order(order) for order in orders)


def _order_status(order: Any) -> str:
    value = _row_get(order, "status")
    return str(getattr(value, "value", value) or "").lower()


def _is_authoritative_filled_order(order: Any) -> bool:
    """Return whether an order row proves an exchange fill.

    OKX can return a terminal ``canceled`` order with a non-zero ``accFillSz``.
    The local order is then stored as ``partial``.  Treating every partial row
    as filled would either count an unconfirmed submission as a trade or omit a
    real partial fill from the contract audit.  Partial rows therefore need a
    concrete exchange id, positive filled quantity, fill timestamp and an OKX
    confirmation marker (or equivalent native fill evidence).
    """

    status = _order_status(order)
    if status in FILLED_STATUSES:
        return True
    if status not in PARTIAL_FILLED_STATUSES:
        return False

    raw = _safe_dict(_row_get(order, "okx_raw_fills"))
    exchange_order_id = str(_row_get(order, "exchange_order_id") or "").strip()
    if not exchange_order_id:
        return False
    raw_order_id = str(raw.get("order_id") or raw.get("ordId") or "").strip()
    if raw_order_id and raw_order_id != exchange_order_id:
        return False

    sync_status = str(_row_get(order, "okx_sync_status") or "").strip().lower()
    confirmed = (
        sync_status in PARTIAL_FILL_SYNC_STATUSES
        or raw.get("execution_result_confirmed") is True
        or raw.get("fills_history_confirmed") is True
        or (
            raw.get("order_detail_confirmed") is True
            and str(raw.get("source") or "").strip() == "okx_order_detail"
        )
    )
    if not confirmed:
        return False

    filled_contracts = max(
        _safe_float(raw.get("contracts"), 0.0),
        _safe_float(raw.get("filled_contracts"), 0.0),
        _safe_float(_row_get(order, "okx_fill_contracts"), 0.0),
    )
    filled_quantity = max(
        _safe_float(raw.get("base_quantity"), 0.0),
        _safe_float(raw.get("filled_quantity"), 0.0),
    )
    if filled_contracts <= 0 and filled_quantity <= 0:
        return False

    fill_timestamp = (
        _row_get(order, "filled_at")
        or raw.get("filled_at")
        or raw.get("fill_time")
        or raw.get("timestamp")
        or raw.get("ts")
    )
    if _as_utc(fill_timestamp) is None:
        return False
    fill_price = max(
        _safe_float(raw.get("avg_price"), 0.0),
        _safe_float(raw.get("fill_price"), 0.0),
        _safe_float(_row_get(order, "price"), 0.0),
    )
    return fill_price > 0


def _action(row: Any) -> str:
    value = _row_get(row, "action")
    return str(getattr(value, "value", value) or "").lower()


def _violation(decision: Any, reason: str, details: dict[str, Any]) -> dict[str, Any]:
    return {
        "reason": reason,
        "decision_id": _row_get(decision, "id"),
        "symbol": _row_get(decision, "symbol"),
        "action": _action(decision),
        "details": details,
    }


def _row_get(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(key, default)
    return getattr(row, key, default)


def _safe_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _finite_value(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if isfinite(result) else None


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if isfinite(result) else default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _as_utc(value: Any) -> datetime | None:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
