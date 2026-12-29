"""Report live return-source health and normal paper-trading continuity."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

from sqlalchemy import select

from db.session import get_read_session_ctx
from models.decision import AIDecision
from services.normal_paper_trade import normal_paper_entry_contract_reasons

_NORMAL_PAPER_PRIMARY_QUALITY_GATE_REASONS = {
    "normal_paper_trade_training_shadow_only",
    "normal_paper_trade_quality_observation_shadow_only",
    "model_fee_after_objective_not_positive",
    "direction_support_recent_side_loss",
    "direction_support_expected_net_not_positive",
    "direction_support_risk_adjusted_return_not_positive",
    "direction_support_objective_net_not_positive",
    "direction_support_quality_observation_loss_probability_too_high",
    "direction_support_quant_family_conflict",
    "direction_support_strong_expert_opposition",
}
_NORMAL_PAPER_QUALITY_GATE_REASONS = _NORMAL_PAPER_PRIMARY_QUALITY_GATE_REASONS | {
    "direction_support_quant_evidence_missing"
}


def _safe_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _row_value(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(key, default)
    return getattr(row, key, default)


def _raw(row: Any) -> dict[str, Any]:
    return _safe_dict(
        _row_value(row, "raw_llm_response")
        or _row_value(row, "raw_response")
        or _row_value(row, "decision_learning_snapshot")
    )


def _as_utc(value: Any) -> datetime | None:
    if not isinstance(value, datetime):
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _source_count(raw: dict[str, Any]) -> int:
    candidate = _safe_dict(raw.get("authoritative_return_candidate"))
    side = _safe_dict(candidate.get("side_evidence"))
    try:
        direct = int(float(side.get("production_source_count") or 0))
    except (TypeError, ValueError):
        direct = 0
    evidence = _safe_dict(raw.get("entry_candidate_evidence"))
    total = direct
    for name in ("long", "short"):
        try:
            total = max(
                total,
                int(float(_safe_dict(evidence.get(name)).get("production_source_count") or 0)),
            )
        except (TypeError, ValueError):
            continue
    return max(total, 0)


def _is_normal_paper_candidate(raw: dict[str, Any]) -> bool:
    contract = _safe_dict(raw.get("normal_paper_trade"))
    return bool(contract) and not normal_paper_entry_contract_reasons(contract)


def _paper_trade_gate_reasons(raw: dict[str, Any]) -> list[str]:
    selection = _safe_dict(raw.get("paper_trade_selection"))
    if selection.get("selected") is True:
        shadow_reason = {
            "paper_training_entry": "normal_paper_trade_training_shadow_only",
            "paper_quality_observation": "normal_paper_trade_quality_observation_shadow_only",
        }.get(str(selection.get("selection_reason") or ""))
        if (
            shadow_reason
            and _safe_dict(raw.get("normal_paper_trade")).get("authorized") is not True
        ):
            return [shadow_reason]
        return []
    by_side = _safe_dict(selection.get("by_side"))
    reasons: list[str] = []
    for side in ("long", "short"):
        support = _safe_dict(by_side.get(side))
        blockers = support.get("blocking_reasons")
        if isinstance(blockers, list):
            reasons.extend(str(reason) for reason in blockers if str(reason).strip())
        try:
            expected_net = float(support.get("expected_net_return_pct"))
            objective_net = float(support.get("objective_net_return_pct"))
        except (TypeError, ValueError):
            expected_net = objective_net = 0.0
        if expected_net > 0.0 and objective_net <= 0.0:
            reasons.append("direction_support_risk_adjusted_return_not_positive")
        reason = str(support.get("reason") or "").strip()
        if reason and reason != "independent_positive_direction_support_ready":
            reasons.append(reason)
    return list(dict.fromkeys(reasons))


def _is_quality_gated_paper_decision(raw: dict[str, Any]) -> bool:
    reasons = _paper_trade_gate_reasons(raw)
    reason_set = set(reasons)
    return bool(
        reason_set & _NORMAL_PAPER_PRIMARY_QUALITY_GATE_REASONS
        and reason_set.issubset(_NORMAL_PAPER_QUALITY_GATE_REASONS)
    )


def summarize_production_source_health(
    decisions: list[Any],
    *,
    now: datetime | None = None,
    decision_interval_seconds: int = 60,
    production_permission: bool = False,
) -> dict[str, Any]:
    checked_at = now or datetime.now(UTC)
    rows = sorted(
        decisions,
        key=lambda row: _as_utc(_row_value(row, "created_at")) or datetime.min.replace(tzinfo=UTC),
        reverse=True,
    )
    market_rows = [
        row for row in rows if str(_row_value(row, "analysis_type") or "market") == "market"
    ]
    source_rows = [row for row in market_rows if _source_count(_raw(row)) > 0]
    latest_market_at = _as_utc(_row_value(market_rows[0], "created_at")) if market_rows else None
    last_source_at = _as_utc(_row_value(source_rows[0], "created_at")) if source_rows else None
    oldest_at = _as_utc(_row_value(market_rows[-1], "created_at")) if market_rows else None
    no_source_since = last_source_at or oldest_at
    no_source_seconds = (
        max((checked_at - no_source_since).total_seconds(), 0.0)
        if no_source_since is not None
        else None
    )
    warning_after = max(int(decision_interval_seconds or 60) * 6, 600)
    critical_after = max(int(decision_interval_seconds or 60) * 30, 3600)
    market_decision_age_seconds = (
        max((checked_at - latest_market_at).total_seconds(), 0.0)
        if latest_market_at is not None
        else None
    )
    decision_pipeline_active = bool(
        market_decision_age_seconds is not None and market_decision_age_seconds < warning_after
    )
    recent_market_rows = [
        row
        for row in market_rows
        if (
            (created_at := _as_utc(_row_value(row, "created_at"))) is not None
            and max((checked_at - created_at).total_seconds(), 0.0) < critical_after
        )
    ]
    paper_selection_rows = [
        row for row in recent_market_rows if _safe_dict(_raw(row).get("paper_trade_selection"))
    ]
    quality_gated_rows = [
        row for row in paper_selection_rows if _is_quality_gated_paper_decision(_raw(row))
    ]
    quality_gate_reason_counts: dict[str, int] = {}
    for row in quality_gated_rows:
        for gate_reason in _paper_trade_gate_reasons(_raw(row)):
            quality_gate_reason_counts[gate_reason] = (
                quality_gate_reason_counts.get(gate_reason, 0) + 1
            )
    normal_paper_rows = [row for row in market_rows if _is_normal_paper_candidate(_raw(row))]
    normal_paper_executed = sum(bool(_row_value(row, "was_executed")) for row in normal_paper_rows)
    last_execution_at = next(
        (
            _as_utc(_row_value(row, "created_at"))
            for row in normal_paper_rows
            if _row_value(row, "was_executed")
        ),
        None,
    )
    recent_execution = bool(
        last_execution_at and (checked_at - last_execution_at).total_seconds() < warning_after
    )
    latest_normal_paper_at = (
        _as_utc(_row_value(normal_paper_rows[0], "created_at")) if normal_paper_rows else None
    )
    no_normal_paper_since = latest_normal_paper_at or oldest_at
    no_normal_paper_seconds = (
        max((checked_at - no_normal_paper_since).total_seconds(), 0.0)
        if no_normal_paper_since is not None
        else None
    )
    recent_candidate = no_normal_paper_seconds is not None and (
        latest_normal_paper_at is not None and no_normal_paper_seconds < warning_after
    )
    paper_trade_alert_active = bool(
        market_rows
        and no_normal_paper_seconds is not None
        and no_normal_paper_seconds >= critical_after
    )
    paper_trade_alert_reason = (
        "continuous_no_normal_paper_candidate" if paper_trade_alert_active else None
    )
    quality_gate_waiting = bool(
        paper_trade_alert_active
        and decision_pipeline_active
        and paper_selection_rows
        and len(quality_gated_rows) == len(paper_selection_rows)
    )
    if not market_rows:
        status = "warning"
        reason = "market_decision_evidence_unavailable"
    elif (
        production_permission
        and no_source_seconds is not None
        and no_source_seconds >= critical_after
    ):
        status = "critical"
        reason = "continuous_no_production_return_source"
    elif not decision_pipeline_active:
        status = "warning"
        reason = "market_decision_pipeline_stale"
    elif not production_permission:
        if quality_gate_waiting:
            status = "warning"
            reason = "normal_paper_quality_gate_waiting"
        elif paper_trade_alert_active:
            status = "warning"
            reason = paper_trade_alert_reason
        else:
            status = "ok"
            reason = "live_production_permission_disabled"
    elif source_rows and no_source_seconds is not None and no_source_seconds < warning_after:
        if paper_trade_alert_active:
            status = "warning"
            reason = paper_trade_alert_reason
        else:
            status = "ok"
            reason = "governed_production_return_source_recent"
    else:
        status = "warning"
        reason = "production_return_source_recovery_window"
    return {
        "status": status,
        "reason": reason,
        "alert_active": status in {"warning", "critical"},
        "production_permission": bool(production_permission),
        "market_decision_count": len(market_rows),
        "latest_market_decision_at": latest_market_at.isoformat() if latest_market_at else None,
        "market_decision_age_seconds": (
            round(market_decision_age_seconds, 3)
            if market_decision_age_seconds is not None
            else None
        ),
        "decision_pipeline_active": decision_pipeline_active,
        "production_source_decision_count": len(source_rows),
        "latest_production_source_at": last_source_at.isoformat() if last_source_at else None,
        "continuous_no_source_seconds": (
            round(no_source_seconds, 3) if no_source_seconds is not None else None
        ),
        "warning_after_seconds": warning_after,
        "critical_after_seconds": critical_after,
        "normal_paper_candidate_count": len(normal_paper_rows),
        "normal_paper_executed_count": normal_paper_executed,
        "latest_normal_paper_candidate_at": (
            latest_normal_paper_at.isoformat() if latest_normal_paper_at else None
        ),
        "continuous_no_normal_paper_candidate_seconds": (
            round(no_normal_paper_seconds, 3) if no_normal_paper_seconds is not None else None
        ),
        "latest_normal_paper_execution_at": (
            last_execution_at.isoformat() if last_execution_at else None
        ),
        "continuous_training_after_settlement": bool(normal_paper_executed),
        "paper_trade_status": (
            "active"
            if recent_execution
            else "observing"
            if quality_gate_waiting
            else "awaiting_execution"
            if recent_candidate
            else "stale"
            if paper_trade_alert_active
            else "waiting"
        ),
        "paper_trade_alert_active": paper_trade_alert_active,
        "paper_trade_alert_reason": paper_trade_alert_reason,
        "paper_selection_decision_count": len(paper_selection_rows),
        "quality_gated_decision_count": len(quality_gated_rows),
        "quality_gate_reason_counts": quality_gate_reason_counts,
        "observing": quality_gate_waiting,
        "hard_failure": bool(
            not decision_pipeline_active
            or (production_permission and reason == "continuous_no_production_return_source")
        ),
        "recovery_state": (
            "normal_paper_quality_gate_waiting"
            if quality_gate_waiting
            else "normal_paper_trading"
            if recent_execution
            else "normal_paper_execution_waiting"
            if recent_candidate
            else "normal_paper_candidate_waiting"
        ),
        "checked_at": checked_at.isoformat(),
    }


class ProductionSourceHealthService:
    async def report(
        self,
        *,
        hours: int = 24,
        limit: int = 5000,
        decision_interval_seconds: int = 60,
        exhaustive: bool = False,
    ) -> dict[str, Any]:
        capped_hours = max(1, min(int(hours or 24), 168))
        capped_limit = max(100, min(int(limit or 5000), 10000))
        since = datetime.now(UTC) - timedelta(hours=capped_hours)
        async with get_read_session_ctx() as session:
            rows: list[Any] = []
            last_id: int | None = None
            page_count = 0
            truncated = False
            max_rows = 100_000
            while True:
                conditions = [
                    AIDecision.created_at >= since,
                    AIDecision.analysis_type == "market",
                    AIDecision.decision_learning_snapshot_version >= 1,
                ]
                if last_id is not None:
                    conditions.append(AIDecision.id < last_id)
                statement = (
                    select(
                        AIDecision.id,
                        AIDecision.created_at,
                        AIDecision.analysis_type,
                        AIDecision.was_executed,
                        AIDecision.decision_learning_snapshot.label("raw_llm_response"),
                    )
                    .where(*conditions)
                    .order_by(AIDecision.id.desc())
                    .limit(capped_limit + 1 if not exhaustive else capped_limit)
                )
                result = await session.execute(statement)
                page = result.mappings().all()
                page_count += 1
                if not page:
                    break
                if not exhaustive and len(page) > capped_limit:
                    truncated = True
                    rows.extend(page[:capped_limit])
                    break
                rows.extend(page)
                if len(rows) >= max_rows:
                    truncated = True
                    rows = rows[:max_rows]
                    break
                if len(page) < capped_limit:
                    break
                last_id = int(page[-1]["id"])
        report = summarize_production_source_health(
            [SimpleNamespace(**dict(row)) for row in rows],
            decision_interval_seconds=decision_interval_seconds,
        )
        report["window_hours"] = capped_hours
        report["coverage"] = {
            "complete": not truncated,
            "truncated": truncated,
            "requested_limit": capped_limit,
            "window_hours": capped_hours,
            "exhaustive": bool(exhaustive),
            "page_count": page_count,
            "row_count": len(rows),
        }
        report["coverage_complete"] = not truncated
        if truncated:
            report["coverage_warning"] = (
                "The source-health audit reached its row limit; the displayed "
                "window is partial and must not be treated as a complete history."
            )
            if report.get("status") == "ok":
                report["status"] = "warning"
                report["reason"] = "audit_window_truncated"
        return report
