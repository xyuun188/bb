"""Unified dynamic exit sizing from fee-after PnL and downside pressure."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from math import isfinite
from typing import Any

from ai_brain.base_model import Action, DecisionOutput
from services.current_position_management import (
    ALLOWED_MANAGEMENT_ACTIONS,
    CURRENT_POSITION_MANAGEMENT_KIND,
    CURRENT_POSITION_MANAGEMENT_VERSION,
    PROFIT_LOCK_LEDGER_KEY,
    current_position_management_contract_complete,
)
from services.dynamic_policy_values import continuous_budget_fraction
from services.execution_cost_model import funding_cost_estimate
from services.exit_execution_singleflight import EXIT_INTENT_KEY
from services.paper_bootstrap_canary import assess_paper_canary_position_horizon
from services.paper_training import assess_paper_training_position_horizon

EARLY_EXIT_OBSERVATION_MINUTES = 15.0
# A position still earning funding should not be stopped out by ordinary
# early-entry noise before that carry is realised, so the observation window is
# widened only for materially favourable, production-eligible funding.
FUNDING_FAVORED_EARLY_EXIT_OBSERVATION_MINUTES = 30.0
FUNDING_FAVORED_MIN_CASHFLOW_RISK_SHARE = 0.05
MIN_AUTOMATED_EXIT_FRACTION = 0.05
MIN_EARLY_MODEL_EXIT_PRESSURE = MIN_AUTOMATED_EXIT_FRACTION * 2.0
MIN_LOSS_REDUCTION_STOP_USAGE = 0.50
MIN_LOSS_CONTINUATION_EVIDENCE = 0.25
STANDARD_EXIT_REASSESSMENT_SECONDS = 10 * 60
MIN_TARGET_CLOSE_FRACTION_STEP = 0.10
# A non-hard partial exit must not leave a residual position too small to be
# worth a review slot.  Slicing profit off a ~50 USDT training position
# repeatedly left 2-15 USDT remnants that still consumed one of the bounded
# review slots, so new entries were blocked as "capacity full".  When the
# remainder after this slice falls below the floor, close the whole remainder.
MIN_RESIDUAL_POSITION_NOTIONAL_USDT = 20.0
DYNAMIC_EXIT_EXECUTION_CONTRACT_VERSION = "2026-08-24.dynamic-exit-execution-contract.v1"
# Profit locking scales against the declared take-profit distance.  Locking
# fully at one stop distance capped every training position at roughly a 1:1
# reward-to-risk payoff, because a 1.5x-stop take profit was already fully
# harvested before the price could reach it.  Reaching the take-profit price
# is not required; the pressure rises gradually from 1R and is complete only
# at the take-profit distance.
PROFIT_LOCK_FULL_LOCK_AT_TAKE_PROFIT = True


def _profit_lock_pressure(
    lifecycle_net_pnl: float,
    planned_risk: float,
    *,
    take_profit_distance: float,
) -> float:
    """Return the fraction of the position the profit lock should close.

    ``lifecycle_net_pnl / planned_risk`` is the classic 1R trigger, but as a
    continuous target it forced a ~1:1 payoff.  Pressure now stays at zero
    until net profit covers the planned risk (1R), then rises linearly to 1.0
    at the take-profit distance (>= 2R when the plan is 2:1).
    """

    if planned_risk <= 0.0 or lifecycle_net_pnl <= 0.0:
        return 0.0

    full_lock_pnl = max(take_profit_distance, planned_risk)
    if lifecycle_net_pnl <= planned_risk:
        return 0.0
    span = max(full_lock_pnl - planned_risk, 0.0)
    if span <= 0.0:
        return 1.0
    return _clamp((lifecycle_net_pnl - planned_risk) / span)


def _take_profit_distance(
    positions: list[dict[str, Any]],
    lifecycle_entry_quantity: float,
) -> float:
    """Return the planned take-profit cash distance across a position group.

    The take-profit price may be absent or stale on a position; callers fall
    back to one planned risk (``planned_risk``), which reproduces the legacy
    1R-scaled lock when no target is declared.
    """

    total = 0.0
    for position in positions:
        if not isinstance(position, dict):
            continue
        entry = max(_safe_float(position.get("entry_price")), 0.0)
        target = max(_safe_float(position.get("take_profit")), 0.0)
        qty = max(_safe_float(position.get("quantity")), 0.0)
        if entry <= 0.0 or target <= 0.0 or qty <= 0.0:
            return 0.0
        total += abs(target - entry) * qty
    return total


def _safe_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if isfinite(number) else default


def _clamp(value: float) -> float:
    return min(max(value, 0.0), 1.0)


def _normalized_symbol(value: Any) -> str:
    return str(value or "").upper().replace("/", "").replace("-", "").replace(":USDT", "")


def _position_side(position: dict[str, Any]) -> str:
    side = str(
        position.get("side")
        or position.get("position_side")
        or _safe_dict(position.get("info")).get("posSide")
        or ""
    ).lower()
    return "long" if side in {"long", "buy"} else "short" if side in {"short", "sell"} else ""


def _model_exit_payload(raw: dict[str, Any]) -> dict[str, Any]:
    """Recover the original model exit request across policy re-evaluations.

    Position-review decisions are evaluated once while building close evidence
    and again immediately before execution.  The second pass must reuse the
    model request, not the previous pass's policy-authorized fraction.
    """

    model_exit = _safe_dict(raw.get("model_exit_recommendation"))
    if model_exit:
        return model_exit

    close_evidence = _safe_dict(raw.get("close_evidence"))
    model_exit = _safe_dict(close_evidence.get("model_exit_recommendation"))
    if model_exit:
        return model_exit

    # ``apply_dynamic_exit`` persists the model inputs in its assessment.  Use
    # those values on a later pass when no explicit recommendation is present.
    prior_policy = _safe_dict(raw.get("dynamic_exit_policy"))
    if "model_requested_close_fraction" in prior_policy or "model_exit_confidence" in prior_policy:
        return {
            "requested_close_fraction": prior_policy.get("model_requested_close_fraction"),
            "confidence": prior_policy.get("model_exit_confidence"),
        }
    return {}


def _parse_utc_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value or "").strip()
        if not text:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            try:
                numeric = float(text)
            except (TypeError, ValueError):
                return None
            if numeric > 100_000_000_000:
                numeric /= 1000.0
            try:
                parsed = datetime.fromtimestamp(numeric, UTC)
            except (OverflowError, OSError, ValueError):
                return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class DynamicExitAssessment:
    eligible: bool
    reason: str
    close_fraction: float
    lifecycle_entry_quantity: float
    lifecycle_closed_fraction: float
    profit_lock_realized_quantity: float
    profit_lock_realized_fraction: float
    profit_lock_target_fraction: float
    lifecycle_target_gap: float
    profit_lock_target_gap: float
    required_incremental_lifecycle_fraction: float
    target_close_fraction: float
    incremental_close_fraction: float
    last_confirmed_exit_at: str | None
    seconds_since_last_confirmed_exit: float | None
    previous_target_close_fraction: float | None
    target_close_fraction_step: float
    exit_reassessment_ready: bool
    hard_risk: bool
    gross_unrealized_pnl_usdt: float
    fee_after_unrealized_pnl_usdt: float
    funding_fee_usdt: float
    settled_funding_fee: float
    expected_future_funding_cashflow: float
    current_lifecycle_net_pnl: float
    projected_hold_net_pnl: float
    next_funding_time: str | None
    funding_fee_included: bool
    funding_evidence_status: str
    funding_evidence_eligible: bool
    funding_loss_budget_crossed: bool
    projected_funding_budget_crossed: bool
    projected_funding_cost_usdt: float
    projected_funding_risk_usage: float
    funding_cost_projection_eligible: bool
    funding_cost_projection_reason: str
    lifecycle_net_pnl_usdt: float
    fee_buffer_usdt: float
    entry_fee_usdt: float
    estimated_exit_cost_usdt: float
    execution_cost_complete: bool
    current_management_contract_complete: bool
    profit_retrace_ratio: float
    profit_lock_pressure: float
    stop_risk_usage: float
    continuation_deterioration: float
    opposite_pressure: float
    replacement_opportunity_eligible: bool
    replacement_symbol: str | None
    replacement_side: str | None
    replacement_expected_net_return_pct: float
    replacement_return_lcb_pct: float
    replacement_advantage_pct: float
    replacement_pressure: float
    portfolio_exposure_pressure: float
    model_requested_close_fraction: float
    model_exit_confidence: float
    model_exit_pressure: float
    loss_reduction_evidence_complete: bool
    planned_stop_crossed: bool
    position_age_minutes: float | None
    position_age_evidence_complete: bool
    early_exit_observation_active: bool
    economic_exit_evidence_complete: bool
    paper_canary_horizon_elapsed: bool
    paper_canary_horizon_minutes: int
    paper_canary_expires_at: str | None
    paper_training_horizon_elapsed: bool
    paper_training_horizon_minutes: float
    paper_training_expires_at: str | None
    current_management_contract_versions: tuple[str, ...]
    residual_position_too_small: bool
    policy_provenance: dict[str, Any]
    profit_lock_reference: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_dynamic_exit_execution_contract(assessment: Any) -> dict[str, Any]:
    """Validate the evidence boundary immediately before any exit order.

    The sizing calculation is intentionally separate from execution permission.
    This contract prevents a stale or partially populated assessment from
    reaching either the normal review executor or the fast risk path.
    """

    reasons: list[str] = []
    if assessment is None:
        reasons.append("dynamic_exit_assessment_missing")
        return {
            "version": DYNAMIC_EXIT_EXECUTION_CONTRACT_VERSION,
            "allowed": False,
            "hard_risk": False,
            "close_fraction": 0.0,
            "block_reasons": reasons,
        }

    eligible = getattr(assessment, "eligible", None) is True
    close_fraction = _safe_float(getattr(assessment, "close_fraction", 0.0), 0.0)
    hard_risk = bool(getattr(assessment, "hard_risk", False))
    if not eligible:
        reasons.append("dynamic_exit_policy_not_eligible")
    if close_fraction <= 0.0:
        reasons.append("dynamic_exit_close_fraction_not_positive")

    explicit_hard_evidence = {
        "planned_stop_crossed": bool(getattr(assessment, "planned_stop_crossed", False)),
        "funding_loss_budget_crossed": bool(
            getattr(assessment, "funding_loss_budget_crossed", False)
        ),
        "projected_funding_budget_crossed": bool(
            getattr(assessment, "projected_funding_budget_crossed", False)
        ),
    }
    if hard_risk and not any(explicit_hard_evidence.values()):
        reasons.append("hard_risk_evidence_missing")

    if not hard_risk:
        if getattr(assessment, "execution_cost_complete", None) is not True:
            reasons.append("exit_execution_cost_incomplete")
        if getattr(assessment, "current_management_contract_complete", None) is not True:
            reasons.append("current_position_management_contract_incomplete")
        if getattr(assessment, "position_age_evidence_complete", None) is not True:
            reasons.append("position_age_evidence_missing")
        age = getattr(assessment, "position_age_minutes", None)
        if age is None or _safe_float(age, -1.0) < EARLY_EXIT_OBSERVATION_MINUTES:
            reasons.append("minimum_position_observation_not_elapsed")
        if getattr(assessment, "early_exit_observation_active", None) is True:
            reasons.append("early_exit_observation_active")
        if getattr(assessment, "economic_exit_evidence_complete", None) is not True:
            reasons.append("economic_exit_evidence_incomplete")
        if getattr(assessment, "exit_reassessment_ready", True) is not True:
            reasons.append("dynamic_exit_observation_interval_active")
        if close_fraction + 1e-9 < MIN_AUTOMATED_EXIT_FRACTION:
            reasons.append("dynamic_exit_fraction_below_execution_minimum")

    # Preserve first occurrence order for deterministic dashboard diagnostics.
    reasons = list(dict.fromkeys(reasons))
    return {
        "version": DYNAMIC_EXIT_EXECUTION_CONTRACT_VERSION,
        "allowed": not reasons,
        "hard_risk": hard_risk,
        "close_fraction": round(close_fraction if not reasons else 0.0, 8),
        "explicit_hard_evidence": explicit_hard_evidence,
        "position_age_minutes": getattr(assessment, "position_age_minutes", None),
        "position_age_evidence_complete": getattr(
            assessment, "position_age_evidence_complete", None
        ),
        "current_management_contract_complete": getattr(
            assessment, "current_management_contract_complete", None
        ),
        "economic_exit_evidence_complete": getattr(
            assessment, "economic_exit_evidence_complete", None
        ),
        "block_reasons": reasons,
    }


def _matching_positions(
    decision: DecisionOutput,
    positions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    target_side = "long" if decision.action == Action.CLOSE_LONG else "short"
    symbol = _normalized_symbol(decision.symbol)
    return [
        item
        for item in positions
        if isinstance(item, dict)
        and (
            not _normalized_symbol(item.get("symbol"))
            or _normalized_symbol(item.get("symbol")) == symbol
        )
        and _position_side(item) == target_side
    ]


def assess_dynamic_exit(
    decision: DecisionOutput,
    positions: list[dict[str, Any]],
) -> DynamicExitAssessment:
    raw = _safe_dict(decision.raw_response)
    model_exit = _model_exit_payload(raw)
    model_requested_close_fraction = _clamp(
        max(
            _safe_float(model_exit.get("requested_close_fraction"), 0.0),
            _safe_float(decision.suggested_close_fraction, 0.0),
        )
    )
    model_exit_confidence = _clamp(_safe_float(model_exit.get("confidence"), decision.confidence))
    model_exit_pressure = model_requested_close_fraction * model_exit_confidence
    matches = _matching_positions(decision, positions)

    gross_pnl = 0.0
    notional = 0.0
    entry_fees = 0.0
    exit_fee_rates: list[float] = []
    planned_risk = 0.0
    peak_profit = 0.0
    planned_stop_crossed = False
    management_contracts: list[dict[str, Any]] = []
    management_pressure_values: list[float] = []
    current_quantity = 0.0
    lifecycle_entry_quantity = 0.0
    profit_lock_realized_quantity = 0.0
    latest_confirmed_exit_intent: dict[str, Any] = {}
    latest_confirmed_exit_at: datetime | None = None
    funding_fee_observed = 0.0
    funding_fee_eligible = 0.0
    funding_bill_count = 0
    funding_contract_count = 0
    eligible_funding_contract_count = 0
    seen_funding_contracts: set[str] = set()
    canary_horizon_assessments: list[dict[str, Any]] = []
    training_horizon_assessments: list[dict[str, Any]] = []
    position_ages_minutes: list[float] = []
    observed_at = datetime.now(UTC)
    for position in matches:
        qty = abs(
            _safe_float(
                position.get("quantity", position.get("qty", position.get("contracts"))),
                0.0,
            )
        )
        entry = max(
            _safe_float(
                position.get("entry_price", position.get("entryPrice", position.get("avgPx"))),
                0.0,
            ),
            0.0,
        )
        current = max(
            _safe_float(
                position.get(
                    "current_price",
                    position.get("markPrice", position.get("lastPrice")),
                ),
                0.0,
            ),
            0.0,
        )
        position_notional = abs(
            _safe_float(
                position.get("notional_usdt", position.get("position_value_usdt")),
                0.0,
            )
        )
        if position_notional <= 0 and qty > 0 and current > 0:
            position_notional = qty * current
        reported = position.get("unrealized_pnl", position.get("unrealizedPnl"))
        if reported is not None:
            pnl = _safe_float(reported, 0.0)
        elif qty > 0 and entry > 0 and current > 0:
            pnl = (
                (current - entry) * qty
                if _position_side(position) == "long"
                else (entry - current) * qty
            )
        else:
            pnl = 0.0
        gross_pnl += pnl
        notional += position_notional
        entry_fees += max(
            _safe_float(position.get("entry_fee_usdt", position.get("entry_fee")), 0.0),
            0.0,
        )
        raw_fee_rate = max(
            _safe_float(
                position.get(
                    "exit_fee_rate",
                    position.get("taker_fee_rate", position.get("fee_rate")),
                ),
                0.0,
            ),
            0.0,
        )
        if raw_fee_rate > 0.0:
            exit_fee_rates.append(raw_fee_rate)
        elif position_notional > 0.0:
            actual_entry_fee = max(
                _safe_float(
                    position.get("entry_fee_usdt", position.get("entry_fee")),
                    0.0,
                ),
                0.0,
            )
            if actual_entry_fee > 0.0:
                exit_fee_rates.append(actual_entry_fee / position_notional)
        stop_distance = max(_safe_float(position.get("stop_loss_pct"), 0.0), 0.0)
        stop_price = max(_safe_float(position.get("stop_loss"), 0.0), 0.0)
        if stop_distance <= 0 and stop_price > 0 and entry > 0:
            stop_distance = abs(entry - stop_price) / entry
        trigger_price = (
            max(
                _safe_float(position.get("protection_trigger_price"), 0.0),
                0.0,
            )
            or current
        )
        if stop_price > 0 and trigger_price > 0:
            planned_stop_crossed = planned_stop_crossed or (
                (_position_side(position) == "long" and trigger_price <= stop_price)
                or (_position_side(position) == "short" and trigger_price >= stop_price)
            )
        planned_risk += position_notional * stop_distance
        peak_profit = max(
            peak_profit,
            _safe_float(
                position.get("peak_unrealized_pnl", position.get("peak_pnl_usdt")),
                0.0,
            ),
        )
        management = _safe_dict(position.get("current_management_contract"))
        management_contracts.append(management)
        profit_lock_ledger = _safe_dict(management.get(PROFIT_LOCK_LEDGER_KEY))
        profit_lock_realized_quantity = max(
            profit_lock_realized_quantity,
            max(_safe_float(profit_lock_ledger.get("realized_quantity"), 0.0), 0.0),
        )
        exit_intent = _safe_dict(management.get(EXIT_INTENT_KEY))
        exit_updated_at = _parse_utc_datetime(exit_intent.get("updated_at"))
        if (
            exit_intent.get("state") == "exchange_progress_confirmed"
            and exit_updated_at is not None
            and (latest_confirmed_exit_at is None or exit_updated_at > latest_confirmed_exit_at)
        ):
            latest_confirmed_exit_intent = dict(exit_intent)
            latest_confirmed_exit_at = exit_updated_at
        current_quantity += qty
        contract_lifecycle_quantity = max(
            _safe_float(management.get("lifecycle_entry_quantity"), 0.0),
            0.0,
        )
        if contract_lifecycle_quantity <= 0.0:
            full_entry_notional = _safe_float(
                management.get("full_entry_notional_usdt"),
                0.0,
            )
            contract_lifecycle_quantity = (
                full_entry_notional / entry if full_entry_notional > 0.0 and entry > 0.0 else qty
            )
        lifecycle_entry_quantity = max(
            lifecycle_entry_quantity,
            contract_lifecycle_quantity,
            qty,
        )
        funding_identity = str(
            _safe_dict(management.get("policy_provenance")).get("contract_fingerprint")
            or ",".join(str(value) for value in management.get("position_fragment_ids") or [])
            or id(management)
        )
        if funding_identity not in seen_funding_contracts:
            seen_funding_contracts.add(funding_identity)
            funding_contract_count += 1
            contract_funding_fee = _safe_float(
                management.get(
                    "settled_funding_fee",
                    management.get("funding_fee_usdt"),
                ),
                0.0,
            )
            contract_bill_count = max(
                int(_safe_float(management.get("funding_bill_count"), 0.0)),
                0,
            )
            funding_fee_observed += contract_funding_fee
            funding_bill_count += contract_bill_count
            if management.get("funding_evidence_eligible") is True:
                eligible_funding_contract_count += 1
                funding_fee_eligible += contract_funding_fee
        canary_horizon_assessments.append(assess_paper_canary_position_horizon(position))
        training_horizon_assessments.append(assess_paper_training_position_horizon(position))
        opened_at = _parse_utc_datetime(
            position.get("created_at")
            or position.get("opened_at")
            or position.get("entry_time")
            or position.get("entry_timestamp")
        )
        if opened_at is not None:
            position_ages_minutes.append(max((observed_at - opened_at).total_seconds(), 0.0) / 60.0)
        if management.get("management_eligible") is True and not management.get("blockers"):
            management_pressure_values.append(
                _clamp(_safe_float(management.get("portfolio_concentration_pressure"), 0.0))
            )

    execution_cost = _safe_dict(raw.get("execution_cost"))
    round_trip_cost_pct = max(_safe_float(execution_cost.get("total_pct"), 0.0), 0.0)
    if not exit_fee_rates and execution_cost.get("production_eligible") is True:
        exit_fee_rates.append(round_trip_cost_pct / 200.0)
    execution_cost_complete = bool(exit_fee_rates or notional <= 0.0)
    exit_fee_rate = sum(exit_fee_rates) / len(exit_fee_rates) if exit_fee_rates else 0.0
    close_fee = notional * exit_fee_rate
    fee_buffer = entry_fees + close_fee
    estimated_exit_cost_rate = max(
        exit_fee_rate,
        round_trip_cost_pct / 200.0 if execution_cost.get("production_eligible") is True else 0.0,
    )
    estimated_exit_cost = notional * estimated_exit_cost_rate
    price_fee_after_pnl = gross_pnl - fee_buffer
    funding_evidence_eligible = bool(
        funding_contract_count > 0 and eligible_funding_contract_count == funding_contract_count
    )
    funding_fee_included = funding_evidence_eligible
    included_funding_fee = funding_fee_eligible if funding_fee_included else 0.0
    estimated_exit_slippage = (
        notional * max(_safe_float(execution_cost.get("slippage_pct"), 0.0), 0.0) / 200.0
        if execution_cost.get("production_eligible") is True
        else 0.0
    )
    current_lifecycle_net_pnl = price_fee_after_pnl + included_funding_fee - estimated_exit_slippage
    lifecycle_net_pnl = current_lifecycle_net_pnl
    peak_profit = max(peak_profit, gross_pnl)
    retrace = _clamp((peak_profit - gross_pnl) / peak_profit) if peak_profit > 0 else 0.0
    target_side = "long" if decision.action == Action.CLOSE_LONG else "short"
    feature_snapshot = _safe_dict(decision.feature_snapshot)
    funding_interval_minutes = _safe_float(
        feature_snapshot.get("funding_interval_minutes"),
        0.0,
    )
    if funding_interval_minutes <= 0.0:
        funding_interval_hours = _safe_float(
            feature_snapshot.get("funding_interval_hours"),
            0.0,
        )
        funding_interval_minutes = funding_interval_hours * 60.0
    funding_projection = funding_cost_estimate(
        feature_snapshot,
        side=target_side,
        horizon_minutes=funding_interval_minutes,
    )
    projected_funding_cost = (
        notional * float(funding_projection.adverse_cost_pct) / 100.0
        if funding_projection.production_eligible
        and funding_projection.adverse_cost_pct is not None
        else 0.0
    )
    expected_future_funding_cashflow = (
        notional * float(funding_projection.signed_cashflow_pct) / 100.0
        if funding_projection.production_eligible
        and funding_projection.signed_cashflow_pct is not None
        else 0.0
    )
    expected_future_price_return_pct = _safe_float(
        model_exit.get("expected_future_price_return_pct"),
        0.0,
    )
    expected_future_price_pnl = notional * expected_future_price_return_pct / 100.0
    projected_hold_net_pnl = (
        current_lifecycle_net_pnl + expected_future_price_pnl + expected_future_funding_cashflow
    )
    funding_evidence_status = (
        "complete"
        if funding_fee_included and funding_projection.production_eligible
        else "settled_complete_future_unavailable"
        if funding_fee_included
        else "settled_funding_unavailable"
    )
    # Keep price loss and funding loss separate.  The previous implementation
    # used total negative PnL here, so an ordinary stop-sized price move could
    # be mislabeled as a funding-budget breach and trigger duplicate hard-exit
    # diagnostics.
    adverse_funding_loss = max(-min(included_funding_fee, 0.0), 0.0)
    # Price movement and confirmed adverse funding both consume the same
    # planned-risk budget, while the dedicated funding flag below remains
    # limited to funding itself.
    price_loss = max(-gross_pnl, 0.0)
    funding_adjusted_loss = price_loss + adverse_funding_loss
    remaining_planned_risk = max(planned_risk - funding_adjusted_loss, 0.0)
    funding_loss_budget_crossed = bool(
        funding_fee_included and planned_risk > 0.0 and funding_adjusted_loss + 1e-9 >= planned_risk
    )
    projected_funding_budget_crossed = bool(
        funding_projection.production_eligible
        and planned_risk > 0.0
        and projected_funding_cost > 0.0
        and projected_funding_cost + 1e-9 >= remaining_planned_risk
    )
    projected_funding_risk_usage = (
        _clamp(projected_funding_cost / planned_risk) if planned_risk > 0.0 else 0.0
    )
    hard_risk = bool(
        planned_stop_crossed or funding_loss_budget_crossed or projected_funding_budget_crossed
    )
    elapsed_canary_horizons = [
        item
        for item in canary_horizon_assessments
        if item.get("authorized") is True and item.get("elapsed") is True
    ]
    paper_canary_horizon_elapsed = bool(elapsed_canary_horizons)
    elapsed_training_horizons = [
        item
        for item in training_horizon_assessments
        if item.get("authorized") is True and item.get("elapsed") is True
    ]
    paper_training_horizon_elapsed = bool(elapsed_training_horizons)
    # Entry and estimated exit fees are already/inevitably paid costs, not
    # evidence that market price has consumed the planned stop budget.
    stop_usage = (
        _clamp(funding_adjusted_loss / planned_risk)
        if planned_risk > 0
        else _clamp(funding_adjusted_loss / notional)
        if notional > 0
        else 0.0
    )
    market_returns = [
        _safe_float(feature_snapshot.get(name), 0.0)
        for name in ("returns_1", "returns_5", "returns_20")
    ]
    total_move = sum(abs(value) for value in market_returns)
    adverse_move = sum(
        abs(value)
        for value in market_returns
        if (target_side == "long" and value < 0.0) or (target_side == "short" and value > 0.0)
    )
    adverse_direction_share = _clamp(adverse_move / total_move) if total_move > 0.0 else 0.0
    # Directional agreement is not loss magnitude. Scale it by the fraction of
    # the position's planned stop budget already consumed so tiny aligned moves
    # cannot force a full close in one review.
    continuation = adverse_direction_share * stop_usage
    replacement = _safe_dict(raw.get("stronger_opportunity"))
    replacement_cost = _safe_dict(replacement.get("execution_cost"))
    replacement_expected = max(
        _safe_float(replacement.get("expected_net_return_pct"), 0.0),
        0.0,
    )
    replacement_lcb = max(
        _safe_float(replacement.get("return_lcb_pct"), 0.0),
        0.0,
    )
    replacement_expected_loss_value = _safe_float(
        replacement.get("expected_loss_pct"),
        float("nan"),
    )
    replacement_expected_loss = (
        max(replacement_expected_loss_value, 0.0)
        if isfinite(replacement_expected_loss_value)
        else 0.0
    )
    replacement_eligible = bool(
        str(raw.get("execution_mode") or "").lower() == "paper"
        and replacement.get("available") is True
        and replacement.get("production_eligible") is True
        and replacement.get("execution_scope") == "paper_only"
        and replacement.get("production_permission") is False
        and replacement.get("creates_order") is False
        and replacement.get("can_increase_leverage") is False
        and replacement_expected > 0.0
        and replacement_lcb > 0.0
        and isfinite(replacement_expected_loss_value)
        and replacement_expected_loss_value >= 0.0
        and replacement_cost.get("production_eligible") is True
        and _normalized_symbol(replacement.get("symbol"))
        and _normalized_symbol(replacement.get("symbol")) != _normalized_symbol(decision.symbol)
        and str(replacement.get("side") or "").lower() in {"long", "short"}
    )
    current_fee_after_return_pct = lifecycle_net_pnl / notional * 100.0 if notional > 0 else 0.0
    replacement_advantage = (
        max(replacement_lcb - current_fee_after_return_pct, 0.0) if replacement_eligible else 0.0
    )
    replacement_scale = (
        abs(replacement_lcb) + abs(current_fee_after_return_pct) + replacement_expected_loss
    )
    replacement_pressure = (
        _clamp(replacement_advantage / replacement_scale) if replacement_scale > 0.0 else 0.0
    )
    opposite = replacement_pressure
    current_management_contract_complete = bool(
        matches
        and len(management_contracts) == len(matches)
        and all(
            contract.get("management_eligible") is True
            and contract.get("contract_version") == CURRENT_POSITION_MANAGEMENT_VERSION
            and contract.get("kind") == CURRENT_POSITION_MANAGEMENT_KIND
            and contract.get("entry_fee_evidence_complete") is True
            and contract.get("protection_evidence_complete") is True
            and contract.get("can_expand_position") is False
            and contract.get("can_increase_leverage") is False
            and tuple(contract.get("allowed_actions") or ()) == ALLOWED_MANAGEMENT_ACTIONS
            and not contract.get("blockers")
            and current_position_management_contract_complete(position, contract)
            for position, contract in zip(matches, management_contracts, strict=True)
        )
    )
    adverse_position_pressure = continuous_budget_fraction(
        retrace,
        stop_usage,
        continuation,
        opposite,
    )
    portfolio_pressure = (
        max(management_pressure_values, default=0.0) * adverse_position_pressure
        if current_management_contract_complete
        else 0.0
    )
    profit_lock_eligible = bool(
        current_management_contract_complete and execution_cost_complete and lifecycle_net_pnl > 0.0
    )
    take_profit_distance = _take_profit_distance(
        positions,
        lifecycle_entry_quantity,
    )
    profit_lock_full_lock_pnl = max(take_profit_distance, planned_risk)
    profit_lock_pressure = _profit_lock_pressure(
        lifecycle_net_pnl,
        planned_risk,
        take_profit_distance=take_profit_distance,
    )
    profit_management_pressure = max(retrace, profit_lock_pressure)
    position_loss = lifecycle_net_pnl < 0.0
    market_loss_reduction_evidence = bool(
        stop_usage + 1e-9 >= MIN_LOSS_REDUCTION_STOP_USAGE
        and continuation + 1e-9 >= MIN_LOSS_CONTINUATION_EVIDENCE
    )
    independent_loss_reduction_evidence = bool(
        model_exit_pressure + 1e-9 >= MIN_AUTOMATED_EXIT_FRACTION or opposite > 0.0
    )
    # Concentration scales pressure derived from this same position's loss.
    # It cannot independently authorize that loss as evidence for an exit.
    loss_reduction_evidence_complete = bool(
        not position_loss
        or hard_risk
        or market_loss_reduction_evidence
        or independent_loss_reduction_evidence
    )
    # The prediction horizon is a label deadline, not position-exit authority.
    # Keep its elapsed state in the assessment for audit and training only.
    target_close_fraction = (
        1.0
        if hard_risk
        else continuous_budget_fraction(
            profit_management_pressure,
            stop_usage,
            continuation,
            opposite,
            portfolio_pressure,
            model_exit_pressure,
        )
    )
    lifecycle_closed_fraction = (
        _clamp(1.0 - current_quantity / lifecycle_entry_quantity)
        if lifecycle_entry_quantity > 0.0
        else 0.0
    )
    profit_lock_realized_quantity = min(
        profit_lock_realized_quantity,
        lifecycle_entry_quantity,
    )
    profit_lock_realized_fraction = (
        _clamp(profit_lock_realized_quantity / lifecycle_entry_quantity)
        if lifecycle_entry_quantity > 0.0
        else 0.0
    )
    profit_lock_target_fraction = profit_management_pressure if profit_lock_eligible else 0.0
    profit_lock_reference = {
        "planned_risk_usdt": round(planned_risk, 8),
        "take_profit_distance_usdt": round(take_profit_distance, 8),
        "lock_fully_at_net_pnl_usdt": round(profit_lock_full_lock_pnl, 8),
        "lock_fully_at_net_pnl_usdt_fallback": round(planned_risk, 8),
    }
    lifecycle_target_gap = max(
        target_close_fraction - lifecycle_closed_fraction,
        0.0,
    )
    profit_lock_target_gap = max(
        profit_lock_target_fraction - profit_lock_realized_fraction,
        0.0,
    )
    required_incremental_lifecycle_fraction = max(
        lifecycle_target_gap,
        profit_lock_target_gap,
    )
    remaining_lifecycle_fraction = max(1.0 - lifecycle_closed_fraction, 0.0)
    close_fraction = (
        1.0
        if hard_risk
        else _clamp(required_incremental_lifecycle_fraction / remaining_lifecycle_fraction)
        if remaining_lifecycle_fraction > 0.0
        else 0.0
    )
    current_notional = max(notional, 0.0)
    residual_notional_after_slice = current_notional * (1.0 - close_fraction)
    # Close the whole remainder when the slice would leave too little to
    # review.  This only widens an already-authorized non-hard slice; it
    # never creates an exit on its own.
    residual_position_too_small = bool(
        not hard_risk
        and 0.0 < close_fraction < 1.0
        and current_notional > 0.0
        and residual_notional_after_slice < MIN_RESIDUAL_POSITION_NOTIONAL_USDT
    )
    if residual_position_too_small:
        close_fraction = 1.0
    seconds_since_last_confirmed_exit = (
        max((observed_at - latest_confirmed_exit_at).total_seconds(), 0.0)
        if latest_confirmed_exit_at is not None
        else None
    )
    previous_target_close_fraction = (
        _safe_float(latest_confirmed_exit_intent.get("target_close_fraction"), 0.0)
        if "target_close_fraction" in latest_confirmed_exit_intent
        else None
    )
    target_close_fraction_step = (
        max(target_close_fraction - previous_target_close_fraction, 0.0)
        if previous_target_close_fraction is not None
        else 0.0
    )
    exit_reassessment_ready = bool(
        hard_risk
        or latest_confirmed_exit_at is None
        or (
            seconds_since_last_confirmed_exit is not None
            and seconds_since_last_confirmed_exit + 1e-9 >= STANDARD_EXIT_REASSESSMENT_SECONDS
        )
        or target_close_fraction_step + 1e-9 >= MIN_TARGET_CLOSE_FRACTION_STEP
    )
    position_age_evidence_complete = bool(matches and len(position_ages_minutes) == len(matches))
    position_age_minutes = min(position_ages_minutes) if position_ages_minutes else None
    funding_favored_early_observation = bool(
        not hard_risk
        and funding_projection.production_eligible
        and expected_future_funding_cashflow > 0.0
        and planned_risk > 0.0
        and expected_future_funding_cashflow
        >= planned_risk * FUNDING_FAVORED_MIN_CASHFLOW_RISK_SHARE
    )
    early_exit_observation_minutes = (
        FUNDING_FAVORED_EARLY_EXIT_OBSERVATION_MINUTES
        if funding_favored_early_observation
        else EARLY_EXIT_OBSERVATION_MINUTES
    )
    early_exit_observation_active = bool(
        not hard_risk
        and close_fraction > 0.0
        and (
            not position_age_evidence_complete
            or position_age_minutes is None
            or position_age_minutes < early_exit_observation_minutes
        )
    )
    economic_exit_evidence_complete = not early_exit_observation_active
    reasons: list[str] = []
    if not matches:
        reasons.append("position_economics_missing")
    if not hard_risk and matches and not current_management_contract_complete:
        reasons.append("current_position_management_contract_incomplete")
    if not hard_risk and target_close_fraction <= 0:
        reasons.append("dynamic_exit_pressure_zero")
    elif not hard_risk and close_fraction <= 0:
        if profit_lock_target_fraction > 0.0 and profit_lock_target_gap <= 1e-9:
            reasons.append("profit_lock_target_already_filled")
        else:
            reasons.append("dynamic_exit_risk_target_already_realized")
    if not hard_risk and position_loss and not loss_reduction_evidence_complete:
        reasons.append("loss_reduction_evidence_insufficient")
    if (
        not hard_risk
        and 0.0 < close_fraction
        and close_fraction + 1e-9 < MIN_AUTOMATED_EXIT_FRACTION
    ):
        reasons.append("dynamic_exit_fraction_below_execution_minimum")
    if (
        not hard_risk
        and gross_pnl > 0
        and lifecycle_net_pnl <= 0
        and stop_usage <= 0
        and continuation <= 0
    ):
        reasons.append("fee_after_profit_not_positive")
    if not hard_risk and not execution_cost_complete:
        reasons.append("exit_execution_cost_missing")
    if not hard_risk and close_fraction > 0.0 and not exit_reassessment_ready:
        reasons.append("dynamic_exit_observation_interval_active")
    if not hard_risk and matches and not position_age_evidence_complete:
        reasons.append("position_age_evidence_missing")
    elif not hard_risk and early_exit_observation_active:
        reasons.append("minimum_position_observation_not_elapsed")
    eligible = not reasons
    provenance = {
        "source": (
            "current_position_takeover_lifecycle_pnl_funding_peak_planned_stop_market_portfolio_and_replacement_facts"
        ),
        "observation_window": "current_position_review",
        "sample_count": len(matches),
        "generated_at": datetime.now(UTC).isoformat(),
        "strategy_version": "2026-11-16.execution-price-protection.v21",
        "fallback_reason": ",".join(reasons),
        "early_exit_observation_minutes": EARLY_EXIT_OBSERVATION_MINUTES,
        "minimum_automated_exit_fraction": MIN_AUTOMATED_EXIT_FRACTION,
        "minimum_early_model_exit_pressure": MIN_EARLY_MODEL_EXIT_PRESSURE,
        "minimum_loss_reduction_stop_usage": MIN_LOSS_REDUCTION_STOP_USAGE,
        "minimum_loss_continuation_evidence": MIN_LOSS_CONTINUATION_EVIDENCE,
        "portfolio_concentration_authorizes_loss_exit": False,
        "standard_exit_reassessment_seconds": STANDARD_EXIT_REASSESSMENT_SECONDS,
        "minimum_target_close_fraction_step": MIN_TARGET_CLOSE_FRACTION_STEP,
        "minimum_residual_position_notional_usdt": MIN_RESIDUAL_POSITION_NOTIONAL_USDT,
        "close_fraction_basis": (
            "max_of_total_lifecycle_target_gap_and_confirmed_profit_lock_target_gap"
        ),
        "funding_fee_source": "current_position_management_contract",
        "funding_cost_projection_source": "current_okx_funding_rate_next_interval",
    }
    return DynamicExitAssessment(
        eligible=eligible,
        reason="dynamic_exit_policy_passed" if eligible else ",".join(reasons),
        close_fraction=round(close_fraction if eligible else 0.0, 8),
        lifecycle_entry_quantity=round(lifecycle_entry_quantity, 12),
        lifecycle_closed_fraction=round(lifecycle_closed_fraction, 8),
        profit_lock_realized_quantity=round(profit_lock_realized_quantity, 12),
        profit_lock_realized_fraction=round(profit_lock_realized_fraction, 8),
        profit_lock_target_fraction=round(profit_lock_target_fraction, 8),
        lifecycle_target_gap=round(lifecycle_target_gap, 8),
        profit_lock_target_gap=round(profit_lock_target_gap, 8),
        required_incremental_lifecycle_fraction=round(
            required_incremental_lifecycle_fraction,
            8,
        ),
        target_close_fraction=round(target_close_fraction, 8),
        incremental_close_fraction=round(close_fraction, 8),
        last_confirmed_exit_at=(
            latest_confirmed_exit_at.isoformat() if latest_confirmed_exit_at is not None else None
        ),
        seconds_since_last_confirmed_exit=(
            round(seconds_since_last_confirmed_exit, 3)
            if seconds_since_last_confirmed_exit is not None
            else None
        ),
        previous_target_close_fraction=(
            round(previous_target_close_fraction, 8)
            if previous_target_close_fraction is not None
            else None
        ),
        target_close_fraction_step=round(target_close_fraction_step, 8),
        exit_reassessment_ready=exit_reassessment_ready,
        hard_risk=hard_risk,
        gross_unrealized_pnl_usdt=round(gross_pnl, 8),
        fee_after_unrealized_pnl_usdt=round(price_fee_after_pnl, 8),
        funding_fee_usdt=round(funding_fee_observed, 8),
        settled_funding_fee=round(funding_fee_observed, 8),
        expected_future_funding_cashflow=round(
            expected_future_funding_cashflow,
            8,
        ),
        current_lifecycle_net_pnl=round(current_lifecycle_net_pnl, 8),
        projected_hold_net_pnl=round(projected_hold_net_pnl, 8),
        next_funding_time=funding_projection.next_funding_time,
        funding_fee_included=funding_fee_included,
        funding_evidence_status=funding_evidence_status,
        funding_evidence_eligible=funding_evidence_eligible,
        funding_loss_budget_crossed=funding_loss_budget_crossed,
        projected_funding_budget_crossed=projected_funding_budget_crossed,
        projected_funding_cost_usdt=round(projected_funding_cost, 8),
        projected_funding_risk_usage=round(projected_funding_risk_usage, 8),
        funding_cost_projection_eligible=funding_projection.production_eligible,
        funding_cost_projection_reason=funding_projection.reason,
        lifecycle_net_pnl_usdt=round(lifecycle_net_pnl, 8),
        fee_buffer_usdt=round(fee_buffer, 8),
        entry_fee_usdt=round(entry_fees, 8),
        estimated_exit_cost_usdt=round(estimated_exit_cost, 8),
        execution_cost_complete=execution_cost_complete,
        current_management_contract_complete=current_management_contract_complete,
        profit_retrace_ratio=round(retrace, 8),
        profit_lock_pressure=round(profit_lock_pressure, 8),
        stop_risk_usage=round(stop_usage, 8),
        continuation_deterioration=round(continuation, 8),
        opposite_pressure=round(opposite, 8),
        replacement_opportunity_eligible=replacement_eligible,
        replacement_symbol=(str(replacement.get("symbol")) if replacement_eligible else None),
        replacement_side=(str(replacement.get("side")) if replacement_eligible else None),
        replacement_expected_net_return_pct=round(replacement_expected, 8),
        replacement_return_lcb_pct=round(replacement_lcb, 8),
        replacement_advantage_pct=round(replacement_advantage, 8),
        replacement_pressure=round(replacement_pressure, 8),
        portfolio_exposure_pressure=round(portfolio_pressure, 8),
        model_requested_close_fraction=round(model_requested_close_fraction, 8),
        model_exit_confidence=round(model_exit_confidence, 8),
        model_exit_pressure=round(model_exit_pressure, 8),
        loss_reduction_evidence_complete=loss_reduction_evidence_complete,
        planned_stop_crossed=planned_stop_crossed,
        position_age_minutes=(
            round(position_age_minutes, 8) if position_age_minutes is not None else None
        ),
        position_age_evidence_complete=position_age_evidence_complete,
        early_exit_observation_active=early_exit_observation_active,
        economic_exit_evidence_complete=economic_exit_evidence_complete,
        paper_canary_horizon_elapsed=paper_canary_horizon_elapsed,
        paper_canary_horizon_minutes=max(
            (int(item.get("horizon_minutes") or 0) for item in elapsed_canary_horizons),
            default=0,
        ),
        paper_canary_expires_at=next(
            (
                str(item.get("expires_at"))
                for item in elapsed_canary_horizons
                if item.get("expires_at")
            ),
            None,
        ),
        paper_training_horizon_elapsed=paper_training_horizon_elapsed,
        paper_training_horizon_minutes=max(
            (_safe_float(item.get("horizon_minutes"), 0.0) for item in elapsed_training_horizons),
            default=0.0,
        ),
        paper_training_expires_at=next(
            (
                str(item.get("expires_at"))
                for item in elapsed_training_horizons
                if item.get("expires_at")
            ),
            None,
        ),
        current_management_contract_versions=tuple(
            sorted(
                {
                    str(contract.get("contract_version") or "")
                    for contract in management_contracts
                    if str(contract.get("contract_version") or "")
                }
            )
        ),
        residual_position_too_small=residual_position_too_small,
        policy_provenance=provenance,
        profit_lock_reference=profit_lock_reference,
    )


def apply_dynamic_exit(
    decision: DecisionOutput,
    positions: list[dict[str, Any]],
) -> DynamicExitAssessment:
    assessment = assess_dynamic_exit(decision, positions)
    execution_contract = evaluate_dynamic_exit_execution_contract(assessment)
    raw = _safe_dict(decision.raw_response)
    raw["dynamic_exit_policy"] = assessment.to_dict()
    raw["dynamic_exit_execution_contract"] = execution_contract
    raw["close_fraction"] = assessment.close_fraction
    raw["action_plan"] = (
        "close"
        if assessment.close_fraction >= 1.0
        else "reduce"
        if assessment.close_fraction > 0.0
        else "hold"
    )
    decision.raw_response = raw
    decision.position_size_pct = assessment.close_fraction
    return assessment


def attach_dynamic_exit_observation(
    decision: DecisionOutput,
    positions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Attach fee-after position economics without changing a hold decision."""

    symbol = _normalized_symbol(decision.symbol)
    sides = tuple(
        side
        for side in ("long", "short")
        if any(
            isinstance(position, dict)
            and (
                not _normalized_symbol(position.get("symbol"))
                or _normalized_symbol(position.get("symbol")) == symbol
            )
            and _position_side(position) == side
            for position in positions
        )
    )
    by_side: dict[str, dict[str, Any]] = {}
    for side in sides:
        probe = replace(
            decision,
            action=(Action.CLOSE_LONG if side == "long" else Action.CLOSE_SHORT),
            raw_response=dict(_safe_dict(decision.raw_response)),
            position_size_pct=0.0,
        )
        by_side[side] = assess_dynamic_exit(probe, positions).to_dict()

    if len(by_side) == 1:
        summary = dict(next(iter(by_side.values())))
    elif by_side:
        children = list(by_side.values())
        additive_fields = (
            "gross_unrealized_pnl_usdt",
            "fee_after_unrealized_pnl_usdt",
            "funding_fee_usdt",
            "settled_funding_fee",
            "expected_future_funding_cashflow",
            "current_lifecycle_net_pnl",
            "projected_hold_net_pnl",
            "lifecycle_net_pnl_usdt",
            "fee_buffer_usdt",
            "estimated_exit_cost_usdt",
            "projected_funding_cost_usdt",
        )
        summary = {
            field: round(sum(_safe_float(item.get(field), 0.0) for item in children), 8)
            for field in additive_fields
        }
        evidence_complete = all(item.get("funding_evidence_eligible") is True for item in children)
        future_complete = all(
            item.get("funding_cost_projection_eligible") is True for item in children
        )
        summary.update(
            {
                "eligible": False,
                "reason": "observation_only_hold_by_side",
                "close_fraction": 0.0,
                "hard_risk": any(item.get("hard_risk") is True for item in children),
                "next_funding_time": next(
                    (
                        item.get("next_funding_time")
                        for item in children
                        if item.get("next_funding_time")
                    ),
                    None,
                ),
                "funding_fee_included": evidence_complete,
                "funding_evidence_eligible": evidence_complete,
                "funding_evidence_status": (
                    "complete"
                    if evidence_complete and future_complete
                    else "settled_complete_future_unavailable"
                    if evidence_complete
                    else "settled_funding_unavailable"
                ),
                "funding_cost_projection_eligible": future_complete,
                "funding_cost_projection_reason": (
                    "current_direction_funding_cashflow_ready"
                    if future_complete
                    else "one_or_more_position_sides_unavailable"
                ),
                "profit_lock_pressure": max(
                    (_safe_float(item.get("profit_lock_pressure"), 0.0) for item in children),
                    default=0.0,
                ),
                "observed_close_fraction_by_side": {
                    side: _safe_float(item.get("close_fraction"), 0.0)
                    for side, item in by_side.items()
                },
            }
        )
    else:
        summary = {
            "eligible": False,
            "reason": "position_economics_missing",
            "close_fraction": 0.0,
            "settled_funding_fee": 0.0,
            "expected_future_funding_cashflow": 0.0,
            "current_lifecycle_net_pnl": 0.0,
            "projected_hold_net_pnl": 0.0,
            "next_funding_time": None,
            "funding_fee_included": False,
            "funding_evidence_eligible": False,
            "funding_evidence_status": "settled_funding_unavailable",
            "funding_cost_projection_eligible": False,
            "funding_cost_projection_reason": "position_economics_missing",
            "profit_lock_pressure": 0.0,
        }

    summary.update(
        {
            "observation_only": True,
            "observed_action": decision.action.value,
            "by_side": by_side,
        }
    )
    raw = dict(_safe_dict(decision.raw_response))
    raw["dynamic_exit_policy"] = summary
    decision.raw_response = raw
    return summary
