"""Authoritative dynamic risk budget and entry sizing.

Risk budget is generated before position size.  Each sizing pass solves one
current authoritative notional from that independent budget and a stressed
loss fraction.  Only an actual order shape or confirmed fill may reconcile
that contract to the executable notional; execution reconciliation never
feeds a stale queued size back into a fresh sizing pass.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from math import ceil, floor, isclose, isfinite, sqrt
from typing import Any

from ai_brain.base_model import Action, DecisionOutput
from core.entry_protection import entry_protection_prices
from core.symbols import normalize_trading_symbol, okx_inst_id_from_symbol
from core.training_contracts import AUTHORITATIVE_TRADE_OUTCOME_SOURCES
from services.dynamic_leverage_allocator import DynamicLeverageAllocator, DynamicLeverageInput
from services.entry_capacity import EntryCapacityPolicy
from services.execution_cost_model import execution_cost_estimate
from services.normal_paper_trade import (
    NORMAL_PAPER_TRADE_DIRECTION_CONCENTRATION_ALERT_THRESHOLD,
    NORMAL_PAPER_TRADE_MAX_SINGLE_TRADE_RISK_FRACTION,
    NORMAL_PAPER_TRADE_MIN_FILL_DRIFT_RESERVE_FRACTION,
    NORMAL_PAPER_TRADE_SIZING_VERSION,
    PAPER_TRAINING_BOUNDED_MIN_EXPECTED_PROFIT_USDT,
    PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION,
    PAPER_TRAINING_TAKE_PROFIT_STOP_MULTIPLE,
    is_normal_paper_trade_decision,
    normal_paper_trade_contract_reasons,
    paper_shadow_entry_blocker,
    paper_training_order_economics,
    reconcile_normal_paper_trade_contract,
)
from services.okx_native_facts import (
    OKX_STOP_LOSS_SLIPPAGE_SOURCE,
    okx_minimum_order_notional_usdt,
)
from services.okx_perpetual_sdk import okx_credential_scope
from services.production_trade_gate import validate_production_trade_gate
from services.return_objective import (
    execution_cost_with_slippage_floor,
    reprice_execution_opportunity,
)

RISK_SIZING_VERSION = "2026-11-19.independent-profit-risk-budget.v4"
LIVE_RULES_CANARY_SIZING_VERSION = "2026-11-19.live-rules-canary-sizing.v3"
LEVERAGE_TIER_SELECTION_VERSION = "2026-07-15.okx-target-notional-tier.v1"

EntryProfitRiskSizingEvaluator = Callable[
    [DecisionOutput, str, list[dict[str, Any]]],
    Awaitable[None],
]
EntryBalanceProvider = Callable[[str, DecisionOutput | None], Awaitable[float | None]]
EntryExchangeRiskFactsProvider = Callable[
    [str, DecisionOutput, list[dict[str, Any]]],
    Awaitable[dict[str, Any]],
]


def _safe_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if isfinite(number) else default


def _clamp(value: float) -> float:
    return min(max(value, 0.0), 1.0)


def _normalized_ratio(value: Any) -> float:
    number = max(_safe_float(value, 0.0), 0.0)
    return number / 100.0 if number > 1.0 else number


def _fingerprint(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=True, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def solve_size_aware_positive_expected_net(
    *,
    feature_snapshot: dict[str, Any],
    side: str,
    maximum_notional_usdt: float,
    minimum_notional_usdt: float,
    contract_step_notional_usdt: float,
    expected_net_return_pct: float,
    return_lcb_pct: float,
    execution_cost: dict[str, Any],
    execution_slippage_floor_pct: float = 0.0,
    require_positive_lcb: bool = True,
    stressed_loss_fraction: float = 0.0,
    minimum_expected_profit_usdt: float = 0.0,
    minimum_expected_profit_to_stress: float = 0.0,
    adverse_move_pct: float = 0.0,
) -> dict[str, Any]:
    """Maximize expected net profit within the risk budget and native book.

    VWAP cost makes profit piecewise linear in size. Check the book boundaries
    and the last executable step before depth or the return gate cuts off the
    search, then choose the highest expected profit among those sizes.
    """

    maximum = max(_safe_float(maximum_notional_usdt, 0.0), 0.0)
    minimum = max(_safe_float(minimum_notional_usdt, 0.0), 0.0)
    original_cost_pct = max(_safe_float(execution_cost.get("total_pct"), 0.0), 0.0)
    original_expected = _safe_float(expected_net_return_pct, float("nan"))
    original_lcb = _safe_float(return_lcb_pct, float("nan"))
    economics_stress_fraction = max(_safe_float(stressed_loss_fraction, 0.0), 0.0)
    economics_minimum_profit = max(
        _safe_float(minimum_expected_profit_usdt, 0.0),
        0.0,
    )
    economics_profit_to_stress = max(
        _safe_float(minimum_expected_profit_to_stress, 0.0),
        0.0,
    )
    economics_enabled = bool(economics_minimum_profit > 0.0 or economics_profit_to_stress > 0.0)
    result = {
        "production_eligible": False,
        "reason": "size_aware_inputs_incomplete",
        "selected_notional_usdt": maximum,
        "expected_net_return_pct": original_expected,
        "return_lcb_pct": original_lcb,
        "execution_cost": dict(execution_cost),
        "original_notional_usdt": maximum,
        "original_execution_cost_pct": original_cost_pct,
        "original_expected_net_return_pct": original_expected,
        "original_return_lcb_pct": original_lcb,
        "iterations": 0,
        "reduced": False,
        "objective": "maximize_expected_net_profit_usdt",
        "minimum_expected_profit_usdt": economics_minimum_profit,
        "minimum_expected_profit_to_stress": economics_profit_to_stress,
        "stressed_loss_fraction": economics_stress_fraction,
        "training_economics_applied": economics_enabled,
    }
    normalized_side = str(side or "").lower()
    if (
        maximum <= 0.0
        or minimum <= 0.0
        or maximum + 1e-9 < minimum
        or normalized_side not in {"long", "short"}
        or not isfinite(original_expected)
        or not isfinite(original_lcb)
        or original_cost_pct <= 0.0
    ):
        return result

    step = max(_safe_float(contract_step_notional_usdt, 0.0), 0.0)
    executable_minimum = max(minimum, step)
    if step > 0.0:
        executable_minimum = ceil(executable_minimum / step - 1e-10) * step
        maximum = floor(maximum / step + 1e-10) * step
    if maximum + 1e-9 < executable_minimum:
        result["reason"] = "exchange_step_exceeds_risk_budget"
        return result

    def _quantize(notional: float) -> float:
        candidate = min(max(_safe_float(notional, 0.0), executable_minimum), maximum)
        if step <= 0.0:
            return candidate
        units = max(floor(candidate / step + 1e-10), 1)
        quantized = units * step
        if quantized < executable_minimum:
            quantized = executable_minimum
        return min(quantized, maximum)

    def economics(candidate_notional: float, expected: float) -> tuple[float, float, bool]:
        expected_profit = candidate_notional * expected / 100.0
        minimum_profit = max(
            economics_minimum_profit,
            candidate_notional * economics_stress_fraction * economics_profit_to_stress,
        )
        economics_passed = not economics_enabled or (
            isfinite(expected_profit)
            and isfinite(minimum_profit)
            and (economics_profit_to_stress <= 0.0 or economics_stress_fraction > 0.0)
            and expected_profit + 1e-8 >= minimum_profit
        )
        return expected_profit, minimum_profit, economics_passed

    def evaluate(notional: float) -> dict[str, Any] | None:
        candidate_notional = _quantize(notional)
        snapshot = dict(feature_snapshot)
        snapshot["planned_order_notional_usdt"] = candidate_notional
        snapshot["planned_order_side"] = normalized_side
        candidate_cost = execution_cost_estimate(snapshot).to_dict()
        if (
            candidate_cost.get("production_eligible") is not True
            or candidate_cost.get("order_size_complete") is not True
        ):
            return None
        candidate_cost_pct = max(
            _safe_float(candidate_cost.get("total_pct"), 0.0),
            0.0,
        )
        cost_delta = execution_cost_with_slippage_floor(
            candidate_cost_pct,
            candidate_cost.get("slippage_pct"),
            execution_slippage_floor_pct,
        ) - execution_cost_with_slippage_floor(
            original_cost_pct,
            execution_cost.get("slippage_pct"),
            execution_slippage_floor_pct,
        )
        expected_profit, minimum_profit, economics_passed = economics(
            candidate_notional, original_expected - cost_delta
        )
        return {
            "notional": candidate_notional,
            "cost": candidate_cost,
            "expected": original_expected - cost_delta,
            "lcb": original_lcb - cost_delta,
            "expected_profit": expected_profit,
            "minimum_expected_profit": minimum_profit,
            "economics_passed": economics_passed,
        }

    upper = evaluate(maximum)
    if upper is None and not (
        feature_snapshot.get("orderbook_bids") or feature_snapshot.get("orderbook_asks")
    ):
        # Some paper snapshots only contain the pre-sizing spread/fee facts,
        # without enough native order-book levels for a second size-specific
        # VWAP pass.  Preserve that existing audited cost contract when its
        # return satisfies the same entry scope as the native-book path.
        if (
            execution_cost.get("production_eligible") is True
            and original_expected > 0.0
            and isfinite(original_lcb)
            and (not require_positive_lcb or original_lcb > 0.0)
        ):
            profit, minimum_profit, passed = economics(maximum, original_expected)
            result.update(
                production_eligible=passed,
                reason=(
                    "positive_pre_sizing_cost_at_full_risk_size"
                    if passed
                    else "no_training_size_meets_minimum_expected_profit"
                ),
                selected_notional_usdt=maximum,
                expected_net_profit_usdt=profit,
                minimum_expected_profit_usdt=minimum_profit,
                training_economics_passed=passed,
                reduced=maximum + 1e-9 < result["original_notional_usdt"],
            )
            return result
        result["reason"] = "full_risk_size_cost_incomplete"
        return result

    candidates = {executable_minimum, maximum}
    bid = _safe_float(feature_snapshot.get("bid"), 0.0)
    ask = _safe_float(feature_snapshot.get("ask"), 0.0)
    reference = (bid + ask) / 2.0 if bid > 0.0 and ask >= bid else 0.0
    contract_base = _safe_float(feature_snapshot.get("contract_value_base"), 0.0)
    for book_side in ("orderbook_asks", "orderbook_bids"):
        cumulative_base = 0.0
        for level in _safe_list(feature_snapshot.get(book_side)):
            if not isinstance(level, (list, tuple)) or len(level) < 2:
                continue
            price = _safe_float(level[0], 0.0)
            contracts = _safe_float(level[1], 0.0)
            if price <= 0.0 or contracts <= 0.0:
                continue
            cumulative_base += contracts * contract_base
            boundary = cumulative_base * reference
            if boundary < executable_minimum or boundary > maximum:
                continue
            lower = _quantize(boundary)
            candidates.add(lower)
            if step > 0.0 and lower + step <= maximum:
                candidates.add(lower + step)

    evaluated = [upper] if upper is not None else []
    for notional in sorted(candidates):
        if upper is not None and abs(notional - upper["notional"]) <= 1e-9:
            continue
        candidate = evaluate(notional)
        if candidate is not None:
            evaluated.append(candidate)

    def passes_return_gate(candidate: dict[str, Any] | None) -> bool:
        return bool(
            candidate is not None
            and candidate["expected"] > 0.0
            and isfinite(candidate["lcb"])
            and (not require_positive_lcb or candidate["lcb"] > 0.0)
        )

    def passes_selection_gate(candidate: dict[str, Any] | None) -> bool:
        return bool(passes_return_gate(candidate) and candidate.get("economics_passed") is True)

    if step > 0.0 and not passes_return_gate(upper):
        best_passing = max(
            (candidate for candidate in evaluated if passes_return_gate(candidate)),
            key=lambda candidate: candidate["notional"],
            default=None,
        )
        if best_passing is not None:
            lower_step = round(best_passing["notional"] / step)
            upper_step = round(maximum / step)
            # On an ordered book, round-trip cost and depth usage cannot
            # improve as size increases. Only retain prices actually tested.
            while upper_step - lower_step > 1:
                middle_step = (lower_step + upper_step) // 2
                candidate = evaluate(middle_step * step)
                if candidate is not None:
                    evaluated.append(candidate)
                if passes_return_gate(candidate):
                    lower_step = middle_step
                else:
                    upper_step = middle_step

    # A training slippage floor adds a profit breakpoint inside a book level.
    # Bracket it with already priced sizes, then test both adjacent contract
    # steps. Never interpolate an executable price or exceed the risk ceiling.
    slippage_floor = _safe_float(execution_slippage_floor_pct, 0.0)
    if economics_enabled and step > 0.0 and slippage_floor > 0.0:
        lower_step = 0
        upper_step = round(maximum / step)
        for candidate in evaluated:
            units = round(candidate["notional"] / step)
            if candidate["cost"]["slippage_pct"] <= slippage_floor:
                lower_step = max(lower_step, units)
            else:
                upper_step = min(upper_step, units)
        while lower_step and upper_step - lower_step > 1:
            middle_step = (lower_step + upper_step) // 2
            candidate = evaluate(middle_step * step)
            if candidate is not None:
                evaluated.append(candidate)
            if candidate is not None and candidate["cost"]["slippage_pct"] <= slippage_floor:
                lower_step = middle_step
            else:
                upper_step = middle_step

    if not evaluated:
        result["reason"] = "round_trip_size_cost_incomplete"
        return result
    return_profitable = [candidate for candidate in evaluated if passes_return_gate(candidate)]
    profitable = [candidate for candidate in evaluated if passes_selection_gate(candidate)]
    # Rank only already eligible sizes. Keep the audited distribution intact:
    # the independent price guard debits the actual adverse move at submission.
    drift = max(_safe_float(adverse_move_pct, 0.0), 0.0)
    selection_pool = profitable or return_profitable or evaluated
    selected = (
        max(
            selection_pool,
            key=lambda candidate: (
                candidate["notional"] * (candidate["expected"] - drift) / 100.0,
                candidate["expected"],
                -candidate["notional"],
            ),
        )
        if profitable
        else min(evaluated, key=lambda candidate: candidate["notional"])
    )
    if drift > 0.0:
        result["selection_adverse_move_pct"] = drift
        result["selection_net_after_move_usdt"] = (
            selected["notional"] * (selected["expected"] - drift) / 100.0
        )
    iterations = len(evaluated)
    reduced = selected["notional"] + 1e-9 < result["original_notional_usdt"]

    result.update(
        {
            "selected_notional_usdt": selected["notional"],
            "expected_net_return_pct": selected["expected"],
            "return_lcb_pct": selected["lcb"],
            "execution_cost": selected["cost"],
            "iterations": iterations,
            "reduced": reduced,
            "expected_net_profit_usdt": selected["expected_profit"],
            "minimum_expected_profit_usdt": selected["minimum_expected_profit"],
            "training_economics_passed": selected["economics_passed"],
        }
    )
    if selected["expected"] <= 0.0:
        result["reason"] = "no_positive_expected_net_at_exchange_minimum"
        return result
    if not return_profitable and require_positive_lcb:
        result["reason"] = "no_positive_return_lcb_at_executable_size"
        return result
    if economics_enabled and not profitable:
        result["reason"] = "no_training_size_meets_minimum_expected_profit"
        return result
    result.update(
        {
            "production_eligible": True,
            "reason": (
                "positive_fee_after_reduced_risk_size"
                if reduced
                else (
                    "positive_expected_net_with_downside_stress"
                    if not require_positive_lcb
                    else "positive_fee_after_full_risk_size"
                )
            ),
        }
    )
    return result


def _tier_value(tier: dict[str, Any], *keys: str) -> float:
    info = _safe_dict(tier.get("info"))
    for key in keys:
        value = _safe_float(tier.get(key), float("nan"))
        if isfinite(value) and value > 0:
            return value
        value = _safe_float(info.get(key), float("nan"))
        if isfinite(value) and value > 0:
            return value
    return 0.0


def select_okx_leverage_tier(
    leverage_tiers: Any,
    *,
    target_notional_usdt: float,
    mark_price: float,
    contract_spec: dict[str, Any] | None,
    current_position_notional_usdt: float = 0.0,
    current_position_contracts: float = 0.0,
) -> dict[str, Any]:
    """Select the authoritative OKX leverage tier for the projected position."""

    rows = [dict(row) for row in _safe_list(leverage_tiers) if isinstance(row, dict)]
    valid_rows = [row for row in rows if _tier_value(row, "maxLeverage", "max_leverage") >= 1]
    target_notional = max(_safe_float(target_notional_usdt, 0.0), 0.0)
    current_notional = max(_safe_float(current_position_notional_usdt, 0.0), 0.0)
    current_contracts = max(_safe_float(current_position_contracts, 0.0), 0.0)
    price = max(_safe_float(mark_price, 0.0), 0.0)
    spec = _safe_dict(contract_spec)
    ct_val = max(_safe_float(spec.get("ctVal"), 0.0), 0.0)
    ct_mult = max(_safe_float(spec.get("ctMult"), 0.0), 0.0)
    contract_unit_notional = ct_val * ct_mult * price
    target_contracts = (
        target_notional / contract_unit_notional if contract_unit_notional > 0 else 0.0
    )
    projected_notional = current_notional + target_notional
    projected_contracts = current_contracts + target_contracts
    reasons: list[str] = []
    selected: dict[str, Any] = {}
    selection_source = ""

    if target_notional <= 0:
        reasons.append("target_notional_missing_for_leverage_tier")
    if not valid_rows:
        reasons.append("okx_leverage_tiers_missing")

    notional_bounded = [
        row for row in valid_rows if _tier_value(row, "maxNotional", "max_notional") > 0
    ]
    size_bounded = [row for row in valid_rows if _tier_value(row, "maxSz", "max_size") > 0]
    maximum_additional_notional: float | None = None
    if notional_bounded:
        maximum_additional_notional = max(
            max(_tier_value(row, "maxNotional", "max_notional") for row in notional_bounded)
            - current_notional,
            0.0,
        )
    elif size_bounded and contract_unit_notional > 0:
        maximum_additional_notional = (
            max(
                max(_tier_value(row, "maxSz", "max_size") for row in size_bounded)
                - current_contracts,
                0.0,
            )
            * contract_unit_notional
        )
    if not reasons and notional_bounded:
        selected = min(
            (
                row
                for row in notional_bounded
                if projected_notional <= _tier_value(row, "maxNotional", "max_notional")
            ),
            key=lambda row: _tier_value(row, "maxNotional", "max_notional"),
            default={},
        )
        selection_source = "okx_normalized_notional_bounds"
    elif not reasons and size_bounded:
        if contract_unit_notional <= 0:
            reasons.append("okx_contract_unit_notional_missing_for_leverage_tier")
        else:
            selected = min(
                (
                    row
                    for row in size_bounded
                    if projected_contracts <= _tier_value(row, "maxSz", "max_size")
                ),
                key=lambda row: _tier_value(row, "maxSz", "max_size"),
                default={},
            )
            selection_source = "okx_contract_size_bounds"
    elif not reasons:
        if len(valid_rows) == 1:
            selected = valid_rows[0]
            selection_source = "okx_single_reported_tier_maximum"
        else:
            reasons.append("okx_leverage_tier_bounds_missing")

    if not reasons and not selected:
        reasons.append("projected_position_exceeds_reported_leverage_tiers")
    max_leverage = _tier_value(selected, "maxLeverage", "max_leverage")
    if not reasons and max_leverage < 1:
        reasons.append("selected_okx_leverage_tier_missing_maximum")

    eligible = not reasons
    generated_at = datetime.now(UTC).isoformat()
    audit_inputs = {
        "target_notional_usdt": target_notional,
        "current_position_notional_usdt": current_notional,
        "current_position_contracts": current_contracts,
        "mark_price": price,
        "ct_val": ct_val,
        "ct_mult": ct_mult,
        "tier_count": len(rows),
        "tiers_fingerprint": _fingerprint(rows),
    }
    return {
        "production_eligible": eligible,
        "reason": "okx_target_notional_tier_selected" if eligible else ",".join(reasons),
        "selection_source": selection_source,
        "max_leverage": max_leverage if eligible else 0.0,
        "selected_tier": selected if eligible else {},
        "target_notional_usdt": target_notional,
        "current_position_notional_usdt": current_notional,
        "projected_position_notional_usdt": projected_notional,
        "maximum_additional_notional_usdt": maximum_additional_notional,
        "mark_price": price,
        "contract_spec": spec,
        "contract_unit_notional_usdt": contract_unit_notional,
        "target_contracts": target_contracts,
        "current_position_contracts": current_contracts,
        "projected_position_contracts": projected_contracts,
        "tier_count": len(rows),
        "tiers_fingerprint": audit_inputs["tiers_fingerprint"],
        "policy_provenance": {
            "source": "okx_position_tiers_and_native_contract_spec",
            "observation_window": "current_pre_entry_projected_position",
            "sample_count": len(valid_rows),
            "generated_at": generated_at,
            "strategy_version": LEVERAGE_TIER_SELECTION_VERSION,
            "fallback_reason": "" if eligible else ",".join(reasons),
            "input_fingerprint": _fingerprint(audit_inputs),
        },
    }


def _production_source_count(opportunity: dict[str, Any]) -> int:
    breakdown = _safe_dict(opportunity.get("expected_net_breakdown"))
    return sum(
        1
        for component in _safe_list(breakdown.get("components"))
        if (
            _safe_dict(component).get("included_in_return_distribution") is True
            or (
                "included_in_return_distribution" not in _safe_dict(component)
                and _safe_dict(component).get("production_eligible") is True
            )
        )
    )


def _side(decision: DecisionOutput) -> str:
    return "long" if decision.action == Action.LONG else "short"


def _atr_ratio(decision: DecisionOutput) -> float:
    snapshot = _safe_dict(decision.feature_snapshot)
    explicit = _normalized_ratio(snapshot.get("atr_pct"))
    if explicit > 0:
        return explicit
    atr = max(_safe_float(snapshot.get("atr_14"), 0.0), 0.0)
    price = max(_safe_float(snapshot.get("current_price", snapshot.get("close")), 0.0), 0.0)
    return atr / price if atr > 0 and price > 0 else 0.0


def _path_adverse_fraction(decision: DecisionOutput) -> float:
    values = [
        _safe_float(value, float("nan"))
        for value in _safe_list(_safe_dict(decision.feature_snapshot).get("close_sequence"))
    ]
    prices = [value for value in values if isfinite(value) and value > 0]
    if len(prices) < 2:
        return 0.0
    adverse = 0.0
    anchor = prices[0]
    if _side(decision) == "long":
        for price in prices[1:]:
            anchor = max(anchor, price)
            adverse = max(adverse, (anchor - price) / anchor)
    else:
        for price in prices[1:]:
            anchor = min(anchor, price)
            adverse = max(adverse, (price - anchor) / anchor)
    return adverse


def _actual_trade_calibration(opportunity: dict[str, Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for component in _safe_list(
        _safe_dict(opportunity.get("expected_net_breakdown")).get("components")
    ):
        item = _safe_dict(component)
        if item.get("included_in_return_distribution") is not True:
            continue
        calibration = _safe_dict(item.get("actual_trade_calibration"))
        if calibration.get("source_authority") in AUTHORITATIVE_TRADE_OUTCOME_SOURCES:
            rows.append(calibration)
    if not rows:
        return {}
    symbol_rows = [row for row in rows if row.get("profile_source") == "symbol_side"]
    return (symbol_rows or rows)[0]


def _same_mode_stop_slippage_distribution(
    opportunity: dict[str, Any],
    execution_mode: str,
    *,
    symbol: str,
    side: str,
) -> dict[str, Any]:
    target_symbol = normalize_trading_symbol(symbol)
    target_side = str(side or "").strip().lower()
    target_mode = str(execution_mode or "").strip().lower()
    credential_scope = okx_credential_scope(target_mode)
    calibration = _safe_dict(opportunity.get("stop_loss_slippage_calibration"))
    distribution = _safe_dict(calibration.get("stop_loss_slippage_pct"))
    if (
        calibration.get("source_authority") not in AUTHORITATIVE_TRADE_OUTCOME_SOURCES
        or calibration.get("profile_source") != "symbol_side"
        or normalize_trading_symbol(str(calibration.get("symbol") or "")) != target_symbol
        or str(calibration.get("side") or "").strip().lower() != target_side
        or str(calibration.get("execution_mode") or "").strip().lower() != target_mode
        or calibration.get("stop_loss_slippage_source") != OKX_STOP_LOSS_SLIPPAGE_SOURCE
        or not credential_scope
        or calibration.get("stop_loss_slippage_credential_scope") != credential_scope
        or _safe_float(distribution.get("count"), 0.0) <= 0.0
        or _safe_float(distribution.get("expected"), -1.0) < 0.0
    ):
        return {}
    return distribution


def _distribution_tail(value: Any) -> float:
    distribution = _safe_dict(value)
    return max(
        _safe_float(distribution.get("expected"), 0.0),
        _safe_float(distribution.get("upper_hinge"), 0.0),
        _safe_float(distribution.get("maximum"), 0.0),
        0.0,
    )


def stop_gap_stressed_loss_fraction(
    *,
    stop_distance_fraction: float,
    stop_slippage_fraction: float,
    stop_trigger_to_entry_price_ratio: float,
) -> float:
    # OKX stop slippage is measured against the trigger, not the entry price.
    return stop_distance_fraction + stop_slippage_fraction * stop_trigger_to_entry_price_ratio


def _rolling_realized_lcb_pct(calibration: dict[str, Any]) -> float | None:
    distribution = _safe_dict(calibration.get("net_return_after_all_cost_pct"))
    count = int(_safe_float(distribution.get("count"), 0.0))
    lower = _safe_float(distribution.get("lower_hinge"), float("nan"))
    return lower if count > 0 and isfinite(lower) else None


def _position_notional(
    position: dict[str, Any],
    contract_specs: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    info = _safe_dict(position.get("info"))
    direct = abs(
        _safe_float(
            position.get("notional")
            or position.get("notional_usd")
            or position.get("notionalUsd")
            or info.get("notionalUsd")
            or info.get("notional")
            or info.get("posValue"),
            0.0,
        )
    )
    inst_id = str(info.get("instId") or position.get("okx_inst_id") or "").upper()
    spec = _safe_dict(contract_specs.get(inst_id))
    contracts = abs(
        _safe_float(
            position.get("contracts") or position.get("sz") or info.get("pos") or info.get("qty"),
            0.0,
        )
    )
    ct_val = max(
        _safe_float(spec.get("ctVal"), 0.0),
        _safe_float(position.get("contract_size") or position.get("contractSize"), 0.0),
        _safe_float(info.get("ctVal"), 0.0),
    )
    ct_mult = max(_safe_float(spec.get("ctMult") or info.get("ctMult"), 0.0), 0.0)
    mark = max(
        _safe_float(position.get("current_price") or position.get("markPrice"), 0.0),
        _safe_float(info.get("markPx"), 0.0),
    )
    calculated = contracts * ct_val * ct_mult * mark
    notional = direct if direct > 0 else calculated
    return notional, {
        "inst_id": inst_id,
        "contracts": contracts,
        "ct_val": ct_val,
        "ct_mult": ct_mult,
        "mark_price": mark,
        "notional_source": "okx_notional_usd" if direct > 0 else "okx_contract_spec_and_mark",
    }


def _candidate_existing_exposure(
    decision: DecisionOutput,
    positions: list[dict[str, Any]],
    contract_specs: dict[str, Any],
) -> dict[str, float]:
    candidate_symbol = normalize_trading_symbol(decision.symbol)
    candidate_side = _side(decision)
    notional = 0.0
    contracts = 0.0
    leverages: list[float] = []
    for position in positions:
        item = _safe_dict(position)
        if item.get("is_open", True) is False:
            continue
        info = _safe_dict(item.get("info"))
        position_symbol = normalize_trading_symbol(
            item.get("symbol") or info.get("instId") or item.get("okx_inst_id")
        )
        position_side = str(item.get("side") or info.get("posSide") or "").lower()
        if position_symbol != candidate_symbol or position_side != candidate_side:
            continue
        position_notional, valuation = _position_notional(item, contract_specs)
        notional += position_notional
        contracts += max(_safe_float(valuation.get("contracts"), 0.0), 0.0)
        leverage = max(
            _safe_float(
                item.get("leverage") or info.get("lever") or info.get("leverage"),
                0.0,
            ),
            0.0,
        )
        if leverage > 0.0:
            leverages.append(leverage)
    return {
        "notional_usdt": notional,
        "contracts": contracts,
        "leverage": min(leverages) if leverages else 0.0,
    }


def _portfolio_risk_snapshot(
    positions: list[dict[str, Any]],
    *,
    candidate_side: str,
    contract_specs: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    current_stressed_loss = 0.0
    current_margin = 0.0
    gross_notional = 0.0
    same_side_notional = 0.0
    rows: list[dict[str, Any]] = []
    blockers: list[str] = []
    for position in positions:
        item = _safe_dict(position)
        if item.get("is_open", True) is False:
            continue
        notional, valuation = _position_notional(item, contract_specs)
        side = str(item.get("side") or "").lower()
        mark = valuation["mark_price"]
        stop = max(_safe_float(item.get("stop_loss") or item.get("stop_loss_price"), 0.0), 0.0)
        leverage = max(
            _safe_float(item.get("leverage") or _safe_dict(item.get("info")).get("lever"), 1.0), 1.0
        )
        direct_margin = _safe_float(
            item.get("margin")
            or item.get("initial_margin")
            or item.get("initialMargin")
            or _safe_dict(item.get("info")).get("imr"),
            0.0,
        )
        margin = (
            direct_margin if direct_margin > 0 else notional / leverage if notional > 0 else 0.0
        )
        adverse_stop = (
            max(stop - mark, 0.0) / mark
            if side == "short" and mark > 0
            else max(mark - stop, 0.0) / mark
            if side == "long" and mark > 0
            else 0.0
        )
        if notional <= 0 or mark <= 0:
            blockers.append("open_position_native_valuation_incomplete")
        if adverse_stop <= 0:
            blockers.append("open_position_stress_stop_incomplete")
        stressed_loss = notional * adverse_stop
        gross_notional += notional
        current_margin += margin
        current_stressed_loss += stressed_loss
        if side == candidate_side:
            same_side_notional += notional
        rows.append(
            {
                **valuation,
                "symbol": normalize_trading_symbol(item.get("symbol")),
                "side": side,
                "margin_mode": item.get("marginMode")
                or _safe_dict(item.get("info")).get("mgnMode"),
                "leverage": leverage,
                "stop_price": stop,
                "stress_loss_fraction": adverse_stop,
                "stressed_loss_usdt": stressed_loss,
                "margin_usdt": margin,
            }
        )
    concentration = same_side_notional / gross_notional if gross_notional > 0 else 0.0
    return {
        "current_stressed_loss_usdt": current_stressed_loss,
        "current_margin_usdt": current_margin,
        "gross_notional_usdt": gross_notional,
        "same_side_notional_usdt": same_side_notional,
        "direction_concentration": concentration,
        "positions": rows,
    }, list(dict.fromkeys(blockers))


def build_portfolio_risk_snapshot(
    positions: list[dict[str, Any]],
    *,
    candidate_side: str,
    contract_specs: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Expose the shared native portfolio valuation contract to bounded entry policies."""

    return _portfolio_risk_snapshot(
        positions,
        candidate_side=candidate_side,
        contract_specs=contract_specs,
    )


def _correlation_pressure(
    decision: DecisionOutput,
    positions: list[dict[str, Any]],
) -> tuple[float, str]:
    if not positions:
        return 0.0, "empty_portfolio"
    strategy = _safe_dict(_safe_dict(decision.raw_response).get("strategy_mode"))
    context = _safe_dict(strategy.get("portfolio_correlation"))
    key = f"{normalize_trading_symbol(decision.symbol)}|{_side(decision)}"
    row = _safe_dict(context.get(key))
    value = _safe_float(row.get("weighted_adverse_correlation"), float("nan"))
    if isfinite(value):
        return _clamp(value), "current_feature_return_correlation"
    return 0.0, "missing"


def _reconciliation_history(sizing: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        dict(item)
        for item in _safe_list(sizing.get("execution_reconciliations"))
        if isinstance(item, dict)
    ]


def confirmed_fill_has_valid_submission(
    sizing: dict[str, Any], facts: dict[str, Any], notional: float
) -> bool:
    """Keep the submission minimum gate separate from a proven fill settlement."""

    pre_submit = next(
        (
            row
            for row in reversed(_reconciliation_history(sizing))
            if row.get("source") == "okx_pre_submit_order_shape"
        ),
        {},
    )
    pre_facts = _safe_dict(pre_submit.get("facts"))
    submitted = _safe_float(pre_facts.get("order_contracts"), 0.0)
    filled = _safe_float(facts.get("filled_contracts"), 0.0)
    contract_size = _safe_float(facts.get("contract_size"), 0.0)
    price = _safe_float(facts.get("execution_price"), 0.0)
    minimum = _safe_float(pre_submit.get("minimum_order_notional_usdt"), 0.0)
    return bool(
        pre_submit.get("eligible") is True
        and not pre_submit.get("reasons")
        and pre_submit.get("facts_fingerprint") == _fingerprint(pre_facts)
        and minimum > 0
        and _safe_float(pre_submit.get("final_notional_usdt"), 0.0) + 1e-8 >= minimum
        and str(facts.get("order_id") or "").strip()
        and str(facts.get("okx_symbol") or "").strip()
        and facts.get("okx_symbol") == pre_facts.get("okx_symbol")
        and submitted > 0
        and 0 < filled <= submitted + 1e-8
        and price > 0
        and contract_size > 0
        and isclose(contract_size, _safe_float(pre_facts.get("contract_size"), 0.0), rel_tol=1e-9)
        and notional > 0
        and isclose(notional, filled * contract_size * price, rel_tol=1e-7, abs_tol=1e-8)
    )


def _training_quote_fingerprint(opportunity: dict[str, Any]) -> str:
    # The gross forecast, funding and measured slippage floor must survive
    # size changes. Bind these and the last executable quote as one snapshot.
    return _fingerprint(
        {
            "distribution": opportunity.get("return_distribution_contract"),
            "cost": opportunity.get("execution_cost"),
        }
    )


def _execution_slippage_floor_pct(distribution: dict[str, Any]) -> float:
    distribution_transformations = _safe_dict(distribution.get("transformations"))
    slippage_cost_basis = str(
        distribution_transformations.get("authoritative_slippage_cost_basis") or ""
    )
    return (
        max(
            _safe_float(
                distribution_transformations.get("authoritative_slippage_expected_pct"),
                0.0,
            ),
            0.0,
        )
        if slippage_cost_basis == "expected"
        else 0.0
    )


def training_return_budget_resize(
    decision: DecisionOutput,
    *,
    maximum_contracts: float,
    minimum_contracts: float,
    contract_step: float,
    notional_per_contract: float,
    limit_price: float,
) -> dict[str, float] | None:
    """Estimate a smaller lot for price-budget diagnostics; never grant permission."""
    raw = _safe_dict(decision.raw_response)
    sizing = _safe_dict(raw.get("profit_risk_sizing"))
    check = _safe_dict(raw.get("entry_execution_price_check"))
    snapshot = _safe_dict(decision.feature_snapshot)
    side = _side(decision)
    original = _safe_float(check.get("snapshot_price"), 0.0)
    if not (
        sizing.get("execution_scope") == "paper_only"
        and sizing.get("paper_training_entry_mode") is True
        and check.get("reason") == "paper_execution_quote_consumed_return_budget"
        and side in {"long", "short"}
        and snapshot.get("orderbook_asks")
        and snapshot.get("orderbook_bids")
        and min(original, limit_price, contract_step, notional_per_contract) > 0
        and maximum_contracts > max(minimum_contracts, contract_step)
    ):
        return None
    # Reserve drift to the first executable tick, not just the last ticker price.
    # The final price guard checks the repriced (unadjusted) edge independently.
    direction = 1 if side == "long" else -1
    drift_pct = max(0.0, direction * (limit_price - original) / original * 100.0)
    opportunity = _safe_dict(raw.get("opportunity_score"))
    distribution = _safe_dict(opportunity.get("return_distribution_contract"))
    step_value = contract_step * notional_per_contract
    solution = solve_size_aware_positive_expected_net(
        feature_snapshot=snapshot,
        side=side,
        maximum_notional_usdt=maximum_contracts * notional_per_contract,
        minimum_notional_usdt=max(
            minimum_contracts * notional_per_contract,
            _safe_float(sizing.get("minimum_order_notional_usdt"), 0.0),
        ),
        contract_step_notional_usdt=step_value,
        expected_net_return_pct=_safe_float(sizing.get("expected_net_return_pct"), float("nan"))
        - drift_pct,
        return_lcb_pct=_safe_float(sizing.get("return_lcb_pct"), float("nan")),
        execution_cost=_safe_dict(sizing.get("execution_cost")),
        execution_slippage_floor_pct=_execution_slippage_floor_pct(distribution),
        require_positive_lcb=False,
        minimum_expected_profit_usdt=PAPER_TRAINING_BOUNDED_MIN_EXPECTED_PROFIT_USDT,
    )
    if solution["production_eligible"] is not True:
        return None
    lots = round(solution["selected_notional_usdt"] / step_value)
    selected = round(lots * contract_step, 12)
    if not 0 < selected < maximum_contracts or selected < minimum_contracts:
        return None
    return {
        "original_contracts": maximum_contracts,
        "selected_contracts": selected,
        "drift_pct": drift_pct,
        "expected_profit_usdt": solution["expected_net_profit_usdt"],
    }


def reconcile_profit_risk_sizing(
    decision: DecisionOutput,
    *,
    final_notional_usdt: float,
    final_leverage: float,
    source: str,
    execution_facts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Reconcile an actual executable order shape with the sizing contract.

    This boundary is intentionally downstream-only.  It may reduce the
    current authorized notional for exchange limits, protection-derived
    ceilings, or a confirmed partial fill.  Fresh market facts must call the
    sizing policy again instead of using this function to restore a queued
    value.
    """

    raw = _safe_dict(decision.raw_response)
    sizing = dict(_safe_dict(raw.get("profit_risk_sizing")))
    # Execution facts are signed into reconciliation history. Snapshot nested
    # exchange evidence so later balance checks cannot mutate that fingerprint.
    facts = deepcopy(execution_facts or {})
    original_target = max(_safe_float(sizing.get("target_notional_usdt"), 0.0), 0.0)
    fill_notional_ceiling = max(
        _safe_float(
            sizing.get("fill_notional_ceiling_usdt") or sizing.get("final_notional_usdt"),
            0.0,
        ),
        0.0,
    )
    risk_budget = max(_safe_float(sizing.get("risk_budget_usdt"), 0.0), 0.0)
    protection_risk = _safe_dict(facts.get("protection_risk"))
    stress = max(
        _safe_float(sizing.get("stressed_loss_fraction"), 0.0),
        _safe_float(protection_risk.get("stressed_loss_fraction"), 0.0),
        0.0,
    )
    if source == "okx_pre_submit_order_shape" and protection_risk:
        stress = max(
            stress,
            _safe_float(protection_risk.get("stressed_loss_fraction"), 0.0),
        )
    minimum_order_notional = max(
        _safe_float(sizing.get("minimum_order_notional_usdt"), 0.0),
        0.0,
    )
    latest_order_rules = _safe_dict(facts.get("okx_order_rules"))
    latest_minimum_order_notional = max(
        _safe_float(latest_order_rules.get("min_notional_usdt"), 0.0),
        0.0,
    )
    if (
        source in {"okx_pre_submit_order_shape", "okx_pre_submit_protection_risk"}
        and latest_minimum_order_notional > 0.0
    ):
        minimum_order_notional = latest_minimum_order_notional
    margin_basis = max(_safe_float(sizing.get("available_margin_usdt"), 0.0), 0.0)
    expected_net = max(_safe_float(sizing.get("expected_net_return_pct"), 0.0), 0.0)
    return_lcb = _safe_float(sizing.get("return_lcb_pct"), float("nan"))
    leverage_tier = _safe_dict(sizing.get("leverage_tier_selection"))
    tier_max_leverage = max(_safe_float(leverage_tier.get("max_leverage"), 0.0), 0.0)
    notional = max(_safe_float(final_notional_usdt, 0.0), 0.0)
    leverage = max(_safe_float(final_leverage, 0.0), 0.0)
    model_requested_leverage = max(
        _safe_float(sizing.get("model_requested_leverage"), 0.0),
        0.0,
    )
    reserve = max(
        _safe_float(sizing.get("estimated_fill_drift_reserve_fraction"), 0.0),
        0.0,
    )
    # Missing legacy flags must not default to "explicit". A historical 1x
    # value is only a schema baseline, never a fresh model hard cap.
    model_leverage_is_explicit = (
        model_requested_leverage > 1.0 and sizing.get("model_leverage_is_explicit") is True
    )
    model_position_fraction = _clamp(
        _safe_float(sizing.get("model_requested_position_fraction"), 0.0)
    )
    model_notional_cap = max(
        _safe_float(sizing.get("model_requested_notional_cap_usdt"), 0.0),
        _safe_float(sizing.get("model_final_notional_cap_usdt"), 0.0),
        0.0,
    )
    if model_notional_cap <= 0.0 and model_position_fraction > 0.0:
        model_notional_cap = (
            margin_basis * model_position_fraction * max(model_requested_leverage, 1.0)
        )
    canonicalized_protection_contract = False
    canonical_target = original_target
    canonical_fill_ceiling = fill_notional_ceiling
    canonical_risk_limited_target = max(
        _safe_float(sizing.get("risk_limited_target_notional_usdt"), 0.0),
        0.0,
    )
    # Native stop formatting can widen the actual stressed loss after the
    # original sizing pass. Reconcile that fresh pressure into the same
    # contract before validating the order; otherwise execution would consume
    # a smaller temporary limit while the persisted target still advertises
    # the stale larger amount.
    if protection_risk and risk_budget > 0.0 and stress > 0.0:
        canonical_risk_limited_target = risk_budget / stress
        ceiling_candidates = [canonical_risk_limited_target]
        if fill_notional_ceiling > 0.0:
            ceiling_candidates.append(fill_notional_ceiling)
        if margin_basis > 0.0 and leverage > 0.0:
            ceiling_candidates.append(margin_basis * leverage)
        if model_notional_cap > 0.0:
            ceiling_candidates.append(model_notional_cap)
        canonical_fill_ceiling = min(ceiling_candidates)
        reserved_target = (
            canonical_fill_ceiling / (1.0 + reserve) if canonical_fill_ceiling > 0.0 else 0.0
        )
        canonical_target = (
            min(original_target, reserved_target) if original_target > 0.0 else reserved_target
        )
        canonicalized_protection_contract = True
        original_target = canonical_target
        fill_notional_ceiling = canonical_fill_ceiling
    reasons: list[str] = []
    if sizing.get("production_eligible") is not True:
        reasons.append("upstream_sizing_ineligible")
    if notional <= 0 or leverage < 1 or stress <= 0 or margin_basis <= 0:
        reasons.append("execution_reconciliation_inputs_incomplete")
    if leverage_tier.get("production_eligible") is not True or tier_max_leverage < 1:
        reasons.append("execution_leverage_tier_contract_missing")
    elif leverage > tier_max_leverage + 1e-8:
        reasons.append("execution_leverage_exceeds_selected_okx_tier")
    if (
        model_leverage_is_explicit
        and model_requested_leverage >= 1.0
        and leverage > model_requested_leverage + 1e-8
    ):
        reasons.append("execution_leverage_exceeds_model_request")
    notional_ceiling = (
        fill_notional_ceiling
        if source == "okx_confirmed_entry_fill" and fill_notional_ceiling > 0
        else original_target
    )
    if original_target <= 0 or notional > notional_ceiling + 1e-8:
        reasons.append("execution_notional_exceeds_authoritative_target")
    if model_notional_cap > 0.0 and notional > model_notional_cap + 1e-8:
        reasons.append("execution_position_exceeds_model_request")
    settled_fill = bool(
        source == "okx_confirmed_entry_fill"
        and confirmed_fill_has_valid_submission(sizing, facts, notional)
    )
    if (
        minimum_order_notional > 0.0
        and notional + 1e-8 < minimum_order_notional
        and not settled_fill
    ):
        reasons.append("execution_notional_below_exchange_minimum")
    planned_loss = notional * stress
    if risk_budget <= 0 or planned_loss > risk_budget + 1e-8:
        reasons.append("execution_stressed_loss_exceeds_risk_budget")
    # An old approval is not reusable. Only a recorded submission matching
    # the exchange fill can enter the historical reconciliation path.
    shadow_blocker = paper_shadow_entry_blocker(raw)
    if shadow_blocker and not settled_fill:
        reasons.append(shadow_blocker)
    training_economics = None
    if sizing.get("paper_training_entry_mode") is True and source != "okx_confirmed_entry_fill":
        # A reduced quote can still be evaluated for shadow attribution. Do
        # not replace the original opportunity, book or authorization with it.
        quoted = _safe_dict(sizing.get("execution_cost"))
        quoted_size = _safe_float(quoted.get("order_notional_usdt"), 0.0)
        if (
            set(reasons) <= {"upstream_sizing_ineligible", shadow_blocker}
            and sizing.get("execution_scope") == "paper_only"
            and source
            in {
                "okx_pre_submit_protection_risk",
                "okx_pre_submit_order_shape",
                "okx_51004_position_limit_retry",
            }
            and quoted.get("order_size_complete") is True
            and quoted.get("order_side") in {"long", "short"}
        ):
            opportunity = _safe_dict(raw.get("opportunity_score"))
            snapshot = dict(
                _safe_dict(decision.feature_snapshot), planned_order_side=_side(decision)
            )
            # The cost report rounds notional to 8 decimals, but each leg's
            # VWAP was computed from the exact amount retained in the snapshot.
            original_size = _safe_float(snapshot.get("planned_order_notional_usdt"), 0.0)
            snapshot["planned_order_notional_usdt"] = (
                original_size if round(original_size, 8) == quoted_size else quoted_size
            )
            reference = execution_cost_estimate(snapshot).to_dict()
            # The estimator stamps each invocation, not the market observation.
            # Compare every other field, including the native book fingerprint.
            reference["policy_provenance"]["generated_at"] = _safe_dict(
                quoted.get("policy_provenance")
            ).get("generated_at")
            snapshot["planned_order_notional_usdt"] = notional
            cost = execution_cost_estimate(snapshot).to_dict()
            if notional > quoted_size + 1e-8:
                reasons.append("normal_paper_execution_cost_notional_too_small")
            elif (
                reference != quoted
                or sizing.get("training_quote_fingerprint")
                != _training_quote_fingerprint(opportunity)
                or opportunity.get("execution_cost") != quoted
                or not isclose(
                    expected_net,
                    _safe_float(opportunity.get("expected_net_return_pct"), float("nan")),
                    abs_tol=1e-8,
                )
                or not isclose(
                    return_lcb,
                    _safe_float(opportunity.get("return_lcb_pct"), float("nan")),
                    abs_tol=1e-8,
                )
            ):
                reasons.append("paper_training_execution_quote_mismatch")
            elif not cost.get("production_eligible") or not cost.get("order_size_complete"):
                reasons.append("normal_paper_order_size_cost_incomplete")
            else:
                opportunity = reprice_execution_opportunity(opportunity, execution_cost=cost)
                expected_net = _safe_float(opportunity.get("expected_net_return_pct"), 0.0)
                return_lcb = _safe_float(opportunity.get("return_lcb_pct"), float("nan"))
        if set(reasons) <= {"upstream_sizing_ineligible", shadow_blocker}:
            training_economics = paper_training_order_economics(
                notional,
                expected_net,
                stress,
                minimum_profit_usdt=PAPER_TRAINING_BOUNDED_MIN_EXPECTED_PROFIT_USDT,
            )
            if not training_economics["passed"]:
                reasons.append("paper_training_order_value_below_minimum")
        # Keep downside and stress diagnostics independent of authorization.
        if not isfinite(return_lcb):
            reasons.append("normal_paper_size_aware_downside_return_missing")
        elif return_lcb <= 0.0 and stress + 1e-8 < -return_lcb / 100.0:
            reasons.append("paper_training_downside_stress_understated")
    eligible = not reasons
    generated_at = datetime.now(UTC).isoformat()
    history = _reconciliation_history(sizing)
    history.append(
        {
            "source": source,
            "generated_at": generated_at,
            "final_notional_usdt": round(notional, 8),
            "final_leverage": round(leverage, 8),
            "minimum_order_notional_usdt": round(minimum_order_notional, 8),
            "minimum_order_supported": bool(
                settled_fill or notional + 1e-8 >= minimum_order_notional
            ),
            "facts": facts,
            "facts_fingerprint": _fingerprint(facts),
            "eligible": eligible,
            "reasons": reasons,
        }
    )
    position_size = notional / max(margin_basis * leverage, 1e-12) if eligible else 0.0
    contract_updates = {
        "production_eligible": eligible,
        "reason": "execution_notional_reconciled" if eligible else ",".join(reasons),
        "position_size_pct": round(position_size, 8),
        "final_notional_usdt": round(notional, 8),
        "final_margin_usdt": round(notional / leverage, 8) if leverage > 0 else 0.0,
        "final_leverage": round(leverage, 8),
        "minimum_order_notional_usdt": round(minimum_order_notional, 8),
        "planned_stressed_loss_usdt": round(planned_loss, 8),
        "minimum_order_supported": bool(settled_fill or notional + 1e-8 >= minimum_order_notional),
        "stressed_loss_fraction": stress,
        "expected_profit_usdt": round(notional * expected_net / 100.0, 8),
        "execution_reconciliations": history,
    }
    if shadow_blocker and not settled_fill:
        # The attempted amount stays in the reconciliation event, never in
        # the order fields. Keep the original estimate tied to its own size.
        contract_updates.update(
            final_notional_usdt=0.0,
            final_margin_usdt=0.0,
            final_leverage=1.0,
            expected_profit_usdt=0.0,
            planned_stressed_loss_usdt=sizing.get("planned_stressed_loss_usdt", 0.0),
        )
        if training_economics is not None:
            history[-1]["shadow_economics"] = {
                **training_economics,
                "expected_net_return_pct": round(expected_net, 8),
            }
    if canonicalized_protection_contract:
        contract_updates.update(
            {
                "risk_limited_target_notional_usdt": round(
                    canonical_risk_limited_target,
                    8,
                ),
                "target_notional_usdt": round(canonical_target, 8),
                "fill_notional_ceiling_usdt": round(canonical_fill_ceiling, 8),
            }
        )
    sizing.update(contract_updates)
    provenance = dict(_safe_dict(sizing.get("policy_provenance")))
    strategy_version = str(
        sizing.get("contract_version") or provenance.get("strategy_version") or RISK_SIZING_VERSION
    )
    provenance.update(
        {
            "generated_at": generated_at,
            "strategy_version": strategy_version,
            "fallback_reason": "" if eligible else ",".join(reasons),
            "contract_fingerprint": _fingerprint(
                {
                    "risk_budget_usdt": sizing.get("risk_budget_usdt"),
                    "stressed_loss_fraction": sizing.get("stressed_loss_fraction"),
                    "final_notional_usdt": sizing.get("final_notional_usdt"),
                    "final_leverage": sizing["final_leverage"],
                    "leverage_tier_input_fingerprint": _safe_dict(
                        leverage_tier.get("policy_provenance")
                    ).get("input_fingerprint"),
                    "execution_reconciliations": history,
                }
            ),
        }
    )
    sizing["policy_provenance"] = provenance
    raw["profit_risk_sizing"] = sizing
    live_ml_contract = raw.get("live_ml_profit_contract")
    if isinstance(live_ml_contract, dict):
        live_ml_contract = dict(live_ml_contract)
        live_ml_contract["position_size_pct"] = round(position_size, 8)
        raw["live_ml_profit_contract"] = live_ml_contract
    decision.raw_response = raw
    decision.position_size_pct = position_size if eligible else 0.0
    decision.suggested_leverage = leverage if eligible else 1.0
    return {"eligible": eligible, "reasons": reasons, "sizing": sizing}


def uplift_profit_risk_sizing_to_exchange_minimum(
    decision: DecisionOutput,
    *,
    minimum_notional_usdt: float,
    available_margin_usdt: float,
    leverage: float,
    source: str,
    execution_facts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Raise a stale executable size to the current exchange minimum.

    A queued decision can cross an instrument's minimum notional by a few
    decimals while waiting for the execution slot. The current minimum may be
    used only when the already-authorized fill ceiling, model cap, margin, and
    stressed-loss budget all cover it. This is a contract refresh, not a new
    size decision and it never lowers a position or relaxes a veto.
    """

    raw = _safe_dict(decision.raw_response)
    sizing = dict(_safe_dict(raw.get("profit_risk_sizing")))
    current = max(_safe_float(sizing.get("final_notional_usdt"), 0.0), 0.0)
    minimum = max(_safe_float(minimum_notional_usdt, 0.0), 0.0)
    margin = max(_safe_float(available_margin_usdt, 0.0), 0.0)
    final_leverage = max(_safe_float(leverage, 1.0), 1.0)
    facts = deepcopy(execution_facts or {})
    blocker = paper_shadow_entry_blocker(raw)
    if blocker:
        return {"eligible": False, "changed": False, "reasons": [blocker], "sizing": sizing}
    if minimum <= 0.0 or current + 1e-8 >= minimum:
        return {"eligible": True, "changed": False, "sizing": sizing}

    reasons: list[str] = []
    if sizing.get("production_eligible") is not True:
        reasons.append("upstream_sizing_ineligible")
    fill_ceiling = max(_safe_float(sizing.get("fill_notional_ceiling_usdt"), 0.0), 0.0)
    if fill_ceiling <= 0.0 or minimum > fill_ceiling + 1e-8:
        reasons.append("exchange_minimum_exceeds_authorized_fill_ceiling")
    model_cap = max(
        _safe_float(sizing.get("model_requested_notional_cap_usdt"), 0.0),
        _safe_float(sizing.get("model_final_notional_cap_usdt"), 0.0),
        0.0,
    )
    if model_cap > 0.0 and minimum > model_cap + 1e-8:
        reasons.append("exchange_minimum_exceeds_model_notional_cap")
    if margin <= 0.0 or minimum > margin * final_leverage + 1e-8:
        reasons.append("exchange_minimum_exceeds_available_margin")
    protection_risk = _safe_dict(facts.get("protection_risk"))
    stress = max(
        _safe_float(sizing.get("stressed_loss_fraction"), 0.0),
        _safe_float(protection_risk.get("stressed_loss_fraction"), 0.0),
        0.0,
    )
    risk_budget = max(_safe_float(sizing.get("risk_budget_usdt"), 0.0), 0.0)
    if stress <= 0.0 or risk_budget <= 0.0:
        reasons.append("exchange_minimum_risk_inputs_incomplete")
    elif minimum * stress > risk_budget + 1e-8:
        reasons.append("exchange_minimum_exceeds_stressed_loss_budget")
    if reasons:
        return {"eligible": False, "changed": False, "reasons": reasons, "sizing": sizing}

    generated_at = datetime.now(UTC).isoformat()
    history = list(_safe_list(sizing.get("execution_minimum_uplifts")))
    history.append(
        {
            "source": str(source or "execution_minimum_uplift"),
            "generated_at": generated_at,
            "previous_final_notional_usdt": round(current, 8),
            "minimum_notional_usdt": round(minimum, 8),
            "final_leverage": round(final_leverage, 8),
            "facts": facts,
            "facts_fingerprint": _fingerprint(facts),
        }
    )
    sizing.update(
        {
            "target_notional_usdt": round(
                max(_safe_float(sizing.get("target_notional_usdt"), 0.0), minimum),
                8,
            ),
            "final_notional_usdt": round(minimum, 8),
            "final_margin_usdt": round(minimum / final_leverage, 8),
            "final_leverage": round(final_leverage, 8),
            "minimum_order_notional_usdt": round(minimum, 8),
            "minimum_order_supported": True,
            "planned_stressed_loss_usdt": round(minimum * stress, 8),
            "expected_profit_usdt": round(
                minimum * _safe_float(sizing.get("expected_net_return_pct"), 0.0) / 100.0,
                8,
            ),
            "position_size_pct": round(
                minimum / max(margin * final_leverage, 1e-12),
                8,
            ),
            "execution_minimum_uplifts": history,
        }
    )
    provenance = dict(_safe_dict(sizing.get("policy_provenance")))
    provenance.update(
        {
            "generated_at": generated_at,
            "fallback_reason": "",
            "contract_fingerprint": _fingerprint(sizing),
        }
    )
    sizing["policy_provenance"] = provenance
    raw["profit_risk_sizing"] = sizing
    decision.raw_response = raw
    decision.position_size_pct = sizing["position_size_pct"]
    decision.suggested_leverage = final_leverage
    return {"eligible": True, "changed": True, "sizing": sizing}


@dataclass(slots=True)
class EntryProfitRiskSizingPolicy:
    """Generate the single production risk budget and position contract."""

    evaluator: EntryProfitRiskSizingEvaluator | None = None
    allocated_order_balance: EntryBalanceProvider | None = None
    exchange_risk_facts: EntryExchangeRiskFactsProvider | None = None
    dynamic_leverage_allocator: Any | None = None

    async def apply(
        self,
        decision: DecisionOutput,
        model_mode: str,
        open_positions: list[dict[str, Any]] | None = None,
    ) -> None:
        if self.evaluator is not None:
            await self.evaluator(decision, model_mode, open_positions or [])
            return
        if not decision.is_entry:
            return
        if self.allocated_order_balance is None:
            raise RuntimeError("EntryProfitRiskSizingPolicy requires allocated_order_balance")

        if str(model_mode).lower() == "paper":
            await self._apply_normal_paper_sizing(
                decision,
                model_mode,
                open_positions or [],
            )
            return

        raw = _safe_dict(decision.raw_response)
        gate_validation = validate_production_trade_gate(raw.get("production_trade_gate"))
        if (
            str(model_mode or "").lower() != "paper"
            and gate_validation.valid
            and gate_validation.mode == "live_rules_canary"
        ):
            await self._apply_live_rules_canary_sizing(
                decision,
                model_mode,
                open_positions or [],
                gate_validation.gate,
            )
            return
        opportunity = _safe_dict(raw.get("opportunity_score"))
        distribution = _safe_dict(opportunity.get("return_distribution_contract"))
        execution_cost = _safe_dict(opportunity.get("execution_cost"))
        strategy = _safe_dict(raw.get("strategy_mode"))
        positions = open_positions or []
        facts = (
            await self.exchange_risk_facts(model_mode, decision, positions)
            if self.exchange_risk_facts is not None
            else _safe_dict(raw.get("exchange_risk_facts"))
        )
        allocated_margin = max(
            _safe_float(await self.allocated_order_balance(model_mode, decision), 0.0),
            0.0,
        )
        fact_available_margin = max(
            _safe_float(facts.get("available_margin_usdt"), 0.0),
            0.0,
        )
        available_margin = (
            min(allocated_margin, fact_available_margin)
            if allocated_margin > 0 and fact_available_margin > 0
            else fact_available_margin
        )
        account_equity = max(_safe_float(facts.get("account_equity_usdt"), 0.0), 0.0)
        model_position_fraction = _clamp(_safe_float(decision.position_size_pct, 0.0))
        model_position_cap_applied = model_position_fraction > 0.0
        model_requested_leverage = max(
            _safe_float(decision.suggested_leverage, 1.0),
            1.0,
        )
        expected_net = _safe_float(distribution.get("raw_expected_return_pct"), float("nan"))
        if not isfinite(expected_net):
            expected_net = _safe_float(opportunity.get("expected_net_return_pct"), float("nan"))
        return_lcb = _safe_float(distribution.get("objective_expected_return_pct"), float("nan"))
        if not isfinite(return_lcb):
            return_lcb = _safe_float(opportunity.get("return_lcb_pct"), float("nan"))
        uncertainty_pct = max(_safe_float(distribution.get("uncertainty_penalty_pct"), 0.0), 0.0)
        expected_loss_pct = max(_safe_float(distribution.get("tail_loss_penalty_pct"), 0.0), 0.0)
        if expected_loss_pct <= 0:
            expected_loss_pct = max(_safe_float(opportunity.get("expected_loss_pct"), 0.0), 0.0)
        loss_probability = _clamp(
            _safe_float(
                opportunity.get(
                    "loss_probability", opportunity.get("server_profit_loss_probability")
                ),
                1.0,
            )
        )
        tail_risk = _clamp(_safe_float(opportunity.get("tail_risk_score"), loss_probability))
        profit_quality = max(_safe_float(opportunity.get("profit_quality_ratio"), 0.0), 0.0)
        source_count = _production_source_count(opportunity)
        calibration = _actual_trade_calibration(opportunity)
        rolling_realized_lcb = _rolling_realized_lcb_pct(calibration)

        snapshot = _safe_dict(decision.feature_snapshot)
        declared_stop = _normalized_ratio(decision.stop_loss_pct)
        declared_take_profit = _normalized_ratio(decision.take_profit_pct)
        atr_ratio = _atr_ratio(decision)
        path_adverse = _path_adverse_fraction(decision)
        volatility = _normalized_ratio(snapshot.get("volatility_20"))
        wick = max(_safe_float(snapshot.get("abnormal_wick_max_pct"), 0.0) / 100.0, 0.0)
        stop_slippage_distribution = _same_mode_stop_slippage_distribution(
            opportunity,
            model_mode,
            symbol=decision.symbol,
            side=_side(decision),
        )
        stop_slippage_tail = _distribution_tail(stop_slippage_distribution) / 100.0
        general_slippage_tail = _distribution_tail(calibration.get("slippage_pct")) / 100.0
        market_impact = (
            max(
                _safe_float(execution_cost.get("slippage_pct"), 0.0),
                _safe_float(execution_cost.get("liquidity_penalty_pct"), 0.0),
                _safe_float(execution_cost.get("imbalance_penalty_pct"), 0.0),
                _safe_float(execution_cost.get("market_impact_pct"), 0.0),
                0.0,
            )
            / 100.0
        )
        protection_stop_fraction = max(
            declared_stop,
            atr_ratio,
            path_adverse,
            volatility,
            wick,
            expected_loss_pct / 100.0,
            general_slippage_tail,
            market_impact,
        )
        stop_trigger_to_entry_price_ratio = (
            max(1.0 - protection_stop_fraction, 0.0)
            if _side(decision) == "long"
            else 1.0 + protection_stop_fraction
        )
        stop_gap_stress_fraction = stop_gap_stressed_loss_fraction(
            stop_distance_fraction=protection_stop_fraction,
            stop_slippage_fraction=stop_slippage_tail,
            stop_trigger_to_entry_price_ratio=stop_trigger_to_entry_price_ratio,
        )
        stressed_loss_fraction = max(protection_stop_fraction, stop_gap_stress_fraction)
        cost_pct = max(_safe_float(execution_cost.get("total_pct"), 0.0), 0.0)
        positive_return = max(expected_net, 0.0) if isfinite(expected_net) else 0.0
        positive_lcb = max(return_lcb, 0.0) if isfinite(return_lcb) else 0.0
        dynamic_take_profit = max(declared_take_profit, (positive_return + cost_pct) / 100.0)

        contract_specs = _safe_dict(facts.get("contract_specs"))
        portfolio, portfolio_blockers = _portfolio_risk_snapshot(
            positions,
            candidate_side=_side(decision),
            contract_specs=contract_specs,
        )
        correlation_pressure, correlation_source = _correlation_pressure(decision, positions)
        dependency_capacity = 1.0 / (
            1.0 + portfolio["direction_concentration"] + correlation_pressure
        )
        drawdown_pressure = _clamp(_safe_float(strategy.get("drawdown_pressure"), 0.0))
        drawdown_capacity = 1.0 - drawdown_pressure
        return_quality_basis = positive_lcb
        return_quality = return_quality_basis / max(
            return_quality_basis + uncertainty_pct + expected_loss_pct + cost_pct,
            1e-12,
        )
        survival_quality = (1.0 - loss_probability) * (1.0 - tail_risk)
        realized_downside = max(-(rolling_realized_lcb or 0.0), 0.0) / 100.0
        realized_return_basis = positive_lcb
        realized_history_capacity = (realized_return_basis / 100.0) / max(
            realized_return_basis / 100.0 + realized_downside,
            1e-12,
        )
        side_depth = max(
            _safe_float(
                snapshot.get(
                    "orderbook_ask_depth" if _side(decision) == "long" else "orderbook_bid_depth"
                ),
                0.0,
            ),
            0.0,
        )
        liquidity_budget_share = _clamp(side_depth / max(account_equity, 1e-12))
        # Drawdown is a portfolio-level diagnostic. It must not become a
        # global multiplier on every independent opportunity: doing so turns a
        # losing period into a permanent "all trades are tiny" mode and also
        # starves the training loop of representative fills. Per-entry safety
        # remains enforced by current return quality, realized-history quality,
        # liquidity, stress loss, and the remaining portfolio budget.
        single_trade_budget_fraction = _clamp(
            return_quality * survival_quality * realized_history_capacity * liquidity_budget_share
        )
        portfolio_budget_fraction = _clamp(single_trade_budget_fraction * dependency_capacity)
        single_trade_budget = account_equity * single_trade_budget_fraction
        portfolio_risk_budget = account_equity * portfolio_budget_fraction
        remaining_portfolio_budget = max(
            portfolio_risk_budget - portfolio["current_stressed_loss_usdt"],
            0.0,
        )
        risk_budget = min(single_trade_budget, remaining_portfolio_budget)
        risk_limited_target_notional = (
            risk_budget / stressed_loss_fraction if stressed_loss_fraction > 0 else 0.0
        )
        model_requested_notional_cap = (
            available_margin * model_position_fraction * model_requested_leverage
            if model_position_cap_applied
            else risk_limited_target_notional
        )
        target_notional = min(
            risk_limited_target_notional,
            model_requested_notional_cap,
        )
        target_inst_id = str(
            facts.get("target_inst_id") or okx_inst_id_from_symbol(decision.symbol)
        ).upper()
        target_contract_spec = _safe_dict(contract_specs.get(target_inst_id))
        existing_exposure = _candidate_existing_exposure(decision, positions, contract_specs)
        target_price = max(
            _safe_float(snapshot.get("current_price", snapshot.get("close")), 0.0),
            0.0,
        )
        leverage_tier_selection = select_okx_leverage_tier(
            facts.get("leverage_tiers"),
            target_notional_usdt=target_notional,
            mark_price=target_price,
            contract_spec=target_contract_spec,
            current_position_notional_usdt=existing_exposure["notional_usdt"],
            current_position_contracts=existing_exposure["contracts"],
        )
        system_max_leverage = max(
            _safe_float(leverage_tier_selection.get("max_leverage"), 0.0),
            0.0,
        )

        reasons: list[str] = []
        if str(model_mode or "").lower() != "paper" and not gate_validation.valid:
            reasons.append(gate_validation.reason)
        if facts.get("production_eligible") is not True:
            reasons.append("exchange_risk_facts_ineligible")
        if leverage_tier_selection.get("production_eligible") is not True:
            reasons.append(
                str(leverage_tier_selection.get("reason") or "okx_leverage_tier_ineligible")
            )
        if account_equity <= 0:
            reasons.append("account_equity_missing")
        if available_margin <= 0:
            reasons.append("available_margin_missing")
        if system_max_leverage < 1:
            reasons.append("exchange_system_max_leverage_missing")
        if source_count <= 0:
            reasons.append("production_return_observations_missing")
        if not isfinite(expected_net) or expected_net <= 0:
            reasons.append("fee_after_expected_return_not_positive")
        if not isfinite(return_lcb) or return_lcb <= 0:
            reasons.append("fee_after_return_lcb_not_positive")
        if rolling_realized_lcb is None:
            reasons.append("rolling_authoritative_return_distribution_missing")
        if execution_cost.get("production_eligible") is not True or cost_pct <= 0:
            reasons.append("production_execution_cost_missing")
        if side_depth <= 0:
            reasons.append("live_orderbook_depth_missing")
        if stressed_loss_fraction <= 0:
            reasons.append("stressed_loss_fraction_missing")
        if correlation_source == "missing":
            reasons.append("portfolio_correlation_missing")
        reasons.extend(portfolio_blockers)
        if risk_budget <= 0 or target_notional <= 0:
            reasons.append("independent_risk_budget_zero")

        eligible = not reasons
        allocator = self.dynamic_leverage_allocator or DynamicLeverageAllocator()
        leverage_decision = allocator.allocate(
            DynamicLeverageInput(
                symbol=decision.symbol,
                requested_leverage=model_requested_leverage,
                system_max_leverage=system_max_leverage,
                target_notional_usdt=target_notional,
                available_margin_usdt=available_margin,
                stressed_loss_fraction=stressed_loss_fraction,
                expected_net_return_pct=positive_return,
                return_lcb_pct=positive_lcb,
                expected_loss_pct=expected_loss_pct,
                profit_quality_ratio=profit_quality,
                loss_probability=loss_probability,
                tail_risk_score=tail_risk,
                aligned_source_count=source_count,
                atr_pct=atr_ratio,
                execution_cost=execution_cost,
                portfolio_capacity_fraction=dependency_capacity,
            )
        )
        if leverage_decision.policy_provenance.get("production_eligible") is not True:
            reasons.extend(leverage_decision.reasons)
            eligible = False
        leverage = float(leverage_decision.final_integer_leverage) if eligible else 1.0
        model_final_notional_cap = model_requested_notional_cap
        final_notional = (
            min(
                target_notional,
                side_depth,
                available_margin * leverage,
                model_final_notional_cap,
            )
            if eligible
            else 0.0
        )
        final_margin = final_notional / leverage if leverage > 0 else 0.0
        final_size = final_margin / available_margin if available_margin > 0 else 0.0
        planned_loss = final_notional * stressed_loss_fraction
        if final_notional <= 0 or planned_loss > risk_budget + 1e-8:
            reasons.append("final_notional_exceeds_independent_risk_contract")
            eligible = False
            final_notional = final_margin = final_size = planned_loss = 0.0

        generated_at = datetime.now(UTC).isoformat()
        audit_inputs = {
            "account_equity_usdt": account_equity,
            "available_margin_usdt": available_margin,
            "drawdown_pressure": drawdown_pressure,
            "expected_net_return_pct": expected_net,
            "return_lcb_pct": return_lcb,
            "rolling_realized_return_lcb_pct": rolling_realized_lcb,
            "return_uncertainty_pct": uncertainty_pct,
            "expected_loss_pct": expected_loss_pct,
            "protection_stop_fraction": protection_stop_fraction,
            "stop_slippage_tail_fraction": stop_slippage_tail,
            "stop_gap_stressed_loss_fraction": stop_gap_stress_fraction,
            "stop_trigger_to_entry_price_ratio": stop_trigger_to_entry_price_ratio,
            "loss_probability": loss_probability,
            "tail_risk_score": tail_risk,
            "liquidity_capacity_usdt": side_depth,
            "direction_concentration": portfolio["direction_concentration"],
            "correlation_pressure": correlation_pressure,
            "current_portfolio_stressed_loss_usdt": portfolio["current_stressed_loss_usdt"],
            "system_max_leverage": system_max_leverage,
            "model_requested_position_fraction": model_position_fraction,
            "model_requested_leverage": model_requested_leverage,
            "model_requested_notional_cap_usdt": model_requested_notional_cap,
            "model_position_cap_applied": model_position_cap_applied,
            "leverage_tier_input_fingerprint": _safe_dict(
                leverage_tier_selection.get("policy_provenance")
            ).get("input_fingerprint"),
        }
        provenance = {
            "source": "independent_return_drawdown_liquidity_tail_and_portfolio_risk_budget",
            "observation_window": "current_decision_account_and_okx_native_portfolio",
            "sample_count": source_count,
            "generated_at": generated_at,
            "strategy_version": RISK_SIZING_VERSION,
            "fallback_reason": "" if eligible else ",".join(dict.fromkeys(reasons)),
            "input_fingerprint": _fingerprint(audit_inputs),
        }
        sizing = {
            "contract_version": RISK_SIZING_VERSION,
            "contract_lifecycle": "live_ml",
            "execution_scope": "mode_authoritative",
            "production_permission": None,
            "production_eligible": eligible,
            "reason": "independent_dynamic_risk_budget_ready"
            if eligible
            else provenance["fallback_reason"],
            "account_equity_usdt": round(account_equity, 8),
            "available_margin_usdt": round(available_margin, 8),
            "position_size_pct": round(final_size, 8),
            "risk_budget_usdt": round(risk_budget, 8),
            "single_trade_risk_budget_usdt": round(single_trade_budget, 8),
            "portfolio_risk_budget_usdt": round(portfolio_risk_budget, 8),
            "remaining_portfolio_risk_budget_usdt": round(remaining_portfolio_budget, 8),
            "current_portfolio_stressed_loss_usdt": round(
                portfolio["current_stressed_loss_usdt"], 8
            ),
            "planned_stressed_loss_usdt": round(planned_loss, 8),
            "target_notional_usdt": round(target_notional, 8),
            "risk_limited_target_notional_usdt": round(
                risk_limited_target_notional,
                8,
            ),
            "model_requested_position_fraction": round(model_position_fraction, 8),
            "model_requested_leverage": round(model_requested_leverage, 8),
            "model_requested_notional_cap_usdt": round(
                model_requested_notional_cap,
                8,
            ),
            "model_final_notional_cap_usdt": round(model_final_notional_cap, 8),
            "model_position_cap_applied": model_position_cap_applied,
            "final_notional_usdt": round(final_notional, 8),
            "final_margin_usdt": round(final_margin, 8),
            "final_leverage": round(leverage, 8),
            "expected_net_return_pct": round(positive_return, 8),
            "expected_profit_usdt": round(final_notional * positive_return / 100.0, 8),
            "declared_stop_loss_fraction": round(declared_stop, 8),
            "stressed_loss_fraction": round(stressed_loss_fraction, 8),
            "declared_take_profit_fraction": round(declared_take_profit, 8),
            "dynamic_take_profit_fraction": round(dynamic_take_profit, 8),
            "stress_components": {
                "planned_stop_fraction": round(protection_stop_fraction, 8),
                "atr_fraction": round(atr_ratio, 8),
                "path_adverse_fraction": round(path_adverse, 8),
                "volatility_fraction": round(volatility, 8),
                "abnormal_wick_fraction": round(wick, 8),
                "expected_tail_loss_fraction": round(expected_loss_pct / 100.0, 8),
                "actual_stop_slippage_tail_fraction": round(stop_slippage_tail, 8),
                "stop_gap_stressed_loss_fraction": round(
                    stop_gap_stress_fraction,
                    8,
                ),
                "stop_trigger_to_entry_price_ratio": round(
                    stop_trigger_to_entry_price_ratio,
                    8,
                ),
                "actual_execution_slippage_tail_fraction": round(general_slippage_tail, 8),
                "current_orderbook_impact_fraction": round(market_impact, 8),
            },
            "budget_factors": {
                "return_quality": round(return_quality, 8),
                "survival_quality": round(survival_quality, 8),
                "drawdown_capacity": round(drawdown_capacity, 8),
                "drawdown_capacity_policy": "portfolio_diagnostic_only",
                "realized_history_capacity": round(realized_history_capacity, 8),
                "liquidity_budget_share": round(liquidity_budget_share, 8),
                "portfolio_dependency_capacity": round(dependency_capacity, 8),
            },
            "portfolio_risk_snapshot": portfolio,
            "exchange_contract_specs": contract_specs,
            "exchange_risk_facts_provenance": facts.get("policy_provenance"),
            "leverage_tier_selection": leverage_tier_selection,
            "dynamic_leverage_decision": leverage_decision.to_dict(),
            "audit_inputs": audit_inputs,
            "units": {
                "money": "USDT",
                "returns": "percentage_points",
                "fractions": "decimal_ratio",
                "position_size_pct": "available_margin_fraction",
                "notional": "USDT",
            },
            "policy_provenance": provenance,
        }
        sizing["policy_provenance"]["contract_fingerprint"] = _fingerprint(sizing)
        raw["profit_risk_sizing"] = sizing
        raw["dynamic_leverage_decision"] = leverage_decision.to_dict()
        decision.raw_response = raw
        decision.position_size_pct = final_size if eligible else 0.0
        decision.suggested_leverage = leverage if eligible else 1.0
        decision.stop_loss_pct = protection_stop_fraction if eligible else decision.stop_loss_pct
        decision.take_profit_pct = dynamic_take_profit if eligible else decision.take_profit_pct

    async def _apply_live_rules_canary_sizing(
        self,
        decision: DecisionOutput,
        model_mode: str,
        open_positions: list[dict[str, Any]],
        gate: dict[str, Any],
    ) -> None:
        """Build a bounded live size without consuming model profit or size claims."""

        raw = _safe_dict(decision.raw_response)
        opportunity = _safe_dict(raw.get("opportunity_score"))
        execution_cost = _safe_dict(opportunity.get("execution_cost"))
        facts = (
            await self.exchange_risk_facts(model_mode, decision, open_positions)
            if self.exchange_risk_facts is not None
            else _safe_dict(raw.get("exchange_risk_facts"))
        )
        allocated_margin = max(
            _safe_float(await self.allocated_order_balance(model_mode, decision), 0.0),
            0.0,
        )
        fact_margin = max(_safe_float(facts.get("available_margin_usdt"), 0.0), 0.0)
        available_margin = (
            min(allocated_margin, fact_margin)
            if allocated_margin > 0 and fact_margin > 0
            else fact_margin
        )
        account_equity = max(_safe_float(facts.get("account_equity_usdt"), 0.0), 0.0)
        risk_limits = _safe_dict(gate.get("risk"))
        gate_evidence_risk = _safe_dict(_safe_dict(gate.get("evidence")).get("risk"))
        max_notional = max(_safe_float(risk_limits.get("max_notional_usdt"), 0.0), 0.0)
        max_daily_loss = max(
            _safe_float(risk_limits.get("max_daily_loss_usdt"), 0.0),
            0.0,
        )
        max_open_positions = max(
            int(_safe_float(risk_limits.get("max_open_positions"), 0.0)),
            0,
        )
        current_daily_loss = max(
            _safe_float(gate_evidence_risk.get("daily_loss_usdt"), 0.0),
            0.0,
        )
        remaining_daily_loss = max(max_daily_loss - current_daily_loss, 0.0)

        snapshot = _safe_dict(decision.feature_snapshot)
        calibration = _actual_trade_calibration(opportunity)
        stop_slippage_distribution = _same_mode_stop_slippage_distribution(
            opportunity,
            model_mode,
            symbol=decision.symbol,
            side=_side(decision),
        )
        atr_ratio = _atr_ratio(decision)
        path_adverse = _path_adverse_fraction(decision)
        volatility = _normalized_ratio(snapshot.get("volatility_20"))
        wick = max(_safe_float(snapshot.get("abnormal_wick_max_pct"), 0.0) / 100.0, 0.0)
        stop_slippage_tail = _distribution_tail(stop_slippage_distribution) / 100.0
        general_slippage_tail = _distribution_tail(calibration.get("slippage_pct")) / 100.0
        cost_pct = max(_safe_float(execution_cost.get("total_pct"), 0.0), 0.0)
        market_impact = (
            max(
                _safe_float(execution_cost.get("slippage_pct"), 0.0),
                _safe_float(execution_cost.get("liquidity_penalty_pct"), 0.0),
                _safe_float(execution_cost.get("imbalance_penalty_pct"), 0.0),
                _safe_float(execution_cost.get("market_impact_pct"), 0.0),
                cost_pct,
            )
            / 100.0
        )
        protection_stop_fraction = max(
            atr_ratio,
            path_adverse,
            volatility,
            wick,
            general_slippage_tail,
            market_impact,
        )
        stop_trigger_to_entry_price_ratio = (
            max(1.0 - protection_stop_fraction, 0.0)
            if _side(decision) == "long"
            else 1.0 + protection_stop_fraction
        )
        stop_gap_stress_fraction = stop_gap_stressed_loss_fraction(
            stop_distance_fraction=protection_stop_fraction,
            stop_slippage_fraction=stop_slippage_tail,
            stop_trigger_to_entry_price_ratio=stop_trigger_to_entry_price_ratio,
        )
        stressed_loss_fraction = max(protection_stop_fraction, stop_gap_stress_fraction)
        take_profit_fraction = protection_stop_fraction * 1.5 + cost_pct / 100.0
        side_depth = max(
            _safe_float(
                snapshot.get(
                    "orderbook_ask_depth" if _side(decision) == "long" else "orderbook_bid_depth"
                ),
                0.0,
            ),
            0.0,
        )
        portfolio, portfolio_blockers = _portfolio_risk_snapshot(
            open_positions,
            candidate_side=_side(decision),
            contract_specs=_safe_dict(facts.get("contract_specs")),
        )
        per_trade_daily_loss_budget = (
            max_daily_loss / max_open_positions
            if max_daily_loss > 0 and max_open_positions > 0
            else 0.0
        )
        risk_budget = min(remaining_daily_loss, per_trade_daily_loss_budget)
        risk_limited_notional = (
            risk_budget / stressed_loss_fraction
            if risk_budget > 0 and stressed_loss_fraction > 0
            else 0.0
        )
        target_notional = min(
            max_notional,
            risk_limited_notional,
            available_margin,
            side_depth,
        )
        target_price = max(
            _safe_float(snapshot.get("current_price", snapshot.get("close")), 0.0),
            0.0,
        )
        target_inst_id = str(
            facts.get("target_inst_id") or okx_inst_id_from_symbol(decision.symbol)
        ).upper()
        contract_specs = _safe_dict(facts.get("contract_specs"))
        selected_contract_spec = _safe_dict(contract_specs.get(target_inst_id))
        exchange_minimum_order = okx_minimum_order_notional_usdt(
            selected_contract_spec,
            target_price,
        )
        exchange_min_notional = _safe_float(
            exchange_minimum_order.get("minimum_notional_usdt"),
            0.0,
        )
        existing_exposure = _candidate_existing_exposure(
            decision,
            open_positions,
            contract_specs,
        )
        leverage_tier_selection = select_okx_leverage_tier(
            facts.get("leverage_tiers"),
            target_notional_usdt=target_notional,
            mark_price=target_price,
            contract_spec=selected_contract_spec,
            current_position_notional_usdt=existing_exposure["notional_usdt"],
            current_position_contracts=existing_exposure["contracts"],
        )

        reasons: list[str] = []
        if max_notional <= 0:
            reasons.append("rules_canary_max_notional_missing")
        if max_daily_loss <= 0 or remaining_daily_loss <= 0:
            reasons.append("rules_canary_daily_loss_budget_exhausted")
        if max_open_positions <= 0:
            reasons.append("rules_canary_max_open_positions_missing")
        if facts.get("production_eligible") is not True:
            reasons.append("exchange_risk_facts_ineligible")
        if account_equity <= 0:
            reasons.append("account_equity_missing")
        if available_margin <= 0:
            reasons.append("available_margin_missing")
        if target_price <= 0:
            reasons.append("rules_canary_mark_price_missing")
        if exchange_minimum_order.get("production_eligible") is not True:
            reasons.append("rules_canary_exchange_minimum_incomplete")
        elif target_notional + 1e-8 < exchange_min_notional:
            reasons.append("rules_canary_notional_below_exchange_minimum")
        if execution_cost.get("production_eligible") is not True or cost_pct <= 0:
            reasons.append("rules_canary_execution_cost_incomplete")
        if side_depth <= 0:
            reasons.append("live_orderbook_depth_missing")
        if stressed_loss_fraction <= 0:
            reasons.append("stressed_loss_fraction_missing")
        if leverage_tier_selection.get("production_eligible") is not True:
            reasons.append(
                str(leverage_tier_selection.get("reason") or "okx_leverage_tier_ineligible")
            )
        reasons.extend(portfolio_blockers)
        if risk_budget <= 0 or target_notional <= 0:
            reasons.append("rules_canary_risk_budget_zero")

        reasons = list(dict.fromkeys(reasons))
        eligible = not reasons
        final_notional = target_notional if eligible else 0.0
        final_leverage = 1.0
        final_margin = final_notional
        position_size = (
            final_margin / available_margin if eligible and available_margin > 0 else 0.0
        )
        planned_loss = final_notional * stressed_loss_fraction
        generated_at = datetime.now(UTC).isoformat()
        audit_inputs = {
            "gate_version": gate.get("version"),
            "max_notional_usdt": max_notional,
            "max_daily_loss_usdt": max_daily_loss,
            "max_open_positions": max_open_positions,
            "per_trade_daily_loss_budget_usdt": per_trade_daily_loss_budget,
            "current_daily_loss_usdt": current_daily_loss,
            "account_equity_usdt": account_equity,
            "available_margin_usdt": available_margin,
            "side_depth_usdt": side_depth,
            "target_inst_id": target_inst_id,
            "target_price": target_price,
            "exchange_minimum_order": exchange_minimum_order,
            "stressed_loss_fraction": stressed_loss_fraction,
            "protection_stop_fraction": protection_stop_fraction,
            "stop_slippage_tail_fraction": stop_slippage_tail,
            "stop_gap_stressed_loss_fraction": stop_gap_stress_fraction,
            "stop_trigger_to_entry_price_ratio": stop_trigger_to_entry_price_ratio,
            "execution_cost_pct": cost_pct,
            "current_portfolio_stressed_loss_usdt": portfolio["current_stressed_loss_usdt"],
            "leverage_tier_input_fingerprint": _safe_dict(
                leverage_tier_selection.get("policy_provenance")
            ).get("input_fingerprint"),
        }
        provenance = {
            "source": "production_trade_gate_and_current_okx_risk_facts",
            "observation_window": "current_live_rules_canary_pre_entry",
            "sample_count": 1,
            "generated_at": generated_at,
            "strategy_version": LIVE_RULES_CANARY_SIZING_VERSION,
            "fallback_reason": "" if eligible else ",".join(reasons),
            "input_fingerprint": _fingerprint(audit_inputs),
        }
        sizing = {
            "contract_version": LIVE_RULES_CANARY_SIZING_VERSION,
            "contract_lifecycle": "live_rules_canary",
            "execution_scope": "live_rules_canary",
            "production_permission": True,
            "decision_authority": "rules",
            "model_can_influence": False,
            "production_eligible": eligible,
            "reason": "live_rules_canary_risk_budget_ready"
            if eligible
            else provenance["fallback_reason"],
            "account_equity_usdt": round(account_equity, 8),
            "available_margin_usdt": round(available_margin, 8),
            "position_size_pct": round(position_size, 8),
            "risk_budget_usdt": round(risk_budget, 8),
            "single_trade_risk_budget_usdt": round(risk_budget, 8),
            "portfolio_risk_budget_usdt": round(remaining_daily_loss, 8),
            "remaining_portfolio_risk_budget_usdt": round(remaining_daily_loss, 8),
            "current_portfolio_stressed_loss_usdt": round(
                portfolio["current_stressed_loss_usdt"],
                8,
            ),
            "planned_stressed_loss_usdt": round(planned_loss, 8),
            "target_inst_id": target_inst_id,
            "target_price": round(target_price, 12),
            "target_notional_usdt": round(target_notional, 8),
            "fill_notional_ceiling_usdt": round(target_notional, 8),
            "risk_limited_target_notional_usdt": round(risk_limited_notional, 8),
            "model_requested_position_fraction": 0.0,
            "model_requested_leverage": 1.0,
            "model_requested_notional_cap_usdt": 0.0,
            "model_final_notional_cap_usdt": 0.0,
            "model_position_cap_applied": False,
            "final_notional_usdt": round(final_notional, 8),
            "final_margin_usdt": round(final_margin, 8),
            "final_leverage": final_leverage,
            "expected_net_return_pct": 0.0,
            "expected_profit_usdt": 0.0,
            "declared_stop_loss_fraction": 0.0,
            "stressed_loss_fraction": round(stressed_loss_fraction, 8),
            "declared_take_profit_fraction": 0.0,
            "dynamic_take_profit_fraction": round(take_profit_fraction, 8),
            "stress_components": {
                "planned_stop_fraction": round(protection_stop_fraction, 8),
                "atr_fraction": round(atr_ratio, 8),
                "path_adverse_fraction": round(path_adverse, 8),
                "volatility_fraction": round(volatility, 8),
                "abnormal_wick_fraction": round(wick, 8),
                "actual_stop_slippage_tail_fraction": round(
                    stop_slippage_tail,
                    8,
                ),
                "stop_gap_stressed_loss_fraction": round(
                    stop_gap_stress_fraction,
                    8,
                ),
                "stop_trigger_to_entry_price_ratio": round(
                    stop_trigger_to_entry_price_ratio,
                    8,
                ),
                "actual_execution_slippage_tail_fraction": round(
                    general_slippage_tail,
                    8,
                ),
                "current_orderbook_impact_fraction": round(market_impact, 8),
            },
            "rules_canary_limits": {
                "max_notional_usdt": round(max_notional, 8),
                "max_daily_loss_usdt": round(max_daily_loss, 8),
                "max_open_positions": max_open_positions,
                "per_trade_daily_loss_budget_usdt": round(
                    per_trade_daily_loss_budget,
                    8,
                ),
                "current_daily_loss_usdt": round(current_daily_loss, 8),
                "remaining_daily_loss_usdt": round(remaining_daily_loss, 8),
                "leverage_cap": 1,
            },
            "selected_contract_spec": selected_contract_spec,
            "exchange_minimum_order": exchange_minimum_order,
            "exchange_min_notional_usdt": round(exchange_min_notional, 8),
            "portfolio_risk_snapshot": portfolio,
            "exchange_contract_specs": contract_specs,
            "exchange_risk_facts_provenance": facts.get("policy_provenance"),
            "leverage_tier_selection": leverage_tier_selection,
            "audit_inputs": audit_inputs,
            "units": {
                "money": "USDT",
                "returns": "percentage_points",
                "fractions": "decimal_ratio",
                "position_size_pct": "available_margin_fraction",
                "notional": "USDT",
            },
            "policy_provenance": provenance,
        }
        sizing["policy_provenance"]["contract_fingerprint"] = _fingerprint(sizing)
        raw["profit_risk_sizing"] = sizing
        raw.pop("dynamic_leverage_decision", None)
        decision.raw_response = raw
        decision.position_size_pct = position_size if eligible else 0.0
        decision.suggested_leverage = final_leverage
        if eligible:
            decision.stop_loss_pct = protection_stop_fraction
            decision.take_profit_pct = take_profit_fraction

    async def _apply_normal_paper_sizing(
        self,
        decision: DecisionOutput,
        model_mode: str,
        open_positions: list[dict[str, Any]],
    ) -> None:
        """Size every new paper strategy trade without production statistics."""

        raw = _safe_dict(decision.raw_response)
        normal_trade = _safe_dict(raw.get("normal_paper_trade"))
        training_mode = (
            str(normal_trade.get("selection_reason") or "").strip() == "paper_training_entry"
        )
        strategy = _safe_dict(raw.get("strategy_mode"))
        drawdown_pressure = _clamp(_safe_float(strategy.get("drawdown_pressure"), 0.0))
        opportunity = _safe_dict(raw.get("opportunity_score"))
        execution_cost = _safe_dict(opportunity.get("execution_cost"))
        opportunity = reprice_execution_opportunity(opportunity, execution_cost=execution_cost)
        distribution = _safe_dict(opportunity.get("return_distribution_contract"))
        facts = (
            await self.exchange_risk_facts(model_mode, decision, open_positions)
            if self.exchange_risk_facts is not None
            else _safe_dict(raw.get("exchange_risk_facts"))
        )
        allocated_margin = max(
            _safe_float(await self.allocated_order_balance(model_mode, decision), 0.0),
            0.0,
        )
        fact_margin = max(_safe_float(facts.get("available_margin_usdt"), 0.0), 0.0)
        available_margin = (
            min(allocated_margin, fact_margin)
            if allocated_margin > 0 and fact_margin > 0
            else max(allocated_margin, fact_margin)
        )
        account_equity = max(_safe_float(facts.get("account_equity_usdt"), 0.0), 0.0)
        snapshot = _safe_dict(decision.feature_snapshot)
        target_price = max(
            _safe_float(snapshot.get("current_price", snapshot.get("close")), 0.0),
            0.0,
        )
        side = _side(decision)
        depth_key = "orderbook_ask_depth" if side == "long" else "orderbook_bid_depth"
        side_depth = max(_safe_float(snapshot.get(depth_key), 0.0), 0.0)
        recommendation = _safe_dict(raw.get("multidimensional_recommendation"))
        recommendation_fallback_fields = {
            str(item) for item in _safe_list(recommendation.get("fallback_fields"))
        }
        leverage_contributors = _safe_list(
            _safe_dict(recommendation.get("contributors")).get("suggested_leverage")
        )
        position_contributors = _safe_list(
            _safe_dict(recommendation.get("contributors")).get("position_size_pct")
        )
        # A new sizing pass may only consume the current recommendation. An
        # older profit_risk_sizing envelope is an execution result, not model
        # input; inheriting it can turn a stale 1x flag into a hard cap.
        recommendation_leverage = (
            recommendation.get("suggested_leverage")
            if "suggested_leverage" in recommendation
            else decision.suggested_leverage
        )
        model_requested_leverage = max(
            _safe_float(recommendation_leverage, 1.0),
            1.0,
        )
        # A one-times value is the baseline/default in the paper decision
        # schema. It is not a differentiated model cap; otherwise an
        # observation-only expert returning the default would permanently
        # force every training entry to one-times leverage. Values above the
        # baseline remain explicit upper bounds and are still reduced by the
        # dynamic allocator and exchange tier.
        model_leverage_is_explicit = model_requested_leverage > 1.0 and (
            bool(leverage_contributors)
            and "suggested_leverage" not in recommendation_fallback_fields
            if recommendation
            else False
        )
        recommendation_position = (
            recommendation.get("position_size_pct")
            if "position_size_pct" in recommendation
            else decision.position_size_pct
        )
        model_position_fraction = _clamp(_safe_float(recommendation_position, 0.0))
        model_position_is_explicit = (
            bool(position_contributors)
            and "position_size_pct" not in recommendation_fallback_fields
            if recommendation
            else False
        )
        model_position_cap_applied = bool(
            model_position_fraction > 0.0 and model_position_is_explicit
        )
        contract_specs = _safe_dict(facts.get("contract_specs"))
        target_inst_id = str(
            facts.get("target_inst_id") or okx_inst_id_from_symbol(decision.symbol)
        ).upper()
        target_contract_spec = _safe_dict(contract_specs.get(target_inst_id))
        existing_exposure = _candidate_existing_exposure(
            decision,
            open_positions,
            contract_specs,
        )
        portfolio_snapshot, _portfolio_reasons = _portfolio_risk_snapshot(
            open_positions,
            candidate_side=side,
            contract_specs=contract_specs,
        )
        portfolio_snapshot.update(
            {
                "risk_scope": "all_open_paper_positions",
                "all_open_position_count": len(open_positions),
                "normal_paper_position_count": len(open_positions),
            }
        )
        current_portfolio_risk = max(
            _safe_float(
                portfolio_snapshot.get("current_stressed_loss_usdt"),
                0.0,
            ),
            0.0,
        )
        direction_concentration = max(
            _safe_float(portfolio_snapshot.get("direction_concentration"), 0.0),
            0.0,
        )
        concentration_risk_fraction = (
            current_portfolio_risk / account_equity if account_equity > 0.0 else 0.0
        )
        direction_concentration_alert = bool(
            direction_concentration >= NORMAL_PAPER_TRADE_DIRECTION_CONCENTRATION_ALERT_THRESHOLD
        )
        declared_stop = _normalized_ratio(decision.stop_loss_pct)
        declared_take_profit = _normalized_ratio(decision.take_profit_pct)
        volatility = _normalized_ratio(snapshot.get("volatility_20"))
        contract_return_lcb_pct = _safe_float(
            normal_trade.get("objective_net_return_pct"),
            0.0,
        )
        negative_lcb_stress_fraction = max(
            -contract_return_lcb_pct / 100.0,
            -_safe_float(distribution.get("objective_expected_return_pct"), 0.0) / 100.0,
            -_safe_float(opportunity.get("return_lcb_pct"), 0.0) / 100.0,
            0.0,
        )
        stress_fraction = max(
            declared_stop,
            volatility,
            negative_lcb_stress_fraction,
            0.01,
        )
        protection_stop_fraction = stress_fraction
        # A lower forecast quantile can reduce size, never widen the stop.
        negative_lcb_stress_fraction = max(
            negative_lcb_stress_fraction,
            -_safe_float(distribution.get("lower_quantile_return_pct"), 0.0) / 100.0,
        )
        stress_fraction = max(stress_fraction, negative_lcb_stress_fraction)
        stop_slippage_distribution = _same_mode_stop_slippage_distribution(
            opportunity,
            model_mode,
            symbol=decision.symbol,
            side=side,
        )
        stop_slippage_tail = _distribution_tail(stop_slippage_distribution) / 100.0
        stop_trigger_to_entry_price_ratio = (
            max(1.0 - protection_stop_fraction, 0.0)
            if side == "long"
            else 1.0 + protection_stop_fraction
        )
        # Preview the executor's stop geometry before authorizing an indivisible
        # contract. Keep the stop distance separate from price-band stress so
        # repeated sizing passes cannot compound that stress into wider stops.
        if snapshot.get("buy_price_limit") and snapshot.get("sell_price_limit"):
            if target_price > 0.0:
                native_stop, _ = entry_protection_prices(
                    side=side,
                    reference_price=target_price,
                    stop_loss_fraction=protection_stop_fraction,
                    take_profit_fraction=max(declared_take_profit, 0.01),
                    current_quote=snapshot,
                )
                tick = max(_safe_float(target_contract_spec.get("tickSz"), 0.0), 0.0)
                if tick > 0.0:
                    native_stop = (
                        floor(native_stop / tick) if side == "long" else ceil(native_stop / tick)
                    ) * tick
                worst_entry = (
                    max(target_price, _safe_float(snapshot.get("buy_price_limit")))
                    if side == "long"
                    else min(target_price, _safe_float(snapshot.get("sell_price_limit")))
                )
                stress_fraction = max(
                    stress_fraction,
                    abs(native_stop - worst_entry) / worst_entry,
                )
                stop_trigger_to_entry_price_ratio = max(
                    native_stop / worst_entry,
                    0.0,
                )
        quote_band_stress_fraction = stress_fraction
        stop_gap_stress_fraction = stop_gap_stressed_loss_fraction(
            stop_distance_fraction=quote_band_stress_fraction,
            stop_slippage_fraction=stop_slippage_tail,
            stop_trigger_to_entry_price_ratio=stop_trigger_to_entry_price_ratio,
        )
        stress_fraction = max(stress_fraction, stop_gap_stress_fraction)
        single_trade_risk_fraction = min(
            max(
                _safe_float(normal_trade.get("single_trade_risk_fraction_cap"), 0.0),
                0.0,
            ),
            NORMAL_PAPER_TRADE_MAX_SINGLE_TRADE_RISK_FRACTION,
        )
        if training_mode:
            # A bounded training entry samples the market with a five times
            # smaller budget than a validated edge. Its fee-after mean is a
            # fraction of an ordinary entry's, so one training stop must not
            # outweigh the whole sampled edge.
            single_trade_risk_fraction = min(
                single_trade_risk_fraction,
                PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION,
            )
        single_trade_risk_budget = account_equity * single_trade_risk_fraction
        # Downside uncertainty still increases stress for every entry.
        risk_budget = single_trade_risk_budget
        risk_limited_notional = risk_budget / stress_fraction if stress_fraction > 0 else 0.0
        risk_and_liquidity_ceiling = min(side_depth, risk_limited_notional)
        minimum_order = okx_minimum_order_notional_usdt(
            target_contract_spec,
            target_price,
        )
        minimum_order_notional = max(
            _safe_float(minimum_order.get("minimum_notional_usdt"), 0.0),
            0.0,
        )
        contract_step_notional = max(
            _safe_float(minimum_order.get("lot_size_contracts"), 0.0)
            * _safe_float(minimum_order.get("contract_unit_notional_usdt"), 0.0),
            0.0,
        )
        contract_step_fill_reserve_fraction = (
            contract_step_notional / risk_and_liquidity_ceiling
            if risk_and_liquidity_ceiling > 0.0
            else 0.0
        )
        fill_drift_reserve_fraction = max(
            max(_safe_float(execution_cost.get("total_pct"), 0.0), 0.0) / 100.0,
            contract_step_fill_reserve_fraction,
            NORMAL_PAPER_TRADE_MIN_FILL_DRIFT_RESERVE_FRACTION,
        )
        tier_target_notional = (
            risk_and_liquidity_ceiling / (1.0 + fill_drift_reserve_fraction)
            if risk_and_liquidity_ceiling > 0
            else 0.0
        )
        leverage_tier_selection = select_okx_leverage_tier(
            facts.get("leverage_tiers"),
            target_notional_usdt=tier_target_notional,
            mark_price=target_price,
            contract_spec=target_contract_spec,
            current_position_notional_usdt=existing_exposure["notional_usdt"],
            current_position_contracts=existing_exposure["contracts"],
        )
        tier_entry_capacity = leverage_tier_selection.get("maximum_additional_notional_usdt")
        if tier_entry_capacity is not None:
            risk_and_liquidity_ceiling = min(
                risk_and_liquidity_ceiling,
                max(_safe_float(tier_entry_capacity), 0.0),
            )
            tier_target_notional = risk_and_liquidity_ceiling / (1.0 + fill_drift_reserve_fraction)
            leverage_tier_selection = select_okx_leverage_tier(
                facts.get("leverage_tiers"),
                target_notional_usdt=tier_target_notional,
                mark_price=target_price,
                contract_spec=target_contract_spec,
                current_position_notional_usdt=existing_exposure["notional_usdt"],
                current_position_contracts=existing_exposure["contracts"],
            )
        max_leverage = max(
            _safe_float(leverage_tier_selection.get("max_leverage"), 0.0),
            0.0,
        )
        requested_leverage = (
            min(model_requested_leverage, max_leverage)
            if model_leverage_is_explicit and max_leverage >= 1.0
            else max(max_leverage, 1.0)
        )
        model_requested_notional_cap = (
            available_margin * model_position_fraction * requested_leverage
            if model_position_cap_applied
            else risk_and_liquidity_ceiling
        )
        fill_notional_ceiling = min(
            available_margin * requested_leverage,
            risk_and_liquidity_ceiling,
            model_requested_notional_cap,
        )
        unconstrained_target_notional = (
            fill_notional_ceiling / (1.0 + fill_drift_reserve_fraction)
            if fill_notional_ceiling > 0
            else 0.0
        )
        minimum_order_supported = bool(
            minimum_order_notional > 0.0
            and fill_notional_ceiling
            >= minimum_order_notional * (1.0 + fill_drift_reserve_fraction)
        )
        target_notional = unconstrained_target_notional
        expected_net = _safe_float(
            distribution.get("raw_expected_return_pct"),
            float("nan"),
        )
        if not isfinite(expected_net):
            expected_net = _safe_float(
                opportunity.get("expected_net_return_pct"),
                float("nan"),
            )
        if not isfinite(expected_net):
            expected_net = _safe_float(
                normal_trade.get("expected_net_return_pct"),
                0.0,
            )
        return_lcb = _safe_float(
            distribution.get("objective_expected_return_pct"),
            float("nan"),
        )
        if not isfinite(return_lcb):
            return_lcb = _safe_float(
                opportunity.get("return_lcb_pct"),
                float("nan"),
            )
        if not isfinite(return_lcb):
            return_lcb = _safe_float(normal_trade.get("objective_net_return_pct"), 0.0)
        execution_slippage_floor_pct = _execution_slippage_floor_pct(distribution)
        adverse_move_pct = 0.0
        if training_mode and snapshot.get("orderbook_bids") and snapshot.get("orderbook_asks"):
            basis = _safe_dict(raw.get("pre_execution_analysis_basis"))
            check = _safe_dict(raw.get("pre_execution_price_check"))
            original = _safe_float(basis.get("snapshot_price"), 0.0)
            latest = _safe_float(check.get("latest_price"), 0.0)
            if (
                basis.get("validated") is True
                and basis.get("symbol") == decision.symbol
                and basis.get("action") == decision.action.value
                and original > 0.0
                and latest > 0.0
                and _safe_float(check.get("snapshot_price"), 0.0) == original
            ):
                direction = 1 if side == "long" else -1
                adverse_move_pct = max(0.0, direction * (latest - original) / original * 100.0)
        size_aware_solution = solve_size_aware_positive_expected_net(
            adverse_move_pct=adverse_move_pct,
            feature_snapshot=snapshot,
            side=side,
            maximum_notional_usdt=target_notional,
            minimum_notional_usdt=minimum_order_notional,
            contract_step_notional_usdt=contract_step_notional,
            expected_net_return_pct=expected_net,
            return_lcb_pct=return_lcb,
            execution_cost=execution_cost,
            # Shadow comparisons may measure downside; they cannot submit.
            require_positive_lcb=not training_mode,
            # The return distribution already prices this same-mode expected
            # slippage floor. Reuse it while repricing size so its delta is
            # applied once, not once in scoring and again in sizing.
            execution_slippage_floor_pct=execution_slippage_floor_pct,
            # The execution contract re-checks the absolute review floor on the
            # final size. Requiring a size-invariant profit-to-stress ratio here
            # would reject every size for a weak-but-positive signal, so only
            # the absolute floor is solved against.
            stressed_loss_fraction=stress_fraction if training_mode else 0.0,
            # The profit-to-stress ratio (expected_net / stress_fraction) is
            # size invariant: enforcing it here rejects a whole signal class
            # at every size and starves the training channel of all samples.
            # Only the absolute review floor constrains the selected size; the
            # ratio stays recorded by paper_training_order_economics for audit.
            minimum_expected_profit_usdt=(
                PAPER_TRAINING_BOUNDED_MIN_EXPECTED_PROFIT_USDT if training_mode else 0.0
            ),
        )
        selected_size_cost = _safe_dict(size_aware_solution.get("execution_cost"))
        size_aware_solution_eligible = size_aware_solution.get("production_eligible") is True
        raw_signal_return = _safe_float(
            normal_trade.get("current_raw_expected_return_pct"),
            _safe_float(distribution.get("raw_expected_return_pct"), 0.0),
        )
        if selected_size_cost.get("order_size_complete") is True:
            expected_net = _safe_float(
                size_aware_solution.get("expected_net_return_pct"),
                expected_net,
            )
            return_lcb = _safe_float(
                size_aware_solution.get("return_lcb_pct"),
                return_lcb,
            )
            execution_cost = selected_size_cost
            # The solver consumes the current net distribution. Persist that
            # same cost delta across the full distribution and all aliases.
            transformations = dict(_safe_dict(distribution.get("transformations")))
            transformations.setdefault(
                "live_execution_cost_pct",
                size_aware_solution["original_execution_cost_pct"],
            )
            transformations.setdefault(
                "live_slippage_pct",
                _safe_dict(opportunity.get("execution_cost")).get("slippage_pct"),
            )
            distribution["transformations"] = transformations
            opportunity["return_distribution_contract"] = distribution
            opportunity = reprice_execution_opportunity(opportunity, execution_cost=execution_cost)
            distribution = _safe_dict(opportunity.get("return_distribution_contract"))
            expected_net = _safe_float(opportunity.get("expected_net_return_pct"), float("nan"))
            return_lcb = _safe_float(opportunity.get("return_lcb_pct"), float("nan"))
            if size_aware_solution_eligible:
                target_notional = max(
                    _safe_float(
                        size_aware_solution.get("selected_notional_usdt"),
                        target_notional,
                    ),
                    0.0,
                )
                snapshot["planned_order_notional_usdt"] = target_notional
                snapshot["planned_order_side"] = side
                decision.feature_snapshot = snapshot
                leverage_tier_selection = select_okx_leverage_tier(
                    facts.get("leverage_tiers"),
                    target_notional_usdt=target_notional,
                    mark_price=target_price,
                    contract_spec=target_contract_spec,
                    current_position_notional_usdt=existing_exposure["notional_usdt"],
                    current_position_contracts=existing_exposure["contracts"],
                )
                max_leverage = max(
                    _safe_float(leverage_tier_selection.get("max_leverage"), 0.0),
                    0.0,
                )
                requested_leverage = (
                    min(model_requested_leverage, max_leverage)
                    if model_leverage_is_explicit and max_leverage >= 1.0
                    else max(max_leverage, 1.0)
                )
                model_requested_notional_cap = (
                    available_margin * model_position_fraction * requested_leverage
                    if model_position_cap_applied
                    else risk_and_liquidity_ceiling
                )
                fill_notional_ceiling = min(
                    available_margin * requested_leverage,
                    risk_and_liquidity_ceiling,
                    model_requested_notional_cap,
                )
        raw["opportunity_score"] = opportunity
        normal_trade = reconcile_normal_paper_trade_contract(normal_trade, opportunity)
        raw["normal_paper_trade"] = normal_trade
        contract_reasons = normal_paper_trade_contract_reasons(normal_trade)
        if contract_reasons:
            permission = dict(_safe_dict(raw.get("entry_permission")))
            permission.update(
                granted=False,
                reason=contract_reasons[0],
                blocking_category="profit_gate",
                blocking_reasons=contract_reasons,
            )
            raw["entry_permission"] = permission
        decision.raw_response = raw
        training_shadow_only = training_mode
        quality_observation = normal_trade.get("selection_reason") == "paper_quality_observation"
        shadow_only = training_mode or quality_observation
        negative_lcb_stress_fraction = max(
            negative_lcb_stress_fraction,
            -return_lcb / 100.0,
            -_safe_float(distribution.get("lower_quantile_return_pct"), 0.0) / 100.0,
            0.0,
        )
        stress_fraction = max(stress_fraction, negative_lcb_stress_fraction)
        risk_limited_notional = risk_budget / stress_fraction
        risk_and_liquidity_ceiling = min(side_depth, risk_limited_notional)
        fill_notional_ceiling = min(fill_notional_ceiling, risk_and_liquidity_ceiling)
        target_notional = min(
            target_notional,
            fill_notional_ceiling / (1.0 + fill_drift_reserve_fraction),
        )
        minimum_order_supported = bool(
            minimum_order_supported
            and fill_notional_ceiling
            >= minimum_order_notional * (1.0 + fill_drift_reserve_fraction)
        )
        expected_loss = max(
            _safe_float(opportunity.get("expected_loss_pct"), 0.0),
            _safe_float(distribution.get("tail_loss_penalty_pct"), 0.0),
            0.0,
        )
        loss_probability = _clamp(
            _safe_float(
                opportunity.get(
                    "loss_probability",
                    opportunity.get(
                        "server_profit_loss_probability",
                        normal_trade.get("loss_probability"),
                    ),
                ),
                1.0,
            )
        )
        tail_risk = _clamp(
            max(
                _safe_float(opportunity.get("tail_risk_score"), 0.0),
                _safe_float(distribution.get("tail_loss_probability"), 0.0),
            )
        )
        profit_quality = max(_safe_float(opportunity.get("profit_quality_ratio"), 0.0), 0.0)
        aligned_source_count = len(
            {
                str(item).strip()
                for item in _safe_list(normal_trade.get("quant_evidence_families"))
                if str(item).strip()
            }
        )
        allocator = self.dynamic_leverage_allocator or DynamicLeverageAllocator()
        leverage_decision = allocator.allocate(
            DynamicLeverageInput(
                symbol=decision.symbol,
                requested_leverage=requested_leverage,
                system_max_leverage=max_leverage,
                target_notional_usdt=target_notional,
                available_margin_usdt=available_margin,
                stressed_loss_fraction=stress_fraction,
                # Training uses the current raw signal for leverage discovery;
                # the fee-after realized return remains the immutable label.
                expected_net_return_pct=expected_net,
                return_lcb_pct=return_lcb,
                expected_loss_pct=expected_loss,
                profit_quality_ratio=profit_quality,
                loss_probability=loss_probability,
                tail_risk_score=tail_risk,
                aligned_source_count=aligned_source_count,
                atr_pct=_atr_ratio(decision),
                execution_cost=execution_cost,
                portfolio_capacity_fraction=1.0,
                policy_scope="paper",
            )
        )
        dynamic_leverage_limit = float(leverage_decision.final_integer_leverage)
        existing_position_leverage = max(
            _safe_float(existing_exposure.get("leverage"), 0.0),
            0.0,
        )
        existing_leverage_exceeds_dynamic_limit = bool(
            existing_position_leverage > dynamic_leverage_limit + 1e-8
        )
        final_leverage = (
            existing_position_leverage
            if existing_position_leverage > 0.0
            else dynamic_leverage_limit
        )
        model_final_notional_cap = model_requested_notional_cap
        final_notional = min(
            target_notional,
            available_margin * final_leverage,
            side_depth,
            model_final_notional_cap,
        )
        # The exchange minimum is authoritative once the risk/liquidity
        # ceiling proved it can support one complete contract.  A fractional
        # solver step can otherwise leave the final notional a few decimals
        # below the minimum and reject an otherwise valid paper entry.
        if minimum_order_supported and final_notional + 1e-8 < minimum_order_notional:
            final_notional = minimum_order_notional
            target_notional = max(target_notional, minimum_order_notional)
        # A rejected training quote describes the priced size, not the original
        # risk ceiling. Keep it diagnostic only; the solver veto below still applies.
        priced_notional = final_notional
        if (
            training_mode
            and not size_aware_solution_eligible
            and selected_size_cost.get("order_size_complete") is True
        ):
            quoted = _safe_float(size_aware_solution.get("selected_notional_usdt"), 0.0)
            if isfinite(quoted) and quoted > 0.0:
                priced_notional = quoted
        planned_loss = priced_notional * stress_fraction
        training_capacity = EntryCapacityPolicy(
            normalize_symbol=normalize_trading_symbol,
        ).paper_training_review_capacity(decision, open_positions)
        training_economics = (
            paper_training_order_economics(
                priced_notional,
                expected_net,
                stress_fraction,
                minimum_profit_usdt=PAPER_TRAINING_BOUNDED_MIN_EXPECTED_PROFIT_USDT,
            )
            if training_mode
            else None
        )
        # The take profit must reward more than the stop risks.  Taking the
        # largest of the model's declared target, its expected return and one
        # stop distance left the target equal to the stop whenever the model
        # asked for less, so every training payoff was capped at 1:1 and the
        # progressive profit lock had no room between 1R and the target.
        # Training entries therefore target at least 1.5 stop distances; a
        # larger model target or expected return still wins.
        dynamic_take_profit = max(
            declared_take_profit,
            abs(expected_net) / 100.0,
            protection_stop_fraction,
            (
                protection_stop_fraction * PAPER_TRAINING_TAKE_PROFIT_STOP_MULTIPLE
                if training_mode
                else 0.0
            ),
        )
        reasons: list[str] = []
        reasons.extend(contract_reasons)
        if not is_normal_paper_trade_decision(decision):
            reasons.append("normal_paper_trade_contract_incomplete")
        exchange_fact_provenance = _safe_dict(facts.get("policy_provenance"))
        exchange_fact_blockers = list(
            dict.fromkeys(
                [
                    item.strip()
                    for item in str(exchange_fact_provenance.get("fallback_reason") or "").split(
                        ","
                    )
                    if item.strip()
                ]
                + [
                    str(
                        _safe_dict(facts.get("entry_instrument_availability")).get("reason") or ""
                    ).strip()
                ]
                + [
                    f"missing_contract_spec:{item}"
                    for item in _safe_list(facts.get("missing_contract_specs"))
                    if str(item).strip()
                ]
            )
        )
        exchange_fact_blockers = [item for item in exchange_fact_blockers if item]
        if facts.get("production_eligible") is not True:
            reasons.append("normal_paper_exchange_facts_ineligible")
            reasons.extend(exchange_fact_blockers)
        if account_equity <= 0 or available_margin <= 0:
            reasons.append("normal_paper_account_incomplete")
        if target_price <= 0:
            reasons.append("normal_paper_mark_price_missing")
        if side_depth <= 0:
            reasons.append("normal_paper_orderbook_depth_missing")
        if leverage_tier_selection.get("production_eligible") is not True:
            reasons.append("normal_paper_leverage_tier_incomplete")
        if leverage_decision.policy_provenance.get("production_eligible") is not True:
            reasons.extend(leverage_decision.reasons)
        if not size_aware_solution_eligible:
            size_reason = str(
                size_aware_solution.get("reason") or "full_risk_size_profitability_not_proven"
            )
            reasons.append(f"normal_paper_size_aware_{size_reason}")
        if not isfinite(expected_net) or expected_net <= 0.0:
            reasons.append("normal_paper_expected_net_not_positive_after_size_cost")
        if training_mode and raw_signal_return <= 0.0:
            reasons.append("normal_paper_training_raw_return_not_positive")
        if training_capacity is not None and not training_capacity["passed"]:
            reasons.append(
                training_capacity.get("block_reason") or "paper_training_review_capacity_full"
            )
        if training_economics is not None and not training_economics["passed"]:
            reasons.append("paper_training_order_value_below_minimum")
        if not isfinite(return_lcb):
            reasons.append("normal_paper_downside_return_missing_after_size_cost")
        elif return_lcb <= 0.0 and not training_mode:
            # Only an ordinary entry can proceed to execution.
            reasons.append("normal_paper_return_lcb_not_positive_after_size_cost")
        if existing_leverage_exceeds_dynamic_limit:
            reasons.append("normal_paper_existing_leverage_exceeds_dynamic_limit")
        if final_notional <= 0:
            reasons.append("normal_paper_notional_zero")
        if minimum_order_notional <= 0.0:
            reasons.append("normal_paper_minimum_order_unknown")
        elif not minimum_order_supported or final_notional + 1e-8 < minimum_order_notional:
            reasons.append("paper_min_order_exceeds_risk_budget")
        if not isfinite(stress_fraction) or stress_fraction <= 0:
            reasons.append("normal_paper_stress_fraction_missing")
        if execution_cost.get("production_eligible") is not True or (
            _safe_float(execution_cost.get("total_pct"), 0.0) <= 0.0
        ):
            reasons.append("normal_paper_execution_cost_incomplete")
        eligible = not reasons and not shadow_only
        generated_at = datetime.now(UTC).isoformat()
        audit_inputs = {
            "account_equity_usdt": account_equity,
            "available_margin_usdt": available_margin,
            "target_price": target_price,
            "side_depth": side_depth,
            "requested_leverage": requested_leverage,
            "model_requested_leverage": model_requested_leverage,
            "model_leverage_is_explicit": model_leverage_is_explicit,
            "dynamic_leverage_limit": dynamic_leverage_limit,
            "existing_position_leverage": existing_position_leverage,
            "model_requested_position_fraction": model_position_fraction,
            "model_position_is_explicit": model_position_is_explicit,
            "model_requested_notional_cap_usdt": model_requested_notional_cap,
            "model_position_cap_applied": model_position_cap_applied,
            "final_leverage": final_leverage,
            "paper_quality_observation_mode": quality_observation,
            "paper_training_entry_mode": training_mode,
            "paper_training_review_capacity": training_capacity,
            "paper_training_order_economics": training_economics,
            "paper_training_shadow_only": training_shadow_only,
            "paper_quality_shadow_only": shadow_only,
            "paper_quality_non_positive_return_lcb": False,
            "paper_quality_observation_leverage_cap": None,
            "drawdown_pressure": round(drawdown_pressure, 8),
            "drawdown_capacity_policy": "portfolio_diagnostic_only",
            "target_notional_usdt": target_notional,
            "minimum_order_notional_usdt": minimum_order_notional,
            "minimum_order_supported": minimum_order_supported,
            "fill_notional_ceiling_usdt": fill_notional_ceiling,
            "estimated_fill_drift_reserve_fraction": fill_drift_reserve_fraction,
            "contract_step_notional_usdt": contract_step_notional,
            "contract_step_fill_reserve_fraction": contract_step_fill_reserve_fraction,
            "final_notional_usdt": final_notional,
            "stressed_loss_fraction": stress_fraction,
            "protection_stop_fraction": protection_stop_fraction,
            "stop_slippage_tail_fraction": stop_slippage_tail,
            "stop_gap_stressed_loss_fraction": stop_gap_stress_fraction,
            "stop_trigger_to_entry_price_ratio": stop_trigger_to_entry_price_ratio,
            "negative_lcb_stress_fraction": negative_lcb_stress_fraction,
            "expected_net_return_pct": expected_net,
            "return_lcb_pct": return_lcb,
            "size_aware_profitability": size_aware_solution,
            "dynamic_take_profit_fraction": dynamic_take_profit,
            "single_trade_risk_fraction_cap": single_trade_risk_fraction,
            "single_trade_risk_budget_usdt": single_trade_risk_budget,
            "portfolio_risk_limit_applied": False,
            "direction_concentration": direction_concentration,
            "concentration_risk_fraction": concentration_risk_fraction,
            "direction_concentration_alert": direction_concentration_alert,
            "direction_concentration_alert_threshold": (
                NORMAL_PAPER_TRADE_DIRECTION_CONCENTRATION_ALERT_THRESHOLD
            ),
            "exchange_risk_facts_blockers": exchange_fact_blockers,
            "exchange_risk_facts_provenance": exchange_fact_provenance,
            "leverage_tier_input_fingerprint": _safe_dict(
                leverage_tier_selection.get("policy_provenance")
            ).get("input_fingerprint"),
        }
        provenance = {
            "source": "normal_paper_account_and_native_exchange_contract",
            "observation_window": "current_normal_paper_entry",
            "sample_count": 1,
            "generated_at": generated_at,
            "strategy_version": NORMAL_PAPER_TRADE_SIZING_VERSION,
            "fallback_reason": "" if eligible else ",".join(dict.fromkeys(reasons)),
            "input_fingerprint": _fingerprint(audit_inputs),
        }
        sizing = {
            "contract_version": NORMAL_PAPER_TRADE_SIZING_VERSION,
            "contract_lifecycle": "normal_paper_trade",
            "execution_scope": "paper_only",
            "production_permission": False,
            "production_eligible": eligible,
            "reason": "normal_paper_risk_size_ready" if eligible else provenance["fallback_reason"],
            "account_equity_usdt": round(account_equity, 8),
            "available_margin_usdt": round(available_margin, 8),
            "position_size_pct": round(
                final_notional / max(available_margin * final_leverage, 1e-12),
                8,
            )
            if eligible
            else 0.0,
            "risk_budget_usdt": round(risk_budget, 8),
            "single_trade_risk_budget_usdt": round(single_trade_risk_budget, 8),
            "portfolio_risk_limit_applied": False,
            "direction_concentration": round(direction_concentration, 8),
            "concentration_risk_fraction": round(concentration_risk_fraction, 8),
            "direction_concentration_alert": direction_concentration_alert,
            "direction_concentration_alert_threshold": round(
                NORMAL_PAPER_TRADE_DIRECTION_CONCENTRATION_ALERT_THRESHOLD,
                8,
            ),
            "current_portfolio_stressed_loss_usdt": round(current_portfolio_risk, 8),
            "planned_stressed_loss_usdt": round(planned_loss, 8),
            "target_notional_usdt": round(target_notional, 8),
            "minimum_order_notional_usdt": round(minimum_order_notional, 8),
            "minimum_order_supported": minimum_order_supported,
            "minimum_order_evidence": minimum_order,
            "fill_notional_ceiling_usdt": round(fill_notional_ceiling, 8),
            "estimated_fill_drift_reserve_fraction": round(
                fill_drift_reserve_fraction,
                8,
            ),
            "contract_step_notional_usdt": round(contract_step_notional, 8),
            "contract_step_fill_reserve_fraction": round(
                contract_step_fill_reserve_fraction,
                8,
            ),
            "model_requested_position_fraction": round(model_position_fraction, 8),
            "model_position_is_explicit": model_position_is_explicit,
            "model_requested_leverage": round(model_requested_leverage, 8),
            "model_leverage_is_explicit": model_leverage_is_explicit,
            "leverage_candidate_cap": round(requested_leverage, 8),
            "model_requested_notional_cap_usdt": round(
                model_requested_notional_cap,
                8,
            ),
            "model_position_cap_applied": model_position_cap_applied,
            "risk_limited_target_notional_usdt": round(risk_limited_notional, 8),
            "model_final_notional_cap_usdt": round(model_final_notional_cap, 8),
            "final_notional_usdt": round(final_notional if eligible else 0.0, 8),
            "final_margin_usdt": round(
                final_notional / final_leverage if eligible else 0.0,
                8,
            ),
            "final_leverage": round(final_leverage if eligible else 1.0, 8),
            "paper_quality_observation_mode": quality_observation,
            "paper_training_entry_mode": training_mode,
            "paper_training_review_capacity": training_capacity,
            "paper_training_order_economics": training_economics,
            "paper_training_shadow_only": training_shadow_only,
            "paper_training_bounded_paper_only": training_mode,
            "paper_quality_shadow_only": shadow_only,
            "paper_quality_non_positive_return_lcb": False,
            "paper_quality_observation_leverage_cap": None,
            "drawdown_pressure": round(drawdown_pressure, 8),
            "drawdown_capacity_policy": "portfolio_diagnostic_only",
            "dynamic_leverage_decision": leverage_decision.to_dict(),
            "existing_position_leverage": (
                round(existing_position_leverage, 8) if existing_position_leverage > 0.0 else None
            ),
            "expected_net_return_pct": round(expected_net, 8),
            "expected_profit_usdt": round(final_notional * expected_net / 100.0, 8)
            if eligible
            else 0.0,
            "shadow_expected_profit_usdt": (
                round(priced_notional * expected_net / 100.0, 8) if shadow_only else None
            ),
            "declared_stop_loss_fraction": round(declared_stop, 8),
            "stressed_loss_fraction": round(stress_fraction, 8),
            "stress_components": {
                "planned_stop_fraction": round(protection_stop_fraction, 8),
                "quote_band_stress_fraction": round(quote_band_stress_fraction, 8),
                "actual_stop_slippage_tail_fraction": round(stop_slippage_tail, 8),
                "stop_gap_stressed_loss_fraction": round(
                    stop_gap_stress_fraction,
                    8,
                ),
                "stop_trigger_to_entry_price_ratio": round(
                    stop_trigger_to_entry_price_ratio,
                    8,
                ),
            },
            "negative_lcb_stress_fraction": round(
                negative_lcb_stress_fraction,
                8,
            ),
            "declared_take_profit_fraction": round(
                declared_take_profit,
                8,
            ),
            "dynamic_take_profit_fraction": round(dynamic_take_profit, 8),
            "paper_profitability_gate_applied": True,
            "size_aware_profitability": size_aware_solution,
            "selection_reason": normal_trade.get("selection_reason"),
            "single_trade_risk_fraction_cap": round(single_trade_risk_fraction, 8),
            "return_lcb_pct": round(return_lcb, 8),
            "execution_cost": execution_cost,
            "portfolio_risk_snapshot": portfolio_snapshot,
            "leverage_tier_selection": leverage_tier_selection,
            "exchange_contract_specs": contract_specs,
            "exchange_risk_facts_blockers": exchange_fact_blockers,
            "exchange_risk_facts_provenance": exchange_fact_provenance,
            "entry_instrument_availability": facts.get("entry_instrument_availability"),
            "missing_contract_specs": facts.get("missing_contract_specs"),
            "audit_inputs": audit_inputs,
            "units": {
                "money": "USDT",
                "returns": "percentage_points",
                "fractions": "decimal_ratio",
                "position_size_pct": "virtual_margin_fraction",
                "notional": "USDT",
            },
            "policy_provenance": provenance,
        }
        if training_mode and execution_cost.get("order_size_complete") is True:
            sizing["training_quote_fingerprint"] = _training_quote_fingerprint(opportunity)
        sizing["policy_provenance"]["contract_fingerprint"] = _fingerprint(sizing)
        raw["profit_risk_sizing"] = sizing
        decision.raw_response = raw
        decision.position_size_pct = sizing["position_size_pct"] if eligible else 0.0
        decision.suggested_leverage = sizing["final_leverage"] if eligible else 1.0
        if eligible:
            decision.stop_loss_pct = protection_stop_fraction
            decision.take_profit_pct = sizing["dynamic_take_profit_fraction"]


def build_portfolio_correlation_context(
    feature_vectors: dict[str, Any],
    positions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build current return correlations for each candidate against open exposure."""

    def sequence(value: Any) -> list[float]:
        raw = value.to_dict() if hasattr(value, "to_dict") else _safe_dict(value)
        prices = [_safe_float(item, float("nan")) for item in _safe_list(raw.get("close_sequence"))]
        usable = [item for item in prices if isfinite(item) and item > 0]
        return [usable[index] / usable[index - 1] - 1.0 for index in range(1, len(usable))]

    def correlation(left: list[float], right: list[float]) -> float | None:
        count = min(len(left), len(right))
        if count < 2:
            return None
        x = left[-count:]
        y = right[-count:]
        x_mean = sum(x) / count
        y_mean = sum(y) / count
        covariance = sum((a - x_mean) * (b - y_mean) for a, b in zip(x, y, strict=True))
        x_scale = sqrt(sum((a - x_mean) ** 2 for a in x))
        y_scale = sqrt(sum((b - y_mean) ** 2 for b in y))
        if x_scale <= 0 or y_scale <= 0:
            return None
        return min(max(covariance / (x_scale * y_scale), -1.0), 1.0)

    features = {normalize_trading_symbol(key): value for key, value in feature_vectors.items()}
    result: dict[str, Any] = {}
    for candidate_symbol, candidate_feature in features.items():
        candidate_returns = sequence(candidate_feature)
        for candidate_side, candidate_sign in (("long", 1.0), ("short", -1.0)):
            weighted = 0.0
            total_weight = 0.0
            rows: list[dict[str, Any]] = []
            for position in positions:
                position_symbol = normalize_trading_symbol(position.get("symbol"))
                position_feature = features.get(position_symbol)
                corr = (
                    correlation(candidate_returns, sequence(position_feature))
                    if position_feature
                    else None
                )
                notional, _valuation = _position_notional(_safe_dict(position), {})
                position_sign = 1.0 if str(position.get("side") or "").lower() == "long" else -1.0
                if corr is None or notional <= 0:
                    continue
                adverse = max(corr * candidate_sign * position_sign, 0.0)
                weighted += adverse * notional
                total_weight += notional
                rows.append(
                    {
                        "symbol": position_symbol,
                        "price_return_correlation": round(corr, 8),
                        "exposure_adverse_correlation": round(adverse, 8),
                        "notional_weight_usdt": round(notional, 8),
                    }
                )
            result[f"{candidate_symbol}|{candidate_side}"] = {
                "weighted_adverse_correlation": round(weighted / total_weight, 8)
                if total_weight > 0
                else None,
                "matched_position_count": len(rows),
                "positions": rows,
            }
    return result
