"""Single execution contract for every new OKX paper strategy trade."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from datetime import UTC, datetime
from math import isclose, isfinite
from typing import Any

from ai_brain.base_model import DecisionOutput

NORMAL_PAPER_TRADE_VERSION = "2026-11-27.normal-paper-strategy-trade.v28"
NORMAL_PAPER_SIDE_SELECTION_POLICY = "2026-12-28.validated-entry-shadow-training.v5"
NORMAL_PAPER_TRADE_SIZING_VERSION = "2026-11-27.normal-paper-dynamic-risk.v18"
HISTORICAL_NORMAL_PAPER_TRADE_SIZING_VERSIONS = frozenset(
    {
        "2026-11-22.normal-paper-dynamic-risk.v17",
        "2026-11-22.normal-paper-dynamic-risk.v16",
        "2026-11-20.normal-paper-dynamic-risk.v15",
        "2026-11-19.normal-paper-dynamic-risk.v14",
        "2026-11-19.normal-paper-dynamic-risk.v13",
        "2026-11-14.normal-paper-dynamic-risk.v12",
        "2026-10-30.normal-paper-dynamic-risk.v11",
        "2026-10-20.normal-paper-dynamic-risk.v10",
        "2026-10-14.normal-paper-dynamic-risk.v9",
        "2026-10-10.normal-paper-dynamic-risk.v8",
        "2026-08-25.normal-paper-dynamic-risk.v5",
        "2026-10-07.normal-paper-dynamic-risk.v6",
        "2026-10-09.normal-paper-dynamic-risk.v7",
    }
)
NORMAL_PAPER_ORDER_IDENTITY_VERSION = "2026-07-29.normal-paper-order-identity.v1"
NORMAL_PAPER_CLIENT_ORDER_ID_PREFIX = "BBNP"
HISTORICAL_NORMAL_PAPER_TRADE_VERSIONS = frozenset(
    {
        "2026-11-22.normal-paper-strategy-trade.v27",
        "2026-11-22.normal-paper-strategy-trade.v26",
        "2026-11-21.normal-paper-strategy-trade.v25",
        "2026-11-17.normal-paper-strategy-trade.v24",
        "2026-11-14.normal-paper-strategy-trade.v23",
        "2026-10-31.normal-paper-strategy-trade.v22",
        "2026-10-30.normal-paper-strategy-trade.v21",
        "2026-10-21.normal-paper-strategy-trade.v20",
        "2026-10-21.normal-paper-strategy-trade.v19",
        "2026-10-20.normal-paper-strategy-trade.v18",
        "2026-10-14.normal-paper-strategy-trade.v17",
        "2026-10-10.normal-paper-strategy-trade.v16",
        "2026-10-09.normal-paper-strategy-trade.v15",
        "2026-09-26.normal-paper-strategy-trade.v14",
        "2026-09-26.normal-paper-strategy-trade.v13",
        "2026-09-19.normal-paper-strategy-trade.v12",
        "2026-09-19.normal-paper-strategy-trade.v11",
        "2026-09-18.normal-paper-strategy-trade.v10",
        "2026-09-17.normal-paper-strategy-trade.v9",
        "2026-08-25.normal-paper-strategy-trade.v8",
        "2026-08-21.normal-paper-strategy-trade.v7",
        "2026-08-19.normal-paper-strategy-trade.v6",
        "2026-07-29.normal-paper-strategy-trade.v5",
        "2026-07-28.normal-paper-strategy-trade.v4",
        "2026-07-28.normal-paper-strategy-trade.v3",
        "2026-07-27.normal-paper-strategy-trade.v2",
        "2026-07-22.normal-paper-trade.v1",
    }
)
NORMAL_PAPER_TRADE_SELECTION_REASONS = {
    "strategy_edge_selected",
    "paper_quality_observation",
    "paper_training_entry",
}
# Quality observations and paper-training candidates are learning evidence,
# never order authorization. Only a historically fee-after-validated edge may
# create a new normal paper order.
NORMAL_PAPER_TRADE_NEW_ENTRY_SELECTION_REASONS = frozenset({"strategy_edge_selected"})
# Retain the training budget for shadow comparisons and previously filled orders.
PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION = 0.001
NORMAL_PAPER_TRADE_MAX_SINGLE_TRADE_RISK_FRACTION = 0.005
# Persisted training fills retain these caps for settlement only.
HISTORICAL_PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION = 0.0001
HISTORICAL_PAPER_TRAINING_PORTFOLIO_RISK_FRACTION = 0.0003
HISTORICAL_SHARED_RISK_PAPER_TRAINING_VERSIONS = frozenset(
    {
        "2026-11-14.normal-paper-strategy-trade.v23",
        "2026-11-17.normal-paper-strategy-trade.v24",
        "2026-11-21.normal-paper-strategy-trade.v25",
        "2026-11-22.normal-paper-strategy-trade.v26",
        "2026-11-22.normal-paper-strategy-trade.v27",
    }
)
NORMAL_PAPER_TRADE_MAX_QUALITY_OBSERVATION_LOSS_PROBABILITY = 0.60
NORMAL_PAPER_TRADE_DIRECTION_CONCENTRATION_ALERT_THRESHOLD = 0.80
NORMAL_PAPER_TRADE_LEVERAGE_POLICY = "dynamic_risk_and_okx_tier"
NORMAL_PAPER_TRADE_MIN_FILL_DRIFT_RESERVE_FRACTION = 0.0025
# Training positions consume the same review capacity as validated positions.
# Twelve groups stay below the medium-load review tier (13 groups), so the
# base review batch is unchanged and the urgent-exit batch (14 groups per
# round) can still cover every open position in a single round.
PAPER_TRAINING_REVIEW_GROUP_LIMIT = 12
PAPER_TRAINING_MIN_EXPECTED_PROFIT_USDT = 0.10
# Scaled with the training risk budget (0.1% vs the ordinary 0.5%) so the
# absolute review floor keeps the same proportion of a training stop.
PAPER_TRAINING_BOUNDED_MIN_EXPECTED_PROFIT_USDT = 0.04
PAPER_TRAINING_MIN_EXPECTED_PROFIT_TO_STRESS = 0.10
# A training position targets at least this many stop distances, so a win
# pays for more than one loss and the progressive profit lock has a real
# span between one stop distance and the target.
PAPER_TRAINING_TAKE_PROFIT_STOP_MULTIPLE = 1.5


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _float(value: Any, default: float | None = 0.0) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if isfinite(number) else default


def paper_shadow_entry_blocker(raw_response: Any) -> str | None:
    """Identify observation-only entries even on a queued, previously approved plan."""
    raw = _dict(raw_response)
    contract = _dict(raw.get("normal_paper_trade"))
    sizing = _dict(raw.get("profit_risk_sizing"))
    selection = _dict(raw.get("paper_trade_selection"))
    if (
        contract.get("selection_reason") == "paper_training_entry"
        or selection.get("selection_reason") == "paper_training_entry"
        or contract.get("paper_training_only") is True
        or sizing.get("paper_training_entry_mode") is True
        or sizing.get("paper_training_shadow_only") is True
        or sizing.get("contract_lifecycle") == "paper_training"
        or _dict(raw.get("paper_training"))
    ):
        return "normal_paper_trade_training_shadow_only"
    if (
        contract.get("selection_reason") == "paper_quality_observation"
        or selection.get("selection_reason") == "paper_quality_observation"
        or contract.get("paper_quality_observation_only") is True
        or sizing.get("paper_quality_shadow_only") is True
    ):
        return "normal_paper_trade_quality_observation_shadow_only"
    return None


def normal_paper_current_return_ready(expected_net: Any, downside_return: Any) -> bool:
    """A loss quantile is sizing evidence, not a confidence bound on the mean."""
    expected = _float(expected_net, None)
    downside = _float(downside_return, None)
    return expected is not None and expected > 0.0 and downside is not None


def normal_paper_entry_return_ready(expected_net: Any, downside_return: Any) -> bool:
    """Require both fee-after return estimates to be positive before submission."""

    expected = _float(expected_net, None)
    downside = _float(downside_return, None)
    return expected is not None and expected > 0.0 and downside is not None and downside > 0.0


def paper_training_order_economics(
    notional: float,
    expected_net_return_pct: float,
    stressed_loss_fraction: float,
    *,
    minimum_profit_usdt: float | None = None,
) -> dict[str, Any]:
    """Require training orders to justify an additional position to review.

    The absolute floor keeps an order worth reviewing at all.  The
    profit-to-stress ratio is size invariant (expected_net_return_pct /
    stressed_loss_fraction), so requiring it here rejects a whole signal
    class regardless of size and starves the training channel of every
    sample; it is reported for audit but does not gate the order.
    """

    expected_profit = notional * expected_net_return_pct / 100.0
    stressed_loss = notional * stressed_loss_fraction
    stress_ratio_profit = stressed_loss * PAPER_TRAINING_MIN_EXPECTED_PROFIT_TO_STRESS
    minimum_profit = (
        PAPER_TRAINING_MIN_EXPECTED_PROFIT_USDT
        if minimum_profit_usdt is None
        else max(float(minimum_profit_usdt), 0.0)
    )
    return {
        "expected_profit_usdt": round(expected_profit, 8),
        "minimum_expected_profit_usdt": round(minimum_profit, 8),
        "stress_ratio_reference_profit_usdt": round(stress_ratio_profit, 8),
        "expected_profit_to_stress": (
            round(expected_profit / stressed_loss, 8) if stressed_loss > 0.0 else None
        ),
        "stressed_loss_usdt": round(stressed_loss, 8),
        "passed": isfinite(expected_profit)
        and isfinite(stressed_loss)
        and stressed_loss > 0.0
        and expected_profit + 1e-8 >= minimum_profit,
    }


def _quality_permissions_ready(value: Any) -> bool:
    """Require historical fee-after evidence before ordinary paper execution."""

    permissions = _dict(value)
    if not permissions:
        return False
    for source, permission in permissions.items():
        if not str(source).strip() or not isinstance(permission, dict):
            return False
        if permission.get("paper_execution_permission") is not True:
            return False
        evidence = _dict(permission.get("paper_execution_evidence"))
        sample_count = _float(evidence.get("sample_count"), 0.0) or 0.0
        average_return = _float(evidence.get("average_return"), None)
        return_lcb = _float(evidence.get("return_lcb"), None)
        profit_factor = _float(evidence.get("profit_factor"), None)
        break_even = _dict(permission.get("break_even_contract"))
        if (
            sample_count <= 0.0
            or average_return is None
            or average_return <= 0.0
            or return_lcb is None
            or return_lcb <= 0.0
            or any(
                break_even.get(key) is not True
                for key in (
                    "average_return_above_zero",
                    "return_lcb_above_zero",
                    "profit_factor_above_one",
                )
            )
            or evidence.get("profit_factor_above_break_even") is not True
            or (evidence.get("profit_factor") is not None and profit_factor is None)
            or (profit_factor is not None and profit_factor <= 1.0)
        ):
            return False
    return True


def _quality_permissions_well_formed(value: Any) -> bool:
    permissions = _dict(value)
    return bool(permissions) and all(
        str(source).strip()
        and isinstance(permission, dict)
        and permission.get("paper_execution_permission") in {True, False}
        for source, permission in permissions.items()
    )


def _fingerprint(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def normal_paper_client_order_id(decision_id: Any) -> str:
    """Return the stable OKX client id for one persisted normal-paper decision."""

    try:
        normalized_id = int(decision_id or 0)
    except (TypeError, ValueError):
        return ""
    if normalized_id <= 0:
        return ""
    return f"{NORMAL_PAPER_CLIENT_ORDER_ID_PREFIX}{normalized_id}"


def normal_paper_decision_id_from_client_order_id(value: Any) -> int | None:
    """Recover a normal-paper decision id from an OKX client order id."""

    client_order_id = str(value or "").strip().upper()
    if not client_order_id.startswith(NORMAL_PAPER_CLIENT_ORDER_ID_PREFIX):
        return None
    raw_decision_id = client_order_id[len(NORMAL_PAPER_CLIENT_ORDER_ID_PREFIX) :]
    # The passive entry leg appends exactly one P to the canonical decision id.
    if raw_decision_id.endswith("P"):
        raw_decision_id = raw_decision_id[:-1]
    if not raw_decision_id.isdigit():
        return None
    decision_id = int(raw_decision_id)
    return decision_id if decision_id > 0 else None


def normalize_normal_paper_contract(value: Any) -> dict[str, Any]:
    """Map current or historical envelopes to one analysis protocol.

    The returned object is an analysis/training projection. It is never an
    authorization envelope for a new order. Raw historical fields remain
    available under ``source_*`` keys so settlement and training stay
    auditable while all downstream calculations consume one normalized shape.
    """

    contract = _dict(value)
    version = str(contract.get("version") or "").strip()
    if not version:
        return {}
    if version == NORMAL_PAPER_TRADE_VERSION:
        normalized = dict(contract)
        normalized.update(
            {
                "canonical_protocol_version": NORMAL_PAPER_TRADE_VERSION,
                "protocol_state": "current",
                "source_version": version,
                "production_permission": False,
            }
        )
        return normalized
    if version not in HISTORICAL_NORMAL_PAPER_TRADE_VERSIONS:
        return {}

    expected = _float(
        contract.get("expected_net_return_pct"),
        _float(contract.get("expected_return_pct"), 0.0),
    )
    objective = _float(
        contract.get("objective_net_return_pct"),
        _float(contract.get("return_lcb_pct"), 0.0),
    )
    loss_probability = _float(
        contract.get("loss_probability"),
        _float(contract.get("server_profit_loss_probability"), 1.0),
    )
    route_kind = str(
        contract.get("selection_reason") or contract.get("route_kind") or "historical_normalized"
    ).strip()
    observation = bool(
        contract.get("paper_quality_observation_only") is True
        or route_kind == "paper_quality_observation"
        or (objective is not None and objective <= 0.0)
    )
    source_selection_reason = str(contract.get("selection_reason") or "").strip()
    selection_reason = (
        source_selection_reason
        if source_selection_reason in NORMAL_PAPER_TRADE_SELECTION_REASONS
        else "paper_quality_observation"
        if observation
        else "strategy_edge_selected"
    )
    normalized = {
        "canonical_protocol_version": NORMAL_PAPER_TRADE_VERSION,
        "protocol_state": "historical_normalized",
        "source_version": version,
        "source_contract": deepcopy(contract),
        "version": NORMAL_PAPER_TRADE_VERSION,
        "authorized": False,
        "trade_mode": "paper",
        "execution_scope": "paper_only",
        "entry_type": "normal_strategy_trade",
        "trade_kind": "normal_strategy_trade",
        "production_permission": False,
        "decision_authority": str(
            contract.get("decision_authority")
            or (
                "ensemble"
                if contract.get("order_creation_owner") == "ensemble_trader_unified_decision"
                else "historical"
            )
        ),
        "selection_reason": selection_reason,
        "historical_selection_reason": route_kind,
        "symbol": str(contract.get("symbol") or ""),
        "side": str(contract.get("side") or "").lower(),
        "prediction_horizon_minutes": _float(
            contract.get("prediction_horizon_minutes"),
            0.0,
        ),
        "valid_for_seconds": _float(
            contract.get("valid_for_seconds"),
            0.0,
        ),
        "expected_net_return_pct": expected,
        "objective_net_return_pct": objective,
        "loss_probability": loss_probability,
        "quant_evidence_families": list(contract.get("quant_evidence_families") or []),
        "strong_expert_opposition": bool(contract.get("strong_expert_opposition") is True),
        # Historical caps are preserved only inside source_contract. The
        # canonical projection must not carry old micro-sizing into new logic.
        "single_trade_risk_fraction_cap": NORMAL_PAPER_TRADE_MAX_SINGLE_TRADE_RISK_FRACTION,
        "paper_quality_mode": ("quality_observation" if observation else "validated"),
        "paper_quality_observation_only": observation,
        "quality_observation_reasons": list(
            contract.get("quality_observation_reasons")
            or contract.get("paper_quality_observation_reasons")
            or []
        ),
        "risk_override_permission": False,
        "uses_shared_order_pipeline": True,
        "uses_shared_position_ledger": True,
        "continuous_training_after_trusted_settlement": True,
        "migration_status": "normalized_historical",
    }
    return normalized


def historical_normalized_contract_reasons(value: Any) -> list[str]:
    """Validate the normalized shape used by historical analysis/settlement."""

    normalized = normalize_normal_paper_contract(value)
    if not normalized:
        return ["normal_paper_trade_contract_not_normalizable"]
    if normalized.get("protocol_state") != "historical_normalized":
        return ["normal_paper_trade_historical_state_invalid"]
    reasons: list[str] = []
    if not normalized.get("symbol"):
        reasons.append("normal_paper_trade_symbol_missing")
    if normalized.get("side") not in {"long", "short"}:
        reasons.append("normal_paper_trade_side_missing")
    if normalized.get("execution_scope") != "paper_only":
        reasons.append("normal_paper_trade_scope_invalid")
    return list(dict.fromkeys(reasons))


def attach_normal_paper_order_identity(
    decision: DecisionOutput,
    *,
    model_mode: str,
    decision_id: Any,
) -> dict[str, Any]:
    """Attach an exchange-recoverable identity after the decision row exists."""

    if str(model_mode or "").lower() != "paper" or not decision.is_entry:
        return {}
    raw = dict(_dict(decision.raw_response))
    contract = _dict(raw.get("normal_paper_trade"))
    if normal_paper_entry_contract_reasons(contract):
        return {}
    client_order_id = normal_paper_client_order_id(decision_id)
    if not client_order_id:
        return {}
    identity = {
        "version": NORMAL_PAPER_ORDER_IDENTITY_VERSION,
        "decision_id": int(decision_id),
        "client_order_id": client_order_id,
        "execution_scope": "paper_only",
        "entry_type": "normal_strategy_trade",
        "production_permission": False,
        "normal_trade_contract_fingerprint": contract.get("contract_fingerprint"),
    }
    raw["normal_paper_order_identity"] = identity
    decision.raw_response = raw
    return identity


def normal_paper_order_identity_reasons(
    value: Any,
    *,
    decision_id: Any,
    contract: Any,
    allow_confirmed_fill_recovery: bool = False,
) -> list[str]:
    """Validate an order identity for a new submission or confirmed fill recovery."""

    identity = _dict(value)
    normal_contract = _dict(contract)
    expected_client_id = normal_paper_client_order_id(decision_id)
    reasons: list[str] = []
    if identity.get("version") != NORMAL_PAPER_ORDER_IDENTITY_VERSION:
        reasons.append("normal_paper_order_identity_version_invalid")
    try:
        identity_decision_id = int(identity.get("decision_id") or 0)
        expected_decision_id = int(decision_id or 0)
    except (TypeError, ValueError):
        identity_decision_id = 0
        expected_decision_id = 0
    if expected_decision_id <= 0 or identity_decision_id != expected_decision_id:
        reasons.append("normal_paper_order_identity_decision_mismatch")
    if not expected_client_id or identity.get("client_order_id") != expected_client_id:
        reasons.append("normal_paper_order_identity_client_id_invalid")
    if identity.get("execution_scope") != "paper_only":
        reasons.append("normal_paper_order_identity_scope_invalid")
    if identity.get("entry_type") != "normal_strategy_trade":
        reasons.append("normal_paper_order_identity_entry_type_invalid")
    if identity.get("production_permission") is not False:
        reasons.append("normal_paper_order_identity_production_permission_invalid")
    current = normal_contract.get("version") == NORMAL_PAPER_TRADE_VERSION
    identity_contract_reasons = (
        normal_paper_settlement_contract_reasons(normal_contract)
        if allow_confirmed_fill_recovery or not current
        else normal_paper_entry_contract_reasons(normal_contract)
    )
    if identity_contract_reasons:
        reasons.append("normal_paper_order_identity_trade_contract_invalid")
    submitted = identity.get("normal_trade_contract_fingerprint")
    # A later quote can change the stored contract, but never excuses damage to
    # that contract, an absent identity, or a mismatch on a new submission.
    reconciliation = _dict(normal_contract.get("reconciliation"))
    repriced = (
        allow_confirmed_fill_recovery
        and current
        and normal_contract.get("authorized") is True
        # Previously submitted training orders may have been repriced before a fill.
        and normal_contract.get("selection_reason")
        in {"strategy_edge_selected", "paper_training_entry"}
        and reconciliation.get("source") == "opportunity_score"
        and reconciliation.get("status") == "authorized"
        and isinstance(submitted, str)
        and len(submitted) == 64
        and all(c in "0123456789abcdef" for c in submitted)
    )
    if not submitted or (submitted != normal_contract.get("contract_fingerprint") and not repriced):
        reasons.append("normal_paper_order_identity_contract_mismatch")
    return list(dict.fromkeys(reasons))


def _contract_fingerprint_payload(contract: dict[str, Any]) -> dict[str, Any]:
    payload = {
        key: contract.get(key)
        for key in (
            "version",
            "authorized",
            "trade_mode",
            "execution_scope",
            "entry_type",
            "trade_kind",
            "production_permission",
            "decision_authority",
            "selection_reason",
            "symbol",
            "side",
            "prediction_horizon_minutes",
            "valid_for_seconds",
            "expected_net_return_pct",
            "current_raw_expected_return_pct",
            "direction_objective_net_return_pct",
            "objective_net_return_pct",
            "current_edge_validated",
            "loss_probability",
            "quant_evidence_families",
            "strong_expert_opposition",
            "single_trade_risk_fraction_cap",
            "portfolio_risk_fraction_cap",
            "leverage_policy",
            "model_leverage_role",
            "uses_shared_order_pipeline",
            "uses_shared_position_ledger",
            "continuous_training_after_trusted_settlement",
            "risk_override_permission",
            "quant_quality_permissions",
            "paper_quality_mode",
            "paper_quality_observation_only",
            "quality_observation_reasons",
            "paper_training_only",
            "paper_training_reasons",
            "recent_side_loss_guard",
        )
    }
    return payload


def select_normal_paper_trade_side(
    support_by_side: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    """Rank validated orders first; a selected training candidate is for observation only."""

    by_side = {side: dict(_dict(_dict(support_by_side).get(side))) for side in ("long", "short")}
    for support in by_side.values():
        expected_net = _float(support.get("expected_net_return_pct"), None)
        objective_net = _float(support.get("objective_net_return_pct"), None)
        reasons = [
            str(reason) for reason in support.get("blocking_reasons") or [] if str(reason).strip()
        ]
        if support.get("eligible") is not True:
            reason = str(support.get("reason") or "").strip()
            if reason:
                reasons.append(reason)
        if expected_net is None or expected_net <= 0.0:
            reasons.append("direction_support_expected_net_not_positive")
        if objective_net is None:
            reasons.append("direction_support_objective_net_missing")
        elif objective_net <= 0:
            reasons.append("direction_support_risk_adjusted_return_not_positive")
        if not support.get("quant_evidence_families"):
            if not support.get("quant_family_summaries"):
                reasons.append("direction_support_quant_evidence_missing")
            elif expected_net is None or expected_net <= 0.0:
                reasons.append("direction_support_expected_net_not_positive")
            else:
                reasons.append("direction_support_quant_family_conflict")
        if support.get("execution_cost_complete") is False:
            reasons.append("direction_support_execution_cost_incomplete")
        horizon = _float(support.get("prediction_horizon_minutes"), None)
        if horizon is None or horizon <= 0.0:
            reasons.append("direction_support_prediction_horizon_missing")
        if support.get("strong_expert_opposition") is True:
            reasons.append("direction_support_strong_expert_opposition")
        support["blocking_reasons"] = list(dict.fromkeys(reasons))
    candidates: list[dict[str, Any]] = []
    for side, support in by_side.items():
        if support.get("eligible") is not True:
            continue
        expected_net = _float(support.get("expected_net_return_pct"), None)
        objective_net = _float(support.get("objective_net_return_pct"), None)
        quality_permissions = _dict(support.get("quant_quality_permissions"))
        quality_permission_ready = _quality_permissions_ready(quality_permissions)
        quality_permission_denied = bool(quality_permissions and not quality_permission_ready)
        observation_only = support.get("paper_quality_observation_only") is True
        loss_probability = _float(support.get("loss_probability"), 1.0)
        raw_expected = _float(
            support.get("raw_expected_return_pct"),
            expected_net,
        )
        current_edge = bool(
            support.get("current_edge_validated") is True
            and normal_paper_current_return_ready(expected_net, objective_net)
        )
        ordinary_return_ready = normal_paper_entry_return_ready(
            expected_net,
            objective_net,
        )
        families = sorted(
            {
                str(item).strip()
                for item in support.get("quant_evidence_families") or []
                if str(item).strip()
            }
        )
        training_candidate = bool(
            current_edge
            and _quality_permissions_well_formed(quality_permissions)
            and expected_net is not None
            and expected_net > 0.0
            and ordinary_return_ready
            and raw_expected is not None
            and raw_expected > 0.0
            and 0.0
            <= loss_probability
            <= NORMAL_PAPER_TRADE_MAX_QUALITY_OBSERVATION_LOSS_PROBABILITY
            and not support["blocking_reasons"]
            and support.get("strong_expert_opposition") is not True
            and (
                observation_only
                or quality_permission_denied
                or support.get("paper_training_only") is True
            )
        )
        if (
            training_candidate
            and _dict(support.get("recent_side_loss_guard")).get("blocked") is True
        ):
            support["eligible"] = False
            support["reason"] = "direction_support_recent_side_loss"
            support["blocking_reasons"].append(support["reason"])
            training_candidate = False
        validated_edge = bool(
            current_edge
            and ordinary_return_ready
            and expected_net is not None
            and expected_net > 0.0
            and not support["blocking_reasons"]
            and loss_probability is not None
            and 0.0
            <= loss_probability
            <= NORMAL_PAPER_TRADE_MAX_QUALITY_OBSERVATION_LOSS_PROBABILITY
            and support.get("strong_expert_opposition") is not True
            and support.get("paper_training_only") is not True
            and not observation_only
            and quality_permission_ready
        )
        training_edge = training_candidate and not validated_edge
        if validated_edge or training_edge:
            selection_reason = (
                "strategy_edge_selected" if validated_edge else "paper_training_entry"
            )
            selected_support = dict(support)
            if selection_reason == "paper_training_entry":
                selected_support.update(
                    {
                        "paper_training_only": True,
                        "paper_training_reasons": [
                            *(support.get("paper_training_reasons") or []),
                            *(
                                ["historical_quality_gate_is_observation_only"]
                                if observation_only or quality_permission_denied
                                else []
                            ),
                            "current_directional_evidence_is_training_eligible",
                        ],
                    }
                )
            candidates.append(
                {
                    "side": side,
                    "support": selected_support,
                    "expected_net_return_pct": expected_net,
                    "objective_net_return_pct": objective_net,
                    "loss_probability": loss_probability,
                    "quant_evidence_families": families,
                    "selection_reason": selection_reason,
                    "quality_permission_ready": quality_permission_ready,
                }
            )

    candidates.sort(
        key=lambda item: (
            item["selection_reason"] == "strategy_edge_selected",
            # Compare equally scoped candidates by verified quality before
            # allowing an uncalibrated model's larger prediction to dominate.
            item["quality_permission_ready"],
            float(item["expected_net_return_pct"])
            if item["expected_net_return_pct"] is not None
            else float("-inf"),
            float(item["objective_net_return_pct"])
            if item["objective_net_return_pct"] is not None
            else float("-inf"),
            len(item["quant_evidence_families"]),
            -float(item["loss_probability"]),
        ),
        reverse=True,
    )
    selected = candidates[0] if candidates else None
    if len(candidates) > 1:
        first = candidates[0]
        second = candidates[1]
        first_expected = first["expected_net_return_pct"]
        second_expected = second["expected_net_return_pct"]
        first_objective = first["objective_net_return_pct"]
        second_objective = second["objective_net_return_pct"]
        if (
            first["selection_reason"] == second["selection_reason"]
            and first["quality_permission_ready"] == second["quality_permission_ready"]
            and first_expected is not None
            and second_expected is not None
            and first_objective is not None
            and second_objective is not None
            and isclose(first_expected, second_expected, abs_tol=1e-12)
            and isclose(first_objective, second_objective, abs_tol=1e-12)
        ):
            selected = None

    # Rejected alternatives do not block the selected direction. Keep their
    # reasons in the per-side diagnostics below.
    diagnostic_supports = [selected["support"]] if selected else by_side.values()
    blocking_reasons = list(
        dict.fromkeys(
            str(reason)
            for support in diagnostic_supports
            for reason in support.get("blocking_reasons") or []
            if str(reason).strip()
        )
    )
    quality_gate_reasons = {
        "model_fee_after_objective_not_positive",
        "direction_support_expected_net_not_positive",
        "direction_support_risk_adjusted_return_not_positive",
        "direction_support_objective_net_not_positive",
        "direction_support_objective_net_missing",
        "direction_support_quality_observation_loss_probability_too_high",
        "direction_support_quant_family_conflict",
        "direction_support_strong_expert_opposition",
        "direction_support_recent_side_loss",
    }
    evidence_reasons = {
        "model_fee_after_objective_missing",
        "direction_support_loss_probability_missing",
        "direction_support_execution_cost_incomplete",
        "direction_support_quant_evidence_missing",
        "direction_support_prediction_horizon_missing",
    }
    # An early fee-after rejection skips downstream evidence collection on
    # that side only. Keep the full per-side reasons for audit.
    early_rejection = "model_fee_after_objective_not_positive"
    diagnostic_reasons = {
        str(reason)
        for support in diagnostic_supports
        for reason in (
            [early_rejection]
            if support.get("reason") == early_rejection
            else support.get("blocking_reasons") or []
        )
        if str(reason).strip()
    }
    if selected and selected["selection_reason"] == "paper_training_entry":
        diagnostic_status = "shadow_training"
        blocking_category = "profit_gate"
        blocking_reasons.append("normal_paper_trade_training_shadow_only")
    elif selected:
        diagnostic_status = "selected"
        blocking_category = "none"
    elif diagnostic_reasons and diagnostic_reasons.issubset(quality_gate_reasons):
        diagnostic_status = "profit_gate_blocked"
        blocking_category = "profit_gate"
    elif diagnostic_reasons & evidence_reasons:
        diagnostic_status = "evidence_blocked"
        blocking_category = "evidence"
    elif blocking_reasons:
        diagnostic_status = "direction_blocked"
        blocking_category = "direction"
    else:
        diagnostic_status = "no_candidate"
        blocking_category = "unknown"

    return {
        "version": NORMAL_PAPER_TRADE_VERSION,
        "selection_policy": NORMAL_PAPER_SIDE_SELECTION_POLICY,
        "selected": bool(selected),
        "selected_side": selected["side"] if selected else "neutral",
        "selection_reason": selected["selection_reason"] if selected else "no_direction",
        "selected_support": dict(selected["support"]) if selected else {},
        "eligible_side_count": len(candidates),
        "quality_permission_ready_by_side": {
            side: _quality_permissions_ready(support.get("quant_quality_permissions"))
            for side, support in by_side.items()
        },
        "by_side": by_side,
        "blocking_reasons": blocking_reasons,
        "blocking_reasons_by_side": {
            side: list(
                dict.fromkeys(
                    str(reason)
                    for reason in support.get("blocking_reasons") or []
                    if str(reason).strip()
                )
            )
            for side, support in by_side.items()
        },
        "blocking_category": blocking_category,
        "diagnostic_status": diagnostic_status,
        "production_permission": False,
    }


def build_normal_paper_trade_contract(
    *,
    symbol: str,
    side: str,
    selection_reason: str,
    direction_support: dict[str, Any],
    decision_authority: str = "ensemble",
) -> dict[str, Any]:
    """Build the only contract that can authorize a new paper strategy entry."""

    normalized_side = str(side or "").lower()
    support = _dict(direction_support)
    horizon = _float(support.get("prediction_horizon_minutes"), 0.0) or 0.0
    expected_net = _float(support.get("expected_net_return_pct"), None)
    objective_net = _float(support.get("objective_net_return_pct"), None)
    source_quality_permissions = _dict(support.get("quant_quality_permissions"))
    quality_permissions = {
        str(source): deepcopy(permission)
        for source, permission in source_quality_permissions.items()
        if str(source).strip() and isinstance(permission, dict)
    }
    current_edge_signal = support.get("current_edge_validated")
    if current_edge_signal is None:
        current_edge_signal = not bool(support.get("paper_quality_observation_only"))
    current_edge_validated = bool(
        current_edge_signal is True
        and normal_paper_current_return_ready(expected_net, objective_net)
        and support.get("strong_expert_opposition") is not True
    )
    quality_observation_only = bool(
        not current_edge_validated
        and (
            support.get("paper_quality_observation_only") is True
            or any(
                permission.get("paper_execution_permission") is not True
                for permission in quality_permissions.values()
            )
        )
    )
    if current_edge_validated:
        quality_observation_only = False
    paper_training_only = selection_reason == "paper_training_entry"
    if paper_training_only:
        # Training entries are explicit current-evidence observations, not the
        # older unauthorized quality-observation envelope.
        quality_observation_only = False
    current_raw_expected = _float(support.get("raw_expected_return_pct"), None)
    paper_training_reasons = sorted(
        {
            str(reason)
            for reason in (support.get("paper_training_reasons") or [])
            if str(reason).strip()
        }
    )
    if paper_training_only and not paper_training_reasons:
        paper_training_reasons = [
            "historical_quality_gate_is_observation_only",
            "current_directional_evidence_is_training_eligible",
        ]
    quality_observation_reasons = sorted(
        {
            str(reason)
            for reason in (support.get("paper_quality_observation_reasons") or [])
            if str(reason).strip()
        }
    )
    loss_probability = _float(support.get("loss_probability"), None)
    if (
        normalized_side not in {"long", "short"}
        or selection_reason not in NORMAL_PAPER_TRADE_SELECTION_REASONS
        or support.get("eligible") is not True
        or bool(support.get("blocking_reasons"))
        or support.get("selected_side") != normalized_side
        or horizon <= 0.0
        or expected_net is None
        or expected_net <= 0.0
        or (paper_training_only and (current_raw_expected is None or current_raw_expected <= 0.0))
        or objective_net is None
        or (
            selection_reason != "paper_quality_observation"
            and not normal_paper_entry_return_ready(
                expected_net,
                objective_net,
            )
        )
        or (
            paper_training_only
            and _dict(support.get("recent_side_loss_guard")).get("blocked") is True
        )
        or loss_probability is None
        or not 0.0
        <= loss_probability
        <= NORMAL_PAPER_TRADE_MAX_QUALITY_OBSERVATION_LOSS_PROBABILITY
        or not _quality_permissions_well_formed(quality_permissions)
        or (
            selection_reason == "strategy_edge_selected"
            and (
                not current_edge_validated
                or not _quality_permissions_ready(source_quality_permissions)
                or support.get("paper_quality_observation_only") is True
                or support.get("paper_training_only") is True
                or support.get("execution_cost_complete") is False
                or not support.get("quant_evidence_families")
            )
        )
        or (
            selection_reason == "paper_quality_observation"
            and (
                not quality_observation_only
                or not quality_observation_reasons
                or loss_probability is None
                or loss_probability > NORMAL_PAPER_TRADE_MAX_QUALITY_OBSERVATION_LOSS_PROBABILITY
            )
        )
        or (
            paper_training_only
            and (
                not paper_training_reasons
                or loss_probability is None
                or loss_probability > NORMAL_PAPER_TRADE_MAX_QUALITY_OBSERVATION_LOSS_PROBABILITY
                or support.get("paper_training_only") is not True
                or not support.get("quant_evidence_families")
                or (
                    int(support.get("aligned_expert_count") or 0) < 2
                    and _float(support.get("raw_expected_return_pct"), 0.0) <= 0.0
                )
                or support.get("strong_expert_opposition") is True
            )
        )
    ):
        return {}

    is_new_entry_authorized = bool(
        selection_reason in NORMAL_PAPER_TRADE_NEW_ENTRY_SELECTION_REASONS
    )
    contract = {
        "version": NORMAL_PAPER_TRADE_VERSION,
        # Only validated strategy edges can authorize a new order.
        "authorized": is_new_entry_authorized,
        "trade_mode": "paper",
        "execution_scope": "paper_only",
        "entry_type": "normal_strategy_trade",
        "trade_kind": "normal_strategy_trade",
        "production_permission": False,
        "decision_authority": str(decision_authority or "ensemble"),
        "selection_reason": selection_reason,
        "symbol": str(symbol or ""),
        "side": normalized_side,
        "prediction_horizon_minutes": horizon,
        "valid_for_seconds": horizon * 60.0,
        "expected_net_return_pct": expected_net,
        "current_raw_expected_return_pct": current_raw_expected,
        # Immutable selection evidence. The legacy objective field is used as
        # the executable downside by sizing once a quote has been reconciled.
        "direction_objective_net_return_pct": objective_net,
        "objective_net_return_pct": objective_net,
        "loss_probability": loss_probability,
        "quant_evidence_families": list(support.get("quant_evidence_families") or []),
        "strong_expert_opposition": bool(support.get("strong_expert_opposition") is True),
        "single_trade_risk_fraction_cap": (
            PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION
            if paper_training_only
            else NORMAL_PAPER_TRADE_MAX_SINGLE_TRADE_RISK_FRACTION
        ),
        "paper_training_min_expected_profit_usdt": (
            PAPER_TRAINING_BOUNDED_MIN_EXPECTED_PROFIT_USDT if paper_training_only else None
        ),
        "leverage_policy": NORMAL_PAPER_TRADE_LEVERAGE_POLICY,
        "model_leverage_role": "upper_bound_when_explicit",
        "uses_shared_order_pipeline": True,
        "uses_shared_position_ledger": True,
        "continuous_training_after_trusted_settlement": True,
        "training_eligibility_source": ("trusted_settlement_and_task_specific_training_contract"),
        "risk_override_permission": False,
        "quant_quality_permissions": quality_permissions,
        "current_edge_validated": current_edge_validated,
        "paper_quality_mode": (
            "training"
            if paper_training_only
            else "quality_observation"
            if quality_observation_only
            else "validated"
        ),
        "paper_quality_observation_only": quality_observation_only,
        "quality_observation_reasons": quality_observation_reasons,
        "paper_training_only": paper_training_only,
        "paper_training_reasons": paper_training_reasons,
        "recent_side_loss_guard": deepcopy(_dict(support.get("recent_side_loss_guard"))),
        "generated_at": datetime.now(UTC).isoformat(),
    }
    contract["contract_fingerprint"] = _fingerprint(_contract_fingerprint_payload(contract))
    return contract


def reconcile_normal_paper_trade_contract(
    value: Any,
    opportunity: Any,
) -> dict[str, Any]:
    """Bind entry permission to the final current execution return contract.

    Direction support is calculated before the executable orderbook snapshot is
    available. The opportunity scorer is the later, authoritative cost pass.
    Keep the original direction evidence for audit, but make the persisted
    normal-paper contract consume the same net return and downside values that
    sizing and execution consume.
    """

    contract = dict(_dict(value))
    if contract.get("version") != NORMAL_PAPER_TRADE_VERSION:
        return contract
    original_valid = not normal_paper_entry_contract_reasons(contract)
    scored = _dict(opportunity)
    expected_net = _float(scored.get("expected_net_return_pct"), None)
    return_lcb = _float(scored.get("return_lcb_pct"), None)

    distribution = _dict(scored.get("return_distribution_contract"))
    training_entry = contract.get("selection_reason") == "paper_training_entry"
    quote_objective = _float(distribution.get("objective_expected_return_pct"), None)
    quote_lower = _float(distribution.get("lower_quantile_return_pct"), None)
    training_objective_consistent = (
        quote_objective is not None
        and return_lcb is not None
        and quote_objective > 0.0
        and isclose(quote_objective, return_lcb, rel_tol=0.0, abs_tol=1e-8)
    )
    gross_distribution = _dict(distribution.get("gross_market_distribution"))
    gross_expected = _float(gross_distribution.get("raw_expected_return_pct"), None)
    previous = {
        "expected_net_return_pct": contract.get("expected_net_return_pct"),
        "objective_net_return_pct": contract.get("objective_net_return_pct"),
        "current_raw_expected_return_pct": contract.get("current_raw_expected_return_pct"),
    }
    contract["expected_net_return_pct"] = (
        round(expected_net, 8) if expected_net is not None else None
    )
    contract["objective_net_return_pct"] = round(return_lcb, 8) if return_lcb is not None else None
    contract["current_raw_expected_return_pct"] = (
        round(gross_expected, 8) if gross_expected is not None else None
    )
    contract["current_edge_validated"] = bool(
        expected_net is not None
        and expected_net > 0.0
        and not contract.get("strong_expert_opposition")
    )
    quality_permissions = _dict(contract.get("quant_quality_permissions"))
    selection_reason = str(contract.get("selection_reason") or "")
    current_loss_probability = (
        _float(scored.get("loss_probability"), None)
        if "loss_probability" in scored
        else _float(
            scored.get("server_profit_loss_probability"),
            _float(contract.get("loss_probability"), None),
        )
    )
    contract["loss_probability"] = current_loss_probability
    validated_entry_eligible = bool(
        selection_reason == "strategy_edge_selected"
        and _quality_permissions_ready(quality_permissions)
        and contract["current_edge_validated"]
        and normal_paper_entry_return_ready(expected_net, return_lcb)
        and current_loss_probability is not None
        and 0.0
        <= current_loss_probability
        <= (NORMAL_PAPER_TRADE_MAX_QUALITY_OBSERVATION_LOSS_PROBABILITY)
    )
    entry_eligible = (
        original_valid
        and validated_entry_eligible
        and normal_paper_entry_return_ready(
            contract["expected_net_return_pct"], contract["objective_net_return_pct"]
        )
    )
    reconciliation_reason = (
        "current_execution_expected_return_missing"
        if expected_net is None
        else "current_execution_expected_return_not_positive"
        if expected_net <= 0.0
        else "current_execution_return_lcb_missing"
        if return_lcb is None
        else "current_execution_return_lcb_not_positive"
        if return_lcb <= 0.0
        else "current_execution_direction_objective_missing"
        if training_entry and quote_objective is None
        else "current_execution_direction_objective_mismatch"
        if training_entry and not training_objective_consistent
        else "current_execution_lower_quantile_missing"
        if training_entry and quote_lower is None
        else "current_execution_loss_probability_missing"
        if current_loss_probability is None
        else "current_execution_loss_probability_invalid"
        if not 0.0
        <= current_loss_probability
        <= (NORMAL_PAPER_TRADE_MAX_QUALITY_OBSERVATION_LOSS_PROBABILITY)
        else "normal_paper_trade_training_shadow_only"
        if training_entry
        else "original_direction_contract_not_authorized"
        if not original_valid
        else None
    )
    contract["reconciliation"] = {
        "version": "2026-10-18.normal-paper-current-execution-return.v1",
        "source": "opportunity_score",
        "status": (
            "authorized"
            if entry_eligible and contract.get("authorized") is True
            else "blocked_current_execution_return"
        ),
        "reason": (reconciliation_reason),
        "previous": previous,
        "current": {
            "expected_net_return_pct": (
                round(expected_net, 8) if expected_net is not None else None
            ),
            "return_lcb_pct": round(return_lcb, 8) if return_lcb is not None else None,
            "risk_adjusted_net_return_pct": quote_objective,
            "lower_quantile_net_return_pct": quote_lower,
            "new_entry_return_ready": entry_eligible,
            "positive_return_lcb_required": True,
            "gross_expected_return_pct": (
                round(gross_expected, 8) if gross_expected is not None else None
            ),
            "execution_cost_pct": _float(
                _dict(scored.get("execution_cost")).get("total_pct"),
                None,
            ),
        },
        "generated_at": datetime.now(UTC).isoformat(),
    }
    if not entry_eligible:
        contract["authorized"] = False
    contract["contract_fingerprint"] = _fingerprint(_contract_fingerprint_payload(contract))
    contract["reconciliation"]["blocking_reasons"] = (
        normal_paper_entry_contract_reasons(contract)
        if contract.get("authorized") is not True
        else []
    )
    return contract


def ensure_normal_paper_trade_contract(
    decision: DecisionOutput,
    model_mode: str,
) -> dict[str, Any]:
    """Attach a pre-authorized normal-paper contract; never infer permission."""

    if str(model_mode or "").lower() != "paper" or not decision.is_entry:
        return {}
    raw = _dict(decision.raw_response)
    existing = _dict(raw.get("normal_paper_trade"))
    if not normal_paper_trade_contract_reasons(existing):
        return existing

    # A current contract may have failed after current execution-cost
    # reconciliation. Preserve that exact evidence and its denial; rebuilding
    # it from pre-reconciliation support could silently restore authorization.
    if existing.get("version") == NORMAL_PAPER_TRADE_VERSION:
        return existing

    # A recognized historical envelope may settle an old fill, but it must not
    # survive into the authorization path for a new submission.
    raw.pop("normal_paper_trade", None)
    decision.raw_response = raw
    if existing:
        return {}

    selection = _dict(raw.get("paper_trade_selection"))
    # Historical quality and training candidates remain auditable observation
    # envelopes. They may be materialized for shadow diagnostics, but the
    # contract builder marks them unauthorized and the order path rejects them.
    if (
        str(selection.get("selection_reason") or "").strip()
        not in NORMAL_PAPER_TRADE_SELECTION_REASONS
    ):
        decision.raw_response = raw
        return {}
    support = _dict(raw.get("independent_direction_support"))
    contract = build_normal_paper_trade_contract(
        symbol=decision.symbol,
        side="long" if str(decision.action.value).lower() == "long" else "short",
        selection_reason=str(selection.get("selection_reason") or ""),
        direction_support=support,
        decision_authority=str(selection.get("decision_authority") or "ensemble"),
    )
    if contract:
        raw["normal_paper_trade"] = contract
    decision.raw_response = raw
    return contract


def is_normal_paper_trade_decision(decision: DecisionOutput) -> bool:
    if not decision.is_entry:
        return False
    contract = _dict(_dict(decision.raw_response).get("normal_paper_trade"))
    return not normal_paper_trade_contract_reasons(contract)


def build_normal_paper_position_lifecycle(decision: Any) -> dict[str, Any]:
    """Snapshot the normal paper entry lineage without creating exit behavior."""

    raw = _dict(
        getattr(decision, "raw_response", None)
        or getattr(decision, "raw_llm_response", None)
        or getattr(decision, "decision_learning_snapshot", None)
    )
    contract = _dict(raw.get("normal_paper_trade"))
    # A previously authorized training fill may still need its position lineage.
    if (
        contract.get("selection_reason") == "paper_training_entry"
        and contract.get("authorized") is True
    ):
        if contract.get(
            "version"
        ) != NORMAL_PAPER_TRADE_VERSION or normal_paper_settlement_contract_reasons(contract):
            return {}
    elif normal_paper_entry_contract_reasons(contract):
        return {}
    return {
        "version": NORMAL_PAPER_TRADE_VERSION,
        "kind": "normal_strategy_position",
        "execution_scope": "paper_only",
        "entry_type": "normal_strategy_trade",
        "production_permission": False,
        "decision_authority": contract.get("decision_authority"),
        "selection_reason": contract.get("selection_reason"),
        "prediction_horizon_minutes": contract.get("prediction_horizon_minutes"),
        "entry_decision_id": getattr(decision, "id", None),
        "entry_contract_fingerprint": contract.get("contract_fingerprint"),
        "horizon_is_exit_deadline": False,
    }


def _normal_strategy_trade_contract_reasons(
    value: Any,
    *,
    require_new_entry_permission: bool,
    require_quality_permission: bool = True,
    allow_unauthorized_observation: bool = False,
) -> list[str]:
    contract = _dict(value)
    reasons: list[str] = []
    if contract.get("version") != NORMAL_PAPER_TRADE_VERSION:
        reasons.append("normal_paper_trade_version_invalid")
    selection_reason = str(contract.get("selection_reason") or "")
    observation_mode = selection_reason == "paper_quality_observation"
    training_mode = selection_reason == "paper_training_entry"
    expected_net = _float(contract.get("expected_net_return_pct"), None)
    objective_net = _float(contract.get("objective_net_return_pct"), None)
    observation_only = bool(allow_unauthorized_observation and (observation_mode or training_mode))
    if contract.get("authorized") is not True and not observation_only:
        reasons.append("normal_paper_trade_not_authorized")
    if contract.get("trade_mode") != "paper":
        reasons.append("normal_paper_trade_mode_invalid")
    if contract.get("execution_scope") != "paper_only":
        reasons.append("normal_paper_trade_scope_invalid")
    if contract.get("entry_type") != "normal_strategy_trade":
        reasons.append("normal_paper_trade_entry_type_invalid")
    if contract.get("trade_kind") != "normal_strategy_trade":
        reasons.append("normal_paper_trade_kind_invalid")
    if contract.get("production_permission") is not False:
        reasons.append("normal_paper_trade_production_permission_invalid")
    if contract.get("decision_authority") not in {"model", "ensemble"}:
        reasons.append("normal_paper_trade_decision_authority_invalid")
    if selection_reason not in NORMAL_PAPER_TRADE_SELECTION_REASONS:
        reasons.append("normal_paper_trade_selection_reason_invalid")
    if (
        require_new_entry_permission
        and selection_reason not in NORMAL_PAPER_TRADE_NEW_ENTRY_SELECTION_REASONS
    ):
        reasons.append(
            "normal_paper_trade_training_shadow_only"
            if training_mode
            else "normal_paper_trade_quality_observation_shadow_only"
        )
    if require_new_entry_permission and contract.get("current_edge_validated") is not True:
        reasons.append("normal_paper_trade_current_edge_not_validated")
    if (
        require_new_entry_permission
        and _float(contract.get("direction_objective_net_return_pct"), 0.0) <= 0.0
    ):
        reasons.append("normal_paper_trade_direction_objective_not_positive")
    if str(contract.get("side") or "").lower() not in {"long", "short"}:
        reasons.append("normal_paper_trade_side_missing")
    if not str(contract.get("symbol") or "").strip():
        reasons.append("normal_paper_trade_symbol_missing")
    if contract.get("strong_expert_opposition") is True:
        reasons.append("normal_paper_trade_strong_expert_opposition")
    if expected_net is None or expected_net <= 0.0:
        reasons.append("normal_paper_trade_expected_net_not_positive")
    raw_expected = _float(contract.get("current_raw_expected_return_pct"), None)
    if training_mode and (raw_expected is None or raw_expected <= 0.0):
        reasons.append("normal_paper_trade_training_raw_return_not_positive")
    if objective_net is None:
        reasons.append("normal_paper_trade_objective_net_missing")
    if require_new_entry_permission and not normal_paper_entry_return_ready(
        expected_net, objective_net
    ):
        reasons.append("normal_paper_trade_return_lcb_not_positive")
    if require_new_entry_permission and training_mode and "reconciliation" in contract:
        current = _dict(_dict(contract.get("reconciliation")).get("current"))
        for field in ("risk_adjusted_net_return_pct", "return_lcb_pct"):
            quoted = _float(current.get(field), None)
            if (
                objective_net is None
                or quoted is None
                or quoted <= 0.0
                or not isclose(objective_net, quoted, rel_tol=0.0, abs_tol=1e-8)
            ):
                reasons.append("current_execution_direction_objective_mismatch")
                break
        if _float(current.get("lower_quantile_net_return_pct"), None) is None:
            reasons.append("current_execution_lower_quantile_missing")
    if contract.get("uses_shared_order_pipeline") is not True:
        reasons.append("normal_paper_trade_order_pipeline_split")
    if contract.get("uses_shared_position_ledger") is not True:
        reasons.append("normal_paper_trade_position_ledger_split")
    if contract.get("continuous_training_after_trusted_settlement") is not True:
        reasons.append("normal_paper_trade_training_disabled")
    if contract.get("risk_override_permission") is not False:
        reasons.append("normal_paper_trade_risk_override_invalid")
    observation_reasons = [
        str(reason)
        for reason in contract.get("quality_observation_reasons") or []
        if str(reason).strip()
    ]
    if contract.get("paper_quality_observation_only") is not observation_mode:
        reasons.append("normal_paper_trade_quality_mode_invalid")
    expected_quality_mode = (
        "training" if training_mode else "quality_observation" if observation_mode else "validated"
    )
    if contract.get("paper_quality_mode") != expected_quality_mode:
        reasons.append("normal_paper_trade_quality_mode_invalid")
    if observation_mode and not observation_reasons:
        reasons.append("normal_paper_trade_quality_observation_reason_missing")
    if contract.get("paper_training_only") is not training_mode:
        reasons.append("normal_paper_trade_training_scope_invalid")
    training_reasons = [
        str(reason)
        for reason in contract.get("paper_training_reasons") or []
        if str(reason).strip()
    ]
    if training_mode and not training_reasons:
        reasons.append("normal_paper_trade_training_reason_missing")
    if (
        require_new_entry_permission
        and training_mode
        and _dict(contract.get("recent_side_loss_guard")).get("blocked") is True
    ):
        reasons.append("normal_paper_trade_recent_side_loss")
    loss_probability = _float(contract.get("loss_probability"), None)
    if (
        loss_probability is None
        or not 0.0
        <= loss_probability
        <= NORMAL_PAPER_TRADE_MAX_QUALITY_OBSERVATION_LOSS_PROBABILITY
    ):
        reasons.append("normal_paper_trade_quality_observation_loss_probability_too_high")
    if require_quality_permission:
        quality_permissions = _dict(contract.get("quant_quality_permissions"))
        if not quality_permissions:
            reasons.append("normal_paper_trade_quality_permission_missing")
        if not _quality_permissions_well_formed(quality_permissions):
            reasons.append("normal_paper_trade_quality_permission_invalid")
        if (
            not observation_mode
            and not training_mode
            and not _quality_permissions_ready(quality_permissions)
        ):
            reasons.append("normal_paper_trade_quality_permission_not_profit_validated")
    horizon = _float(contract.get("prediction_horizon_minutes"), 0.0) or 0.0
    valid_for = _float(contract.get("valid_for_seconds"), 0.0) or 0.0
    if horizon <= 0.0 or not isclose(valid_for, horizon * 60.0, abs_tol=1e-8):
        reasons.append("normal_paper_trade_horizon_invalid")
    single_cap = _float(contract.get("single_trade_risk_fraction_cap"), 0.0) or 0.0
    # A bounded training entry carries its own smaller budget. Contracts
    # persisted before that budget existed keep the ordinary cap and must
    # stay settleable, so training mode accepts either cap.
    allowed_single_caps = (
        {
            PAPER_TRAINING_SINGLE_TRADE_RISK_FRACTION,
            NORMAL_PAPER_TRADE_MAX_SINGLE_TRADE_RISK_FRACTION,
        }
        if training_mode
        else {NORMAL_PAPER_TRADE_MAX_SINGLE_TRADE_RISK_FRACTION}
    )
    if not any(
        isclose(single_cap, allowed, rel_tol=1e-12, abs_tol=1e-12)
        for allowed in allowed_single_caps
    ):
        reasons.append("normal_paper_trade_single_risk_cap_invalid")
    portfolio_cap = _float(contract.get("portfolio_risk_fraction_cap"), None)
    if portfolio_cap is not None:
        reasons.append("normal_paper_trade_validated_portfolio_cap_forbidden")
    if contract.get("leverage_policy") != NORMAL_PAPER_TRADE_LEVERAGE_POLICY:
        reasons.append("normal_paper_trade_leverage_policy_invalid")
    if contract.get("model_leverage_role") != "upper_bound_when_explicit":
        reasons.append("normal_paper_trade_model_leverage_role_invalid")
    if contract.get("contract_fingerprint") != _fingerprint(
        _contract_fingerprint_payload(contract)
    ):
        reasons.append("normal_paper_trade_fingerprint_mismatch")
    return list(dict.fromkeys(reasons))


def normal_paper_trade_contract_reasons(value: Any) -> list[str]:
    """Validate the current paper contract and its sizing invariants."""

    return _normal_strategy_trade_contract_reasons(
        value,
        require_new_entry_permission=True,
        require_quality_permission=True,
    )


def normal_paper_entry_contract_reasons(value: Any) -> list[str]:
    """Validate the stricter contract required immediately before submission."""

    return normal_paper_trade_contract_reasons(value)


def normal_paper_trade_observation_contract_reasons(value: Any) -> list[str]:
    """Validate a current observation envelope for audit and training."""

    return _normal_strategy_trade_contract_reasons(
        value,
        require_new_entry_permission=False,
        require_quality_permission=True,
        allow_unauthorized_observation=True,
    )


def normal_paper_settlement_contract_reasons(value: Any) -> list[str]:
    """Validate one current or normalized historical contract for recovery.

    Historical envelopes are converted to the canonical analysis shape first.
    They can support settlement/protection of an already-open position, but the
    normalized projection is never accepted by the new-entry authorization
    validator.
    """

    contract = _dict(value)
    version = contract.get("version")
    if version == NORMAL_PAPER_TRADE_VERSION:
        if contract.get("selection_reason") in {
            "paper_quality_observation",
            "paper_training_entry",
        }:
            return normal_paper_trade_observation_contract_reasons(contract)
        return normal_paper_trade_contract_reasons(contract)
    return historical_normalized_contract_reasons(contract)
