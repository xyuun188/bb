"""Canonical fee-after outcome events shared by OKX demo and live trades."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import structlog
from sqlalchemy import select
from sqlalchemy.orm import load_only

from config.settings import settings
from core.runtime_data_retention_contract import is_ai_decision_retention_payload
from core.training_contracts import (
    AUTHORITATIVE_TRADE_LABEL_VERSION,
    AUTHORITATIVE_TRADE_OUTCOME_AUTHORITY,
    AUTHORITATIVE_TRADE_OUTCOME_SOURCES,
    AUTHORITATIVE_TRADE_OUTCOME_VERSION,
)
from core.training_feature_snapshot import (
    FROZEN_TRAINING_FEATURE_KEYS,
    compact_training_feature_snapshot,
)
from db.session import get_read_session_ctx
from models.account import OkxAccountBill
from models.decision import AIDecision
from models.learning import ShadowBacktest, TradeReflection
from models.trade import Order, Position
from services.okx_order_fact_sync import authoritative_orders_by_exchange_id
from services.okx_position_history_store import load_okx_position_history_records
from services.okx_training_facts import (
    REALIZED_NET_PNL_FORMULA,
    build_funding_bill_lifecycle_facts,
    build_okx_history_training_sample,
    verified_stop_loss_fills,
)
from services.profit_training_contract import (
    PROFIT_TRAINING_TARGET,
    validate_profit_training_sample,
)

AUTHORITATIVE_TRADE_OUTCOME_CONSUMERS = (
    "local_ml",
    "local_ai_tools",
    "strategy_scheduler",
    "expert_memory",
    "dashboard",
)
_DERIVED_OUTCOME_KEYS = {
    "event_type",
    "outcome_id",
    "outcome_version",
    "outcome_fingerprint",
    "authority_level",
    "authority_rank",
    "settlement_fact_trusted",
    "actual_outcome_precedence",
    "reflection",
    "reflection_id",
    "reflection_status",
    "counterfactual_evidence",
    "counterfactual_production_weight",
    "attribution",
    "loss_attribution",
    "outcome_evidence_gaps",
    "outcome_complete",
    "consumer_provenance",
    "learning_summary",
}
_COMPACT_OUTCOME_CACHE_TTL_SECONDS = 60.0
_COMPACT_OUTCOME_MAX_HISTORY_ROWS = 500
_COMPACT_OUTCOME_REFRESH_BATCH_ROWS = 120
_COMPACT_OUTCOME_MAX_SHADOW_ROWS = 2000
_COMPACT_OUTCOME_REFRESH_FAILURE_BACKOFF_SECONDS = 120.0
_DECISION_PROJECTION_QUERY_BATCH_SIZE = 50
# Only these decision branches are consumed while rebuilding the authoritative
# outcome contract or evaluating linked specialist inference. Projecting them at
# JSON path level avoids loading the original model transcript on a busy DB.
_COMPACT_DECISION_LEARNING_KEYS = (
    "normal_paper_trade",
    "paper_exploration",
    "paper_training",
    "paper_bootstrap_canary",
    "production_trade_gate",
    "live_rules_canary_signal",
    "model_shadow_decision",
    "profit_risk_sizing",
)
_SPECIALIST_TOOLS = ("time_series_prediction", "sentiment_analysis")
_SPECIALIST_FIELDS = {
    "model",
    "side",
    "best_side",
    "direction",
    "expected_return_pct",
    "expected_move_pct",
    "timesfm_shadow_side",
    "timesfm_shadow_expected_return_pct",
    "timesfm_shadow_expected_move_pct",
    "specialist_inference_active",
    "actual_inference",
    "primary_model",
    "challenger_model",
    "sequence_length",
    "label",
    "score",
    "available",
    "reason",
    "fallback_reason",
}
_SPECIALIST_BRANCHES = {
    "professional_model_shadow",
    "primary_shadow_result",
    "challenger_shadow_result",
    "shadow_result",
    "predictions",
    "sentiment_primary",
    "sentiment_challenger",
}


# Only these top-level feature facts are consumed by the canonical training
# projection.  Selecting them as JSON paths avoids detoasting the full
# feature_snapshot column for every authoritative lifecycle.
_COMPACT_TRAINING_FEATURE_KEYS = tuple(
    dict.fromkeys(
        (
            *FROZEN_TRAINING_FEATURE_KEYS,
            "adx_14",
            "atr_14",
            "atr_pct",
            "bb_pct",
            "bb_width",
            "change_24h_pct",
            "close",
            "current_price",
            "decision_confidence",
            "funding_interval_hours",
            "funding_interval_minutes",
            "funding_rate",
            "horizon_minutes",
            "macd",
            "macd_diff",
            "macd_signal",
            "news_article_count",
            "news_sentiment_avg",
            "open_interest_value",
            "orderbook_ask_depth",
            "orderbook_bid_depth",
            "orderbook_imbalance",
            "price_vs_sma20",
            "price_vs_sma50",
            "returns_1",
            "returns_5",
            "returns_20",
            "rsi_14",
            "rsi_7",
            "round_trip_fee_pct",
            "social_mention_count",
            "social_sentiment_avg",
            "spread_pct",
            "stoch_k",
            "symbol",
            "volume_24h",
            "volume_ratio",
            "volatility_20",
            "historical_market_path_only",
            "historical_shadow_rebuild_version",
            "training_market_fact_contract",
            "training_label_contract",
            "local_ai_tools_shadow",
        )
    )
)
_compact_outcome_cache: tuple[float, list[dict[str, Any]]] | None = None
_compact_outcome_refresh_task: asyncio.Task[list[dict[str, Any]]] | None = None
_compact_outcome_refresh_failed_until = 0.0
logger = structlog.get_logger(__name__)


def _compact_outcome_refresh_done(
    completed: asyncio.Task[list[dict[str, Any]]],
) -> None:
    global _compact_outcome_refresh_failed_until, _compact_outcome_refresh_task

    if _compact_outcome_refresh_task is completed:
        _compact_outcome_refresh_task = None
    if completed.cancelled():
        return
    try:
        completed.result()
    except Exception as exc:
        _compact_outcome_refresh_failed_until = (
            time.monotonic() + _COMPACT_OUTCOME_REFRESH_FAILURE_BACKOFF_SECONDS
        )
        logger.warning(
            "compact authoritative outcome background refresh failed",
            error=f"{type(exc).__name__}: {exc}"[:240],
        )
    else:
        _compact_outcome_refresh_failed_until = 0.0


def _merge_compact_outcomes(
    previous: list[dict[str, Any]],
    refreshed: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge a small recent refresh without discarding older cached outcomes."""

    merged: dict[str, dict[str, Any]] = {}
    for outcome in [*previous, *refreshed]:
        identity = str(
            outcome.get("outcome_id")
            or outcome.get("lifecycle_key")
            or outcome.get("label_timestamp")
            or ""
        )
        if identity:
            merged[identity] = outcome
    return sorted(
        merged.values(),
        key=lambda outcome: str(outcome.get("label_timestamp") or ""),
    )[-_COMPACT_OUTCOME_MAX_HISTORY_ROWS:]


def _safe_dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _specialist_fields(value: Any) -> dict[str, Any]:
    """Keep only inference inputs consumed by the shadow evaluator, never prompts or text."""
    result = {}
    for key, item in _safe_dict(value).items():
        if key in _SPECIALIST_FIELDS and isinstance(item, (str, int, float, bool)):
            result[key] = item[:160] if isinstance(item, str) else item
        elif key in _SPECIALIST_BRANCHES and (nested := _specialist_fields(item)):
            result[key] = nested
    return result


def _decision_learning_projection(
    row: Any,
    *,
    include_full_snapshot: bool,
) -> dict[str, Any]:
    """Preserve the decision snapshot and fill only missing linked inference evidence."""
    mapping = row._mapping if hasattr(row, "_mapping") else {}
    if not include_full_snapshot:
        return {
            key: value
            for key in _COMPACT_DECISION_LEARNING_KEYS
            if isinstance((value := mapping.get(f"learning_{key}")), dict)
        }
    learning = _safe_dict(mapping.get("decision_learning_snapshot"))
    return learning


def _evaluation_evidence(row: Any) -> dict[str, Any]:
    """Attach inference after settlement fingerprinting, only for the linked decision."""
    mapping = row._mapping
    learning = _safe_dict(mapping.get("decision_learning_snapshot"))
    direct = _safe_dict(learning.get("local_ai_tools"))
    nested = _safe_dict(_safe_dict(learning.get("unified")).get("local_ai_tools"))
    tools = {}
    for key in _SPECIALIST_TOOLS:
        evidence = (
            _specialist_fields(mapping.get(f"runtime_{key}"))
            or _specialist_fields(mapping.get(f"unified_{key}"))
            or _specialist_fields(direct.get(key))
            or _specialist_fields(nested.get(key))
        )
        if evidence:
            tools[key] = evidence
    return tools


def _decision_feature_projection(row: Any) -> dict[str, Any]:
    """Rebuild the bounded training feature map from labeled JSON paths."""

    mapping = row._mapping if hasattr(row, "_mapping") else {}
    projected = {
        key: value
        for key in _COMPACT_TRAINING_FEATURE_KEYS
        if (value := mapping.get(f"feature_{key}")) is not None
        or mapping.get(f"feature_present_{key}") is True
    }
    return compact_training_feature_snapshot(projected)


def _safe_float(value: Any, default: float | None = 0.0) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _as_utc(value: Any) -> datetime | None:
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _canonical_execution_mode(value: Any) -> str:
    mode = str(value or "").strip().lower()
    if mode in {"paper", "demo", "sim", "simulation"}:
        return "paper"
    if mode in {"live", "real", "production"}:
        return "live"
    return ""


def _filter_compact_outcomes(
    outcomes: list[dict[str, Any]],
    *,
    mode: str | None,
    since: datetime | None,
    limit: int | None,
) -> list[dict[str, Any]]:
    selected_mode = _canonical_execution_mode(mode)
    since_utc = _as_utc(since)
    rows = [
        outcome
        for outcome in outcomes
        if not selected_mode or outcome.get("execution_mode") == selected_mode
    ]
    if since_utc is not None:
        filtered: list[dict[str, Any]] = []
        for outcome in rows:
            try:
                label_time = _as_utc(
                    datetime.fromisoformat(str(outcome.get("label_timestamp") or ""))
                )
            except ValueError:
                label_time = None
            if label_time is not None and label_time >= since_utc:
                filtered.append(outcome)
        rows = filtered
    if limit is not None:
        rows = rows[-max(int(limit), 1) :]
    return list(rows)


def _history_matches_since(history: Any, since: datetime | None) -> bool:
    since_utc = _as_utc(since)
    if since_utc is None:
        return True
    updated_at = _as_utc(getattr(history, "updated_at_okx", None))
    if updated_at is not None:
        return updated_at >= since_utc
    opened_at = _as_utc(getattr(history, "opened_at", None))
    return opened_at is not None and opened_at >= since_utc


def _profit_label_contract(
    sample: dict[str, Any],
    *,
    evidence_gaps: list[str],
) -> dict[str, Any]:
    notional = _safe_float(sample.get("notional"), None)
    realized_pnl = _safe_float(sample.get("realized_pnl"), None)
    net_return = _safe_float(sample.get(PROFIT_TRAINING_TARGET), None)
    gross_pnl = _safe_float(sample.get("gross_pnl"), None)
    entry_fee = _safe_float(sample.get("entry_fee"), None)
    close_fee = _safe_float(sample.get("close_fee"), None)
    funding_fee = _safe_float(sample.get("funding_fee"), None)
    liquidation_penalty = _safe_float(sample.get("liquidation_penalty"), 0.0)
    official_fee_signed = _safe_float(sample.get("official_fee_signed"), None)
    if official_fee_signed is None and entry_fee is not None and close_fee is not None:
        official_fee_signed = -(entry_fee + close_fee)
    components = _safe_dict(sample.get("realized_net_pnl_components"))
    if (
        not components
        and gross_pnl is not None
        and official_fee_signed is not None
        and funding_fee is not None
        and liquidation_penalty is not None
    ):
        components_total = gross_pnl + official_fee_signed + funding_fee + liquidation_penalty
        components = {
            "gross_pnl_usdt": gross_pnl,
            "official_fee_signed_usdt": official_fee_signed,
            "funding_fee_usdt": funding_fee,
            "liquidation_penalty_usdt": liquidation_penalty,
            "components_total_usdt": components_total,
            "reported_realized_net_pnl_usdt": realized_pnl,
            "formula_consistent": bool(
                realized_pnl is not None
                and math.isclose(
                    components_total,
                    realized_pnl,
                    rel_tol=1e-5,
                    abs_tol=1e-6,
                )
            ),
        }
    funding_evidence_status = str(
        sample.get("funding_evidence_status")
        or ("verified_position_history" if not evidence_gaps else "unavailable")
    )
    payload = {
        "version": AUTHORITATIVE_TRADE_LABEL_VERSION,
        "label_name": PROFIT_TRAINING_TARGET,
        "execution_mode": sample.get("execution_mode"),
        "lifecycle_key": sample.get("lifecycle_key"),
        "decision_id": int(sample.get("decision_id") or 0),
        "entry_order_id": sample.get("entry_order_id"),
        "close_order_id": sample.get("close_order_id"),
        "entry_order_ids": list(sample.get("entry_order_ids") or []),
        "close_order_ids": list(sample.get("close_order_ids") or []),
        "label_timestamp": sample.get("label_timestamp"),
        PROFIT_TRAINING_TARGET: net_return,
        "realized_net_pnl_usdt": realized_pnl,
        "gross_pnl_usdt": gross_pnl,
        "entry_fee_usdt": entry_fee,
        "close_fee_usdt": close_fee,
        "funding_fee_usdt": funding_fee,
        "liquidation_penalty_usdt": _safe_float(sample.get("liquidation_penalty"), None),
        "notional": notional,
        "slippage_pct": _safe_float(sample.get("slippage"), None),
        "settlement_source": sample.get("settlement_source"),
        "entry_fee_source": sample.get("entry_fee_source"),
        "close_fee_source": sample.get("close_fee_source"),
        "funding_fee_source": sample.get("funding_fee_source"),
        "funding_evidence_status": funding_evidence_status,
        "funding_fee_to_notional_ratio": _safe_float(
            sample.get("funding_fee_to_notional_ratio"), None
        ),
        "funding_bill_count": int(sample.get("funding_bill_count") or 0),
        "funding_bill_ids": list(sample.get("funding_bill_ids") or []),
        "funding_attribution_complete": sample.get(
            "funding_attribution_complete", not evidence_gaps
        )
        is True,
        "realized_net_pnl_formula": sample.get(
            "realized_net_pnl_formula", REALIZED_NET_PNL_FORMULA
        ),
        "realized_net_pnl_components": components,
        "slippage_source": sample.get("slippage_source"),
        "complete": not evidence_gaps,
        "evidence_gaps": list(evidence_gaps),
    }
    return {**payload, "fingerprint": _fingerprint(payload)}


def _reflection_payload(reflection: Any | None) -> dict[str, Any]:
    if reflection is None:
        return {}
    return {
        "reflection_id": int(getattr(reflection, "id", 0) or 0),
        "position_id": int(getattr(reflection, "position_id", 0) or 0),
        "source": str(getattr(reflection, "source", "") or ""),
        "outcome": str(getattr(reflection, "outcome", "") or ""),
        "mistake_summary": str(getattr(reflection, "mistake_summary", "") or ""),
        "improvement_summary": str(getattr(reflection, "improvement_summary", "") or ""),
        "created_at": (
            reflection.created_at.isoformat()
            if isinstance(getattr(reflection, "created_at", None), datetime)
            else None
        ),
    }


def _shadow_counterfactuals(
    rows: list[Any],
    *,
    decision_id: int,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for row in rows:
        if int(getattr(row, "decision_id", 0) or 0) != decision_id:
            continue
        if str(getattr(row, "status", "") or "").lower() != "completed":
            continue
        result.append(
            {
                "shadow_backtest_id": int(getattr(row, "id", 0) or 0),
                "horizon_minutes": int(getattr(row, "horizon_minutes", 0) or 0),
                "long_return_pct": _safe_float(getattr(row, "long_return_pct", None), None),
                "short_return_pct": _safe_float(getattr(row, "short_return_pct", None), None),
                "best_action": str(getattr(row, "best_action", "") or ""),
                "evidence_role": "counterfactual_observation_only",
                "authority_below_actual_outcome": True,
                "production_weight": 0.0,
                "may_override_actual_outcome": False,
            }
        )
    return sorted(result, key=lambda item: (item["horizon_minutes"], item["shadow_backtest_id"]))


def _unavailable_attribution(reason: str) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "contribution_usdt": None,
        "contribution_return_pct": None,
        "reason": reason,
        "may_be_inferred_from_shadow": False,
    }


def _attribution(sample: dict[str, Any]) -> dict[str, Any]:
    over_budget = _safe_float(sample.get("execution_actual_over_budget_loss_usdt"), None)
    execution_slippage_pct = _safe_float(sample.get("slippage"), None)
    execution_slippage_usdt = _safe_float(
        sample.get("execution_slippage_usdt"),
        None,
    )
    planned_stop = _safe_float(sample.get("planned_stop_loss_price"), None)
    entry_price = _safe_float(sample.get("entry_price"), None)
    planned_stop_distance_pct = (
        abs(planned_stop - entry_price) / entry_price * 100.0
        if planned_stop is not None
        and entry_price is not None
        and planned_stop > 0
        and entry_price > 0
        else None
    )
    return {
        "direction_error": _unavailable_attribution(
            "A causal direction contribution needs a same-lifecycle executable counterfactual."
        ),
        "entry_timing_error": _unavailable_attribution(
            "A causal entry-timing contribution needs an authoritative alternative fill path."
        ),
        "position_size_excess": {
            "status": "measured" if over_budget is not None else "unavailable",
            "contribution_usdt": -abs(over_budget) if over_budget is not None else None,
            "contribution_return_pct": None,
            "actual_over_budget_loss_usdt": over_budget,
            "source": "dynamic_risk_budget_vs_okx_realized_loss",
        },
        "stop_distance": {
            "status": "diagnostic" if planned_stop_distance_pct is not None else "unavailable",
            "contribution_usdt": None,
            "contribution_return_pct": None,
            "planned_stop_distance_pct": planned_stop_distance_pct,
            "reason": "Stop distance is observed but is not assigned a fabricated causal PnL value.",
        },
        "execution_slippage": {
            "status": "measured" if execution_slippage_usdt is not None else "unavailable",
            "contribution_usdt": (
                -execution_slippage_usdt if execution_slippage_usdt is not None else None
            ),
            "contribution_return_pct": (
                -abs(execution_slippage_pct) if execution_slippage_pct is not None else None
            ),
            "source": sample.get("slippage_source"),
            "entry_slippage_usdt": sample.get("entry_execution_slippage_usdt"),
            "close_slippage_usdt": sample.get("close_execution_slippage_usdt"),
        },
        "holding_duration_error": _unavailable_attribution(
            "A holding-duration contribution needs an authoritative path after alternative exits."
        ),
        "exit_timing_error": _unavailable_attribution(
            "A causal exit contribution needs executable alternative exit fills."
        ),
        "realized_costs": {
            "status": "measured",
            "entry_fee_usdt": _safe_float(sample.get("entry_fee"), None),
            "close_fee_usdt": _safe_float(sample.get("close_fee"), None),
            "funding_usdt": _safe_float(sample.get("funding_fee"), 0.0),
            "liquidation_penalty_usdt": _safe_float(sample.get("liquidation_penalty"), 0.0),
            "entry_fee_source": sample.get("entry_fee_source"),
            "close_fee_source": sample.get("close_fee_source"),
        },
        "causal_decomposition_complete": False,
        "unknown_components_are_zero": False,
    }


def build_authoritative_trade_outcome(
    sample: dict[str, Any],
    *,
    reflection: Any | None = None,
    shadow_rows: list[Any] | None = None,
) -> dict[str, Any]:
    """Promote one OKX lifecycle sample into the only real-trade outcome contract."""

    sample = dict(sample)
    source = str(sample.get("source") or "").strip()
    lifecycle_key = str(sample.get("lifecycle_key") or "").strip()
    if source not in AUTHORITATIVE_TRADE_OUTCOME_SOURCES or not lifecycle_key:
        raise ValueError("authoritative outcome requires one verified OKX settlement lifecycle")

    source_execution_mode = (
        str(sample.get("source_execution_mode") or sample.get("execution_mode") or "")
        .strip()
        .lower()
    )
    execution_mode = _canonical_execution_mode(sample.get("execution_mode"))
    sample["source_execution_mode"] = source_execution_mode
    sample["execution_mode"] = execution_mode
    decision_id = int(sample.get("decision_id") or 0)
    reflection_fact = _reflection_payload(reflection)
    counterfactuals = _shadow_counterfactuals(
        list(shadow_rows or []),
        decision_id=decision_id,
    )
    gaps = list(
        dict.fromkeys(
            str(value)
            for value in sample.get("training_evidence_gaps", [])
            if value and str(value) != "missing_trade_reflection_link"
        )
    )
    if not execution_mode:
        gaps.append("missing_or_invalid_execution_mode")
    if not decision_id:
        gaps.append("missing_exact_entry_order_decision_link")
    gaps = list(dict.fromkeys(gaps))
    authority = str(sample.get("decision_authority") or "").strip().lower()
    sample["decision_authority"] = authority
    profit_contract = validate_profit_training_sample(sample)
    sample["profit_training_contract"] = profit_contract.to_dict()
    gaps.extend(f"profit_training_contract:{blocker}" for blocker in profit_contract.blockers)
    gaps = list(dict.fromkeys(gaps))
    label_contract = _profit_label_contract(sample, evidence_gaps=gaps)
    sample["training_label_contract"] = label_contract

    identity = {
        "version": AUTHORITATIVE_TRADE_OUTCOME_VERSION,
        "mode": sample.get("execution_mode"),
        "lifecycle_key": lifecycle_key,
        "okx_pos_id": sample.get("okx_pos_id"),
    }
    outcome_id = f"ato:{_fingerprint(identity)[:24]}"
    immutable_facts = {
        key: value for key, value in sample.items() if key not in _DERIVED_OUTCOME_KEYS
    }
    immutable_facts.update(
        {
            "outcome_id": outcome_id,
            "outcome_version": AUTHORITATIVE_TRADE_OUTCOME_VERSION,
        }
    )
    outcome_fingerprint = _fingerprint(immutable_facts)
    outcome = dict(sample)
    outcome.update(
        {
            "event_type": "AuthoritativeTradeOutcome",
            "outcome_id": outcome_id,
            "outcome_version": AUTHORITATIVE_TRADE_OUTCOME_VERSION,
            "outcome_fingerprint": outcome_fingerprint,
            "authority_level": AUTHORITATIVE_TRADE_OUTCOME_AUTHORITY,
            "authority_rank": 100,
            "settlement_fact_trusted": bool(sample.get("trade_fact_trusted")),
            "actual_outcome_precedence": "authoritative",
            "reflection": reflection_fact,
            "reflection_id": reflection_fact.get("reflection_id"),
            "reflection_status": "available" if reflection_fact else "pending_optional",
            "counterfactual_evidence": counterfactuals,
            "counterfactual_production_weight": 0.0,
            "attribution": _attribution(sample),
            "loss_attribution": (
                "authoritative_multi_factor_outcome"
                if (_safe_float(sample.get("realized_pnl"), 0.0) or 0.0) < 0
                else ""
            ),
            "outcome_evidence_gaps": gaps,
            "outcome_complete": not gaps,
            "consumer_provenance": {
                "contract_version": AUTHORITATIVE_TRADE_OUTCOME_VERSION,
                "outcome_id": outcome_id,
                "outcome_fingerprint": outcome_fingerprint,
                "training_label_version": AUTHORITATIVE_TRADE_LABEL_VERSION,
                "training_label_fingerprint": label_contract["fingerprint"],
                "consumers": list(AUTHORITATIVE_TRADE_OUTCOME_CONSUMERS),
                "single_owner": "services.authoritative_trade_outcome",
            },
            "learning_summary": {
                "objective": "maximize_expected_realized_net_return_after_cost",
                "realized_net_pnl_usdt": sample.get("realized_pnl"),
                PROFIT_TRAINING_TARGET: label_contract.get(PROFIT_TRAINING_TARGET),
                "execution_slippage_pct": sample.get("slippage"),
                "actual_over_budget_loss_usdt": sample.get(
                    "execution_actual_over_budget_loss_usdt"
                ),
                "uncertainty_rule": (
                    "Actual loss and tail execution facts recalibrate the distribution; "
                    "one loss never hard-codes the opposite direction."
                ),
            },
        }
    )
    outcome["training_evidence_gaps"] = gaps
    outcome["trade_fact_trusted"] = bool(sample.get("trade_fact_trusted")) and not gaps
    outcome["trade_fact_trust_reason"] = gaps[0] if gaps else ""
    return outcome


async def load_authoritative_stop_outcomes(
    *,
    mode: str,
    since: datetime,
    credential_scope: str,
    limit: int = _COMPACT_OUTCOME_MAX_HISTORY_ROWS,
) -> list[dict[str, Any]]:
    """Read recent stop evidence without reconstructing return-training labels."""
    if not credential_scope:
        return []
    async with get_read_session_ctx() as session:
        histories = await load_okx_position_history_records(
            session,
            mode=mode,
            since=since,
            limit=limit,
        )
        settled_histories = [
            history
            for history in histories
            if history.updated_at_okx is not None and isinstance(history.close_order_ids, list)
        ]
        close_order_ids = sorted(
            {
                str(order_id).strip()
                for history in settled_histories
                for order_id in history.close_order_ids
                if order_id is not None and str(order_id).strip()
            }
        )
        orders: list[Order] = []
        scope = Order.okx_raw_fills["protection_execution"][
            "stop_loss_slippage_credential_scope"
        ].as_string()
        for offset in range(0, len(close_order_ids), 500):
            result = await session.execute(
                select(Order).where(
                    Order.execution_mode == mode,
                    Order.status == "filled",
                    Order.exchange_order_id.in_(close_order_ids[offset : offset + 500]),
                    scope == credential_scope,
                )
            )
            orders.extend(result.scalars().all())
        orders_by_id = authoritative_orders_by_exchange_id(orders)
        return [
            {
                "source": "okx_position_history",
                "execution_mode": mode,
                "symbol": history.symbol,
                "inst_id": history.inst_id,
                "side": history.side,
                "verified_stop_loss_fills": stops,
            }
            for history in settled_histories
            if (stops := verified_stop_loss_fills(history, orders_by_id))
        ]


async def load_authoritative_trade_outcomes(
    *,
    mode: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    limit: int | None = None,
    compact: bool = False,
    include_training_features: bool = False,
    include_decision_evidence: bool = False,
    include_specialist_evidence: bool = False,
    session_factory: Callable[[], AbstractAsyncContextManager[Any]] = get_read_session_ctx,
    _force_compact_refresh: bool = False,
) -> list[dict[str, Any]]:
    """Load deterministic outcome events; no local-position PnL fallback is allowed.

    Compact reads preserve the outcome contract while avoiding multi-megabyte
    decision and shadow payloads that dashboard summaries never consume.
    """

    global _compact_outcome_cache, _compact_outcome_refresh_task
    if include_specialist_evidence and not (compact and include_decision_evidence):
        raise ValueError("specialist evidence requires compact decision evidence")
    specialist_by_decision = {}
    cache_enabled = bool(
        compact
        and until is None
        and not include_training_features
        and not include_decision_evidence
        and session_factory is get_read_session_ctx
        and str(settings.database_url or "").startswith("postgresql")
    )
    if cache_enabled and not _force_compact_refresh:
        # Cold starts used to let every concurrent trading-loop caller run the
        # same heavyweight PostgreSQL reconstruction.  Share one refresh task
        # from the first request, just as we already do for stale-cache
        # refreshes.  The caller's mode/window/limit are applied after the
        # shared full cache has been populated.
        if _compact_outcome_cache is None:
            if (
                _compact_outcome_refresh_task is None or _compact_outcome_refresh_task.done()
            ) and time.monotonic() >= _compact_outcome_refresh_failed_until:
                _compact_outcome_refresh_task = asyncio.create_task(
                    load_authoritative_trade_outcomes(
                        compact=True,
                        _force_compact_refresh=True,
                    )
                )
                _compact_outcome_refresh_task.add_done_callback(_compact_outcome_refresh_done)
            refresh_task = _compact_outcome_refresh_task
            if refresh_task is not None:
                try:
                    await asyncio.shield(refresh_task)
                except Exception:
                    # The shared refresh callback records backoff.  Do not let
                    # every trading-loop caller immediately issue its own
                    # heavyweight reconstruction after the same failure; an
                    # empty compact projection is safer and the next refresh
                    # window will retry once.
                    return []
            if _compact_outcome_cache is not None:
                cached_at, cached_outcomes = _compact_outcome_cache
                del cached_at
                return _filter_compact_outcomes(
                    cached_outcomes,
                    mode=mode,
                    since=since,
                    limit=limit,
                )
            # A failed cold refresh also observes backoff. Falling through
            # would let every caller reconstruct the same failed query.
            return []
    if cache_enabled and _compact_outcome_cache is not None:
        cached_at, cached_outcomes = _compact_outcome_cache
        cache_age = time.monotonic() - cached_at
        if cache_age <= _COMPACT_OUTCOME_CACHE_TTL_SECONDS:
            return _filter_compact_outcomes(
                cached_outcomes,
                mode=mode,
                since=since,
                limit=limit,
            )
        if not _force_compact_refresh:
            if (
                _compact_outcome_refresh_task is None or _compact_outcome_refresh_task.done()
            ) and time.monotonic() >= _compact_outcome_refresh_failed_until:
                _compact_outcome_refresh_task = asyncio.create_task(
                    load_authoritative_trade_outcomes(
                        compact=True,
                        _force_compact_refresh=True,
                    )
                )
                _compact_outcome_refresh_task.add_done_callback(_compact_outcome_refresh_done)
            return _filter_compact_outcomes(
                cached_outcomes,
                mode=mode,
                since=since,
                limit=limit,
            )

    requested_mode = None if cache_enabled else mode
    requested_since = None if cache_enabled else since
    requested_result_limit = None if cache_enabled else limit

    async with session_factory() as session:
        requested_limit = (
            max(int(requested_result_limit), 1)
            if requested_result_limit is not None
            else (
                _COMPACT_OUTCOME_REFRESH_BATCH_ROWS
                if _force_compact_refresh
                else _COMPACT_OUTCOME_MAX_HISTORY_ROWS
            )
        )
        histories = await load_okx_position_history_records(
            session,
            mode=requested_mode,
            since=requested_since,
            until=until,
            limit=requested_limit,
        )
        since_utc = _as_utc(requested_since)
        if since_utc is not None:
            histories = [
                history for history in histories if _history_matches_since(history, since_utc)
            ]
        if requested_result_limit is not None:
            histories = histories[:requested_limit]

        history_inst_ids = {
            str(history.inst_id or "").strip().upper()
            for history in histories
            if str(history.inst_id or "").strip()
        }
        history_modes = {
            "live" if str(history.mode or "").strip().lower() == "live" else "paper"
            for history in histories
        }
        bill_stmt = select(OkxAccountBill)
        if history_inst_ids:
            bill_stmt = bill_stmt.where(OkxAccountBill.inst_id.in_(history_inst_ids))
        if history_modes:
            bill_stmt = bill_stmt.where(OkxAccountBill.mode.in_(history_modes))
        lifecycle_windows = [
            (_as_utc(history.opened_at), _as_utc(history.updated_at_okx)) for history in histories
        ]
        if lifecycle_windows and all(
            opened_at is not None and closed_at is not None and closed_at >= opened_at
            for opened_at, closed_at in lifecycle_windows
        ):
            bill_stmt = bill_stmt.where(
                OkxAccountBill.bill_ts
                >= min(opened_at for opened_at, _ in lifecycle_windows if opened_at is not None),
                OkxAccountBill.bill_ts
                <= max(closed_at for _, closed_at in lifecycle_windows if closed_at is not None),
            )
        account_bills = (
            list((await session.execute(bill_stmt)).scalars().all())
            if histories and history_inst_ids
            else []
        )

        position_ids = {
            int(value)
            for history in histories
            for value in (history.position_ids or [])
            if str(value or "").isdigit() and int(value) > 0
        }
        exchange_order_ids = {
            str(value or "").strip()
            for history in histories
            for value in [
                *(history.entry_order_ids or []),
                *(history.close_order_ids or []),
                *(history.linked_order_ids or []),
            ]
            if str(value or "").strip()
        }
        positions = (
            list(
                (
                    await session.execute(
                        select(Position)
                        .where(Position.id.in_(position_ids))
                        .options(
                            load_only(
                                Position.id,
                                Position.model_name,
                                Position.stop_loss_price,
                                Position.take_profit_price,
                                raiseload=True,
                            )
                        )
                    )
                )
                .scalars()
                .all()
            )
            if position_ids
            else []
        )
        orders: list[Order] = []
        ordered_exchange_ids = sorted(exchange_order_ids)
        for offset in range(0, len(ordered_exchange_ids), _DECISION_PROJECTION_QUERY_BATCH_SIZE):
            exchange_batch = ordered_exchange_ids[
                offset : offset + _DECISION_PROJECTION_QUERY_BATCH_SIZE
            ]
            order_stmt = select(Order).where(Order.exchange_order_id.in_(exchange_batch))
            if history_modes:
                order_stmt = order_stmt.where(Order.execution_mode.in_(history_modes))
            orders.extend((await session.execute(order_stmt)).scalars().all())
        decision_ids = {
            int(order.decision_id or 0) for order in orders if int(order.decision_id or 0) > 0
        }
        if decision_ids and compact:
            decision_columns = [
                AIDecision.id,
                AIDecision.model_name,
                AIDecision.stop_loss_pct,
                AIDecision.take_profit_pct,
            ]
            include_decision_payload = bool(include_decision_evidence)
            if include_specialist_evidence:
                for key in _SPECIALIST_TOOLS:
                    decision_columns.extend(
                        (
                            AIDecision.raw_llm_response[("local_ai_tools", key)].label(
                                f"runtime_{key}"
                            ),
                            AIDecision.raw_llm_response[("unified", "local_ai_tools", key)].label(
                                f"unified_{key}"
                            ),
                        )
                    )
            if include_decision_payload:
                decision_columns.append(AIDecision.decision_learning_snapshot)
            else:
                # Do not drop the decision contract from compact outcome reads.
                # The authoritative sample still needs the exact entry
                # authority/strategy lineage, but loading the full JSON snapshot
                # caused busy PostgreSQL instances to detoast oversized rows.
                decision_columns.extend(
                    AIDecision.decision_learning_snapshot[key].label(f"learning_{key}")
                    for key in _COMPACT_DECISION_LEARNING_KEYS
                )
            if include_training_features:
                decision_columns.extend(
                    AIDecision.feature_snapshot[key].label(f"feature_{key}")
                    for key in _COMPACT_TRAINING_FEATURE_KEYS
                )
                decision_columns.extend(
                    AIDecision.feature_snapshot.op("->")(key)
                    .is_not(None)
                    .label(f"feature_present_{key}")
                    for key in FROZEN_TRAINING_FEATURE_KEYS
                )
            # PostgreSQL can spend minutes detoasting a single large IN query
            # against ``ai_decisions``.  Keep each projection bounded so one
            # slow/oversized decision payload cannot time out the whole
            # authoritative outcome refresh.
            ordered_decision_ids = sorted(decision_ids)
            decision_rows: list[Any] = []
            for offset in range(
                0, len(ordered_decision_ids), _DECISION_PROJECTION_QUERY_BATCH_SIZE
            ):
                decision_batch = ordered_decision_ids[
                    offset : offset + _DECISION_PROJECTION_QUERY_BATCH_SIZE
                ]
                decision_rows.extend(
                    (
                        await session.execute(
                            select(*decision_columns).where(AIDecision.id.in_(decision_batch))
                        )
                    ).all()
                )
            if include_specialist_evidence:
                specialist_by_decision = {
                    row.id: _evaluation_evidence(row) for row in decision_rows
                }
            decisions = [
                SimpleNamespace(
                    id=row.id,
                    model_name=row.model_name,
                    stop_loss_pct=row.stop_loss_pct,
                    take_profit_pct=row.take_profit_pct,
                    feature_snapshot=_decision_feature_projection(row),
                    decision_learning_snapshot=_decision_learning_projection(
                        row,
                        include_full_snapshot=include_decision_payload,
                    ),
                    raw_llm_response=_decision_learning_projection(
                        row,
                        include_full_snapshot=include_decision_payload,
                    ),
                )
                for row in decision_rows
            ]
        else:
            decisions = (
                list(
                    (
                        await session.execute(
                            select(AIDecision).where(AIDecision.id.in_(decision_ids))
                        )
                    )
                    .scalars()
                    .all()
                )
                if decision_ids
                else []
            )
        reflections = (
            list(
                (
                    await session.execute(
                        select(TradeReflection)
                        .where(TradeReflection.position_id.in_(position_ids))
                        .options(
                            load_only(
                                TradeReflection.id,
                                TradeReflection.position_id,
                                TradeReflection.source,
                                TradeReflection.outcome,
                                TradeReflection.mistake_summary,
                                TradeReflection.improvement_summary,
                                TradeReflection.created_at,
                                raiseload=True,
                            )
                        )
                    )
                )
                .scalars()
                .all()
            )
            if position_ids
            else []
        )
        shadow_stmt = select(ShadowBacktest).where(ShadowBacktest.decision_id.in_(decision_ids))
        if compact:
            shadow_stmt = (
                shadow_stmt.options(
                    load_only(
                        ShadowBacktest.id,
                        ShadowBacktest.decision_id,
                        ShadowBacktest.status,
                        ShadowBacktest.horizon_minutes,
                        ShadowBacktest.long_return_pct,
                        ShadowBacktest.short_return_pct,
                        ShadowBacktest.best_action,
                    )
                )
                .order_by(ShadowBacktest.created_at.desc())
                .limit(
                    min(
                        _COMPACT_OUTCOME_MAX_SHADOW_ROWS,
                        max(len(decision_ids) * 4, 100),
                    )
                )
            )
        shadows = list((await session.execute(shadow_stmt)).scalars().all()) if decision_ids else []

    positions_by_id = {int(row.id): row for row in positions}
    orders_by_exchange_id = authoritative_orders_by_exchange_id(orders)
    decisions_by_id = {int(row.id): row for row in decisions}
    decision_raw_by_order_id = {
        order_id: _decision_learning_payload(decisions_by_id.get(int(order.decision_id or 0)))
        for order_id, order in orders_by_exchange_id.items()
        if int(order.decision_id or 0) > 0
    }
    decision_feature_by_order_id = {
        order_id: dict(decision.feature_snapshot or {})
        for order_id, order in orders_by_exchange_id.items()
        if int(order.decision_id or 0) > 0
        and (decision := decisions_by_id.get(int(order.decision_id or 0))) is not None
        and isinstance(decision.feature_snapshot, dict)
    }
    decision_execution_by_order_id = {
        order_id: {
            "decision_id": int(decision.id or 0),
            "model_name": str(decision.model_name or ""),
            "stop_loss_pct": _safe_float(decision.stop_loss_pct, None),
            "take_profit_pct": _safe_float(decision.take_profit_pct, None),
        }
        for order_id, order in orders_by_exchange_id.items()
        if int(order.decision_id or 0) > 0
        and (decision := decisions_by_id.get(int(order.decision_id or 0))) is not None
    }
    reflections_by_position_id = {
        int(row.position_id): row
        for row in sorted(reflections, key=lambda item: int(item.id or 0), reverse=True)
        if int(row.position_id or 0) > 0
    }
    shadows_by_decision_id: dict[int, list[Any]] = {}
    for row in shadows:
        shadows_by_decision_id.setdefault(int(row.decision_id or 0), []).append(row)
    funding_bill_facts_by_lifecycle = build_funding_bill_lifecycle_facts(
        histories,
        account_bills,
    )
    results: list[dict[str, Any]] = []
    for history in histories:
        sample = build_okx_history_training_sample(
            history,
            positions_by_id=positions_by_id,
            orders_by_exchange_id=orders_by_exchange_id,
            decision_raw_by_order_id=decision_raw_by_order_id,
            decision_feature_by_order_id=decision_feature_by_order_id,
            decision_execution_by_order_id=decision_execution_by_order_id,
            funding_bill_lifecycle_facts=funding_bill_facts_by_lifecycle.get(
                str(history.row_identity or ""),
                {
                    "mirror_available": True,
                    "bill_count": 0,
                    "bill_ids": [],
                    "signed_funding_fee_usdt": 0.0,
                    "shared_bill_ids": [],
                    "attribution_complete": True,
                    "source": "okx_account_bills",
                },
            ),
        )
        reflection = next(
            (
                reflections_by_position_id[position_id]
                for position_id in sample.get("position_ids", [])
                if position_id in reflections_by_position_id
            ),
            None,
        )
        outcome = build_authoritative_trade_outcome(
            sample,
            reflection=reflection,
            shadow_rows=shadows_by_decision_id.get(int(sample.get("decision_id") or 0), []),
        )
        if include_specialist_evidence:
            raw = _safe_dict(outcome.get("raw_llm_response"))
            raw.pop("unified", None)
            raw.pop("local_ai_tools", None)
            if tools := specialist_by_decision.get(outcome.get("decision_id")):
                raw["local_ai_tools"] = tools
            outcome["raw_llm_response"] = raw
        if compact and not include_decision_evidence:
            outcome.pop("raw_llm_response", None)
        results.append(outcome)
    results.reverse()
    if cache_enabled:
        previous_outcomes = (
            _compact_outcome_cache[1]
            if _force_compact_refresh and _compact_outcome_cache is not None
            else []
        )
        cached_results = (
            _merge_compact_outcomes(previous_outcomes, results) if previous_outcomes else results
        )
        _compact_outcome_cache = (time.monotonic(), cached_results)
        return _filter_compact_outcomes(
            cached_results,
            mode=mode,
            since=since,
            limit=limit,
        )
    return results


def _decision_learning_payload(decision: Any | None) -> dict[str, Any]:
    if decision is None:
        return {}
    raw = _safe_dict(getattr(decision, "raw_llm_response", None))
    if raw and not is_ai_decision_retention_payload(raw):
        return raw
    return _safe_dict(getattr(decision, "decision_learning_snapshot", None))
