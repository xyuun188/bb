"""Train the server-side local quant tools from local trading history."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import asyncio
import importlib
import inspect
import json
import math
import os
import sys
from collections import Counter, deque
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TextIO

import httpx
from sqlalchemy import func, select

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.runtime_env_bootstrap import (  # noqa: E402
    drop_privileges_to_runtime_user_if_needed,
    load_runtime_env_files,
)

load_runtime_env_files(project_root=ROOT)
drop_privileges_to_runtime_user_if_needed(project_root=ROOT)

from config.settings import settings  # noqa: E402
from core.market_facts import market_fact_contract_reasons  # noqa: E402
from core.okx_instrument_filter import OKX_CRYPTO_UNIVERSE_POLICY
from core.safe_output import safe_error_text, safe_print, safe_response_error_text  # noqa: E402
from core.training_feature_snapshot import compact_training_feature_snapshot  # noqa: E402
from core.url_safety import normalize_http_base_url  # noqa: E402
from db.session import close_db, get_read_session_ctx  # noqa: E402
from models.learning import ShadowBacktest  # noqa: E402
from models.market_data import Kline  # noqa: E402
from models.news import NewsArticle, SocialPost  # noqa: E402
from scripts.run_phase3_paper_resume_observation import (
    DEFAULT_REPORT_DIR as PAPER_OBSERVATION_REPORT_DIR,
)  # noqa: E402
from scripts.run_phase3_paper_resume_observation import (
    collect_phase3_paper_resume_observation,
)
from scripts.run_phase3_paper_resume_observation import (
    write_report as write_paper_observation_report,
)
from services.authoritative_trade_outcome import load_authoritative_trade_outcomes  # noqa: E402
from services.execution_cost_model import round_trip_fee_pct  # noqa: E402
from services.local_ai_training_contract import (  # noqa: E402
    LOCAL_AI_TOOLS_TRAIN_RESULT_PREFIX,
    LOCAL_AI_TOOLS_TRAINING_TRANSPORT_VERSION,
)
from services.ml_training_contract import PRIMARY_PREDICTION_HORIZON_MINUTES
from services.ml_training_dataset import crypto_shadow_candidate_filters
from services.model_promotion_policy import (
    build_phase3_promotion_recommendation,
    build_return_objective_report,
)
from services.okx_training_gate import okx_training_refresh_gate
from services.shadow_training_quarantine import quarantine_dirty_shadow_samples
from services.trading_params import DEFAULT_TRADING_PARAMS
from services.training_data_quality import (
    COMPACT_SEQUENCE_SERIES_FORMAT,
    annotate_training_payload,
    artifact_bound_governance_report,
)
from services.training_epoch import (
    CURRENT_TRAINING_EPOCH_POLICY,
    load_training_data_start,
)

# Public compatibility entry point used by dashboard/status probes.  Training
# itself uses the canonical data-start policy; exposing the alias keeps all
# callers on the same epoch marker without maintaining a second implementation.
load_training_epoch_start = load_training_data_start

_AUTH_FAILURE_STATUS_CODES = {401, 403}
_ERROR_EXCERPT_LIMIT = 700
_REMOTE_TRAINING_TRANSPORT_VERSION = LOCAL_AI_TOOLS_TRAINING_TRANSPORT_VERSION
_REMOTE_TRAINING_MAX_SHADOW_SAMPLES = 512
_REMOTE_COMPARISON_MAX_SHADOW_SAMPLES = 512
_COVERAGE_TRAINING_DAYS = 14
_COVERAGE_SHADOW_SAMPLES_PER_DAY = 128
_EXECUTABLE_SHADOW_CANDIDATE_MULTIPLIER = 8
_SHADOW_IDENTITY_MODULUS = 2_000_000_011
_SHADOW_IDENTITY_MULTIPLIER = 1_000_003
_REMOTE_TRAINING_MAX_TRADE_SAMPLES = 128
_REMOTE_TRAINING_MAX_SEQUENCE_SAMPLES = 32
_REMOTE_TRAINING_MAX_SEQUENCE_LENGTH = 128
_REMOTE_TRAINING_MAX_TEXT_SAMPLES = 128
_SEQUENCE_ROWS_PER_SERIES_LIMIT = _REMOTE_TRAINING_MAX_SEQUENCE_LENGTH
_LOCAL_ML_TRAINING_PARAMS = DEFAULT_TRADING_PARAMS.local_ml_training
_LOCAL_AI_TOOLS_TEXT_FEATURE_KEYS = {
    "symbol", "open_interest_value_unit", "technical_indicator_timeframe",
    "short_returns_timeframe", "volume_ratio_timeframe", "entry_activity_volume_timeframe",
}
_LOCAL_AI_TOOLS_FEATURE_KEYS = {
    *_LOCAL_AI_TOOLS_TEXT_FEATURE_KEYS,
    "change_24h_pct",
    "spread_pct",
    "rsi_14",
    "rsi_7",
    "macd",
    "macd_signal",
    "macd_diff",
    "stoch_k",
    "adx_14",
    "bb_width",
    "bb_pct",
    "atr_14",
    "atr_pct",
    "current_price",
    "close",
    "volume_ratio",
    "returns_1",
    "returns_5",
    "returns_20",
    "volatility_20",
    "price_vs_sma20",
    "price_vs_sma50",
    "funding_rate",
    "funding_interval_minutes",
    "funding_interval_hours",
    "round_trip_fee_pct",
    "volume_24h",
    "open_interest_value",
    "orderbook_imbalance",
    "orderbook_bid_depth",
    "orderbook_ask_depth",
    "news_sentiment_avg",
    "social_sentiment_avg",
    "social_mention_count",
    "news_article_count",
    "decision_confidence",
    "horizon_minutes",
}
_LOCAL_AI_TOOLS_SEQUENCE_KEYS = {
    "close_sequence",
    "volume_sequence",
    "recent_closes",
    "recent_volumes",
}
_LOCAL_AI_TOOLS_MAX_SEQUENCE_LENGTH = 80
_LOCAL_AI_TOOLS_SHADOW_READ_PAGE_SIZE = 500
_TRAINING_READ_STATEMENT_TIMEOUT_MS = 120_000
_TRAINING_IDLE_TRANSACTION_TIMEOUT_MS = 180_000
_TRAINING_LOCK_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "local_ai_tools_training.lock"
)
_LOCAL_AI_TOOLS_SHADOW_TOOL_KEYS = {
    "available",
    "status",
    "model",
    "route_mode",
    "fallback_reason",
    "best_side",
    "side",
    "direction",
    "expected_move_pct",
    "loss_probability",
    "profit_quality_score",
    "confidence",
    "specialist_inference_active",
    "specialist_primary_model",
    "specialist_challenger_model",
    "specialist_artifacts_ready",
    "timesfm_shadow_expected_return_pct",
    "timesfm_shadow_expected_move_pct",
    "timesfm_shadow_side",
    "timesfm_shadow_confidence",
    "timesfm_shadow_horizon_step",
    "chronos_shadow_expected_return_pct",
    "chronos_shadow_expected_move_pct",
    "chronos_shadow_side",
    "chronos_shadow_confidence",
    "chronos_shadow_horizon_step",
}
_LOCAL_AI_TOOLS_SHADOW_FEATURE_SNAPSHOT_KEYS = tuple(
    sorted(
        _LOCAL_AI_TOOLS_FEATURE_KEYS - {"symbol", "decision_confidence", "horizon_minutes"}
    )
)
_LOCAL_AI_TOOLS_SHADOW_FEATURE_COLUMN_PREFIX = "local_tools_feature__"
_LOCAL_AI_TOOLS_SHADOW_PROFESSIONAL_KEYS = {
    "kind",
    "primary_model",
    "challenger_model",
    "artifacts_ready",
    "actual_inference",
    "baseline_response",
    "baseline_model",
    "activation_blocker",
    "promotion_flow",
}


def _training_read_session_ctx():
    return get_read_session_ctx(
        statement_timeout_ms=_TRAINING_READ_STATEMENT_TIMEOUT_MS,
        idle_transaction_timeout_ms=_TRAINING_IDLE_TRANSACTION_TIMEOUT_MS,
    )


async def _refresh_paper_observation_report_for_training() -> dict[str, Any]:
    """Collect promotion evidence at training time and persist the exact snapshot used."""

    try:
        report = await collect_phase3_paper_resume_observation()
        report["training_refresh"] = {
            "refreshed_inline": True,
            "reason": "training_promotion_evaluation",
            "refreshed_at": datetime.now(UTC).isoformat(),
        }
        write_paper_observation_report(
            report,
            settings.data_dir / PAPER_OBSERVATION_REPORT_DIR,
            indent=None,
        )
        report.setdefault("available", True)
        return report
    except Exception as exc:
        return {
            "available": False,
            "status": "refresh_failed",
            "can_use_for_promotion": False,
            "read_only": True,
            "audit_only": True,
            "mutates_database": False,
            "starts_trading_service": False,
            "submits_orders": False,
            "changes_model_routing": False,
            "error": safe_error_text(exc, limit=180),
            "training_refresh": {
                "refreshed_inline": False,
                "reason": "training_promotion_evaluation",
                "failed_at": datetime.now(UTC).isoformat(),
            },
        }


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_utc(value: Any) -> datetime | None:
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _coverage_timestamp(value: Any) -> datetime | None:
    try:
        result = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return result.astimezone(UTC) if result.tzinfo is not None else None


def _parse_coverage_timestamp(value: str) -> datetime:
    timestamp = _coverage_timestamp(value)
    if timestamp is None:
        raise argparse.ArgumentTypeError("expected an ISO timestamp with timezone")
    return timestamp


def _snapshot(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if not value:
        return {}
    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _text(value: Any) -> str:
    return str(value or "").strip()


def _compact_numeric(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in {float("inf"), float("-inf")}:
        return None
    return number


def _compact_sequence(value: Any) -> list[float]:
    if not isinstance(value, list):
        return []
    out: list[float] = []
    for item in value[-_LOCAL_AI_TOOLS_MAX_SEQUENCE_LENGTH:]:
        number = _compact_numeric(item)
        if number is not None:
            out.append(number)
    return out


def _compact_local_ai_tools_features(features: dict[str, Any]) -> dict[str, Any]:
    if "feature_availability_contract" in features:
        # Quality verification still needs the exact sealed inputs. Numerical
        # projection belongs in _training_transport_features after that check.
        return compact_training_feature_snapshot(features)
    compact: dict[str, Any] = {}
    for key in _LOCAL_AI_TOOLS_FEATURE_KEYS:
        if key not in features:
            continue
        if key in _LOCAL_AI_TOOLS_TEXT_FEATURE_KEYS:
            symbol = str(features.get(key) or "").strip()
            if symbol:
                compact[key] = symbol[:40]
            continue
        number = _compact_numeric(features.get(key))
        if number is not None:
            compact[key] = number
    if features.get("historical_market_path_only") is True:
        compact["historical_market_path_only"] = True
    historical_rebuild_version = str(
        features.get("historical_shadow_rebuild_version") or ""
    ).strip()
    if historical_rebuild_version:
        compact["historical_shadow_rebuild_version"] = historical_rebuild_version[:160]
    for key in _LOCAL_AI_TOOLS_SEQUENCE_KEYS:
        sequence = _compact_sequence(features.get(key))
        if sequence:
            compact[key] = sequence
    shadow = _compact_local_ai_tools_shadow(features.get("local_ai_tools_shadow"))
    if shadow:
        compact["local_ai_tools_shadow"] = shadow
    for contract_key in ("training_market_fact_contract", "training_label_contract"):
        contract = features.get(contract_key)
        if isinstance(contract, dict) and contract:
            compact[contract_key] = dict(contract)
    return compact


_TRAINING_SAMPLE_SCALAR_KEYS = (
    "id",
    "decision_id",
    "position_id",
    "symbol",
    "analysis_type",
    "decision_action",
    "decision_confidence",
    "horizon_minutes",
    "label_version",
    "label_timestamp",
    "decision_timestamp",
    "long_return_pct",
    "short_return_pct",
    "best_action",
    "missed_opportunity",
    "sample_weight",
    "data_quality_status",
    "data_quality_score",
    "exclude_from_training",
    "quality_reasons",
    "correlation_weight",
    "side",
    "lifecycle_key",
    "holding_minutes",
    "opened_at",
    "closed_at",
    "updated_at",
    "realized_pnl",
)

_TRAINING_PROFIT_TASK_FIELDS = {
    "market_opportunity_distribution": (
        "eligible",
        "source_authority",
        "long_gross_market_return_pct",
        "short_gross_market_return_pct",
    ),
    "execution_cost_and_slippage_distribution": (
        "eligible",
        "source_authority",
        "horizon_minutes",
        "long_total_cost_pct",
        "short_total_cost_pct",
        "total_cost_pct",
        "slippage_pct",
    ),
    "authoritative_realized_return_distribution": (
        "eligible",
        "source_authority",
        "net_return_after_all_cost_pct",
        "side",
        "stop_loss_slippage_pct",
    ),
}


def _training_transport_features(features: Any) -> dict[str, Any]:
    """Keep only scalar features consumed by the remote model factory.

    Raw model transcripts and evidence contracts remain in the platform audit
    database and quality report. They are not inputs to the numerical models and
    must not cross the model-server tunnel with every rebuild.
    """

    if not isinstance(features, dict):
        return {}
    compact: dict[str, Any] = {}
    for key in _LOCAL_AI_TOOLS_FEATURE_KEYS:
        if key not in features:
            continue
        value = features.get(key)
        if key in _LOCAL_AI_TOOLS_TEXT_FEATURE_KEYS:
            text = str(value or "").strip()
            if text:
                compact[key] = text[:40]
            continue
        number = _compact_numeric(value)
        if number is not None:
            compact[key] = number
    if features.get("historical_market_path_only") is True:
        compact["historical_market_path_only"] = True
    historical_rebuild_version = str(
        features.get("historical_shadow_rebuild_version") or ""
    ).strip()
    if historical_rebuild_version:
        compact["historical_shadow_rebuild_version"] = historical_rebuild_version[:160]
    return compact


def _training_transport_profit_supervision(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    compact = {"version": str(value.get("version") or "")[:120]}
    tasks = value.get("tasks") or {}
    compact_tasks: dict[str, dict[str, Any]] = {}
    if isinstance(tasks, dict):
        for task_name, fields in _TRAINING_PROFIT_TASK_FIELDS.items():
            source = tasks.get(task_name)
            if not isinstance(source, dict):
                continue
            task = {
                field: source.get(field)
                for field in fields
                if field in source
            }
            if task:
                compact_tasks[task_name] = task
    compact["tasks"] = compact_tasks
    return compact


def _evenly_spaced_rows(
    rows: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    """Bound a chronological view while retaining both ends of its history."""

    if len(rows) <= max(int(limit), 1):
        return list(rows)
    target = max(int(limit), 1)
    if target == 1:
        return [rows[-1]]
    last_index = len(rows) - 1
    indices = [round(index * last_index / (target - 1)) for index in range(target)]
    return [rows[index] for index in indices]


def _stable_identity_shadow_rows(
    rows: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    """Keep history endpoints and a bounded, outcome-independent identity sample."""

    ordered = sorted(rows, key=lambda row: int(row["id"]))
    target = max(int(limit), 2)
    if len(ordered) <= target:
        return ordered
    interior = sorted(
        ordered[1:-1],
        key=lambda row: (
            (int(row["id"]) % _SHADOW_IDENTITY_MODULUS)
            * _SHADOW_IDENTITY_MULTIPLIER % _SHADOW_IDENTITY_MODULUS,
            int(row["id"]),
        ),
    )[:target - 2]
    return sorted([ordered[0], *interior, ordered[-1]], key=lambda row: int(row["id"]))


def _transport_sample(sample: dict[str, Any], *, kind: str) -> dict[str, Any]:
    """Project one annotated sample to the model factory's input contract."""

    if kind == "sequence":
        sequence = {
            key: sample.get(key)
            for key in (
                "symbol",
                "timeframe",
                "sequence_format",
                "first_open_time",
                "last_open_time",
                "label_name",
                "label_version",
                "close_sequence",
                "volume_sequence",
                "sample_weight",
                "exclude_from_training",
                "data_quality_status",
                "quality_reasons",
            )
            if key in sample
        }
        closes = list(sequence.get("close_sequence") or [])
        volumes = list(sequence.get("volume_sequence") or [])
        length = min(
            len(closes),
            len(volumes),
            _REMOTE_TRAINING_MAX_SEQUENCE_LENGTH,
        )
        sequence["close_sequence"] = closes[-length:] if length else []
        sequence["volume_sequence"] = volumes[-length:] if length else []
        sequence["observation_count"] = max(length - 31, 0)
        return sequence

    projected = {
        key: sample.get(key)
        for key in _TRAINING_SAMPLE_SCALAR_KEYS
        if key in sample
    }
    if kind == "shadow":
        features = _snapshot(sample.get("features"))
        label = _snapshot(features.get("training_label_contract"))
        label = _snapshot(label.get("labels")) or label
        # Quality validation uses the row's scheduled time. Only the model
        # transport replaces it with the verified result-availability clock.
        projected["label_timestamp"] = label.get("label_timestamp")
        projected["decision_timestamp"] = features.get("original_decision_timestamp")
    projected["features"] = _training_transport_features(sample.get("features"))
    if "profit_supervision" in sample:
        projected["profit_supervision"] = _training_transport_profit_supervision(
            sample.get("profit_supervision")
        )
    correlation = sample.get("correlation_weight") or {}
    if isinstance(correlation, dict):
        correlation_group = str(correlation.get("correlation_group") or "").strip()
        projected["correlation_weight"] = (
            {"correlation_group": correlation_group[:200]}
            if correlation_group
            else {}
        )
    return projected


def _build_training_transport_views(
    training_payload: dict[str, Any],
    *,
    shadow_budget: int = _REMOTE_TRAINING_MAX_SHADOW_SAMPLES,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Build bounded, audit-linked views for the remote training request."""

    source_rows = {
        "shadow": list(training_payload.get("shadow_samples") or []),
        "trade": list(training_payload.get("trade_samples") or []),
        "sequence": list(training_payload.get("sequence_samples") or []),
        "text_sentiment": list(training_payload.get("text_sentiment_samples") or []),
    }
    selected = {
        "shadow": [
            _transport_sample(row, kind="shadow")
            for row in _evenly_spaced_rows(
                source_rows["shadow"], shadow_budget
            )
        ],
        "trade": [
            _transport_sample(row, kind="trade")
            for row in _evenly_spaced_rows(
                source_rows["trade"], _REMOTE_TRAINING_MAX_TRADE_SAMPLES
            )
        ],
        "sequence": [
            _transport_sample(row, kind="sequence")
            for row in _evenly_spaced_rows(
                source_rows["sequence"], _REMOTE_TRAINING_MAX_SEQUENCE_SAMPLES
            )
        ],
        "text_sentiment": [
            {
                key: row.get(key)
                for key in (
                    "id",
                    "source",
                    "platform",
                    "text",
                    "sentiment_score",
                    "engagement_count",
                    "symbols",
                    "created_at",
                    "label_timestamp",
                    "sample_weight",
                    "exclude_from_training",
                    "data_quality_status",
                    "quality_reasons",
                )
                if key in row
            }
            for row in _evenly_spaced_rows(
                source_rows["text_sentiment"], _REMOTE_TRAINING_MAX_TEXT_SAMPLES
            )
        ],
    }
    transport_report = {
        "version": _REMOTE_TRAINING_TRANSPORT_VERSION,
        "source_sample_counts": {key: len(value) for key, value in source_rows.items()},
        "sent_sample_counts": {key: len(value) for key, value in selected.items()},
        "limits": {
            "shadow_samples": shadow_budget,
            "trade_samples": _REMOTE_TRAINING_MAX_TRADE_SAMPLES,
            "sequence_samples": _REMOTE_TRAINING_MAX_SEQUENCE_SAMPLES,
            "sequence_length": _REMOTE_TRAINING_MAX_SEQUENCE_LENGTH,
            "text_sentiment_samples": _REMOTE_TRAINING_MAX_TEXT_SAMPLES,
        },
        "raw_evidence_policy": "retained_on_platform;excluded_from_remote_training_transport",
    }
    return selected, transport_report


def _compact_shadow_scalar(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    number = _compact_numeric(value)
    if number is not None:
        return number
    if isinstance(value, str):
        return value.strip()[:160]
    return None


def _compact_professional_shadow(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    compact: dict[str, Any] = {}
    for key in _LOCAL_AI_TOOLS_SHADOW_PROFESSIONAL_KEYS:
        if key not in value:
            continue
        item = _compact_shadow_scalar(value.get(key))
        if item is not None:
            compact[key] = item

    def compact_shadow_result(result: Any) -> dict[str, Any]:
        if not isinstance(result, dict):
            return {}
        compact_result = {}
        for key in (
            "model",
            "actual_inference",
            "expected_return_pct",
            "expected_move_pct",
            "best_side",
            "direction",
            "confidence",
            "horizon_step",
            "sequence_length",
            "prediction_count",
        ):
            item = _compact_shadow_scalar(result.get(key))
            if item is not None:
                compact_result[key] = item
        return compact_result

    result = value.get("shadow_result")
    if isinstance(result, dict):
        compact_result = compact_shadow_result(result)
        if compact_result:
            compact["shadow_result"] = compact_result
    for key in ("primary_shadow_result", "challenger_shadow_result"):
        compact_result = compact_shadow_result(value.get(key))
        if compact_result:
            compact[key] = compact_result
    return compact


def _compact_local_ai_tools_shadow(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    compact: dict[str, Any] = {}
    status = _compact_shadow_scalar(value.get("status"))
    if status:
        compact["status"] = status
    for tool_name in (
        "profit_prediction",
        "time_series_prediction",
        "sentiment_analysis",
        "exit_advice",
    ):
        tool = value.get(tool_name)
        if not isinstance(tool, dict):
            continue
        item = {}
        for key in _LOCAL_AI_TOOLS_SHADOW_TOOL_KEYS:
            if key not in tool:
                continue
            scalar = _compact_shadow_scalar(tool.get(key))
            if scalar is not None:
                item[key] = scalar
        professional = _compact_professional_shadow(tool.get("professional_model_shadow"))
        if professional:
            item["professional_model_shadow"] = professional
        if item:
            compact[tool_name] = item
    return compact


def _normalize_base_url(raw_base_url: str) -> str:
    """Validate the configured local AI tools API base URL."""
    if not str(raw_base_url or "").strip():
        raise RuntimeError(
            "LOCAL_AI_TOOLS_API_BASE is empty; configure local_ai_tools_api_base "
            "or pass --base-url before training local AI tools."
        )
    try:
        return normalize_http_base_url(
            raw_base_url,
            field_name="LOCAL_AI_TOOLS_API_BASE",
        )
    except ValueError as exc:
        raise RuntimeError(safe_error_text(exc)) from exc


def _build_auth_headers(api_key: str | None = None) -> dict[str, str]:
    key = str(settings.local_ai_tools_api_key if api_key is None else api_key or "").strip()
    if not key:
        return {}
    return {"Authorization": f"Bearer {key}"}


def _response_error_excerpt(response: httpx.Response) -> str:
    return safe_response_error_text(response, limit=_ERROR_EXCERPT_LIMIT)


def _raise_for_training_response(response: httpx.Response) -> None:
    if response.is_success:
        return

    detail = _response_error_excerpt(response)
    if response.status_code in _AUTH_FAILURE_STATUS_CODES:
        message = (
            f"Local AI tools training request was rejected with HTTP {response.status_code}. "
            "Check that LOCAL_AI_TOOLS_API_KEY in /data/trade_ai/local_ai_tools.env "
            "matches local_ai_tools_api_key on this app side. The key itself is never printed."
        )
    else:
        message = f"Local AI tools training request failed with HTTP {response.status_code}."

    if detail:
        message = f"{message} Service response: {detail}"
    raise RuntimeError(message)


async def _post_training_payload(
    base_url: str,
    payload: dict[str, Any],
    *,
    request_timeout: float,
    auth_token: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    normalized_base_url = _normalize_base_url(base_url)
    headers = _build_auth_headers(auth_token)
    timeout = httpx.Timeout(
        connect=request_timeout,
        read=None,
        write=None,
        pool=request_timeout,
    )
    try:
        async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
            response = await client.post(
                f"{normalized_base_url}/train",
                json=payload,
                headers=headers,
            )
    except httpx.RequestError as exc:
        raise RuntimeError(
            f"Local AI tools training request could not reach the service: {safe_error_text(exc)}"
        ) from exc

    _raise_for_training_response(response)
    try:
        parsed = response.json()
    except ValueError as exc:
        raise RuntimeError("Local AI tools training response was not valid JSON.") from exc
    return dict(parsed) if isinstance(parsed, Mapping) else {"value": parsed}


def _shadow_sample_columns() -> tuple[Any, ...]:
    return (
        ShadowBacktest.id,
        ShadowBacktest.decision_id,
        ShadowBacktest.symbol,
        ShadowBacktest.analysis_type,
        ShadowBacktest.decision_action,
        ShadowBacktest.decision_confidence,
        ShadowBacktest.due_at,
        ShadowBacktest.horizon_minutes,
        ShadowBacktest.label_version,
        ShadowBacktest.long_return_pct,
        ShadowBacktest.short_return_pct,
        ShadowBacktest.best_action,
        ShadowBacktest.missed_opportunity,
        ShadowBacktest.training_feature_snapshot,
        ShadowBacktest.feature_snapshot["training_market_fact_contract"].label(
            "raw_training_market_fact_contract"
        ),
    )


def _restore_linked_training_market_fact_contract(
    features: dict[str, Any],
    raw_contract: Any,
) -> dict[str, Any]:
    """Recover compacted label provenance only when the immutable label links it."""

    if not isinstance(raw_contract, dict) or not raw_contract:
        return features
    label_contract = features.get("training_label_contract")
    if not isinstance(label_contract, dict):
        return features

    compacted = compact_training_feature_snapshot(
        {"training_market_fact_contract": raw_contract}
    )
    recovered = compacted.get("training_market_fact_contract")
    if not isinstance(recovered, dict) or not recovered:
        return features

    data_fingerprint = str(recovered.get("data_fingerprint") or "")
    path_fingerprint = str(recovered.get("path_fingerprint") or "")
    if (
        not data_fingerprint
        or not path_fingerprint
        or label_contract.get("market_fact_data_fingerprint") != data_fingerprint
        or label_contract.get("path_fingerprint") != path_fingerprint
    ):
        return features

    stored = features.get("training_market_fact_contract")
    stored = stored if isinstance(stored, dict) else {}
    raw_path = raw_contract.get("price_path")
    raw_path = raw_path if isinstance(raw_path, dict) else {}
    for key, stored_value in stored.items():
        if stored_value is None:
            continue
        recovered_value = recovered.get(key)
        if stored_value == recovered_value:
            continue
        if (
            key == "path_status"
            and stored_value == raw_path.get("status")
            and recovered_value == raw_contract.get("path_status")
        ):
            continue
        if key in recovered:
            return features

    linked_contract = {
        **recovered,
        **{key: value for key, value in stored.items() if value is not None},
    }
    if recovered.get("path_status") is not None:
        linked_contract["path_status"] = recovered["path_status"]
    return {**features, "training_market_fact_contract": linked_contract}


def _shadow_sample_from_mapping(mapping: Mapping[str, Any]) -> dict[str, Any]:
    features = _snapshot(mapping.get("training_feature_snapshot"))
    features = _restore_linked_training_market_fact_contract(
        features,
        mapping.get("raw_training_market_fact_contract"),
    )
    due_at = mapping.get("due_at")
    return {
        "id": int(mapping.get("id") or 0),
        "decision_id": int(mapping.get("decision_id") or 0) or None,
        "label_version": str(mapping.get("label_version") or ""),
        "symbol": str(mapping.get("symbol") or ""),
        "analysis_type": str(mapping.get("analysis_type") or ""),
        "decision_action": str(mapping.get("decision_action") or ""),
        "decision_confidence": _as_float(mapping.get("decision_confidence")),
        "horizon_minutes": int(mapping.get("horizon_minutes") or 10),
        "features": features,
        "long_return_pct": _as_float(mapping.get("long_return_pct")),
        "short_return_pct": _as_float(mapping.get("short_return_pct")),
        "label_timestamp": due_at.isoformat() if isinstance(due_at, datetime) else None,
        "best_action": mapping.get("best_action"),
        "missed_opportunity": bool(mapping.get("missed_opportunity")),
    }


def _compact_training_shadow_sample(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Project one shadow row through the canonical training transport."""

    features = _snapshot(row.get("features"))
    if not features:
        return None
    sealed = "feature_availability_contract" in features
    if not sealed:
        features.setdefault("symbol", row.get("symbol"))
    features.setdefault("decision_confidence", _as_float(row.get("decision_confidence")))
    features.setdefault("horizon_minutes", int(row.get("horizon_minutes") or 10))
    fee_pct, _fee_source = round_trip_fee_pct(features)
    if fee_pct > 0 and not sealed:
        features["round_trip_fee_pct"] = fee_pct
    compact_features = _compact_local_ai_tools_features(features)
    if not compact_features:
        return None
    return {
        "id": int(row.get("id") or 0),
        "decision_id": int(row.get("decision_id") or 0) or None,
        "label_version": str(row.get("label_version") or ""),
        "symbol": row.get("symbol"),
        "analysis_type": row.get("analysis_type"),
        "decision_action": row.get("decision_action"),
        "decision_confidence": _as_float(row.get("decision_confidence")),
        "horizon_minutes": int(row.get("horizon_minutes") or 10),
        "features": compact_features,
        "model_shadow_action": str(features.get("model_shadow_action") or "").lower(),
        "long_return_pct": _as_float(row.get("long_return_pct")),
        "short_return_pct": _as_float(row.get("short_return_pct")),
        "label_timestamp": row.get("label_timestamp"),
        "best_action": row.get("best_action"),
        "missed_opportunity": bool(row.get("missed_opportunity")),
    }


async def _load_shadow_samples(
    *,
    sample_budget: int | None = None,
    executable_only: bool = True,
    recent_only: bool = False,
    created_from: datetime | None = None,
    created_before: datetime | None = None,
    due_before: datetime | None = None,
) -> list[dict[str, Any]]:
    """Separate executable training from explicitly requested historical research.

    Bound the latest raw identities before inspecting provenance, then retain
    stable identities within that rolling window. Rejected rows must never
    refill the window from older history or realized winners.
    """

    before_id: int | None = None
    samples: list[dict[str, Any]] = []
    epoch_start = load_training_data_start()

    def append_sample(row: Mapping[str, Any]) -> None:
        sample = _compact_training_shadow_sample(row)
        if sample is None:
            return
        if executable_only:
            features = sample["features"]
            if features.get("historical_market_path_only") is True:
                return
            if market_fact_contract_reasons(
                features.get("training_market_fact_contract")
            ):
                return
        samples.append(sample)

    filters = (
        ShadowBacktest.status == "completed",
        ShadowBacktest.created_at >= epoch_start,
        ShadowBacktest.long_return_pct.is_not(None),
        ShadowBacktest.short_return_pct.is_not(None),
    )
    if created_from is not None:
        filters += (ShadowBacktest.created_at >= created_from,)
    if created_before is not None:
        filters += (ShadowBacktest.created_at < created_before,)
    if due_before is not None:
        filters += (ShadowBacktest.due_at < due_before,)
    if executable_only:
        filters += (
            ShadowBacktest.horizon_minutes == PRIMARY_PREDICTION_HORIZON_MINUTES,
            *crypto_shadow_candidate_filters(),
        )
    requested_limit = max(int(sample_budget or 0), 2) if sample_budget is not None else 0
    candidate_limit = requested_limit * (
        _EXECUTABLE_SHADOW_CANDIDATE_MULTIPLIER
        if executable_only and not recent_only else 1
    )
    if requested_limit and not executable_only and not recent_only:
        async with _training_read_session_ctx() as session:
            total_result = await session.execute(
                select(func.count(ShadowBacktest.id)).where(*filters)
            )
            total_count = int(total_result.scalar() or 0)
            if total_count > candidate_limit:
                stride = max(
                    math.ceil((total_count - 1) / (candidate_limit - 1)),
                    1,
                )
                selected_ranks = list(range(1, total_count + 1, stride))
                if selected_ranks[-1] != total_count:
                    selected_ranks.append(total_count)
                ranked_ids = (
                    select(
                        ShadowBacktest.id.label("shadow_id"),
                        func.row_number()
                        .over(order_by=ShadowBacktest.id.asc())
                        .label("sample_rank"),
                    )
                    .where(*filters)
                    .subquery()
                )
                stmt = (
                    select(*_shadow_sample_columns())
                    .join(
                        ranked_ids,
                        ranked_ids.c.shadow_id == ShadowBacktest.id,
                    )
                    .where(
                        ranked_ids.c.sample_rank.in_(selected_ranks)
                    )
                    .order_by(ShadowBacktest.id.desc())
                )
                result = await session.stream(stmt)
                async for row in result.mappings():
                    append_sample(_shadow_sample_from_mapping(row))
                samples.reverse()
                return _evenly_spaced_rows(samples, requested_limit)

    raw_rows_read = 0
    while True:
        page_limit = _LOCAL_AI_TOOLS_SHADOW_READ_PAGE_SIZE
        if requested_limit:
            page_limit = min(page_limit, candidate_limit - raw_rows_read)
            if page_limit <= 0:
                break
        async with _training_read_session_ctx() as session:
            stmt = (
                select(*_shadow_sample_columns())
                .where(*filters)
                .order_by(ShadowBacktest.id.desc())
                .limit(page_limit)
            )
            if before_id is not None:
                stmt = stmt.where(ShadowBacktest.id < before_id)
            rows = [_shadow_sample_from_mapping(row) for row in (await session.execute(stmt)).mappings().all()]
        if not rows:
            break
        raw_rows_read += len(rows)
        before_id = int(rows[-1].get("id") or 0) or before_id
        for row in rows:
            append_sample(row)
        if len(rows) < page_limit:
            break
    samples.reverse()
    if requested_limit and executable_only and not recent_only:
        return _stable_identity_shadow_rows(samples, requested_limit)
    return _evenly_spaced_rows(samples, requested_limit) if requested_limit else samples


def _coverage_shadow_clocks(row: dict[str, Any]) -> tuple[datetime | None, datetime | None]:
    features = _snapshot(row.get("features"))
    label = _snapshot(features.get("training_label_contract"))
    label = _snapshot(label.get("labels")) or label
    return (
        _coverage_timestamp(features.get("original_decision_timestamp")),
        _coverage_timestamp(label.get("label_timestamp")),
    )


async def _load_coverage_shadow_samples(cutoff: datetime) -> list[dict[str, Any]]:
    """Take the same bounded quota per day before inspecting outcomes."""
    rows = []
    for offset in range(_COVERAGE_TRAINING_DAYS, 0, -1):
        start = cutoff - timedelta(days=offset)
        end = start + timedelta(days=1)
        batch = await _load_shadow_samples(
            sample_budget=_COVERAGE_SHADOW_SAMPLES_PER_DAY,
            created_from=start,
            created_before=end,
            due_before=cutoff,
        )
        for row in batch:
            decision_at, label_at = _coverage_shadow_clocks(row)
            if decision_at and label_at and start <= decision_at < end and decision_at < label_at < cutoff:
                rows.append(row)
    return rows


async def _load_comparison_shadow_view(
    *,
    coverage_cutoff: datetime | None = None,
    frozen_at: datetime | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Keep recent settled facts out of fitting and training quality statistics."""

    if coverage_cutoff is None:
        samples = await _load_shadow_samples(
            sample_budget=_REMOTE_COMPARISON_MAX_SHADOW_SAMPLES,
            recent_only=True,
        )
    else:
        assert frozen_at is not None
        available = await _load_shadow_samples(
            sample_budget=_REMOTE_COMPARISON_MAX_SHADOW_SAMPLES,
            created_from=coverage_cutoff,
            created_before=frozen_at,
            due_before=frozen_at,
        )
        samples = []
        for row in available:
            decision_at, label_at = _coverage_shadow_clocks(row)
            if decision_at and label_at and coverage_cutoff <= decision_at < label_at < frozen_at:
                samples.append(row)
    payload = annotate_training_payload(
        shadow_samples=samples,
        trade_samples=[],
        sequence_samples=[],
        text_sentiment_samples=[],
    )
    rows = [
        _transport_sample(row, kind="shadow")
        for row in payload["shadow_samples"]
    ]
    return rows, {
        "selection_policy": (
            "frozen_primary_horizon_comparison"
            if coverage_cutoff is not None else "latest_bounded_primary_horizon_raw_identities"
        ),
        "sample_count": len(rows),
        "sample_limit": _REMOTE_COMPARISON_MAX_SHADOW_SAMPLES,
        "used_for_fitting": False,
        "independent_profitability_exam": False,
        "eligibility_policy": "canonical_shadow_training_quality_and_locked_costs",
        "temporal_policy": "server_excludes_both_artifacts_training_label_overlap",
    }


async def _load_trade_samples(*, compact: bool = False) -> list[dict[str, Any]]:
    """Load the only trainable realized-trade source."""

    samples = await load_authoritative_trade_outcomes(
        since=load_training_data_start(),
        compact=compact,
        include_training_features=compact,
        session_factory=_training_read_session_ctx,
    )
    for sample in samples:
        features = _compact_local_ai_tools_features(_snapshot(sample.get("features")))
        if features:
            if "feature_availability_contract" not in features:
                features.setdefault("symbol", sample.get("symbol"))
            sample["features"] = features
    return samples


async def _completed_shadow_sample_count() -> int:
    epoch_start = load_training_data_start()
    async with _training_read_session_ctx() as session:
        result = await session.execute(
            select(func.count(ShadowBacktest.id)).where(
                ShadowBacktest.status == "completed",
                ShadowBacktest.created_at >= epoch_start,
                ShadowBacktest.long_return_pct.is_not(None),
                ShadowBacktest.short_return_pct.is_not(None),
                *crypto_shadow_candidate_filters(),
            )
        )
        return int(result.scalar() or 0)


async def _completed_trade_sample_count() -> int:
    """Return the cumulative clean trade sample cursor for local AI training.

    Closed trade facts are preserved as raw audit history, so there is no durable
    `quarantined` row status to count. The training cursor must therefore be
    computed from the same clean view that is sent to the model server.
    """

    loader = _load_trade_samples
    trade_samples = (
        await loader(compact=True)
        if "compact" in inspect.signature(loader).parameters
        else await loader()
    )
    payload = annotate_training_payload(
        shadow_samples=[],
        trade_samples=trade_samples,
        sequence_samples=[],
        text_sentiment_samples=[],
    )
    return len(payload["trade_samples"])


async def _load_sequence_samples() -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    current_key: tuple[str, str] | None = None
    closes: deque[float] = deque(maxlen=_SEQUENCE_ROWS_PER_SERIES_LIMIT)
    volumes: deque[float] = deque(maxlen=_SEQUENCE_ROWS_PER_SERIES_LIMIT)
    first_open_time: datetime | None = None
    last_open_time: datetime | None = None

    def flush_series() -> None:
        nonlocal closes, volumes, first_open_time, last_open_time
        if current_key is None:
            return
        observation_count = max(len(closes) - 31, 0)
        if observation_count > 0:
            symbol, timeframe = current_key
            samples.append(
                {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "sequence_format": COMPACT_SEQUENCE_SERIES_FORMAT,
                    "first_open_time": (
                        first_open_time.isoformat() if first_open_time else None
                    ),
                    "last_open_time": (
                        last_open_time.isoformat() if last_open_time else None
                    ),
                    "close_sequence": list(closes),
                    "volume_sequence": list(volumes),
                    "observation_count": observation_count,
                    "label_name": "gross_market_move_pct",
                    "label_version": "2026-07-12.observation-only.v1",
                    "production_eligible": False,
                }
            )
        closes = deque(maxlen=_SEQUENCE_ROWS_PER_SERIES_LIMIT)
        volumes = deque(maxlen=_SEQUENCE_ROWS_PER_SERIES_LIMIT)
        first_open_time = None
        last_open_time = None

    async with _training_read_session_ctx() as session:
        epoch_start = load_training_data_start()
        ranked = (
            select(
                Kline.symbol,
                Kline.timeframe,
                Kline.open_time,
                Kline.close,
                Kline.volume,
                func.row_number()
                .over(
                    partition_by=(Kline.symbol, Kline.timeframe),
                    order_by=Kline.open_time.desc(),
                )
                .label("series_rank"),
            )
            .where(Kline.timeframe.in_(("1m", "5m", "15m", "1h")))
            .where(Kline.open_time >= epoch_start)
            .subquery()
        )
        stmt = (
            select(
                ranked.c.symbol,
                ranked.c.timeframe,
                ranked.c.open_time,
                ranked.c.close,
                ranked.c.volume,
            )
            .where(ranked.c.series_rank <= _SEQUENCE_ROWS_PER_SERIES_LIMIT)
            .order_by(
                ranked.c.symbol.asc(),
                ranked.c.timeframe.asc(),
                ranked.c.open_time.asc(),
            )
        )
        result = await session.stream(stmt)
        async for row in result.mappings():
            key = (str(row.get("symbol") or ""), str(row.get("timeframe") or ""))
            if current_key is not None and key != current_key:
                flush_series()
            if key != current_key:
                current_key = key
            open_time = row.get("open_time")
            if isinstance(open_time, datetime):
                first_open_time = first_open_time or open_time
                last_open_time = open_time
            closes.append(_as_float(row.get("close")))
            volumes.append(_as_float(row.get("volume")))
    flush_series()
    # Keep the local process bounded by the same transport contract used for
    # the model-server request.  Loading every historical series here defeats
    # the remote payload limit and was the source of repeatable trainer OOMs.
    return _evenly_spaced_rows(samples, _REMOTE_TRAINING_MAX_SEQUENCE_SAMPLES)


def _lock_file(handle: TextIO) -> None:
    """Acquire the training process lock without a polling threshold."""

    if os.name == "nt":
        msvcrt = importlib.import_module("msvcrt")
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        return
    fcntl = importlib.import_module("fcntl")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _try_acquire_training_lock() -> TextIO | None:
    """Prevent manual and scheduled rebuilds from expanding the same data twice."""

    _TRAINING_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    handle = open(_TRAINING_LOCK_PATH, "a+", encoding="utf-8")
    try:
        _lock_file(handle)
    except OSError:
        handle.close()
        return None
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


def _symbols_from_json(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value if item]
    if isinstance(value, dict):
        values = value.get("symbols") or value.get("items") or value.get("mentioned") or []
        if isinstance(values, list):
            return [str(item) for item in values if item]
        return [str(k) for k, v in value.items() if v]
    return []


async def _load_text_sentiment_samples() -> list[dict[str, Any]]:
    epoch_start = load_training_data_start()
    async with _training_read_session_ctx() as session:
        # Text is auxiliary supervision.  Bound the database result before
        # materializing rows; limiting only after ``scalars().all()`` still
        # loads the entire news/social history and can exhaust the trainer.
        news_stmt = select(
            NewsArticle.source,
            NewsArticle.title,
            NewsArticle.summary,
            NewsArticle.sentiment_score,
            NewsArticle.symbols_mentioned,
            NewsArticle.published_at,
        ).order_by(
            NewsArticle.published_at.desc().nullslast(), NewsArticle.id.desc()
        )
        social_stmt = select(
            SocialPost.platform,
            SocialPost.content,
            SocialPost.sentiment_score,
            SocialPost.engagement_count,
            SocialPost.symbols,
            SocialPost.posted_at,
        ).order_by(
            SocialPost.posted_at.desc().nullslast(), SocialPost.id.desc()
        )
        news_stmt = news_stmt.where(
            NewsArticle.published_at >= epoch_start
        ).limit(_REMOTE_TRAINING_MAX_TEXT_SAMPLES)
        social_stmt = social_stmt.where(
            SocialPost.posted_at >= epoch_start
        ).limit(_REMOTE_TRAINING_MAX_TEXT_SAMPLES)
        news_result = await session.execute(news_stmt)
        social_result = await session.execute(social_stmt)
        news_rows = list(news_result.mappings().all())
        social_rows = list(social_result.mappings().all())

    samples: list[dict[str, Any]] = []
    for news_row in news_rows:
        text = " ".join(
            part for part in [news_row.get("title"), news_row.get("summary")] if part
        )
        if not text.strip():
            continue
        samples.append(
            {
                "source": "news",
                "platform": news_row.get("source"),
                "text": text[:1200],
                "sentiment_score": _as_float(news_row.get("sentiment_score")),
                "symbols": _symbols_from_json(news_row.get("symbols_mentioned")),
                "created_at": (
                    news_row.get("published_at").isoformat()
                    if news_row.get("published_at")
                    else None
                ),
            }
        )
    for social_row in social_rows:
        text = str(social_row.get("content") or "").strip()
        if not text:
            continue
        samples.append(
            {
                "source": "social",
                "platform": social_row.get("platform"),
                "text": text[:1200],
                "sentiment_score": _as_float(social_row.get("sentiment_score")),
                "engagement_count": int(social_row.get("engagement_count") or 0),
                "symbols": _symbols_from_json(social_row.get("symbols")),
                "created_at": (
                    social_row.get("posted_at").isoformat()
                    if social_row.get("posted_at")
                    else None
                ),
            }
        )
    # Text is auxiliary supervision; retain a deterministic chronological
    # sample instead of materializing an unbounded news/social history.
    return _evenly_spaced_rows(samples, _REMOTE_TRAINING_MAX_TEXT_SAMPLES)


async def _main() -> None:
    parser = argparse.ArgumentParser(description="Train server-side local AI quant tools")
    parser.add_argument("--base-url", default=settings.local_ai_tools_api_base)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--skip-quarantine", action="store_true")
    parser.add_argument(
        "--training-mode",
        choices=("shadow", "paper_bootstrap", "formal", "walk_forward"),
        default="shadow",
        help=(
            "Phase-3 model-factory mode. paper_bootstrap persists a paper-only "
            "gross-market artifact while chronological authoritative cost holdout warms up."
        ),
    )
    parser.add_argument(
        "--persist-artifact",
        action="store_true",
        help="Allow the remote local_ai_tools service to write its model bundle.",
    )
    parser.add_argument(
        "--confirm-phase3-rebuild",
        action="store_true",
        help="Required together with --persist-artifact for a Phase 3 bundle rebuild.",
    )
    parser.add_argument(
        "--coverage-cutoff",
        type=_parse_coverage_timestamp,
        metavar="ISO8601",
        help="Run a non-persisting 14-day coverage experiment with a frozen post-cutoff holdout.",
    )
    parser.add_argument(
        "--coverage-frozen-at",
        type=_parse_coverage_timestamp,
        metavar="ISO8601",
        help="Reuse a fixed holdout end for a coverage experiment (default: run start).",
    )
    args = parser.parse_args()
    now = datetime.now(UTC)
    frozen_at = args.coverage_frozen_at or now
    coverage_cutoff = args.coverage_cutoff
    if args.coverage_frozen_at is not None and (coverage_cutoff is None or frozen_at > now):
        parser.error("--coverage-frozen-at requires --coverage-cutoff and cannot be in the future")
    if coverage_cutoff is not None and (
        args.persist_artifact or args.confirm_phase3_rebuild or args.training_mode not in {"shadow", "walk_forward"}
        or coverage_cutoff >= frozen_at
    ):
        parser.error("--coverage-cutoff requires a past cutoff and a non-persisting shadow run")
    if args.persist_artifact and not args.confirm_phase3_rebuild:
        raise SystemExit("--persist-artifact requires --confirm-phase3-rebuild")
    okx_gate = okx_training_refresh_gate()
    if not bool(okx_gate.get("allowed")):
        raise SystemExit(
            "OKX daily reconciliation blocks local AI tools training refresh: "
            f"{okx_gate.get('reason')}"
        )

    quarantine_result = {
        "skipped": True,
        "reason": "skip_quarantine flag enabled",
    }
    if not args.persist_artifact:
        quarantine_result = {
            "skipped": True,
            "reason": "phase3_preflight_no_quarantine_writes",
        }
    elif not args.skip_quarantine:
        quarantine_result = await quarantine_dirty_shadow_samples()

    if coverage_cutoff is None:
        shadow_loader = _load_shadow_samples
        shadow_samples = (
            await shadow_loader(sample_budget=_REMOTE_TRAINING_MAX_SHADOW_SAMPLES)
            if "sample_budget" in inspect.signature(shadow_loader).parameters
            else await shadow_loader()
        )
        comparison_samples, comparison_report = await _load_comparison_shadow_view()
        shadow_budget = _REMOTE_TRAINING_MAX_SHADOW_SAMPLES
    else:
        shadow_samples = await _load_coverage_shadow_samples(coverage_cutoff)
        comparison_samples, comparison_report = await _load_comparison_shadow_view(
            coverage_cutoff=coverage_cutoff, frozen_at=frozen_at,
        )
        shadow_budget = _COVERAGE_TRAINING_DAYS * _COVERAGE_SHADOW_SAMPLES_PER_DAY
    trade_loader = _load_trade_samples
    trade_samples = (
        await trade_loader(compact=True)
        if "compact" in inspect.signature(trade_loader).parameters
        else await trade_loader()
    )
    if coverage_cutoff is not None:
        trade_samples = [
            row for row in trade_samples
            if (label_at := _coverage_timestamp(row.get("label_timestamp"))) and label_at < coverage_cutoff
        ]
    sequence_samples = await _load_sequence_samples() if coverage_cutoff is None else []
    text_sentiment_samples = await _load_text_sentiment_samples() if coverage_cutoff is None else []
    training_payload = annotate_training_payload(
        shadow_samples=shadow_samples,
        trade_samples=trade_samples,
        sequence_samples=sequence_samples,
        text_sentiment_samples=text_sentiment_samples,
    )
    transport_views, training_transport_report = _build_training_transport_views(
        training_payload, shadow_budget=shadow_budget,
    )
    training_transport_report["comparison_view"] = comparison_report
    training_transport_report["shadow_sampling"] = {
        "policy": "latest_raw_identity_window_with_stable_priority_and_endpoints",
        "trading_universe_policy": OKX_CRYPTO_UNIVERSE_POLICY,
        "universe_basis": "explicit_asset_class_in_frozen_market_fact",
        "outcome_dependent": False,
        "candidate_limit": (
            _REMOTE_TRAINING_MAX_SHADOW_SAMPLES
            * _EXECUTABLE_SHADOW_CANDIDATE_MULTIPLIER
        ),
        "raw_identity_candidate_refill_allowed": False,
    }
    if coverage_cutoff is not None:
        coverage = Counter(
            decision_at.date().isoformat()
            for row in transport_views["shadow"]
            if (decision_at := _coverage_timestamp(row.get("decision_timestamp")))
        )
        training_transport_report["shadow_sampling"].update({
            "policy": "bounded_daily_primary_horizon_coverage",
            "candidate_limit": shadow_budget * _EXECUTABLE_SHADOW_CANDIDATE_MULTIPLIER,
            "training_window_start": (coverage_cutoff - timedelta(days=_COVERAGE_TRAINING_DAYS)).isoformat(),
            "training_cutoff": coverage_cutoff.isoformat(),
            "comparison_frozen_at": frozen_at.isoformat(),
            "sent_rows_by_utc_date": dict(sorted(coverage.items())),
        })
    quality_report = training_payload["quality_report"]
    training_payload["governance_report"] = artifact_bound_governance_report(
        quality_report,
        persist_artifact=bool(args.persist_artifact),
    )
    governance_report = training_payload["governance_report"]
    label_consistency = training_payload["quality_report"].get(
        "training_label_consistency", {}
    )
    if label_consistency.get("promotion_blocked"):
        raise SystemExit(
            "Training labels failed algebra consistency checks: "
            + json.dumps(label_consistency, ensure_ascii=False)
        )
    completed_shadow_count = await _completed_shadow_sample_count()
    completed_trade_count = len(training_payload["trade_samples"])
    paper_observation_report = (
        await _refresh_paper_observation_report_for_training() if coverage_cutoff is None else {}
    )
    return_objective_report = build_return_objective_report(
        trade_samples=training_payload["trade_samples"],
        shadow_samples=training_payload["shadow_samples"],
    )

    # The complete annotated rows stay on the platform for audit and quality
    # reporting, but only the bounded projections cross the model-server tunnel.
    # Drop local list references before serializing the request to avoid keeping
    # the original multi-hundred-megabyte payload alive during the POST.
    training_payload.clear()
    shadow_samples.clear()
    trade_samples.clear()
    sequence_samples.clear()
    text_sentiment_samples.clear()

    payload = {
        "source": "local_trading_system",
        "shadow_samples": transport_views["shadow"],
        "comparison_shadow_samples": comparison_samples,
        "trade_samples": transport_views["trade"],
        "sequence_samples": transport_views["sequence"],
        "text_sentiment_samples": transport_views["text_sentiment"],
        "completed_shadow_sample_count": completed_shadow_count,
        "completed_trade_sample_count": completed_trade_count,
        "trade_sample_cursor_policy": CURRENT_TRAINING_EPOCH_POLICY,
        "training_quarantine": quarantine_result,
        "quality_report": quality_report,
        "governance_report": governance_report,
        "training_transport_report": training_transport_report,
        "training_mode": args.training_mode,
        "persist_artifact": bool(args.persist_artifact),
        "confirm_phase3_rebuild": bool(args.confirm_phase3_rebuild),
        "okx_daily_reconciliation_gate": okx_gate,
        "paper_observation_report": paper_observation_report,
        "return_objective_report": return_objective_report,
        "profit_supervision_report": quality_report.get(
            "profit_supervision",
            {},
        ),
    }
    if coverage_cutoff is not None:
        payload["compare_preflight"] = True
    payload["promotion_recommendation"] = build_phase3_promotion_recommendation(
        training_mode=args.training_mode,
        quality_report=quality_report,
        governance_report=governance_report,
        paper_observation_report=paper_observation_report,
        completed_shadow_sample_count=completed_shadow_count,
        completed_trade_sample_count=completed_trade_count,
        return_objective_report=return_objective_report,
    )
    result = await _post_training_payload(
        args.base_url,
        payload,
        request_timeout=args.timeout,
    )
    safe_print(
        LOCAL_AI_TOOLS_TRAIN_RESULT_PREFIX
        + json.dumps(result, ensure_ascii=False, sort_keys=True)
    )


async def _run_cli() -> None:
    """Run the trainer and dispose its async engine on the same event loop."""

    try:
        await _main()
    except MemoryError:
        safe_print(
            LOCAL_AI_TOOLS_TRAIN_RESULT_PREFIX
            + json.dumps(
                {
                    "trained": False,
                    "reason": "resource_memory",
                    "error": "MemoryError",
                    "training_process_isolated": True,
                },
                ensure_ascii=False,
            )
        )
    except Exception as exc:
        # Always emit the structured frame consumed by the scheduler.  A bare
        # traceback makes the scheduler classify the run as an opaque failure
        # and leaves the dashboard without a retryable result.
        safe_print(
            LOCAL_AI_TOOLS_TRAIN_RESULT_PREFIX
            + json.dumps(
                {
                    "trained": False,
                    "reason": "error",
                    "error": safe_error_text(exc, limit=700),
                    "training_process_isolated": True,
                },
                ensure_ascii=False,
            )
        )
    finally:
        # The scheduler invokes this module in an isolated worker thread.  The
        # asyncpg pool is bound to that thread's event loop and must be
        # disposed before asyncio.run() tears the loop down.
        await close_db()


if __name__ == "__main__":
    training_lock = _try_acquire_training_lock()
    if training_lock is None:
        safe_print(
            LOCAL_AI_TOOLS_TRAIN_RESULT_PREFIX
            + json.dumps(
                {
                    "trained": False,
                    "reason": "local_ai_tools_training_already_running",
                    "training_process_isolated": True,
                },
                ensure_ascii=False,
            )
        )
    else:
        try:
            asyncio.run(_run_cli())
        finally:
            training_lock.close()
