"""
Dashboard API endpoints — system status, market data, account balance.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from typing import Any, overload

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request

from config.settings import (
    ENSEMBLE_TRADER_NAME,
    FIXED_AI_MODEL_SLOTS,
    MARKET_ANALYSIS_EXPERT_NAMES,
    POSITION_ANALYSIS_EXPERT_NAMES,
    settings,
)
from core.safe_output import safe_error_text
from core.symbols import (
    normalize_trading_symbol,
    okx_inst_id_from_symbol,
    symbol_from_okx_inst_id,
    symbol_query_variants,
)
from core.trading_mode import mode_manager
from data_feed.okx_rest_client import OKXRestClient
from data_feed.okx_ticker_volume import okx_swap_volume_fields
from executor.okx_executor import OKXExecutor
from services.account_accounting_service import (
    allocatable_balance_from_snapshot,
    tradeable_balance_from_snapshot,
)
from services.continuous_observation import (
    ContinuousObservationStore,
    ContinuousObservationWorkerState,
)
from services.decision_execution_trace import (
    EXECUTION_OUTCOME_LABELS,
    build_execution_trace,
    execution_receipt_has_pair_restriction,
)
from services.decision_reason_recovery import DecisionReasonRecoveryPolicy
from services.decision_state import decision_state_from_raw
from services.entry_funnel_diagnostics import (
    ENTRY_FUNNEL_REASONS,
    build_direction_symmetry_report,
    classify_entry_funnel_reason,
)
from services.entry_signal_extraction import (
    enrich_signal_payload,
    first_tool_payload,
    signal_return_distribution,
    unwrap_tool_payload,
)
from services.entry_signal_extraction import (
    payload_side as signal_payload_side,
)
from services.entry_signal_extraction import (
    signal_available as signal_payload_available,
)
from services.exchange_position_state import (
    exchange_position_display_valuation as _exchange_position_display_valuation,
)
from services.exchange_position_state import (
    exchange_snapshot_price as _exchange_snapshot_price,
)
from services.exchange_position_state import (
    exchange_snapshot_quantity as _exchange_snapshot_quantity,
)
from services.exchange_position_state import (
    exchange_snapshot_unrealized as _exchange_snapshot_unrealized,
)
from services.exchange_position_state import (
    parse_exchange_position_snapshot,
)
from services.execution_reason_localizer import localize_execution_reason
from services.manual_close_marker import MANUAL_CLOSE_LABEL, is_manual_close_order
from services.model_training_registry import build_model_training_registry
from services.model_training_state import (
    LOCAL_AI_TOOL_MODEL_IDS,
    ModelTrainingStateStore,
    training_timeline,
)
from services.observability_contract import build_snapshot, status_from_sections
from services.okx_balance_snapshot import balance_snapshot_verified, finite_balance_value
from services.okx_error_classifier import is_okx_temporary_service_error
from services.okx_lifecycle_order_allocations import lifecycle_order_allocation
from services.phase3_boundary import PHASE3_CLEAN_START_UTC, PHASE3_FIRST_CLEAN_DAY
from services.server_monitor_status import get_server_monitor_status_async
from services.trading_params import DEFAULT_TRADING_PARAMS
from services.training_effectiveness_report import (
    TrainingEffectivenessReportService,
    apply_report_filters,
    build_generation_failed_report,
    generation_failure_report_path,
    load_cached_training_effectiveness_report,
    load_generation_failure_report,
    report_directory,
    should_preserve_cached_report,
)
from services.training_epoch import (
    CURRENT_TRAINING_EPOCH_POLICY,
    load_training_epoch_start,
    training_data_scope,
)
from services.vector_memory import get_vector_memory_service
from web_dashboard.api import model_observability_sections as _model_observability_sections
from web_dashboard.api.model_training_status import load_model_training_report
from web_dashboard.api.security import require_destructive_dashboard_confirmation
from web_dashboard.api.text_sanitize import sanitize_payload, sanitize_text

router = APIRouter()
logger = structlog.get_logger(__name__)
BEIJING_TZ = timezone(timedelta(hours=8))
_NATIVE_DATETIME_TYPE = datetime
OKX_AUTHORITATIVE_LEDGER_MODEL = "okx_authoritative_sync"
EXECUTION_LEDGER_MODEL_NAMES = (ENSEMBLE_TRADER_NAME, OKX_AUTHORITATIVE_LEDGER_MODEL)
LOCAL_ML_TRAINING_PARAMS = DEFAULT_TRADING_PARAMS.local_ml_training
_training_effectiveness_generation_tasks: dict[str, asyncio.Task[Any]] = {}
_training_effectiveness_generation_started_at: dict[str, float] = {}
_TRAINING_EFFECTIVENESS_REFRESH_COOLDOWN_SECONDS = 60.0
STRATEGY_LEARNING_PARAMS = DEFAULT_TRADING_PARAMS.strategy_learning
_ANALYSIS_DETAIL_VECTOR_MEMORY_TIMEOUT_SECONDS = 3.0
MODEL_TRAINING_STATE_STORE = ModelTrainingStateStore(
    settings.data_dir / "model_training_scheduler_state.json"
)
CONTINUOUS_OBSERVATION_STORES = {
    hours: ContinuousObservationStore(
        settings.data_dir / "dashboard_read_models" / f"continuous_observation_{hours}h.json",
        default_required_hours=hours,
    )
    for hours in (24, 72)
}
CONTINUOUS_OBSERVATION_WORKER_STATE = ContinuousObservationWorkerState(
    settings.data_dir / "dashboard_read_models" / "continuous_observation_worker.json"
)


# In-memory reference to the trading service (set by main loop)
_trading_service = None
_data_service = None
_local_ai_tools_status_client = None
_ml_signal_status_service = None
_EXCHANGE_MARK_CACHE_TTL_SECONDS = 15.0
_EXCHANGE_OPEN_SYMBOL_CACHE_TTL_SECONDS = 15.0
_PUBLIC_TICKER_CACHE_TTL_SECONDS = 10.0
_DASHBOARD_OKX_POSITION_READ_TIMEOUT_SECONDS = 3.0
_DASHBOARD_OKX_POSITION_INITIALIZE_TIMEOUT_SECONDS = 3.0
_DASHBOARD_OKX_BALANCE_READ_TIMEOUT_SECONDS = 12.0
_DASHBOARD_OKX_BALANCE_INITIALIZE_TIMEOUT_SECONDS = 5.0
_DASHBOARD_OKX_BALANCE_CACHE_TTL_SECONDS = 5.0
_DASHBOARD_OKX_POSITION_CACHE_TTL_SECONDS = 5.0
_DASHBOARD_OKX_REALTIME_REFRESH_WAIT_SECONDS = 2.5
_DASHBOARD_OKX_BALANCE_STALE_CACHE_TTL_SECONDS = 300.0
_DASHBOARD_OKX_POSITION_STALE_CACHE_TTL_SECONDS = 180.0
_DASHBOARD_OPEN_POSITION_SNAPSHOT_CACHE_TTL_SECONDS = 5.0
_DASHBOARD_OPEN_POSITION_SNAPSHOT_STALE_TTL_SECONDS = 180.0
# Keep a failed private read cached longer than the exchange timeout and
# circuit-breaker probe window so dashboard polling cannot recreate a request
# storm while OKX account APIs are recovering.
_DASHBOARD_OKX_BALANCE_ERROR_CACHE_TTL_SECONDS = 30.0
_DASHBOARD_OKX_POSITION_ERROR_CACHE_TTL_SECONDS = 30.0
_DASHBOARD_OKX_PROTECTION_CACHE_TTL_SECONDS = 20.0
_DASHBOARD_OKX_PROTECTION_STALE_CACHE_TTL_SECONDS = 180.0
_DASHBOARD_OKX_PROTECTION_INITIAL_WAIT_SECONDS = 0.35
_DASHBOARD_OKX_PROTECTION_READ_TIMEOUT_SECONDS = 12.0
_DASHBOARD_OKX_LOCK_TIMEOUT_SECONDS = 4.0
_DASHBOARD_OPEN_POSITION_EVIDENCE_TIMEOUT_SECONDS = 15.0
_DASHBOARD_OPEN_POSITION_EVIDENCE_INITIAL_WAIT_SECONDS = 0.35
_DASHBOARD_OPEN_POSITION_EVIDENCE_CACHE_TTL_SECONDS = 20.0
_DASHBOARD_OPEN_POSITION_EVIDENCE_STALE_TTL_SECONDS = 180.0
_DASHBOARD_OPENING_FUNNEL_TIMEOUT_SECONDS = 15.0
_DASHBOARD_OPENING_FUNNEL_DB_TIMEOUT_MILLISECONDS = 12_000
_DASHBOARD_ANALYSIS_SERVER_SCAN_LIMIT = 1_000
_DASHBOARD_OPENING_FUNNEL_MAX_ROWS = 50
_DASHBOARD_OPENING_FUNNEL_CACHE_TTL_SECONDS = 30.0
_DASHBOARD_CLIENT_SHUTDOWN_TIMEOUT_SECONDS = 1.0
_DASHBOARD_LOCAL_AI_STATUS_TIMEOUT_SECONDS = 8.0
_DASHBOARD_LOCAL_AI_STATUS_STALE_MAX_AGE_SECONDS = 15 * 60.0
_DASHBOARD_LOCAL_AI_CURSOR_TIMEOUT_SECONDS = 1.0
_DASHBOARD_ML_SHADOW_COUNT_TIMEOUT_SECONDS = 1.5
_DASHBOARD_ML_STATUS_TIMEOUT_SECONDS = 8.0
_DASHBOARD_ML_STATUS_STALE_TTL_SECONDS = 15 * 60.0
_DASHBOARD_ANALYSIS_RECORDS_TIMEOUT_SECONDS = 12.0
_DASHBOARD_ANALYSIS_RECORDS_CACHE_TTL_SECONDS = 5.0
_DASHBOARD_ANALYSIS_RECORDS_STALE_TTL_SECONDS = 15 * 60.0
_DASHBOARD_MODEL_CONTRIBUTION_CACHE_TTL_SECONDS = 120.0
_DASHBOARD_MODEL_CONTRIBUTION_STALE_TTL_SECONDS = 15 * 60.0
_DASHBOARD_MODEL_CONTRIBUTION_STATS_TIMEOUT_SECONDS = 12.0
_DASHBOARD_HEAVY_CACHE_TTL_SECONDS = 60.0
_DASHBOARD_MODEL_OBSERVABILITY_TTL_SECONDS = 20.0
_DASHBOARD_MODEL_OBSERVABILITY_STALE_TTL_SECONDS = 15 * 60.0
_DASHBOARD_EXPERT_MEMORY_CACHE_TTL_SECONDS = 60.0
_DASHBOARD_EXPERT_MEMORY_STALE_TTL_SECONDS = 15 * 60.0
_DASHBOARD_CLOSED_LEDGER_CACHE_TTL_SECONDS = 60.0
_DASHBOARD_CLOSED_LEDGER_STALE_TTL_SECONDS = 600.0
_DASHBOARD_PENDING_LEDGER_CACHE_TTL_SECONDS = 15.0
_DASHBOARD_CLOSED_LEDGER_SNAPSHOT_VERSION = 3
_DASHBOARD_CLOSED_LEDGER_SNAPSHOT_MAX_AGE_SECONDS = 30 * 24 * 60 * 60
_DASHBOARD_DAILY_PNL_MAX_ORDER_ROWS = 20000
_DASHBOARD_PROFIT_ATTRIBUTION_MAX_ORDER_ROWS = 6000
_DASHBOARD_MODEL_CONTRIBUTION_MAX_ORDER_ROWS = 5000
_DASHBOARD_DAILY_PNL_SNAPSHOT_VERSION = 4
_DASHBOARD_DAILY_PNL_SNAPSHOT_MAX_AGE_SECONDS = 7 * 24 * 3600
_dashboard_daily_pnl_refresh_tasks: dict[tuple[str, int], asyncio.Task[Any]] = {}
_recent_paper_closes: list[dict[str, Any]] = []
_DASHBOARD_OKX_CONFIRMED_ORDER_STATUSES = {
    "okx_confirmed",
    "okx_only_backfilled",
    "okx_execution_result_confirmed",
}
_DASHBOARD_POSITION_HISTORY_ORDER_WINDOW_SECONDS = 10 * 60
_dashboard_okx_position_cache: dict[str, tuple[datetime, list[dict[str, Any]], Any | None]] = {}
_dashboard_okx_position_error_cache: dict[str, tuple[datetime, str, Any | None]] = {}
_dashboard_okx_position_locks: dict[str, asyncio.Lock] = {}
_dashboard_okx_position_refresh_tasks: dict[str, asyncio.Task[Any]] = {}
_dashboard_open_position_snapshot_cache: dict[str, tuple[datetime, list[dict[str, Any]]]] = {}
_dashboard_open_position_snapshot_locks: dict[str, asyncio.Lock] = {}
_dashboard_open_position_snapshot_refresh_tasks: dict[str, asyncio.Task[Any]] = {}
_dashboard_open_position_evidence_cache: dict[
    str, tuple[datetime, list[dict[str, Any]], dict[str, Any] | None]
] = {}
_dashboard_open_position_evidence_refresh_tasks: dict[
    str, asyncio.Task[tuple[list[dict[str, Any]], dict[str, Any] | None]]
] = {}
_dashboard_okx_protection_cache: dict[str, tuple[datetime, dict[str, Any]]] = {}
_dashboard_okx_protection_locks: dict[str, asyncio.Lock] = {}
_dashboard_okx_protection_refresh_tasks: dict[str, asyncio.Task[Any]] = {}
_exchange_mark_cache: dict[str, tuple[datetime, dict[tuple[str, str], dict[str, Any]]]] = {}
_exchange_open_symbol_cache: dict[str, tuple[datetime, set[str]]] = {}
_public_ticker_cache: dict[str, tuple[datetime, dict[str, dict]]] = {}
_dashboard_okx_balance_cache: dict[str, tuple[datetime, dict[str, Any]]] = {}
_dashboard_okx_balance_error_cache: dict[str, tuple[datetime, dict[str, Any], Any | None]] = {}
_dashboard_okx_balance_locks: dict[str, asyncio.Lock] = {}
_dashboard_okx_balance_refresh_tasks: dict[str, asyncio.Task[Any]] = {}
_dashboard_read_only_okx_executors: dict[str, Any] = {}
_dashboard_read_only_okx_executor_factories: dict[str, Any] = {}
_dashboard_read_only_okx_executor_locks: dict[str, asyncio.Lock] = {}
_dashboard_read_only_okx_executor_loops: dict[str, asyncio.AbstractEventLoop] = {}
_dashboard_public_rest_client: Any | None = None
_dashboard_public_rest_client_factory: Any | None = None
_dashboard_public_rest_client_lock: asyncio.Lock | None = None
_dashboard_heavy_cache: dict[tuple[Any, ...], tuple[datetime, Any]] = {}
_dashboard_heavy_cache_locks: dict[tuple[Any, ...], asyncio.Lock] = {}
_STRATEGY_LEARNING_SNAPSHOT_VERSION = 1
_STRATEGY_LEARNING_REQUEST_CACHE_TTL_SECONDS = 15.0
_STRATEGY_LEARNING_SNAPSHOT_MAX_AGE_SECONDS = 7 * 24 * 60 * 60
_STRATEGY_LEARNING_SNAPSHOT_DIR = settings.data_dir / "dashboard_strategy_learning"
_dashboard_closed_ledger_refresh_tasks: dict[tuple[Any, ...], asyncio.Task[Any]] = {}
_DASHBOARD_ML_STATUS_CACHE_TTL_SECONDS = 20.0
_DASHBOARD_SUMMARY_CACHE_TTL_SECONDS = 5.0
_DASHBOARD_SUMMARY_REFRESH_WAIT_SECONDS = 3.0
_DASHBOARD_SUMMARY_STALE_CACHE_TTL_SECONDS = _DASHBOARD_OPEN_POSITION_SNAPSHOT_STALE_TTL_SECONDS
_DECISION_REASON_RECOVERY = DecisionReasonRecoveryPolicy()
_model_observability_refresh_task: asyncio.Task[Any] | None = None
_dashboard_model_observability_section_refresh_tasks: dict[tuple[Any, ...], asyncio.Task[Any]] = {}
_dashboard_expert_memory_refresh_tasks: dict[tuple[Any, ...], asyncio.Task[Any]] = {}
_dashboard_summary_refresh_tasks: dict[tuple[Any, ...], asyncio.Task[Any]] = {}
_dashboard_summary_stale_cache: dict[tuple[Any, ...], tuple[datetime, Any]] = {}
_dashboard_model_contribution_stats_refresh_tasks: dict[tuple[Any, ...], asyncio.Task[Any]] = {}


def _dashboard_open_position_snapshot_key(selected_mode: str) -> str:
    return f"{selected_mode}:{settings.database_url}"


def _bounded_dashboard_payload(
    value: Any,
    *,
    depth: int = 0,
    max_depth: int = 7,
    max_items: int = 80,
    max_text: int = 1600,
) -> Any:
    """Bound list/detail responses without returning stored model transcripts wholesale."""

    if depth > max_depth:
        return None
    if isinstance(value, str):
        return value if len(value) <= max_text else f"{value[:max_text]}..."
    if isinstance(value, dict):
        return {
            str(key): _bounded_dashboard_payload(
                nested,
                depth=depth + 1,
                max_depth=max_depth,
                max_items=max_items,
                max_text=max_text,
            )
            for key, nested in list(value.items())[:max_items]
        }
    if isinstance(value, (list, tuple)):
        return [
            _bounded_dashboard_payload(
                item,
                depth=depth + 1,
                max_depth=max_depth,
                max_items=max_items,
                max_text=max_text,
            )
            for item in list(value)[:max_items]
        ]
    return value


def _compact_training_scheduler_state(value: Any) -> dict[str, Any]:
    """Keep scheduler diagnostics small enough for browser/API polling.

    The persisted state deliberately retains complete governance reports for
    audits. Dashboard responses only need lifecycle counters, timestamps and
    a short recent history; sending full fold/LOSO reports made cold registry
    refreshes spend seconds serializing megabytes of JSON.
    """

    source = value if isinstance(value, dict) else {}
    result = {
        key: source[key]
        for key in (
            "version",
            "status",
            "state_file_available",
            "updated_at",
            "stale_scheduler_ids",
            "superseded_scheduler_ids",
            "heartbeat_stale",
            "timed_out_model_ids",
            "training_timeout_exceeded",
            "failed_model_ids",
            "transient_failed_model_ids",
            "hard_failed_model_ids",
            "interrupted_model_ids",
            "unhealthy_model_ids",
            "model_state_counts",
            "model_state_healthy",
        )
        if key in source
    }

    schedulers = source.get("schedulers")
    if isinstance(schedulers, dict):
        result["schedulers"] = {
            str(scheduler_id): _bounded_dashboard_payload(
                row,
                max_depth=2,
                max_items=24,
                max_text=240,
            )
            for scheduler_id, row in schedulers.items()
            if isinstance(row, dict)
        }

    models = source.get("models")
    if isinstance(models, dict):
        compact_models: dict[str, Any] = {}
        for model_id, row in models.items():
            if not isinstance(row, dict):
                continue
            compact = {
                key: row[key]
                for key in (
                    "model_id",
                    "state",
                    "scheduler_id",
                    "scheduler_heartbeat_id",
                    "scheduler_heartbeat_at",
                    "last_check_at",
                    "last_started_at",
                    "last_finished_at",
                    "last_successful_training_at",
                    "last_training_attempt_state",
                    "last_training_attempt_error",
                    "next_check_at",
                    "last_error",
                    "error",
                    "reason",
                    "trigger_reason",
                    "last_force",
                    "active_run_id",
                    "active_sample_cursor",
                    "sample_cursor",
                    "retry_count",
                    "failure_class",
                    "resource_failure_count",
                    "resource_error_class",
                    "running_age_seconds",
                    "training_timeout_exceeded",
                )
                if key in row
            }
            if isinstance(row.get("last_result"), dict):
                compact["last_result"] = _bounded_dashboard_payload(
                    row["last_result"], max_depth=3, max_items=28, max_text=320
                )
            if isinstance(row.get("last_successful_result"), dict):
                compact["last_successful_result"] = _bounded_dashboard_payload(
                    row["last_successful_result"], max_depth=3, max_items=40, max_text=320
                )
            history = row.get("history")
            if isinstance(history, list):
                compact["history"] = _bounded_dashboard_payload(
                    history[-8:], max_depth=2, max_items=16, max_text=240
                )
            compact_models[str(model_id)] = compact
        result["models"] = compact_models
    return result


def _compact_local_ai_tools_status_for_dashboard(value: Any) -> dict[str, Any]:
    """Trim large evaluation manifests while preserving model card fields."""

    status = dict(value) if isinstance(value, dict) else {}
    for key in (
        "quality_report",
        "governance_report",
        "promotion_recommendation",
        "return_objective_report",
        "authoritative_trade_return_evidence",
        "walk_forward_report",
        "leave_one_symbol_out_report",
        "oos_return_evaluation",
        "execution_cost_holdout_report",
        "profit_supervision_report",
        "training_transport_report",
    ):
        if isinstance(status.get(key), dict):
            status[key] = _bounded_dashboard_payload(
                status[key], max_depth=4, max_items=28, max_text=420
            )
    if isinstance(status.get("health"), dict):
        status["health"] = _bounded_dashboard_payload(
            status["health"], max_depth=3, max_items=24, max_text=320
        )
    if isinstance(status.get("models"), dict):
        status["models"] = _bounded_dashboard_payload(
            status["models"], max_depth=3, max_items=24, max_text=320
        )
    return status


def _compact_ml_status_for_dashboard(status: dict[str, Any]) -> dict[str, Any]:
    """Keep the ML page useful without shipping full evaluation manifests.

    Artifact manifests contain fold-level arrays and historical diagnostics that
    are useful to offline audits but far too large for a one-minute browser poll.
    The trading service still receives its complete in-process status; this
    compaction applies only to the dashboard response.
    """

    payload = dict(status)

    def compact_manifest(value: Any) -> dict[str, Any]:
        raw = value if isinstance(value, dict) else {}
        keep = {
            key: raw[key]
            for key in (
                "artifact_version",
                "artifact_registry_version",
                "artifact_sha256",
                "training_data_sha256",
                "source_code_sha256",
                "trained_at",
                "training_mode",
                "training_policy",
                "model_stage",
                "activation_stage",
                "readiness_state",
                "live_ml_ready",
                "paper_canary_authorized",
                "blocking_reasons",
                "status",
            )
            if key in raw
        }
        for key in ("metrics", "quality_report", "return_evidence_report", "paper_canary_report"):
            if isinstance(raw.get(key), dict):
                keep[key] = _bounded_dashboard_payload(
                    raw[key], max_depth=4, max_items=24, max_text=320
                )
        return keep

    registry = payload.get("artifact_registry")
    if isinstance(registry, dict):
        compact_registry = {
            key: registry[key]
            for key in (
                "available",
                "model_id",
                "registry_version",
                "version",
                "model_path",
                "manifest_path",
                "sha256",
            )
            if key in registry
        }
        pointers = registry.get("pointers")
        if isinstance(pointers, dict):
            compact_registry["pointers"] = {
                str(role): {
                    key: row[key]
                    for key in (
                        "available",
                        "role",
                        "version",
                        "model_path",
                        "manifest_path",
                        "sha256",
                    )
                    if key in row
                }
                | (
                    {"rejection_manifest": compact_manifest(row.get("rejection_manifest"))}
                    if isinstance(row.get("rejection_manifest"), dict)
                    else {}
                )
                | (
                    {"manifest": compact_manifest(row.get("manifest"))}
                    if isinstance(row.get("manifest"), dict)
                    else {}
                )
                | (
                    {"activation_manifest": compact_manifest(row.get("activation_manifest"))}
                    if isinstance(row.get("activation_manifest"), dict)
                    else {}
                )
                for role, row in pointers.items()
                if isinstance(row, dict)
            }
        if isinstance(registry.get("manifest"), dict):
            compact_registry["manifest"] = compact_manifest(registry["manifest"])
        if isinstance(registry.get("activation_manifest"), dict):
            compact_registry["activation_manifest"] = compact_manifest(
                registry["activation_manifest"]
            )
        payload["artifact_registry"] = compact_registry

    for key in (
        "artifact_activation_manifest",
        "live_promotion_manifest",
        "readiness",
        "quality_report",
        "walk_forward_report",
        "leave_one_symbol_out_report",
        "training_task_manifest",
        "replay_weight_manifest",
        "authoritative_trade_return_evidence",
        "actual_trade_calibration",
        "counterfactual_cost_holdout",
        "oos_return_evaluation",
        "strategy_replay_holdout",
        "mixed_horizon_holdout_diagnostics",
        "holdout_horizon_diagnostics",
        "score_bucket_diagnostics",
    ):
        if isinstance(payload.get(key), dict):
            payload[key] = _bounded_dashboard_payload(
                payload[key], max_depth=5, max_items=32, max_text=480
            )
    return payload


def _dashboard_heavy_cache_get(
    key: tuple[Any, ...], ttl_seconds: float = _DASHBOARD_HEAVY_CACHE_TTL_SECONDS
) -> Any | None:
    cached = _dashboard_heavy_cache.get(key)
    if cached is None:
        return None
    cached_at, payload = cached
    if (datetime.now(UTC) - cached_at).total_seconds() > ttl_seconds:
        _dashboard_heavy_cache.pop(key, None)
        return None
    return copy.deepcopy(payload)


def _dashboard_heavy_cache_set(key: tuple[Any, ...], payload: Any) -> Any:
    _dashboard_heavy_cache[key] = (datetime.now(UTC), copy.deepcopy(payload))
    return payload


def _dashboard_heavy_cache_peek(key: tuple[Any, ...], *, max_age_seconds: float) -> Any | None:
    """Return a bounded-age cached value without evicting it as stale."""

    cached = _dashboard_heavy_cache.get(key)
    if cached is None:
        return None
    cached_at, payload = cached
    if (datetime.now(UTC) - cached_at).total_seconds() > max(float(max_age_seconds), 0.0):
        return None
    return copy.deepcopy(payload)


def _strategy_learning_snapshot_path(*, mode: str, detail: str) -> Path:
    safe_mode = "live" if mode == "live" else "paper"
    safe_detail = "full" if detail == "full" else "summary"
    return _STRATEGY_LEARNING_SNAPSHOT_DIR / f"{safe_mode}-{safe_detail}.json"


def _load_strategy_learning_snapshot(*, mode: str, detail: str) -> dict[str, Any] | None:
    path = _strategy_learning_snapshot_path(mode=mode, detail=detail)
    try:
        envelope = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    if (
        not isinstance(envelope, dict)
        or envelope.get("version") != _STRATEGY_LEARNING_SNAPSHOT_VERSION
    ):
        return None
    payload = envelope.get("payload")
    saved_at = envelope.get("saved_at")
    try:
        saved = datetime.fromisoformat(str(saved_at).replace("Z", "+00:00"))
        if saved.tzinfo is None:
            saved = saved.replace(tzinfo=UTC)
        age = max((datetime.now(UTC) - saved.astimezone(UTC)).total_seconds(), 0.0)
    except (TypeError, ValueError):
        return None
    if age > _STRATEGY_LEARNING_SNAPSHOT_MAX_AGE_SECONDS or not isinstance(payload, dict):
        return None
    return {
        **copy.deepcopy(payload),
        "snapshot_saved_at": saved.astimezone(UTC).isoformat(),
        "snapshot_age_seconds": round(age, 3),
    }


def _persist_strategy_learning_snapshot(
    *,
    mode: str,
    detail: str,
    payload: dict[str, Any],
) -> None:
    path = _strategy_learning_snapshot_path(mode=mode, detail=detail)
    path.parent.mkdir(parents=True, exist_ok=True)
    envelope = {
        "version": _STRATEGY_LEARNING_SNAPSHOT_VERSION,
        "saved_at": datetime.now(UTC).isoformat(),
        "payload": _bounded_dashboard_payload(
            payload,
            max_depth=6,
            max_items=80,
            max_text=1600,
        ),
    }
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(
            json.dumps(envelope, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        temporary.replace(path)
    except OSError as exc:
        _log_dashboard_fallback("strategy learning snapshot persist failed", exc, mode=mode)
        try:
            temporary.unlink()
        except OSError:
            pass


def _strategy_learning_stale_fallback(
    *,
    mode: str,
    detail: str,
    reason: str,
    checked_at: datetime | None = None,
) -> dict[str, Any] | None:
    snapshot = _load_strategy_learning_snapshot(mode=mode, detail=detail)
    if snapshot is None:
        return None
    now = checked_at or datetime.now(UTC)
    fallback = {
        **snapshot,
        "status": "stale",
        "stale": True,
        "checked_at": now.isoformat(),
        "stale_at": now.isoformat(),
        "stale_reason": reason,
        "fallback_source": "persisted_last_success",
    }
    schedule = _safe_dict(fallback.get("schedule"))
    schedule.update(
        {
            "scheduler_mode": "stale_snapshot",
            "reason": reason,
        }
    )
    fallback["schedule"] = schedule
    return fallback


async def _dashboard_heavy_cached(
    key: tuple[Any, ...],
    builder: Callable[[], Awaitable[Any]],
    ttl_seconds: float = _DASHBOARD_HEAVY_CACHE_TTL_SECONDS,
    cache_if: Callable[[Any], bool] | None = None,
) -> Any:
    cached = _dashboard_heavy_cache_get(key, ttl_seconds)
    if cached is not None:
        return cached
    lock = _dashboard_heavy_cache_locks.setdefault(key, asyncio.Lock())
    async with lock:
        cached = _dashboard_heavy_cache_get(key, ttl_seconds)
        if cached is not None:
            return cached
        payload = await builder()
        if cache_if is not None and not cache_if(payload):
            return payload
        return _dashboard_heavy_cache_set(key, payload)


def _clear_dashboard_heavy_cache(*names: str) -> None:
    wanted = {name for name in names if name}
    if "closed-position-ledger" in wanted:
        wanted.add("pending-closed-position-ledger")
    if not wanted:
        _dashboard_heavy_cache.clear()
        _dashboard_summary_stale_cache.clear()
        return
    for key in list(_dashboard_heavy_cache):
        if key and key[0] in wanted:
            _dashboard_heavy_cache.pop(key, None)
    if "dashboard-summary" in wanted:
        for key in list(_dashboard_summary_stale_cache):
            if key and key[0] == "dashboard-summary":
                _dashboard_summary_stale_cache.pop(key, None)
    for key, task in list(_dashboard_closed_ledger_refresh_tasks.items()):
        if key and key[0] in wanted:
            if not task.done():
                task.cancel()
            _dashboard_closed_ledger_refresh_tasks.pop(key, None)
    if not wanted or "daily-pnl" in wanted:
        for key, task in list(_dashboard_daily_pnl_refresh_tasks.items()):
            if not task.done():
                task.cancel()
            _dashboard_daily_pnl_refresh_tasks.pop(key, None)
    if not wanted or "model-contribution-stats" in wanted:
        for key, task in list(_dashboard_model_contribution_stats_refresh_tasks.items()):
            if not task.done():
                task.cancel()
            _dashboard_model_contribution_stats_refresh_tasks.pop(key, None)


def _log_dashboard_fallback(event: str, exc: Exception, **fields: Any) -> None:
    """Log a recoverable dashboard fallback without breaking the endpoint."""
    logger.debug(event, error=safe_error_text(exc), **fields)


def _dashboard_okx_account_label(mode: str) -> str:
    return "OKX 实盘账户" if mode == "live" else "OKX 模拟盘账户"


def _dashboard_okx_error_text(exc: Exception, *, resource: str) -> str:
    error = safe_error_text(exc)
    lower = error.lower()
    if is_okx_temporary_service_error(error):
        return f"OKX 返回错误码 50001：{resource}接口临时不可用，系统会自动重试。"
    if isinstance(exc, TimeoutError) or error in ("TimeoutError", "") or "timed out" in lower:
        return f"OKX {resource}响应超时，系统会自动重试"
    if "authorization" in lower or "api key" in lower or "signature" in lower:
        return f"OKX {resource}鉴权失败：{error}"
    return f"OKX {resource}读取失败：{error}"


def _dashboard_okx_balance_refreshing_snapshot(selected_mode: str) -> dict[str, Any]:
    """Return a non-error snapshot while OKX balance warms in the background."""

    selected_mode = "live" if selected_mode == "live" else "paper"
    return {
        "balance_source": _dashboard_okx_account_label(selected_mode),
        "source": "background_refresh",
        "refresh_in_progress": True,
        "balance_status": "refresh_pending",
    }


def _consume_dashboard_refresh_task(
    tasks: dict[str, asyncio.Task[Any]],
    selected_mode: str,
    *,
    label: str,
) -> Callable[[asyncio.Task[Any]], None]:
    def _done(task: asyncio.Task[Any]) -> None:
        if tasks.get(selected_mode) is task:
            tasks.pop(selected_mode, None)
        if task.cancelled():
            return
        try:
            task.result()
        except Exception as exc:
            _log_dashboard_fallback(
                f"dashboard {label} background refresh failed",
                exc,
                mode=selected_mode,
            )

    return _done


def _consume_detached_dashboard_task(task: asyncio.Task[Any]) -> None:
    if task.cancelled():
        return
    try:
        task.result()
    except BaseException:
        return


async def _wait_for_dashboard_refresh(
    task: asyncio.Task[Any],
    *,
    timeout_seconds: float,
) -> bool:
    """Wait briefly for a shared refresh without cancelling it on timeout."""

    done, _pending = await asyncio.wait(
        {task},
        timeout=max(float(timeout_seconds), 0.01),
    )
    if task not in done:
        return False
    if task.cancelled():
        return False
    try:
        task.result()
    except Exception:
        return False
    return True


async def _await_dashboard_operation_bounded(
    operation: Awaitable[Any],
    *,
    timeout_seconds: float,
    label: str,
) -> Any:
    """Return or fail on deadline without waiting for cancellation cleanup."""

    # ``ensure_future`` accepts both coroutine objects and already-created
    # Futures (for example ``asyncio.gather``), keeping the bounded helper
    # usable for composite diagnostics as well as single calls.
    task = asyncio.ensure_future(operation)
    done, _pending = await asyncio.wait({task}, timeout=max(float(timeout_seconds), 0.01))
    if task in done:
        return task.result()
    task.cancel()
    task.add_done_callback(_consume_detached_dashboard_task)
    raise TimeoutError(f"{label} timed out after {timeout_seconds:g}s")


async def _shutdown_dashboard_client_bounded(
    operation: Awaitable[Any],
    *,
    label: str,
    mode: str | None = None,
) -> None:
    try:
        await _await_dashboard_operation_bounded(
            operation,
            timeout_seconds=_DASHBOARD_CLIENT_SHUTDOWN_TIMEOUT_SECONDS,
            label=label,
        )
    except Exception as exc:
        _log_dashboard_fallback(f"{label} failed", exc, mode=mode)


async def _acquire_dashboard_lock(
    lock: asyncio.Lock,
    *,
    label: str,
) -> None:
    try:
        await _await_dashboard_operation_bounded(
            lock.acquire(),
            timeout_seconds=_DASHBOARD_OKX_LOCK_TIMEOUT_SECONDS,
            label=f"{label} lock",
        )
    except TimeoutError as exc:
        raise TimeoutError(
            f"{label} lock timed out after {_DASHBOARD_OKX_LOCK_TIMEOUT_SECONDS:g}s"
        ) from exc


def _store_dashboard_okx_position_cache(
    selected_mode: str,
    positions: list[dict[str, Any]],
    *,
    executor_identity: Any | None,
) -> list[dict[str, Any]]:
    selected_mode = "live" if selected_mode == "live" else "paper"
    normalized_positions = [dict(position) for position in positions or []]
    cached_at = datetime.now(UTC)
    _dashboard_okx_position_cache[selected_mode] = (
        cached_at,
        copy.deepcopy(normalized_positions),
        executor_identity,
    )

    open_symbols: set[str] = set()
    mark_snapshots: dict[tuple[str, str], dict[str, Any]] = {}
    for position in normalized_positions:
        if _is_live_position_open(position):
            symbol = _normalize_dashboard_symbol(position.get("symbol"))
            if symbol:
                open_symbols.add(symbol)
        snapshot = parse_exchange_position_snapshot(
            position,
            symbol_normalizer=_normalize_dashboard_symbol,
        )
        if snapshot:
            mark_snapshots[(str(snapshot["symbol"]), str(snapshot["side"]))] = dict(snapshot)

    _exchange_open_symbol_cache[selected_mode] = (cached_at, open_symbols)
    _exchange_mark_cache[selected_mode] = (cached_at, mark_snapshots)
    _dashboard_okx_position_error_cache.pop(selected_mode, None)
    return normalized_positions


async def _refresh_dashboard_okx_position_cache(selected_mode: str) -> None:
    selected_mode = "live" if selected_mode == "live" else "paper"
    executor = _dashboard_okx_executor_for_mode(selected_mode)
    executor_identity = executor
    try:
        positions = await _fetch_dashboard_okx_positions_uncached(selected_mode, executor=executor)
        _store_dashboard_okx_position_cache(
            selected_mode,
            positions,
            executor_identity=executor_identity,
        )
    except Exception as exc:
        _dashboard_okx_position_error_cache[selected_mode] = (
            datetime.now(UTC),
            _dashboard_okx_error_text(exc, resource="positions"),
            executor_identity,
        )
        raise


def _start_dashboard_okx_position_refresh(selected_mode: str) -> asyncio.Task[Any]:
    task = _dashboard_okx_position_refresh_tasks.get(selected_mode)
    if task is not None and not task.done():
        return task
    task = asyncio.create_task(_refresh_dashboard_okx_position_cache(selected_mode))
    _dashboard_okx_position_refresh_tasks[selected_mode] = task
    task.add_done_callback(
        _consume_dashboard_refresh_task(
            _dashboard_okx_position_refresh_tasks,
            selected_mode,
            label="okx position",
        )
    )
    return task


async def _fetch_dashboard_okx_balance_uncached(selected_mode: str) -> dict[str, Any] | None:
    selected_mode = "live" if selected_mode == "live" else "paper"
    fallback_executor = await _dashboard_read_only_okx_executor(
        selected_mode,
        prefer_shared=False,
    )
    snapshot = await asyncio.wait_for(
        fallback_executor.get_balance_snapshot("USDT"),
        timeout=_DASHBOARD_OKX_BALANCE_READ_TIMEOUT_SECONDS,
    )
    if not balance_snapshot_verified(snapshot):
        error = snapshot.get("error") if isinstance(snapshot, dict) else None
        raise RuntimeError(safe_error_text(error or "unverified OKX balance snapshot"))
    return dict(snapshot)


async def _fetch_dashboard_okx_balance_uncached_with_total_budget(
    selected_mode: str,
) -> dict[str, Any] | None:
    selected_mode = "live" if selected_mode == "live" else "paper"
    try:
        return await asyncio.wait_for(
            _fetch_dashboard_okx_balance_uncached(selected_mode),
            timeout=(
                _DASHBOARD_OKX_BALANCE_INITIALIZE_TIMEOUT_SECONDS
                + _DASHBOARD_OKX_BALANCE_READ_TIMEOUT_SECONDS
                + 1.0
            ),
        )
    except TimeoutError as exc:
        raise TimeoutError("OKX balance background refresh exceeded total budget") from exc


async def _refresh_dashboard_okx_balance_cache(selected_mode: str) -> None:
    selected_mode = "live" if selected_mode == "live" else "paper"
    executor_identity = _dashboard_okx_executor_for_mode(selected_mode)
    lock = _dashboard_okx_balance_locks.setdefault(selected_mode, asyncio.Lock())
    # Foreground summary reads and this background poll are one single-flight
    # operation. If a foreground read is already in progress, skip this poll;
    # it will either populate the cache or publish its own failure state.
    if lock.locked():
        return
    try:
        await _acquire_dashboard_lock(lock, label="dashboard OKX balance cache refresh")
    except TimeoutError:
        # A foreground read may win the race after the unlocked check. Do not
        # turn that expected contention into a new exchange error cache entry.
        return

    try:
        now = datetime.now(UTC)
        cached = _dashboard_okx_balance_cache.get(selected_mode)
        if cached and (now - cached[0]).total_seconds() <= _DASHBOARD_OKX_BALANCE_CACHE_TTL_SECONDS:
            return
        cached_error = _dashboard_okx_balance_error_cache.get(selected_mode)
        if (
            cached_error
            and (now - cached_error[0]).total_seconds()
            <= _DASHBOARD_OKX_BALANCE_ERROR_CACHE_TTL_SECONDS
        ):
            return
        snapshot = await _fetch_dashboard_okx_balance_uncached_with_total_budget(selected_mode)
        if snapshot:
            _dashboard_okx_balance_cache[selected_mode] = (
                datetime.now(UTC),
                copy.deepcopy(snapshot),
            )
            _dashboard_okx_balance_error_cache.pop(selected_mode, None)
    except Exception as exc:
        error = _dashboard_okx_error_text(exc, resource="余额")
        _dashboard_okx_balance_error_cache[selected_mode] = (
            datetime.now(UTC),
            {
                "error": error,
                "balance_error": error,
                "balance_source": _dashboard_okx_account_label(selected_mode),
                "source": "background_refresh",
                "error_cached": True,
            },
            executor_identity,
        )
        raise
    finally:
        lock.release()


def _start_dashboard_okx_balance_refresh(selected_mode: str) -> asyncio.Task[Any]:
    task = _dashboard_okx_balance_refresh_tasks.get(selected_mode)
    if task is not None and not task.done():
        return task
    task = asyncio.create_task(_refresh_dashboard_okx_balance_cache(selected_mode))
    _dashboard_okx_balance_refresh_tasks[selected_mode] = task
    task.add_done_callback(
        _consume_dashboard_refresh_task(
            _dashboard_okx_balance_refresh_tasks,
            selected_mode,
            label="okx balance",
        )
    )
    return task


def _dashboard_okx_position_error_state(mode: str | None = None) -> dict[str, Any] | None:
    selected_mode = "live" if (mode or mode_manager.mode.value) == "live" else "paper"
    cached_error = _dashboard_okx_position_error_cache.get(selected_mode)
    if not cached_error:
        return None
    cached_at, cached_text, cached_executor_identity = cached_error
    age_seconds = (datetime.now(UTC) - cached_at).total_seconds()
    if age_seconds > _DASHBOARD_OKX_POSITION_ERROR_CACHE_TTL_SECONDS:
        return None
    executor = _dashboard_okx_executor_for_mode(selected_mode)
    executor_identity = executor
    if cached_executor_identity is not executor_identity:
        return None
    return {
        "mode": selected_mode,
        "error": cached_text,
        "age_seconds": round(age_seconds, 3),
    }


def _dashboard_okx_positions_temporarily_unavailable(mode: str | None = None) -> bool:
    return _dashboard_okx_position_error_state(mode) is not None


def _usable_dashboard_position_cache(cached_at: datetime) -> bool:
    return (datetime.now(UTC) - cached_at).total_seconds() <= (
        _DASHBOARD_OKX_POSITION_STALE_CACHE_TTL_SECONDS
    )


def _as_utc_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            value = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, _NATIVE_DATETIME_TYPE):
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


@overload
def _safe_float(value: Any, default: None) -> float | None: ...


@overload
def _safe_float(value: Any, default: float = 0.0) -> float: ...


def _safe_float(value: Any, default: float | None = 0.0) -> float | None:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_float_value(value: Any, default: float = 0.0) -> float:
    result = _safe_float(value, default)
    return default if result is None else result


def _weighted_average(items: list[tuple[float, float]]) -> float:
    total_weight = sum(max(float(weight or 0.0), 0.0) for weight, _value in items)
    if total_weight <= 0:
        return 0.0
    return (
        sum(max(float(weight or 0.0), 0.0) * float(value or 0.0) for weight, value in items)
        / total_weight
    )


def _dashboard_position_key(symbol: Any, side: Any) -> tuple[str, str]:
    return (_normalize_dashboard_symbol(str(symbol or "")), str(side or "").lower())


def _exchange_snapshot_margin(snapshot: dict[str, Any]) -> float:
    return _safe_float(snapshot.get("margin_used"), 0.0) or 0.0


def _exchange_position_totals(
    exchange_mark_map: dict[tuple[str, str], dict[str, Any]],
    fallback_margin_by_key: dict[tuple[str, str], float] | None = None,
) -> dict[str, float | int]:
    unrealized = 0.0
    used_margin = 0.0
    fallback_margin_by_key = fallback_margin_by_key or {}
    for key, snapshot in exchange_mark_map.items():
        side = key[1]
        unrealized += _exchange_snapshot_unrealized(snapshot, side)
        margin = _exchange_snapshot_margin(snapshot)
        used_margin += margin if margin > 0 else fallback_margin_by_key.get(key, 0.0)
    return {
        "open_count": len(exchange_mark_map),
        "unrealized_pnl": round(unrealized, 8),
        "used_margin": round(used_margin, 8),
    }


def _local_position_margin(row: Any) -> float:
    quantity = _safe_float(getattr(row, "quantity", None), 0.0) or 0.0
    entry_price = _safe_float(getattr(row, "entry_price", None), 0.0) or 0.0
    leverage = max(_safe_float(getattr(row, "leverage", None), 1.0) or 1.0, 1.0)
    return (quantity * entry_price) / leverage


def _local_group_notional(quantity: Any, entry_price: Any) -> float:
    return (_safe_float(quantity, 0.0) or 0.0) * (_safe_float(entry_price, 0.0) or 0.0)


def _group_open_dashboard_positions(
    positions: list[dict[str, Any]],
    exchange_mark_map: dict[tuple[str, str], dict[str, Any]],
    *,
    mode: str | None,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    order: list[tuple[str, str, str, str]] = []

    for item in positions:
        key_symbol, key_side = _dashboard_position_key(item.get("symbol"), item.get("side"))
        key = (
            str(item.get("model_name") or ""),
            str(item.get("mode") or mode or ""),
            key_symbol,
            key_side,
        )
        local_qty = _safe_float(item.get("local_quantity", item.get("quantity")), 0.0) or 0.0
        local_entry = (
            _safe_float(
                item.get("local_entry_price", item.get("entry_price")),
                0.0,
            )
            or 0.0
        )
        local_unrealized = (
            _safe_float(
                item.get("local_unrealized_pnl", item.get("unrealized_pnl")),
                0.0,
            )
            or 0.0
        )

        if key not in grouped:
            group = dict(item)
            group["symbol"] = key_symbol or item.get("symbol")
            group["side"] = key_side or item.get("side")
            group["position_ids"] = [item.get("id")] if item.get("id") is not None else []
            group["split_count"] = 1
            group["local_quantity"] = local_qty
            group["local_entry_price"] = local_entry
            group["local_unrealized_pnl"] = local_unrealized
            group["_local_notional"] = _local_group_notional(local_qty, local_entry)
            grouped[key] = group
            order.append(key)
            continue

        group = grouped[key]
        if item.get("id") is not None:
            group.setdefault("position_ids", []).append(item.get("id"))
        group["split_count"] = int(group.get("split_count") or 1) + 1
        group["local_quantity"] = (_safe_float(group.get("local_quantity"), 0.0) or 0.0) + local_qty
        group["local_unrealized_pnl"] = (
            _safe_float(group.get("local_unrealized_pnl"), 0.0) or 0.0
        ) + local_unrealized
        group["entry_fee"] = abs(_safe_float(group.get("entry_fee"), 0.0) or 0.0) + abs(
            _safe_float(item.get("entry_fee"), 0.0) or 0.0
        )
        group["close_fee"] = abs(_safe_float(group.get("close_fee"), 0.0) or 0.0) + abs(
            _safe_float(item.get("close_fee"), 0.0) or 0.0
        )
        group_funding_source = str(group.get("funding_fee_source") or "")
        item_funding_source = str(item.get("funding_fee_source") or "")
        if group_funding_source != "current_position_management_contract":
            if item_funding_source == "current_position_management_contract":
                group["funding_fee"] = _safe_float(item.get("funding_fee"), 0.0) or 0.0
                group["funding_fee_source"] = item_funding_source
            else:
                group["funding_fee"] = (_safe_float(group.get("funding_fee"), 0.0) or 0.0) + (
                    _safe_float(item.get("funding_fee"), 0.0) or 0.0
                )
        group["fee"] = group["entry_fee"] + group["close_fee"]
        group["_local_notional"] = (
            _safe_float(group.get("_local_notional"), 0.0) or 0.0
        ) + _local_group_notional(local_qty, local_entry)
        if group["local_quantity"]:
            group["local_entry_price"] = group["_local_notional"] / group["local_quantity"]
        group["leverage"] = max(
            _safe_float(group.get("leverage"), 1.0) or 1.0,
            _safe_float(item.get("leverage"), 1.0) or 1.0,
        )

    for (symbol, side), snapshot in exchange_mark_map.items():
        if any(key[2] == symbol and key[3] == side for key in grouped):
            continue
        key = (ENSEMBLE_TRADER_NAME, "live" if mode == "live" else "paper", symbol, side)
        grouped[key] = {
            "id": None,
            "model_name": ENSEMBLE_TRADER_NAME,
            "mode": key[1],
            "symbol": symbol,
            "side": side,
            "quantity": _exchange_snapshot_quantity(snapshot),
            "entry_price": _safe_float(snapshot.get("entry_price"), 0.0) or 0.0,
            "current_price": _exchange_snapshot_price(snapshot),
            "change_24h": 0.0,
            "unrealized_pnl": _exchange_snapshot_unrealized(snapshot, side),
            "pnl_source": "okx_position",
            "local_quantity": 0.0,
            "local_entry_price": 0.0,
            "local_unrealized_pnl": 0.0,
            "realized_pnl": 0.0,
            "leverage": _safe_float(snapshot.get("leverage"), 1.0) or 1.0,
            "stop_loss": None,
            "take_profit": None,
            "is_open": True,
            "db_is_open": False,
            "exchange_synced": True,
            "close_status": "open",
            "close_status_label": "持有中",
            "close_status_source": "exchange",
            "position_status": "持有中",
            "opened_at": None,
            "closed_at": None,
            "position_ids": [],
            "split_count": 0,
        }
        order.append(key)

    result: list[dict[str, Any]] = []
    for key in order:
        group = grouped[key]
        symbol = key[2]
        side = key[3]
        local_qty = _safe_float(group.get("local_quantity"), 0.0) or 0.0
        local_entry = _safe_float(group.get("local_entry_price"), 0.0) or 0.0
        snapshot = exchange_mark_map.get((symbol, side))
        if snapshot:
            exchange_qty = _exchange_snapshot_quantity(snapshot)
            exchange_entry = _safe_float(snapshot.get("entry_price"), 0.0) or 0.0
            exchange_mark = _exchange_snapshot_price(snapshot)
            exchange_upl = _exchange_snapshot_unrealized(snapshot, side)
            group["quantity"] = exchange_qty if exchange_qty > 0 else local_qty
            group["entry_price"] = exchange_entry if exchange_entry > 0 else local_entry
            if exchange_mark > 0:
                group["current_price"] = exchange_mark
            group["unrealized_pnl"] = exchange_upl
            group["pnl_source"] = "okx_position"
            group["exchange_quantity"] = exchange_qty
            group["exchange_entry_price"] = exchange_entry
            group["exchange_mark_price"] = exchange_mark
            group["exchange_unrealized_pnl"] = exchange_upl
            group["exchange_margin_used"] = _exchange_snapshot_margin(snapshot)
            exchange_leverage = _safe_float(snapshot.get("leverage"), 0.0) or 0.0
            if exchange_leverage > 0:
                # OKX is authoritative; local rows can lag after a restart.
                group["leverage"] = exchange_leverage
        else:
            group["quantity"] = local_qty
            group["entry_price"] = local_entry
            group["unrealized_pnl"] = _safe_float(group.get("local_unrealized_pnl"), 0.0) or 0.0
            group["pnl_source"] = "local_group"
        group["total_pnl"] = (_safe_float(group.get("unrealized_pnl"), 0.0) or 0.0) + (
            _safe_float(group.get("funding_fee"), 0.0) or 0.0
        )
        position_ids = [pid for pid in group.get("position_ids", []) if pid is not None]
        group["position_ids"] = position_ids
        group["id"] = min(position_ids) if position_ids else None
        group["can_manual_close"] = (
            len(position_ids) == 1 and int(group.get("split_count") or 0) <= 1
        )
        group.pop("_local_notional", None)
        result.append(group)
    return result


def _safe_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _analysis_decision_maker(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Return a localized copy of the user-visible model-decision record."""
    source = raw.get("decision_maker")
    if not isinstance(source, dict):
        return None
    payload = dict(source)
    for key in ("reasoning", "reason", "guard_reason"):
        note = str(payload.get(key) or "").strip()
        if note:
            payload[key] = sanitize_text(localize_execution_reason(note))
    return payload


def _analysis_pre_expert_skip(raw: dict[str, Any]) -> dict[str, Any]:
    """Return a normalized expert-call state for analysis-flow rendering."""
    fast_prefilter = _safe_dict(raw.get("fast_prefilter"))
    if fast_prefilter.get("skipped_llm"):
        return {
            "skipped": True,
            "kind": "market_prefilter",
            "label": "行情预检未进入专家",
            "reason": sanitize_text(
                fast_prefilter.get("reason")
                or "本轮行情数据或机会质量未通过预检，因此没有把该交易对送入大模型专家。"
            ),
        }
    position_fast_scan = _safe_dict(raw.get("position_fast_scan"))
    if (
        position_fast_scan.get("skipped_llm")
        or str(position_fast_scan.get("phase") or "").strip().lower() == "position_fast_scan"
    ):
        return {
            "skipped": True,
            "kind": "position_fast_scan",
            "label": "持仓快速扫描未进入专家",
            "reason": sanitize_text(
                localize_execution_reason(position_fast_scan.get("reason"))
                or "本轮是持仓快速扫描；只有出现强平仓、强加仓或高风险信号时才进入专家深度复盘。"
            ),
        }
    market_timeout = _safe_dict(raw.get("market_model_timeout"))
    if market_timeout:
        timeout_seconds = _safe_float(market_timeout.get("timeout_seconds"), 0.0)
        return {
            "skipped": False,
            "attempted": bool(market_timeout.get("expert_coordination_started", True)),
            "timed_out": True,
            "kind": "ensemble_timeout",
            "label": "专家协作整体超时",
            "reason": sanitize_text(
                market_timeout.get("reason")
                or (
                    f"专家协作已经发起，但超过单币种 {timeout_seconds:.0f} 秒时间上限，"
                    "结果未能完整返回并落库。"
                )
            ),
        }
    phase = _safe_dict(raw.get("analysis_idempotency")).get("phase")
    has_expert_evidence = any(
        raw.get(key)
        for key in (
            "attempted_experts",
            "expert_failures",
            "model_timings",
            "opinions",
            "analysis_quality_contract",
        )
    )
    if phase == "fast_risk_exit" and not has_expert_evidence:
        return {
            "skipped": True,
            "kind": "position_rule_exit",
            "label": "规则触发平仓",
            "reason": "持仓快扫按退出规则生成平仓建议，本轮未调用专家。实际结果以执行回执为准。",
        }
    return {"skipped": False, "kind": "", "label": "", "reason": ""}


def _analysis_payload_is_execution_sync(raw: dict[str, Any]) -> bool:
    """Return whether a decision row only records an exchange-side execution sync."""

    return raw.get("system_sync") is True or str(raw.get("source") or "") == (
        "okx_position_reconcile"
    )


def _analysis_missing_expert_status(
    expert_name: str,
    *,
    quality_slots: dict[str, dict[str, Any]],
    timings_by_name: dict[str, dict[str, Any]],
    failures_by_name: dict[str, str],
    attempted_names: set[str],
    pre_expert_skip: dict[str, Any],
    ensemble_timed_out: bool,
    attempt_evidence_status: str,
) -> str:
    """Classify a missing expert from preserved call evidence only."""

    slot = _safe_dict(quality_slots.get(expert_name))
    slot_status = str(slot.get("status") or "").lower()
    timing_status = str(_safe_dict(timings_by_name.get(expert_name)).get("status") or "").lower()
    failure_reason = str(failures_by_name.get(expert_name) or "").lower()
    attempted = expert_name in attempted_names or slot.get("attempted") is True
    if pre_expert_skip.get("skipped"):
        return "pre_expert_skipped"
    if slot_status in {"circuit_breaker_deferred", "analysis_budget_deferred"} or (
        timing_status in {"circuit_breaker_deferred", "analysis_budget_deferred"}
    ):
        return (
            timing_status
            if timing_status
            in {
                "circuit_breaker_deferred",
                "analysis_budget_deferred",
            }
            else slot_status
        )
    if ensemble_timed_out:
        return "ensemble_timeout"
    if slot_status == "timeout" or timing_status in {"timeout", "timeout_fallback"}:
        return "called_timeout"
    if slot_status in {"parse_failed", "invalid"} or "json" in failure_reason:
        return "invalid_response"
    if slot_status == "empty":
        return "empty_response"
    if slot_status in {"failed", "unavailable"} or (attempted and failure_reason):
        return "call_failed"
    if slot_status in {"skipped", "not_attempted"} or (
        "attempted" in slot and slot.get("attempted") is not True
    ):
        return "not_attempted"
    if attempted:
        return "call_failed"
    if attempt_evidence_status == "complete":
        return "not_attempted"
    return "evidence_missing"


def _execution_reason_is_unusable(reason: str | None) -> bool:
    text = str(reason or "").strip()
    if not text:
        return False
    if re.fullmatch(r"\d{12,}", text):
        return True
    return any(
        marker in text
        for marker in (
            "原始说明已损坏",
            "无法准确还原",
            "鍘嗗彶璁板綍",
            "鎹熷潖",
            "这条平仓决策没有找到对应的本地平仓委托记录",
        )
    )


def _recover_execution_reason_from_raw_decision(decision) -> str | None:
    return _DECISION_REASON_RECOVERY.recover(decision)


def _display_execution_reason(decision, order=None) -> str | None:
    reason = getattr(decision, "execution_reason", None) or _fallback_execution_reason(
        decision, order
    )
    sanitized = sanitize_text(localize_execution_reason(reason))
    if _execution_reason_is_unusable(str(sanitized or "")):
        recovered = _recover_execution_reason_from_raw_decision(decision)
        if recovered:
            return localize_execution_reason(recovered)
    return sanitized


def _display_opportunity_score(
    decision,
    raw: dict[str, Any],
    execution_reason: str | None = None,
) -> dict[str, Any] | None:
    opportunity = raw.get("opportunity_score") if isinstance(raw, dict) else None
    if not isinstance(opportunity, dict):
        return None
    payload = dict(opportunity)
    if bool(getattr(decision, "was_executed", False)):
        return payload
    reason_text = sanitize_text(
        localize_execution_reason(execution_reason or getattr(decision, "execution_reason", None))
    )
    final_state = str(
        payload.get("execution_final_state")
        or raw.get("stage_status")
        or raw.get("execution_status")
        or ""
    ).lower()
    if reason_text or final_state in {"skipped", "blocked", "rejected"}:
        payload["selected_for_execution"] = False
        if reason_text:
            payload["selection_reason"] = reason_text
        payload["execution_final_state"] = final_state or "skipped"
        payload.setdefault(
            "execution_final_blocker",
            raw.get("policy_blocker") or raw.get("skip_kind") or "not_executed",
        )
    return payload


def _display_paper_trade_selection(raw: dict[str, Any]) -> dict[str, Any]:
    """Expose entry-gate diagnostics without duplicating the full evidence payload."""

    selection = _safe_dict(raw.get("paper_trade_selection"))
    if not selection:
        return {}
    by_side: dict[str, dict[str, Any]] = {}
    for side in ("long", "short"):
        support = _safe_dict(_safe_dict(selection.get("by_side")).get(side))
        if not support:
            continue
        by_side[side] = {
            key: support.get(key)
            for key in (
                "eligible",
                "reason",
                "expected_net_return_pct",
                "objective_net_return_pct",
                "loss_probability",
                "blocking_reasons",
            )
            if key in support
        }
    result = {
        key: selection.get(key)
        for key in (
            "version",
            "selected",
            "selected_side",
            "selection_reason",
            "eligible_side_count",
            "diagnostic_status",
            "blocking_category",
            "blocking_reasons",
            "blocking_reasons_by_side",
            "decision_authority",
            "production_permission",
        )
        if key in selection
    } | {"by_side": by_side}
    if selection.get("selected") is True:
        # Older rows combined blockers from both sides despite selecting one.
        support = _safe_dict(selection.get("selected_support")) or _safe_dict(
            by_side.get(str(selection.get("selected_side") or ""))
        )
        if "blocking_reasons" in support:
            result["blocking_reasons"] = list(support.get("blocking_reasons") or [])
    return result


def _display_prediction_economics(raw: dict[str, Any]) -> dict[str, Any]:
    """Expose the persisted distribution and cost contract without recalculating it."""

    gate = _safe_dict(raw.get("production_trade_gate"))
    gate_mode = str(gate.get("mode") or "").lower()
    opportunity = _safe_dict(raw.get("opportunity_score"))
    distribution = _safe_dict(opportunity.get("return_distribution_contract"))
    execution_cost = _safe_dict(opportunity.get("execution_cost"))
    breakdown = _safe_dict(opportunity.get("expected_net_breakdown"))
    policy = _safe_dict(raw.get("live_ml_profit_contract"))
    if not opportunity:
        if gate_mode == "live_rules_canary":
            return {
                "available": gate.get("can_trade") is True,
                "production_eligible": gate.get("can_trade") is True,
                "production_trade_gate": gate,
                "execution_mode": "live_rules_canary",
                "blockers": [],
            }
        return {
            "available": False,
            "production_trade_gate": gate,
            "execution_mode": gate_mode or None,
            "blockers": ["entry_opportunity_evidence_missing"],
        }
    strict_live_ml = gate_mode in {"", "live_ml"}
    blockers = list(
        dict.fromkeys(
            str(value)
            for value in (
                (
                    ["live_ml_return_distribution_missing"]
                    if strict_live_ml and not distribution
                    else []
                )
                + (["live_execution_cost_missing"] if not execution_cost else [])
                + (["expected_net_breakdown_missing"] if not breakdown else [])
                + (["live_ml_profit_contract_missing"] if strict_live_ml and not policy else [])
                + _safe_list(distribution.get("blockers"))
                + _safe_list(opportunity.get("blockers"))
                + (
                    [execution_cost.get("reason")]
                    if execution_cost.get("production_eligible") is not True
                    else []
                )
            )
            if value
        )
    )
    if gate_mode == "live_rules_canary":
        blockers = []
    elif gate and gate.get("can_trade") is not True:
        blockers = list(
            dict.fromkeys(
                [
                    str(gate.get("reason") or "production_trade_gate_blocked"),
                    *blockers,
                ]
            )
        )
    rules_canary_available = gate_mode == "live_rules_canary" and gate.get("can_trade") is True
    return {
        "available": rules_canary_available
        or bool(distribution and execution_cost and breakdown and policy),
        "production_eligible": rules_canary_available
        or opportunity.get("production_eligible") is True,
        "production_trade_gate": gate,
        "execution_mode": gate_mode or None,
        "side": opportunity.get("side"),
        "return_distribution_contract": distribution,
        "execution_cost": {
            key: execution_cost.get(key)
            for key in (
                "fee_pct",
                "slippage_pct",
                "total_pct",
                "spread_pct",
                "liquidity_penalty_pct",
                "imbalance_penalty_pct",
                "market_impact_pct",
                "order_notional_usdt",
                "order_size_complete",
                "slippage_source",
                "production_eligible",
                "reason",
                "policy_provenance",
            )
        },
        "cost_and_return_breakdown": {
            key: breakdown.get(key)
            for key in (
                "formula",
                "unit",
                "net_pct",
                "model_gross_pct",
                "live_execution_cost_pct",
                "historical_counterfactual_cost_expected_pct",
                "historical_counterfactual_cost_uncertainty_pct",
                "authoritative_slippage_expected_pct",
                "authoritative_slippage_upper_hinge_pct",
                "authoritative_slippage_tail_excess_pct",
                "authoritative_realized_net_expected_pct",
                "authoritative_realized_net_lower_hinge_pct",
                "market_uncertainty_pct",
                "actual_trade_calibration_uncertainty_pct",
                "cost_deduction_count",
            )
        },
        "live_ml_profit_contract": {
            key: policy.get(key)
            for key in (
                "eligible",
                "reason",
                "expected_net_return_pct",
                "return_lcb_pct",
                "execution_cost_pct",
                "production_source_count",
                "policy_provenance",
            )
        },
        "blockers": blockers,
    }


def _analysis_ml_signal_summary(raw_signal: Any) -> dict[str, Any] | None:
    """Return only the ML fields rendered by analysis list views."""

    signal = _safe_dict(raw_signal)
    if not signal:
        return None

    distribution_fields = (
        "raw_expected_return_pct",
        "objective_expected_return_pct",
        "lower_quantile_return_pct",
        "uncertainty_penalty_pct",
        "dispersion_pct",
        "tail_loss_probability",
        "tail_loss_scale_pct",
    )

    def slim_distribution(value: Any) -> dict[str, Any]:
        container = _safe_dict(value)
        return {
            side: {
                field: side_payload.get(field)
                for field in distribution_fields
                if side_payload.get(field) is not None
            }
            for side in ("long", "short")
            if (side_payload := _safe_dict(container.get(side)))
        }

    predictions = []
    for prediction_value in _safe_list(signal.get("predictions"))[:8]:
        prediction = _safe_dict(prediction_value)
        if not prediction:
            continue
        predictions.append(
            {
                key: prediction.get(key)
                for key in (
                    "horizon_minutes",
                    "best_side",
                    "profit_edge_pct",
                    "risk_score",
                    "long_win_rate",
                    "short_win_rate",
                    "best_win_rate",
                    "profit_quality_score",
                )
                if prediction.get(key) is not None
            }
            | {
                "return_distribution_contract": slim_distribution(
                    prediction.get("return_distribution_contract")
                )
            }
        )

    summary = {
        key: signal.get(key)
        for key in (
            "available",
            "status",
            "mode",
            "prediction_eligible",
            "primary_horizon_minutes",
            "note",
            "suggestion",
            "profit_quality_score",
            "long_win_rate",
            "short_win_rate",
            "profit_edge_pct",
        )
        if signal.get(key) is not None
    }
    summary["predictions"] = predictions
    influence = _safe_dict(signal.get("influence_policy"))
    if influence:
        summary["influence_policy"] = {
            key: influence.get(key)
            for key in ("enabled", "disabled_reason", "reason")
            if influence.get(key) is not None
        }
    return summary


def _side_from_action(action: str | None) -> str:
    value = str(action or "").lower()
    if "short" in value:
        return "short"
    if "long" in value:
        return "long"
    return "hold"


def _side_label(side: str | None) -> str:
    value = str(side or "").lower()
    if value == "long":
        return "做多"
    if value == "short":
        return "做空"
    return "观望"


def _model_side_from_payload(payload: dict | None, side_key: str = "best_side") -> str:
    if not isinstance(payload, dict):
        return ""
    value = str(payload.get(side_key) or payload.get("side") or "").lower()
    if not value:
        direction = str(
            payload.get("direction")
            or payload.get("forecast_direction")
            or payload.get("trend")
            or ""
        ).lower()
        if direction == "up":
            value = "long"
        elif direction == "down":
            value = "short"
    if not value:
        label = str(payload.get("label") or payload.get("sentiment") or "").lower()
        score = _safe_float(payload.get("score"), payload.get("sentiment_score", 0.0)) or 0.0
        if label in {"positive", "bullish"} or score > 0:
            value = "long"
        elif label in {"negative", "bearish"} or score < 0:
            value = "short"
    if value in {"long", "short"}:
        return value
    return ""


def _normalized_tool_payload(
    raw: dict[str, Any],
    canonical_name: str,
    *aliases: str,
) -> dict[str, Any]:
    payload = first_tool_payload(raw, canonical_name, *aliases)
    if payload:
        return payload
    source = _safe_dict(raw.get("local_ai_tools"))
    for key in (canonical_name, *aliases):
        value = source.get(key)
        if isinstance(value, dict):
            normalized = enrich_signal_payload(canonical_name, unwrap_tool_payload(value))
            return normalized or dict(value)
    return {}


def _normalized_local_ai_tools_payload(raw: dict[str, Any]) -> dict[str, Any] | None:
    source = _safe_dict(raw.get("local_ai_tools"))
    if not source:
        return None
    normalized = dict(source)
    normalized["profit_prediction"] = _normalized_tool_payload(
        raw,
        "profit_prediction",
        "profit_model",
        "server_profit",
        "server_profit_model",
        "profit",
    )
    normalized["time_series_prediction"] = _normalized_tool_payload(
        raw,
        "time_series_prediction",
        "timeseries_prediction",
        "sequence_prediction",
        "timeseries",
        "time_series",
    )
    normalized["sentiment_analysis"] = _normalized_tool_payload(
        raw,
        "sentiment_analysis",
        "sentiment_prediction",
        "sentiment_model",
        "sentiment",
    )
    normalized["exit_advice"] = _normalized_tool_payload(
        raw,
        "exit_advice",
        "exit_model",
        "position_exit",
        "exit",
    )
    return normalized


def _extract_primary_ml(raw: dict[str, Any]) -> dict[str, Any]:
    ml = _safe_dict(raw.get("ml_signal"))
    predictions = _safe_list(ml.get("predictions"))
    primary = _safe_dict(predictions[0] if predictions else {})
    best_side = _model_side_from_payload(primary)
    distribution = signal_return_distribution(ml, best_side)
    return {
        "available": bool(ml.get("available")) if ml else False,
        "side": best_side,
        "side_label": _side_label(best_side),
        "raw_expected_return_pct": distribution.get("raw_expected_return_pct"),
        "objective_expected_return_pct": distribution.get("objective_expected_return_pct"),
        "lower_quantile_return_pct": distribution.get("lower_quantile_return_pct"),
        "dispersion_pct": distribution.get("dispersion_pct"),
        "tail_loss_probability": distribution.get("tail_loss_probability"),
        "tail_loss_scale_pct": distribution.get("tail_loss_scale_pct"),
        "return_distribution_contract": distribution,
        "profit_edge_pct": _safe_float(
            primary.get("profit_edge_pct"), ml.get("profit_edge_pct", 0.0)
        )
        or 0.0,
        "win_rate": _safe_float(primary.get("best_win_rate"), 0.0) or 0.0,
        "prediction_eligible": ml.get("prediction_eligible") is True,
        "summary": ml.get("suggestion") or ml.get("note") or "",
    }


def _extract_local_tools(raw: dict[str, Any]) -> dict[str, Any]:
    tools = _normalized_local_ai_tools_payload(raw) or {}
    profit = _safe_dict(tools.get("profit_prediction"))
    ts = _safe_dict(tools.get("time_series_prediction"))
    sentiment = _safe_dict(tools.get("sentiment_analysis"))
    profit_side = signal_payload_side(profit)
    ts_side = signal_payload_side(ts)
    sentiment_side = signal_payload_side(sentiment)
    profit_distribution = signal_return_distribution(profit, profit_side)
    ts_distribution = signal_return_distribution(ts, ts_side)
    return {
        "profit": {
            "available": signal_payload_available(profit),
            "side": profit_side,
            "side_label": _side_label(profit_side),
            "raw_expected_return_pct": profit_distribution.get("raw_expected_return_pct"),
            "objective_expected_return_pct": profit_distribution.get(
                "objective_expected_return_pct"
            ),
            "lower_quantile_return_pct": profit_distribution.get("lower_quantile_return_pct"),
            "dispersion_pct": profit_distribution.get("dispersion_pct"),
            "tail_loss_probability": profit_distribution.get("tail_loss_probability"),
            "tail_loss_scale_pct": profit_distribution.get("tail_loss_scale_pct"),
            "return_distribution_contract": profit_distribution,
            "profit_quality_score": _safe_float(profit.get("profit_quality_score"), 0.0) or 0.0,
            "loss_probability": _safe_float(profit.get(f"{profit_side}_loss_probability"), 0.0)
            or 0.0,
            "model": profit.get("model") or "",
        },
        "timeseries": {
            "available": signal_payload_available(ts),
            "side": ts_side,
            "side_label": _side_label(ts_side),
            "raw_expected_return_pct": ts_distribution.get("raw_expected_return_pct"),
            "objective_expected_return_pct": ts_distribution.get("objective_expected_return_pct"),
            "lower_quantile_return_pct": ts_distribution.get("lower_quantile_return_pct"),
            "dispersion_pct": ts_distribution.get("dispersion_pct"),
            "tail_loss_probability": ts_distribution.get("tail_loss_probability"),
            "tail_loss_scale_pct": ts_distribution.get("tail_loss_scale_pct"),
            "return_distribution_contract": ts_distribution,
            "horizon_minutes": ts.get("horizon_minutes") or ts.get("primary_horizon_minutes"),
            "model": ts.get("model") or "",
        },
        "sentiment": {
            "available": signal_payload_available(sentiment),
            "side": sentiment_side,
            "side_label": _side_label(sentiment_side),
            "score": _safe_float(sentiment.get("score"), sentiment.get("sentiment_score", 0.0))
            or 0.0,
            "summary": sentiment.get("summary") or sentiment.get("reason") or "",
            "model": sentiment.get("model") or "",
        },
    }


def _build_decision_attribution(
    decision: Any, raw: dict[str, Any], experts: list[dict[str, Any]]
) -> dict[str, Any]:
    raw = _safe_dict(raw)
    action = str(getattr(decision, "action", "") or "").lower()
    side = _side_from_action(action)
    executed = bool(getattr(decision, "was_executed", False))
    opportunity = _safe_dict(raw.get("opportunity_score"))
    decision_maker = _safe_dict(raw.get("decision_maker"))
    close_evidence = _safe_dict(raw.get("close_evidence"))
    high_risk_review = _safe_dict(raw.get("high_risk_review"))
    paper_selection = _display_paper_trade_selection(raw)
    entry_permission = _safe_dict(raw.get("entry_permission"))
    ml = _extract_primary_ml(raw)
    local = _extract_local_tools(raw)

    support = 0
    oppose = 0
    hold = 0
    for item in experts or []:
        expert_side = _side_from_action(item.get("action"))
        if side in {"long", "short"} and expert_side == side:
            support += 1
        elif expert_side in {"long", "short"} and expert_side != side:
            oppose += 1
        else:
            hold += 1

    if action == "hold":
        final_reason = (
            getattr(decision, "execution_reason", None)
            or getattr(decision, "reasoning", None)
            or "最终选择观望。"
        )
    elif action in {"close_long", "close_short"}:
        final_reason = (
            close_evidence.get("reason")
            or close_evidence.get("block_reason")
            or getattr(decision, "execution_reason", None)
            or getattr(decision, "reasoning", None)
            or "持仓复盘给出平仓/减仓信号。"
        )
    elif executed:
        final_reason = (
            getattr(decision, "execution_reason", None)
            or "通过机会评分、风控检查和执行前检查，已提交订单。"
        )
    else:
        final_reason = (
            getattr(decision, "execution_reason", None)
            or opportunity.get("selection_reason")
            or decision_maker.get("reasoning")
            or getattr(decision, "reasoning", None)
            or "未达到执行条件。"
        )

    final_reason = localize_execution_reason(final_reason) or final_reason

    return {
        "action": action,
        "side": side,
        "side_label": _side_label(side),
        "executed": executed,
        "ai_experts": {
            "support_count": support,
            "oppose_count": oppose,
            "hold_count": hold,
            "summary": f"{support} 个专家同向，{oppose} 个反向，{hold} 个观望/非方向。",
        },
        "local_ml": ml,
        "server_profit": local.get("profit", {}),
        "timeseries": local.get("timeseries", {}),
        "sentiment": local.get("sentiment", {}),
        "opportunity_score": opportunity,
        "paper_trade_selection": {
            "selected": paper_selection.get("selected"),
            "selected_side": paper_selection.get("selected_side"),
            "selection_reason": paper_selection.get("selection_reason"),
            "diagnostic_status": paper_selection.get("diagnostic_status"),
            "blocking_category": paper_selection.get("blocking_category"),
            "blocking_reasons": list(paper_selection.get("blocking_reasons") or []),
            "eligible_side_count": paper_selection.get("eligible_side_count"),
        },
        "entry_permission": {
            "granted": entry_permission.get("granted"),
            "reason": entry_permission.get("reason"),
            "diagnostic_status": entry_permission.get("diagnostic_status"),
            "blocking_category": entry_permission.get("blocking_category"),
            "blocking_reasons": list(entry_permission.get("blocking_reasons") or []),
        },
        "high_risk_review": high_risk_review,
        "decision_maker": {
            "status": decision_maker.get("status"),
            "action": decision_maker.get("action"),
            "confidence": decision_maker.get("confidence"),
            "reasoning": decision_maker.get("reasoning")
            or decision_maker.get("reason")
            or decision_maker.get("guard_reason"),
        },
        "close_evidence": close_evidence,
        "final_reason": final_reason,
    }


async def _get_today_ai_decision_count(mode: str) -> int:
    """Count AI decisions for the current Beijing calendar day."""
    from sqlalchemy import func, select

    from db.session import get_read_session_ctx
    from models.decision import AIDecision

    selected_mode = "live" if mode == "live" else "paper"
    now_local = datetime.now(BEIJING_TZ)
    start_local = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
    end_local = start_local + timedelta(days=1)
    start_utc = start_local.astimezone(UTC).replace(tzinfo=None)
    end_utc = end_local.astimezone(UTC).replace(tzinfo=None)

    async with get_read_session_ctx() as session:
        result = await session.execute(
            select(func.count(AIDecision.id)).where(
                AIDecision.is_paper.is_(selected_mode != "live"),
                AIDecision.created_at >= start_utc,
                AIDecision.created_at < end_utc,
            )
        )
        return int(result.scalar_one() or 0)


async def _recent_trading_activity_stats(hours: int = 6) -> dict[str, Any]:
    """Return recent DB activity as a heartbeat for split dashboard/trader deployments."""
    from sqlalchemy import func, select

    from db.session import get_read_session_ctx
    from models.decision import AIDecision
    from models.trade import Order

    since = datetime.now(UTC) - timedelta(hours=hours)
    async with get_read_session_ctx() as session:
        decision_row = (
            await session.execute(
                select(func.count(AIDecision.id), func.max(AIDecision.created_at)).where(
                    AIDecision.created_at >= since
                )
            )
        ).one()
        order_row = (
            await session.execute(
                select(func.count(Order.id), func.max(Order.created_at)).where(
                    Order.created_at >= since
                )
            )
        ).one()

    latest_values = [value for value in (decision_row[1], order_row[1]) if value is not None]
    latest_at = max(latest_values) if latest_values else None
    if latest_at and latest_at.tzinfo is None:
        latest_at = latest_at.replace(tzinfo=UTC)
    heartbeat_age_seconds = (
        max((datetime.now(UTC) - latest_at).total_seconds(), 0.0) if latest_at else None
    )
    return {
        "decision_count": int(decision_row[0] or 0),
        "order_count": int(order_row[0] or 0),
        "latest_decision_at": decision_row[1].isoformat() if decision_row[1] else None,
        "latest_order_at": order_row[1].isoformat() if order_row[1] else None,
        "latest_activity_at": latest_at.isoformat() if latest_at else None,
        "heartbeat_age_seconds": heartbeat_age_seconds,
        "window_hours": hours,
    }


def _load_trading_runtime_status() -> dict[str, Any]:
    """Load latest split-process trading runtime heartbeat from disk."""
    path = settings.data_dir / "trading_runtime_status.json"
    try:
        if not path.exists():
            return {}
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            return {}
        heartbeat_at = _as_utc_datetime(data.get("heartbeat_at"))
        if heartbeat_at is not None:
            data["heartbeat_age_seconds"] = max(
                (datetime.now(UTC) - heartbeat_at).total_seconds(),
                0.0,
            )
        elif path.exists():
            data["heartbeat_age_seconds"] = max(
                datetime.now(UTC).timestamp() - path.stat().st_mtime,
                0.0,
            )
        return data
    except Exception as exc:
        logger.debug(
            "failed to load trading runtime heartbeat",
            error=safe_error_text(exc),
        )
        return {}


async def _split_process_trading_stats(mode: str | None = None) -> dict[str, Any]:
    """Fallback stats when dashboard and trading engine run as separate services."""
    settings.refresh_runtime_env(force=True)
    runtime_status = _load_trading_runtime_status()
    try:
        activity = await _recent_trading_activity_stats()
    except Exception as exc:
        logger.warning(
            "failed to load split-process trading stats",
            error=safe_error_text(exc),
        )
        activity = {}
    runtime_age = runtime_status.get("heartbeat_age_seconds")
    heartbeat_age = (
        runtime_age if runtime_age is not None else activity.get("heartbeat_age_seconds")
    )
    running = (
        runtime_status.get("running") is not False
        and heartbeat_age is not None
        and float(heartbeat_age) <= max(float(settings.decision_interval_seconds) * 4, 180.0)
    )
    decision_interval = int(
        runtime_status.get("decision_interval") or settings.decision_interval_seconds
    )
    started_at = _as_utc_datetime(runtime_status.get("started_at"))
    uptime_seconds = int(runtime_status.get("uptime_seconds") or 0)
    if uptime_seconds <= 0 and started_at is not None:
        uptime_seconds = int(max((datetime.now(UTC) - started_at).total_seconds(), 0.0))
    last_round_started = _as_utc_datetime(runtime_status.get("last_round_started_at"))
    last_round_finished = _as_utc_datetime(runtime_status.get("last_round_finished_at"))
    round_active = bool(runtime_status.get("round_active", False))
    if last_round_started is not None and (
        last_round_finished is None or last_round_finished < last_round_started
    ):
        round_active = True
    round_active = running and round_active
    round_running_seconds = (
        int(max((datetime.now(UTC) - last_round_started).total_seconds(), 0.0))
        if round_active and last_round_started is not None
        else 0
    )
    return {
        "running": running,
        "mode": runtime_status.get("mode")
        or ("live" if mode == "live" else mode_manager.mode.value),
        "paused": mode_manager.is_paused,
        "uptime_source": "split_process_heartbeat",
        "uptime_seconds": uptime_seconds if running else 0,
        "started_at": runtime_status.get("started_at") if running else None,
        "heartbeat_at": runtime_status.get("heartbeat_at")
        or runtime_status.get("last_heartbeat_at"),
        "last_heartbeat_at": runtime_status.get("last_heartbeat_at")
        or runtime_status.get("heartbeat_at"),
        "decisions_total": int(activity.get("decision_count") or 0),
        "trades_total": int(activity.get("order_count") or 0),
        "recent_decisions": [],
        "recent_executions": [],
        "current_stage": (runtime_status.get("current_stage") or "split_process")
        if running
        else "stopped",
        "current_stage_label": "独立交易进程运行中" if running else "等待交易心跳",
        "round_active": round_active,
        "round_running_seconds": round_running_seconds,
        "market_analysis_watchdog_seconds": int(
            runtime_status.get("market_analysis_watchdog_seconds")
            or settings.market_analysis_watchdog_seconds
        ),
        "position_analysis_watchdog_seconds": int(
            runtime_status.get("position_analysis_watchdog_seconds")
            or settings.position_analysis_watchdog_seconds
            or settings.market_analysis_watchdog_seconds
        ),
        "market_current_stage": runtime_status.get("market_current_stage")
        if running
        else "stopped",
        "market_round_active": runtime_status.get("market_round_active")
        if running
        else False,
        "market_last_error": runtime_status.get("market_last_error"),
        "position_current_stage": runtime_status.get("position_current_stage")
        if running
        else "stopped",
        "position_round_active": runtime_status.get("position_round_active")
        if running
        else False,
        "position_last_error": runtime_status.get("position_last_error"),
        "last_round_started_at": runtime_status.get("last_round_started_at")
        or activity.get("latest_activity_at"),
        "last_round_finished_at": runtime_status.get("last_round_finished_at")
        or activity.get("latest_activity_at"),
        "last_market_round_started_at": runtime_status.get("last_market_round_started_at"),
        "last_market_round_finished_at": runtime_status.get("last_market_round_finished_at"),
        "last_position_round_started_at": runtime_status.get("last_position_round_started_at"),
        "last_position_round_finished_at": runtime_status.get("last_position_round_finished_at"),
        "last_round_error": runtime_status.get("last_round_error"),
        "okx_authoritative_sync": runtime_status.get("okx_authoritative_sync"),
        "active_model": ENSEMBLE_TRADER_NAME,
        "models": [ENSEMBLE_TRADER_NAME],
        "risk": {},
        "decision_interval": decision_interval,
        "market_loop_interval_seconds": runtime_status.get("market_loop_interval_seconds"),
        "position_loop_interval_seconds": runtime_status.get("position_loop_interval_seconds"),
        "market_round_time_budget_seconds": runtime_status.get("market_round_time_budget_seconds"),
        "split_process_activity": activity,
        "runtime_status": runtime_status,
    }


async def _trading_stats_with_runtime_heartbeat(mode: str | None = None) -> dict[str, Any]:
    """Return trading stats and backfill split-process heartbeat fields when needed."""

    if _trading_service:
        stats = dict(_trading_service.get_stats(mode_filter=mode))
        if stats.get("market_loop_interval_seconds") is not None:
            return stats
        runtime_stats = await _split_process_trading_stats(mode)
        for key in (
            "decision_interval",
            "market_loop_interval_seconds",
            "position_loop_interval_seconds",
            "market_round_time_budget_seconds",
            "market_current_stage",
            "market_round_active",
            "position_current_stage",
            "position_round_active",
            "last_market_round_started_at",
            "last_market_round_finished_at",
            "last_position_round_started_at",
            "last_position_round_finished_at",
            "okx_authoritative_sync",
        ):
            if stats.get(key) is None and runtime_stats.get(key) is not None:
                stats[key] = runtime_stats[key]
        stats.setdefault("runtime_status", runtime_stats.get("runtime_status", {}))
        return stats
    return await _split_process_trading_stats(mode)


def _okx_equity_pnl_from_snapshot(
    *,
    current_equity: float | None,
    pnl_summary: dict | None,
) -> dict[str, Any]:
    summary = pnl_summary or {}
    equity = _safe_float(current_equity, None)
    baseline = _safe_float(summary.get("today_equity_baseline"), None)
    if equity is None or baseline is None or baseline <= 0:
        return {
            "today_total_pnl": None,
            "today_equity_pnl": None,
            "cumulative_total_pnl": None,
            "total_pnl": None,
            "total_pnl_pct": None,
        }
    today_pnl = equity - baseline
    return {
        "today_total_pnl": today_pnl,
        "today_equity_pnl": today_pnl,
        "cumulative_total_pnl": None,
        "total_pnl": None,
        "total_pnl_pct": None,
    }


async def _phase3_equity_pnl_for_mode(
    mode: str,
    *,
    current_equity: float | None,
) -> dict[str, Any]:
    try:
        from db.session import get_read_session_ctx
        from services.equity_baseline import phase3_equity_change_from_snapshots

        async with get_read_session_ctx() as session:
            return await phase3_equity_change_from_snapshots(
                session,
                mode=mode,
                model_name=ENSEMBLE_TRADER_NAME,
                current_equity=current_equity,
            )
    except Exception as exc:
        _log_dashboard_fallback("phase3 equity pnl fallback", exc, mode=mode)
        return {
            "phase3_equity_pnl": None,
            "phase3_equity_pnl_pct": None,
            "phase3_equity_baseline": None,
            "phase3_equity_baseline_at": None,
            "phase3_equity_baseline_source": "okx_unavailable",
            "phase3_equity_start_date": PHASE3_FIRST_CLEAN_DAY,
        }


async def _execution_open_position_metrics(mode: str) -> tuple[list[Any], dict[str, Any]]:
    """Use the same OKX marks and temporary-outage fallback in both PnL views."""
    from sqlalchemy import select
    from sqlalchemy.orm import load_only

    from db.session import get_read_session_ctx
    from models.trade import Position

    selected_mode = "live" if mode == "live" else "paper"
    position_rows = []
    marks_result, symbols_result = await asyncio.gather(
        _get_exchange_position_mark_map(selected_mode),
        _get_exchange_open_position_symbols(selected_mode),
        return_exceptions=True,
    )
    if isinstance(marks_result, Exception):
        _log_dashboard_fallback(
            "exchange mark snapshot fallback",
            marks_result,
            mode=selected_mode,
        )
        exchange_marks = {}
    else:
        exchange_marks = marks_result
    if isinstance(symbols_result, Exception):
        _log_dashboard_fallback(
            "exchange open symbol fallback",
            symbols_result,
            mode=selected_mode,
        )
        exchange_symbols = None
    else:
        exchange_symbols = symbols_result
    # An explicit symbol snapshot of ``set()`` is a successful authoritative
    # answer: the account currently has no open positions.  Only a missing
    # snapshot (``None``) may activate the local-position fallback; otherwise
    # stale error-cache state could resurrect already-closed local rows.
    exchange_temporarily_unavailable = bool(
        exchange_symbols is None
        and not exchange_marks
        and _dashboard_okx_positions_temporarily_unavailable(selected_mode)
    )
    fallback_margin_by_key: dict[tuple[str, str], float] = {}
    fallback_unrealized_by_key: dict[tuple[str, str], float] = {}
    try:
        async with get_read_session_ctx() as session:
            filters = (
                Position.execution_mode == selected_mode,
                Position.model_name.in_(EXECUTION_LEDGER_MODEL_NAMES),
            )
            all_result = await session.execute(
                select(Position)
                .options(
                    load_only(
                        Position.id,
                        Position.symbol,
                        Position.side,
                        Position.quantity,
                        Position.entry_price,
                        Position.leverage,
                        Position.unrealized_pnl,
                        Position.is_open,
                    )
                )
                .where(*filters, Position.is_open.is_(True))
                .order_by(Position.created_at.asc(), Position.id.asc())
            )
            position_rows = list(all_result.scalars().all())
            for pos in position_rows:
                if not pos.is_open:
                    continue
                key = _dashboard_position_key(pos.symbol, pos.side)
                if not exchange_temporarily_unavailable and (
                    exchange_symbols is None or key[0] not in exchange_symbols
                ):
                    continue
                fallback_margin_by_key[key] = fallback_margin_by_key.get(
                    key, 0.0
                ) + _local_position_margin(pos)
                fallback_unrealized_by_key[key] = fallback_unrealized_by_key.get(key, 0.0) + (
                    _safe_float(pos.unrealized_pnl, 0.0) or 0.0
                )
    except Exception as exc:
        _log_dashboard_fallback(
            "execution pnl database summary fallback",
            exc,
            mode=selected_mode,
        )
    # Zero means an authoritative empty snapshot, not a failed exchange read.
    # Do not turn a stale local ledger or absent native marks into a current
    # zero-position/zero-PnL result.
    # A current exchange symbol snapshot is authoritative even when it is an
    # empty set.  A previous transient error must not turn a recovered flat
    # account back into an "unknown" position state.
    positions_snapshot_available = bool(
        exchange_symbols is not None and (exchange_marks or not exchange_symbols)
    )
    if exchange_marks:
        return position_rows, {
            **_exchange_position_totals(exchange_marks, fallback_margin_by_key),
            "positions_snapshot_available": positions_snapshot_available,
        }
    authoritative_empty = exchange_symbols is not None and not exchange_symbols
    if authoritative_empty:
        return position_rows, {
            "open_count": 0,
            "unrealized_pnl": 0.0,
            "used_margin": 0.0,
            "positions_snapshot_available": positions_snapshot_available,
        }
    if exchange_temporarily_unavailable:
        return position_rows, {
            "open_count": len(fallback_margin_by_key),
            "unrealized_pnl": float(sum(fallback_unrealized_by_key.values())),
            "used_margin": float(sum(fallback_margin_by_key.values())),
            "positions_snapshot_available": False,
        }
    return position_rows, {
        "open_count": None,
        "unrealized_pnl": None,
        "used_margin": None,
        "positions_snapshot_available": False,
    }


async def _get_execution_pnl_summary(
    mode: str,
    *,
    balance_snapshot: dict[str, Any] | None = None,
) -> dict:
    """Return official trading PnL and separate account-equity movement."""
    from db.repositories.trade_repo import TradeRepository
    from db.session import get_read_session_ctx, get_session_ctx

    selected_mode = "live" if mode == "live" else "paper"
    today_local = datetime.now(BEIJING_TZ).date()
    closed_ledger_rows = []
    trade_pnl_available = False
    if balance_snapshot is None:
        try:
            balance_snapshot = await _dashboard_okx_balance_snapshot_for_mode(selected_mode)
        except Exception as exc:
            _log_dashboard_fallback("dashboard balance snapshot fallback", exc, mode=selected_mode)
    snapshot = balance_snapshot or {}
    position_rows, position_metrics = await _execution_open_position_metrics(selected_mode)
    validation_snapshot = (
        {**snapshot, "stale": False, "error": None} if snapshot.get("stale") else snapshot
    )
    okx_current_equity = (
        finite_balance_value(snapshot.get("equity"))
        if balance_snapshot_verified(validation_snapshot)
        else None
    )
    allocated = (
        _safe_float(
            snapshot.get("allocatable")
            or snapshot.get("equity")
            or snapshot.get("total")
            or snapshot.get("free"),
            0.0,
        )
        or 0.0
    )
    positions_snapshot_available = position_metrics.get("positions_snapshot_available") is True
    # During a confirmed temporary OKX outage, local open rows are diagnostic
    # fallbacks only. Preserve them for internal reconciliation but do not mark
    # them as a current exchange snapshot; the dashboard renders them unknown.
    local_fallback_available = bool(
        not positions_snapshot_available
        and position_metrics.get("open_count") is not None
        and int(position_metrics.get("open_count") or 0) > 0
    )
    position_values_available = positions_snapshot_available or local_fallback_available
    unrealized_pnl = (
        _safe_float(position_metrics.get("unrealized_pnl"), None)
        if position_values_available
        else None
    )
    used_margin = (
        max(_safe_float(position_metrics.get("used_margin"), 0.0) or 0.0, 0.0)
        if position_values_available
        else None
    )
    open_count = (
        max(int(position_metrics.get("open_count") or 0), 0)
        if position_values_available and position_metrics.get("open_count") is not None
        else None
    )
    try:
        async with get_read_session_ctx() as session:
            closed_ledger_rows, *_ = await _dashboard_closed_position_ledger_rows(
                session,
                TradeRepository(session),
                mode=selected_mode,
                model_names=EXECUTION_LEDGER_MODEL_NAMES,
                paginate=False,
            )
        trade_pnl_available = True
    except Exception as exc:
        _log_dashboard_fallback("execution trade ledger unavailable", exc, mode=selected_mode)
    settled_by_day = _execution_settled_pnl_by_day(closed_ledger_rows, today=today_local)
    today_settled = settled_by_day.get(today_local.isoformat(), {})
    realized_profit = sum(row["realized_profit"] for row in settled_by_day.values())
    realized_loss = sum(row["realized_loss"] for row in settled_by_day.values())
    today_realized_profit = today_settled.get("realized_profit", 0.0)
    today_realized_loss = today_settled.get("realized_loss", 0.0)
    realized_pnl = realized_profit - realized_loss
    today_realized_pnl = today_realized_profit - today_realized_loss
    total_pnl = (
        realized_pnl + unrealized_pnl
        if positions_snapshot_available and unrealized_pnl is not None
        else None
    )
    today_total_pnl = None
    today_risk_pnl = None
    equity_baseline = {}
    phase3_equity = {}
    try:
        from services.equity_baseline import apply_daily_equity_baseline

        async with get_session_ctx() as session:
            equity_baseline = await apply_daily_equity_baseline(
                session,
                mode=selected_mode,
                model_name=ENSEMBLE_TRADER_NAME,
                allocated=allocated,
                positions=position_rows,
                realized_pnl=realized_pnl,
                unrealized_pnl=unrealized_pnl,
                total_pnl=total_pnl,
                current_equity=okx_current_equity,
            )
        today_total_pnl = _safe_float(equity_baseline.get("today_equity_pnl"), None)
        today_risk_pnl = today_total_pnl
    except Exception as exc:
        _log_dashboard_fallback(
            "daily equity baseline fallback",
            exc,
            mode=selected_mode,
        )
        equity_baseline = {}
    phase3_equity = await _phase3_equity_pnl_for_mode(
        selected_mode,
        current_equity=okx_current_equity,
    )
    return {
        "allocated_balance": allocated,
        "realized_profit": realized_profit,
        "realized_loss": realized_loss,
        "realized_pnl": realized_pnl,
        "today_realized_profit": today_realized_profit,
        "today_realized_loss": today_realized_loss,
        "today_realized_pnl": today_realized_pnl,
        "today_closed_realized_profit": today_realized_profit,
        "today_closed_realized_loss": today_realized_loss,
        "today_closed_realized_pnl": today_realized_pnl,
        "today_equity_pnl": today_total_pnl,
        "today_equity_baseline": _safe_float(equity_baseline.get("today_equity_baseline"), None),
        "today_equity_baseline_total_pnl": _safe_float(
            equity_baseline.get("today_equity_baseline_total_pnl"),
            None,
        ),
        "today_equity_baseline_at": equity_baseline.get("today_equity_baseline_at"),
        "today_equity_baseline_source": equity_baseline.get("today_equity_baseline_source"),
        "today_snapshot_date": equity_baseline.get("today_snapshot_date"),
        "phase3_equity_pnl": phase3_equity.get("phase3_equity_pnl"),
        "phase3_equity_pnl_pct": phase3_equity.get("phase3_equity_pnl_pct"),
        "phase3_equity_baseline": phase3_equity.get("phase3_equity_baseline"),
        "phase3_equity_baseline_at": phase3_equity.get("phase3_equity_baseline_at"),
        "phase3_equity_baseline_source": phase3_equity.get("phase3_equity_baseline_source"),
        "phase3_equity_start_date": phase3_equity.get("phase3_equity_start_date"),
        "phase3_equity_observed_start_date": phase3_equity.get("phase3_equity_observed_start_date"),
        "phase3_equity_series_complete": bool(phase3_equity.get("phase3_equity_series_complete")),
        "phase3_equity_scope": phase3_equity.get("phase3_equity_scope"),
        "today_total_pnl": today_total_pnl,
        **_execution_trade_pnl_fields(
            settled_by_day,
            today=today_local,
            unrealized_pnl=unrealized_pnl,
            available=trade_pnl_available and positions_snapshot_available,
        ),
        "today_risk_pnl": today_risk_pnl,
        "unrealized_pnl": unrealized_pnl,
        "total_pnl": total_pnl,
        "cumulative_realized_pnl": realized_pnl,
        "cumulative_unrealized_pnl": unrealized_pnl,
        "cumulative_total_pnl": total_pnl,
        "used_margin": used_margin,
        "remaining_allocation": None,
        "open_positions": open_count,
        "positions_snapshot_available": positions_snapshot_available,
    }


def _clamp_confidence(value: float | None) -> float:
    if value is None:
        return 0.0
    return max(min(float(value), 1.0), 0.0)


def _analysis_display_confidence(
    action: str, trade_confidence: float, experts: list[dict], raw: dict
) -> float:
    """Confidence shown on collaboration records.

    Trade confidence intentionally stays 0 for hold decisions so the executor
    cannot mistake an observation for an order. Analysis records need a
    separate confidence that reflects how strongly the experts supported the
    final collaboration outcome.
    """
    trade_confidence = _clamp_confidence(trade_confidence)
    if action != "hold" or trade_confidence > 0:
        return trade_confidence

    weighted_total = 0.0
    weight_sum = 0.0
    plain_confidences: list[float] = []
    for expert in experts:
        confidence = _safe_float(expert.get("confidence"), None)
        if confidence is None:
            continue
        confidence = _clamp_confidence(confidence)
        plain_confidences.append(confidence)
        weight = _safe_float(expert.get("weight"), 0.0) or 0.0
        if weight > 0:
            weighted_total += confidence * weight
            weight_sum += weight

    if weight_sum > 0:
        return _clamp_confidence(weighted_total / weight_sum)
    if plain_confidences:
        return _clamp_confidence(sum(plain_confidences) / len(plain_confidences))

    weighted_score = abs(_safe_float(raw.get("weighted_score"), 0.0) or 0.0)
    return _clamp_confidence(weighted_score)


def _analysis_display_action(
    decision: Any,
    analysis_type: str,
    execution_reason: str | None,
) -> tuple[str, str | None, str | None]:
    """Separate an observed direction from a final executable market decision."""

    action = str(getattr(decision, "action", "") or "hold").lower()
    if analysis_type != "market" or action not in {"long", "short"}:
        return action, None, None
    if bool(getattr(decision, "was_executed", False)):
        return action, None, None

    position_size = _safe_float(getattr(decision, "position_size_pct", None), 0.0) or 0.0
    if position_size > 0.0 and not execution_reason:
        return action, None, None

    observed_label = "看多" if action == "long" else "看空"
    return (
        "hold",
        action,
        f"方向模型仅给出{observed_label}观察，但本轮未获得新开仓许可；最终裁决为观望。",
    )


def _build_execution_account_status(
    mode: str,
    paper_summary: dict | None = None,
    okx_account: dict | None = None,
    pnl_summary: dict | None = None,
) -> dict:
    """Build the single execution-account payload shown on the dashboard."""
    mode = "live" if mode == "live" else "paper"
    cfg = settings.get_execution_account_config(mode)
    pnl_summary = pnl_summary or {}
    raw_open_positions = pnl_summary.get("open_positions")
    if raw_open_positions is None and "positions_snapshot_available" not in pnl_summary:
        # Preserve the lightweight legacy constructor contract when no PnL
        # summary was supplied at all.  A real summary with an unavailable
        # snapshot must remain unknown rather than infer from local rows.
        paper_positions = (
            paper_summary.get("positions") if isinstance(paper_summary, dict) else None
        )
        raw_open_positions = len(paper_positions) if isinstance(paper_positions, list) else None
    open_positions = max(int(raw_open_positions), 0) if raw_open_positions is not None else None
    # OKX account `used` is an account-level balance field, not position margin.
    # An unavailable position snapshot is not evidence of zero open exposure.
    position_margin_used = (
        max(_safe_float(pnl_summary.get("used_margin"), 0.0) or 0.0, 0.0)
        if open_positions is not None and open_positions > 0
        else 0.0
        if open_positions == 0
        else None
    )
    okx_error_value = (
        (
            okx_account.get("error")
            or okx_account.get("balance_error")
            or okx_account.get("balance_warning")
        )
        if okx_account
        else None
    )
    okx_error = str(okx_error_value) if okx_error_value else None
    if okx_error and is_okx_temporary_service_error(okx_error):
        okx_error = _dashboard_okx_error_text(RuntimeError(okx_error), resource="余额")
    snapshot = dict(okx_account or {})
    stale = snapshot.get("stale") is True
    # Errors attached to a last-good snapshot describe the refresh, not the snapshot.
    validation_snapshot = {**snapshot, "stale": False, "error": None} if stale else snapshot
    okx_balance_available = balance_snapshot_verified(validation_snapshot) and (
        stale or not okx_error
    )
    if not okx_balance_available:
        snapshot = {}
    okx_available = finite_balance_value(snapshot.get("free"))
    okx_used = finite_balance_value(snapshot.get("used"))
    okx_total = finite_balance_value(snapshot.get("total"))
    okx_cash = finite_balance_value(snapshot.get("cash"))
    account_equity = finite_balance_value(snapshot.get("equity"))
    parsed_allocatable = (
        allocatable_balance_from_snapshot(snapshot) if okx_balance_available else None
    )
    available = tradeable_balance_from_snapshot(snapshot) if okx_balance_available else None
    stale_age = finite_balance_value(snapshot.get("stale_age_seconds"))
    balance_as_of = snapshot.get("balance_as_of")
    if stale and stale_age is not None and not balance_as_of:
        balance_as_of = (datetime.now(UTC) - timedelta(seconds=stale_age)).isoformat()
    okx_pnl = _okx_equity_pnl_from_snapshot(
        current_equity=account_equity,
        pnl_summary=pnl_summary,
    )
    pause_reason = None
    entry_pause_reason = None
    market_analysis_pause_reason = None
    if _trading_service:
        entry_pause_reason = getattr(_trading_service, "_entry_pause_reasons", {}).get(
            ENSEMBLE_TRADER_NAME
        )
        market_analysis_pause_reason = getattr(_trading_service, "_new_pair_pause_reasons", {}).get(
            ENSEMBLE_TRADER_NAME
        )
        pause_reason = entry_pause_reason or market_analysis_pause_reason
    if mode_manager.is_paused and not entry_pause_reason:
        entry_pause_reason = (
            "当前执行账户已暂停投资：停止新开仓和新订单提交，已有仓位继续复盘直到触发正常平仓。"
        )
        pause_reason = pause_reason or entry_pause_reason
    pause_reason = _translate_pause_reason(pause_reason)
    entry_pause_reason = _translate_pause_reason(entry_pause_reason)
    market_analysis_pause_reason = _translate_pause_reason(market_analysis_pause_reason)
    if not okx_balance_available and not okx_error:
        okx_error = (
            "OKX 余额同步中"
            if (okx_account or {}).get("refresh_in_progress")
            else "OKX 余额暂无可用快照"
        )
    blocking_balance_error = okx_error if not okx_balance_available else None
    balance_warning = okx_error if okx_balance_available else None
    position_cache = _dashboard_okx_position_cache.get(mode)
    position_as_of = position_cache[0] if position_cache else None
    positions_stale = bool(
        position_as_of
        and (datetime.now(UTC) - position_as_of).total_seconds()
        > _DASHBOARD_OKX_POSITION_CACHE_TTL_SECONDS
    )
    payload = {
        **cfg,
        "model_name": ENSEMBLE_TRADER_NAME,
        "allocated_balance": None,
        "account_balance_source_value": account_equity,
        "account_equity": account_equity,
        "risk_paused": bool(pause_reason),
        "risk_pause_reason": pause_reason,
        "entry_paused": bool(entry_pause_reason),
        "entry_pause_reason": entry_pause_reason,
        "market_analysis_paused": bool(market_analysis_pause_reason),
        "market_analysis_pause_reason": market_analysis_pause_reason,
        "balance_error": blocking_balance_error,
        "balance_warning": balance_warning,
        "okx_available_balance": okx_available,
        "okx_used_balance": okx_used,
        "okx_total_balance": okx_total,
        "okx_cash_balance": okx_cash,
        "okx_equity_balance": account_equity,
        "balance_snapshot_stale": bool(okx_balance_available and stale),
        "balance_snapshot_age_seconds": stale_age if stale else None,
        "balance_as_of": balance_as_of,
        "balance_source": _dashboard_okx_account_label(mode),
        "positions_as_of": position_as_of.isoformat() if position_as_of else None,
        "positions_snapshot_stale": positions_stale,
        "positions_snapshot_available": pnl_summary.get("positions_snapshot_available"),
        "positions_read_unavailable": (
            pnl_summary.get("positions_snapshot_available") is False
            or _dashboard_okx_positions_temporarily_unavailable(mode)
        ),
        "max_allocatable_balance": parsed_allocatable,
        "allocation_exceeds_balance": False,
        "account_pnl_source": "okx_authoritative" if okx_balance_available else "okx_unavailable",
        "local_trade_total_pnl": _safe_float(
            pnl_summary.get("cumulative_total_pnl"),
            _safe_float(pnl_summary.get("total_pnl"), None),
        ),
        "local_trade_today_pnl": _safe_float(pnl_summary.get("today_closed_realized_pnl"), None),
        **_execution_trade_pnl_account_fields(pnl_summary),
        "positions": [],
        "open_positions": open_positions,
        "realized_profit": _safe_float(pnl_summary.get("realized_profit"), 0.0),
        "realized_loss": _safe_float(pnl_summary.get("realized_loss"), 0.0),
        "realized_pnl": _safe_float(pnl_summary.get("realized_pnl"), 0.0),
        "today_realized_profit": _safe_float(pnl_summary.get("today_realized_profit"), 0.0),
        "today_realized_loss": _safe_float(pnl_summary.get("today_realized_loss"), 0.0),
        "today_realized_pnl": _safe_float(pnl_summary.get("today_realized_pnl"), 0.0),
        "today_closed_realized_profit": _safe_float(
            pnl_summary.get("today_closed_realized_profit"), 0.0
        ),
        "today_closed_realized_loss": _safe_float(
            pnl_summary.get("today_closed_realized_loss"), 0.0
        ),
        "today_closed_realized_pnl": _safe_float(pnl_summary.get("today_closed_realized_pnl"), 0.0),
        "today_equity_pnl": okx_pnl["today_equity_pnl"],
        "today_equity_baseline": _safe_float(pnl_summary.get("today_equity_baseline"), None),
        "today_equity_baseline_total_pnl": _safe_float(
            pnl_summary.get("today_equity_baseline_total_pnl"),
            None,
        ),
        "today_equity_baseline_at": pnl_summary.get("today_equity_baseline_at"),
        "today_equity_baseline_source": pnl_summary.get("today_equity_baseline_source"),
        "today_snapshot_date": pnl_summary.get("today_snapshot_date"),
        "phase3_equity_pnl": (
            _safe_float(pnl_summary.get("phase3_equity_pnl"), None)
            if okx_balance_available
            else None
        ),
        "phase3_equity_pnl_pct": (
            _safe_float(pnl_summary.get("phase3_equity_pnl_pct"), None)
            if okx_balance_available
            else None
        ),
        "phase3_equity_baseline": _safe_float(pnl_summary.get("phase3_equity_baseline"), None),
        "phase3_equity_baseline_at": pnl_summary.get("phase3_equity_baseline_at"),
        "phase3_equity_baseline_source": pnl_summary.get("phase3_equity_baseline_source"),
        "phase3_equity_start_date": pnl_summary.get("phase3_equity_start_date")
        or PHASE3_FIRST_CLEAN_DAY,
        "phase3_equity_observed_start_date": pnl_summary.get("phase3_equity_observed_start_date"),
        "phase3_equity_series_complete": bool(pnl_summary.get("phase3_equity_series_complete")),
        "phase3_equity_scope": pnl_summary.get("phase3_equity_scope"),
        "today_total_pnl": okx_pnl["today_total_pnl"],
        "today_risk_pnl": _safe_float(pnl_summary.get("today_risk_pnl"), None),
        "cumulative_profit": _safe_float(pnl_summary.get("realized_profit"), 0.0),
        "cumulative_loss": _safe_float(pnl_summary.get("realized_loss"), 0.0),
        "cumulative_realized_pnl": _safe_float(pnl_summary.get("cumulative_realized_pnl"), 0.0),
        "cumulative_unrealized_pnl": _safe_float(pnl_summary.get("cumulative_unrealized_pnl"), 0.0),
        "cumulative_total_pnl": okx_pnl["cumulative_total_pnl"],
        "total_pnl": okx_pnl["total_pnl"],
        "total_pnl_pct": okx_pnl["total_pnl_pct"],
        "remaining_allocation": available,
    }

    if mode == "paper":
        summary = paper_summary or {}
        unrealized = _safe_float(pnl_summary.get("unrealized_pnl"), None)
        used_margin = position_margin_used
        wallet = (
            okx_cash if okx_cash is not None else (okx_total if okx_total is not None else None)
        )
        payload.update(
            {
                "available_balance": available,
                "current_balance": available,
                "tradeable_balance": available,
                "remaining_allocation": available,
                "wallet_balance": wallet,
                "equity": account_equity,
                "used_margin": used_margin,
                "position_margin_used": used_margin,
                "unrealized_pnl": unrealized,
                "total_pnl": okx_pnl["total_pnl"],
                "cumulative_total_pnl": okx_pnl["cumulative_total_pnl"],
                "total_pnl_pct": okx_pnl["total_pnl_pct"],
                "initial_balance": None,
                "paper_execution_available_balance": _safe_float(
                    available,
                    None,
                ),
                "paper_execution_used_margin": used_margin,
                "positions": summary.get("positions", []),
                "open_positions": open_positions,
            }
        )
        return payload

    if okx_balance_available:
        used_margin = position_margin_used
        total = okx_total
        unrealized = _safe_float(pnl_summary.get("unrealized_pnl"), None)
        payload.update(
            {
                "available_balance": available,
                "current_balance": available,
                "tradeable_balance": available,
                "remaining_allocation": available,
                "wallet_balance": okx_cash if okx_cash is not None else total,
                "equity": account_equity,
                "used_margin": used_margin,
                "position_margin_used": used_margin,
                "unrealized_pnl": unrealized,
                "total_pnl": okx_pnl["total_pnl"],
                "cumulative_total_pnl": okx_pnl["cumulative_total_pnl"],
                "total_pnl_pct": okx_pnl["total_pnl_pct"],
                "initial_balance": None,
            }
        )
    else:
        payload.update(
            {
                "allocated_balance": None,
                "account_equity": None,
                "available_balance": None,
                "current_balance": None,
                "tradeable_balance": None,
                "remaining_allocation": None,
                "wallet_balance": None,
                "equity": None,
                "used_margin": None,
                "position_margin_used": None,
                "unrealized_pnl": None,
                "total_pnl": None,
                "total_pnl_pct": None,
                "initial_balance": None,
            }
        )
    return payload


def _order_status_label(status: str | None) -> str:
    status_map = {
        "filled": "执行成功",
        "partial": "部分成交",
        "open": "等待成交",
        "pending": "等待提交",
        "cancelled": "已取消",
        "canceled": "已取消",
        "rejected": "执行失败",
    }
    return status_map.get(str(status or "").lower(), str(status or "未知"))


def _translate_pause_reason(reason: str | None) -> str | None:
    text = str(reason or "").strip()
    if not text:
        return None
    if "Execution account reached max loss limit" in text:
        total_match = re.search(r"total_pnl=([-0-9.]+)\s*USDT", text)
        max_match = re.search(r"max_loss=([-0-9.]+)\s*USDT", text)
        pct_match = re.search(r"\(([-0-9.]+)%\)", text)
        total = total_match.group(1) if total_match else "-"
        max_loss = max_match.group(1) if max_match else "-"
        pct = pct_match.group(1) if pct_match else "-"
        return (
            f"执行账户已达到最高亏损限制：当前累计盈亏 {total} USDT，"
            f"最高允许亏损 {max_loss} USDT（{pct}%）。暂停分析新的交易对。"
        )
    if "Risk circuit breaker is open" in text:
        detail = text.split("reason=", 1)[1] if "reason=" in text else "触发风险阈值"
        return f"风险熔断已开启，暂停分析新的交易对。原因：{detail}"
    if "OKX usable balance snapshot is unavailable" in text:
        return "未获取到 OKX 可用余额快照，暂停分析新的交易对。"
    if "OKX equity/balance is unavailable" in text:
        return "未获取到 OKX 账户权益或余额，暂停分析新的交易对。"
    if "OKX tradable balance is too low" in text:
        available = re.search(r"available=([-0-9.]+)\s*USDT", text)
        required = re.search(r"minimum_required=([-0-9.]+)\s*USDT", text)
        return (
            f"OKX 可交易余额过低：当前可用 {available.group(1) if available else '-'} USDT，"
            f"最低需要 {required.group(1) if required else '-'} USDT，暂停分析新的交易对。"
        )
    return text


def _fallback_execution_reason(decision, order=None) -> str | None:
    return _fallback_execution_reason_clean(decision, order)


def _decision_raw_payload(decision) -> dict[str, Any]:
    raw = getattr(decision, "raw_llm_response", None)
    if not isinstance(raw, dict):
        raw = getattr(decision, "raw_response", None)
    return raw if isinstance(raw, dict) else {}


def _fallback_execution_reason_clean(decision, order=None) -> str | None:
    """Build a clean, non-mojibake execution reason for dashboard details."""

    if decision.was_executed:
        return None

    action = decision.action
    if action == "hold":
        return "AI 选择观望，未提交订单。"

    if action not in ("long", "short", "close_long", "close_short"):
        return "未保存具体未执行原因。"

    raw = _decision_raw_payload(decision)

    if action in ("long", "short"):
        opportunity = raw.get("opportunity_score") if isinstance(raw, dict) else None
        provenance = (
            opportunity.get("policy_provenance")
            if isinstance(opportunity, dict)
            and isinstance(opportunity.get("policy_provenance"), dict)
            else {}
        )
        if provenance.get("fallback_reason"):
            return "费后收益、实时成本、有效期或来源契约不完整，本轮未提交新开仓订单。"
        return (
            "未找到关联订单记录：这通常表示信号仍在候选排序、下单前检查、"
            "OKX规则校验或订单回写阶段被跳过；请查看本条执行步骤时间线定位具体节点。"
        )

    if action in ("close_long", "close_short"):
        if order is not None:
            status_label = _order_status_label(getattr(order, "status", None))
            exchange_order_id = str(getattr(order, "exchange_order_id", "") or "").strip()
            if exchange_order_id:
                return (
                    f"系统已向 OKX 提交平仓单，OKX 订单号 {exchange_order_id}，"
                    f"最终状态为 {status_label}。如果数量为 0，说明 OKX 未确认成交或仓位未减少。"
                )
            return (
                f"本地已生成平仓单，但未拿到 OKX 订单号，当前本地订单状态为 {status_label}。"
                "请以同时间附近的执行记录和 OKX 订单状态为准。"
            )
        recovered = _recover_execution_reason_from_raw_decision(decision)
        if recovered:
            return recovered
        return (
            "这条平仓决策没有找到对应的本地平仓委托记录，因此系统未把它视为已执行。"
            "请以 OKX 订单状态和执行记录为准。"
        )

    return "未保存具体未执行原因。"


def _humanize_expert_failure(reason: str | None) -> str:
    """Convert provider/runtime errors into short UI-friendly Chinese text."""
    text = str(reason or "").strip()
    lower = text.lower()
    if not text:
        return "本轮没有返回结果。"
    if "timeout" in lower or "timed out" in lower or "readtimeout" in lower:
        return "模型调用超时，本轮没有返回结果。"
    if "json" in lower or "decode" in lower or "parse" in lower:
        return "模型返回格式不符合 JSON 要求，本轮结果被丢弃。"
    if (
        "invalid response" in lower
        or "empty" in lower
        or "not supported" in lower
        or "不被该代理支持" in text
    ):
        return "模型接口返回空结果，可能是当前代理不支持这个模型名。"
    if "401" in lower or "unauthorized" in lower or "invalid api key" in lower:
        return "API Key 无效或没有权限，本轮没有返回结果。"
    if "403" in lower or "forbidden" in lower or "permission" in lower:
        return "模型或接口权限不足，本轮没有返回结果。"
    if "429" in lower or "rate limit" in lower or "too many requests" in lower:
        return "接口限流，本轮没有返回结果。"
    if "shared batch" in lower or "batch connection retry" in lower:
        return (
            "共享模型批量请求传输失败；这是本轮一次共享请求的故障，不代表各个专家模型分别不可用。"
        )
    if "connect" in lower or "connection" in lower or "network" in lower:
        return "模型接口连接失败，本轮没有返回结果。"
    return "模型调用失败，本轮没有返回结果。"


def _decision_type(action: str | None) -> tuple[str, str]:
    if action in ("long", "short"):
        return "entry", "开仓决策"
    if action in ("close_long", "close_short"):
        return "exit", "平仓决策"
    if action == "hold":
        return "hold", "观望决策"
    return "other", "其他决策"


def set_services(trading_svc, data_svc):
    """Called by main loop to inject service references for API access."""
    global _trading_service, _data_service
    _trading_service = trading_svc
    _data_service = data_svc


def _dashboard_okx_executor_for_mode(mode: str) -> Any | None:
    if not _trading_service:
        return None
    getter = getattr(_trading_service, "okx_executor_for_dashboard", None)
    if not callable(getter):
        return None
    return getter("live" if mode == "live" else "paper")


def _trading_service_cached_okx_balance_snapshot(mode: str) -> dict[str, Any] | None:
    if not _trading_service:
        return None
    peeker = getattr(_trading_service, "peek_okx_balance_snapshot_for_mode", None)
    if not callable(peeker):
        return None
    selected_mode = "live" if mode == "live" else "paper"
    try:
        snapshot = peeker(selected_mode, allow_stale=True)
    except TypeError:
        snapshot = peeker(selected_mode)
    if not isinstance(snapshot, dict) or not snapshot:
        return None
    result = dict(snapshot)
    result.pop("error", None)
    result.pop("balance_error", None)
    result.pop("error_cached", None)
    return result


def _dashboard_reason_codes(*values: Any) -> list[str]:
    """Normalize legacy comma-delimited blocker strings into diagnostic codes."""

    normalized: list[str] = []
    for value in values:
        if isinstance(value, (list, tuple, set)):
            for code in _dashboard_reason_codes(*value):
                if code not in normalized:
                    normalized.append(code)
            continue
        text = str(value or "").strip()
        if not text:
            continue
        for item in text.split(","):
            code = item.strip()
            if code and code not in normalized:
                normalized.append(code)
    return normalized


def _dashboard_position_risk_contract(decision: Any) -> dict[str, Any]:
    raw = _safe_dict(getattr(decision, "raw_llm_response", None))
    sizing = _safe_dict(raw.get("profit_risk_sizing"))
    decision_id = getattr(decision, "id", None)
    if not sizing:
        return {
            "available": False,
            "decision_id": decision_id,
            "blockers": ["profit_risk_sizing_missing"],
        }

    reconciliations = [
        {
            "source": item.get("source"),
            "generated_at": item.get("generated_at"),
            "final_notional_usdt": item.get("final_notional_usdt"),
            "final_leverage": item.get("final_leverage"),
            "eligible": item.get("eligible"),
            "reasons": _safe_list(item.get("reasons")),
        }
        for item in _safe_list(sizing.get("execution_reconciliations"))
        if isinstance(item, dict)
    ]
    provenance = _safe_dict(sizing.get("policy_provenance"))
    portfolio = _safe_dict(sizing.get("portfolio_risk_snapshot"))
    paper_canary = _safe_dict(raw.get("paper_bootstrap_canary"))
    runtime_guard = _safe_dict(sizing.get("runtime_guard") or paper_canary.get("runtime_guard"))
    legacy_paper_canary = bool(
        sizing.get("contract_lifecycle") == "paper_bootstrap_canary"
        and sizing.get("execution_scope") == "paper_only"
        and sizing.get("production_permission") is False
        and paper_canary.get("authorized") is True
        and runtime_guard.get("open_position_count") == 0
    )
    contract_version = sizing.get("contract_version")
    if legacy_paper_canary and not contract_version:
        contract_version = provenance.get("strategy_version")
        if not contract_version:
            from services.paper_bootstrap_canary import PAPER_BOOTSTRAP_SIZING_VERSION

            contract_version = PAPER_BOOTSTRAP_SIZING_VERSION
    if legacy_paper_canary and portfolio.get("gross_notional_usdt") is None:
        portfolio = {
            "scope": "paper_bootstrap_canary_positions_only",
            "current_stressed_loss_usdt": 0.0,
            "current_margin_usdt": 0.0,
            "gross_notional_usdt": 0.0,
            "same_side_notional_usdt": 0.0,
            "direction_concentration": 0.0,
            "positions": [],
            "legacy_contract_reconstructed_from_runtime_guard": True,
        }
    risk_budget = sizing.get("risk_budget_usdt")
    if risk_budget is None:
        risk_budget = sizing.get("single_trade_risk_budget_usdt")
    evidence_gaps = [
        name
        for name, value in (
            ("risk_contract_version_missing", contract_version),
            ("independent_risk_budget_missing", risk_budget),
            ("planned_stressed_loss_missing", sizing.get("planned_stressed_loss_usdt")),
            ("target_notional_missing", sizing.get("target_notional_usdt")),
            ("final_notional_missing", sizing.get("final_notional_usdt")),
            (
                "portfolio_stressed_loss_missing",
                sizing.get("current_portfolio_stressed_loss_usdt")
                if sizing.get("current_portfolio_stressed_loss_usdt") is not None
                else portfolio.get("current_stressed_loss_usdt"),
            ),
            ("portfolio_gross_notional_missing", portfolio.get("gross_notional_usdt")),
            ("risk_contract_fingerprint_missing", provenance.get("contract_fingerprint")),
        )
        if value is None or value == ""
    ]
    # Older execution contracts stored multiple machine-readable violations in
    # one comma-delimited ``reason`` string. Keep that raw field for evidence,
    # but expose each code separately so the API and UI can localize it.
    eligibility_blockers = (
        _dashboard_reason_codes(
            sizing.get("reason") or "profit_risk_sizing_not_production_eligible"
        )
        if sizing.get("production_eligible") is not True
        else []
    )
    blockers = _dashboard_reason_codes(
        _safe_list(sizing.get("blockers")),
        eligibility_blockers,
        evidence_gaps,
    )
    target_notional = _safe_float(sizing.get("target_notional_usdt"), None)
    final_notional = _safe_float(sizing.get("final_notional_usdt"), None)
    adjustment_reasons: list[str] = []
    if (
        target_notional is not None
        and final_notional is not None
        and final_notional < target_notional
    ):
        adjustment_reasons.append("final_notional_reduced_from_dynamic_target")
    for item in reconciliations:
        adjustment_reasons.extend(str(value) for value in item.get("reasons") or [] if value)

    return {
        "available": not evidence_gaps,
        "evidence_complete": not evidence_gaps,
        "evidence_gaps": evidence_gaps,
        "decision_id": decision_id,
        "contract_version": contract_version,
        "production_eligible": sizing.get("production_eligible") is True,
        "reason": sizing.get("reason"),
        "blockers": blockers,
        "risk_budget_usdt": sizing.get("risk_budget_usdt"),
        "single_trade_risk_budget_usdt": sizing.get("single_trade_risk_budget_usdt"),
        "portfolio_risk_budget_usdt": sizing.get("portfolio_risk_budget_usdt"),
        "remaining_portfolio_risk_budget_usdt": sizing.get("remaining_portfolio_risk_budget_usdt"),
        "current_portfolio_stressed_loss_usdt": sizing.get("current_portfolio_stressed_loss_usdt"),
        "planned_stressed_loss_usdt": sizing.get("planned_stressed_loss_usdt"),
        "stressed_loss_fraction": sizing.get("stressed_loss_fraction"),
        "target_notional_usdt": sizing.get("target_notional_usdt"),
        "final_notional_usdt": sizing.get("final_notional_usdt"),
        "final_margin_usdt": sizing.get("final_margin_usdt"),
        "expected_net_return_pct": sizing.get("expected_net_return_pct"),
        "expected_profit_usdt": sizing.get("expected_profit_usdt"),
        "portfolio_risk_snapshot": {
            "current_stressed_loss_usdt": portfolio.get("current_stressed_loss_usdt"),
            "current_margin_usdt": portfolio.get("current_margin_usdt"),
            "gross_notional_usdt": portfolio.get("gross_notional_usdt"),
            "same_side_notional_usdt": portfolio.get("same_side_notional_usdt"),
            "direction_concentration": portfolio.get("direction_concentration"),
        },
        "adjustment_reasons": list(dict.fromkeys(adjustment_reasons)),
        "execution_reconciliations": reconciliations,
        "policy_provenance": {
            "source": provenance.get("source"),
            "observation_window": provenance.get("observation_window"),
            "sample_count": provenance.get("sample_count"),
            "generated_at": provenance.get("generated_at"),
            "strategy_version": provenance.get("strategy_version"),
            "fallback_reason": provenance.get("fallback_reason"),
            "input_fingerprint": provenance.get("input_fingerprint"),
            "contract_fingerprint": provenance.get("contract_fingerprint"),
        },
    }


async def _dashboard_open_position_risk_evidence(
    positions: list[dict[str, Any]],
    *,
    mode: str | None,
) -> None:
    from sqlalchemy import select

    from db.session import get_read_session_ctx
    from models.decision import AIDecision
    from models.trade import Order, Position

    position_ids = {
        int(position_id)
        for item in positions
        for position_id in (
            _safe_list(item.get("local_position_ids"))
            or _safe_list(item.get("position_ids"))
            or [item.get("id")]
        )
        if str(position_id or "").isdigit() and int(position_id) > 0
    }
    if not position_ids:
        for item in positions:
            item["risk_contract"] = _dashboard_position_risk_envelope(
                item,
                contracts=[],
                blockers=["local_position_lineage_missing"],
            )
        return

    async with get_read_session_ctx() as session:
        local_rows = list(
            (await session.execute(select(Position).where(Position.id.in_(position_ids))))
            .scalars()
            .all()
        )
        entry_ids_by_position_id = {
            int(row.id): _dashboard_split_exchange_order_ids(row.entry_exchange_order_id)
            for row in local_rows
        }
        entry_ids = {
            exchange_id for values in entry_ids_by_position_id.values() for exchange_id in values
        }
        order_rows: list[Any] = []
        if entry_ids:
            order_stmt = select(Order).where(Order.exchange_order_id.in_(entry_ids))
            if mode:
                order_stmt = order_stmt.where(Order.execution_mode == mode)
            order_rows = list((await session.execute(order_stmt)).scalars().all())
        orders_by_exchange_id = {
            exchange_id: order
            for order in order_rows
            for exchange_id in _dashboard_split_exchange_order_ids(order.exchange_order_id)
        }
        decision_ids = {
            int(order.decision_id) for order in order_rows if getattr(order, "decision_id", None)
        }
        decisions_by_id: dict[int, Any] = {}
        if decision_ids:
            decision_result = await session.execute(
                select(
                    AIDecision.id,
                    AIDecision.decision_learning_snapshot,
                ).where(AIDecision.id.in_(decision_ids))
            )
            decisions_by_id = {
                int(row.id): SimpleNamespace(
                    id=row.id,
                    raw_llm_response=dict(row.decision_learning_snapshot or {}),
                )
                for row in decision_result.all()
                if row.id is not None
            }
            missing_snapshot_ids = {
                decision_id
                for decision_id, decision in decisions_by_id.items()
                if not _safe_dict(decision.raw_llm_response).get("profit_risk_sizing")
            }
            if missing_snapshot_ids:
                legacy_result = await session.execute(
                    select(
                        AIDecision.id,
                        AIDecision.raw_llm_response,
                    ).where(AIDecision.id.in_(missing_snapshot_ids))
                )
                for row in legacy_result.all():
                    if row.id is None:
                        continue
                    decisions_by_id[int(row.id)] = SimpleNamespace(
                        id=row.id,
                        raw_llm_response=dict(row.raw_llm_response or {}),
                    )

    for item in positions:
        item_position_ids = [
            int(value)
            for value in (
                _safe_list(item.get("local_position_ids"))
                or _safe_list(item.get("position_ids"))
                or [item.get("id")]
            )
            if str(value or "").isdigit() and int(value) > 0
        ]
        matched_decisions: dict[int, Any] = {}
        blockers: list[str] = []
        for position_id in item_position_ids:
            entry_ids_for_position = entry_ids_by_position_id.get(position_id, set())
            if not entry_ids_for_position:
                blockers.append(f"position_{position_id}_entry_order_lineage_missing")
                continue
            for entry_id in entry_ids_for_position:
                order = orders_by_exchange_id.get(entry_id)
                if order is None:
                    blockers.append(f"position_{position_id}_entry_order_not_loaded")
                    continue
                decision = decisions_by_id.get(int(order.decision_id or 0))
                if decision is None:
                    blockers.append(f"entry_order_{entry_id}_decision_not_loaded")
                    continue
                matched_decisions[int(decision.id)] = decision
        contracts = [
            _dashboard_position_risk_contract(decision)
            for decision in sorted(
                matched_decisions.values(),
                key=lambda value: int(getattr(value, "id", 0) or 0),
            )
        ]
        blockers.extend(
            blocker
            for contract in contracts
            for blocker in _safe_list(contract.get("blockers"))
            if blocker
        )
        if not contracts and not blockers:
            blockers.append("entry_decision_risk_contract_missing")
        item["risk_contract"] = _dashboard_position_risk_envelope(
            item,
            contracts=contracts,
            blockers=blockers,
        )


def _dashboard_position_risk_envelope(
    position: dict[str, Any],
    *,
    contracts: list[dict[str, Any]],
    blockers: list[str],
) -> dict[str, Any]:
    historical_blockers = list(dict.fromkeys(value for value in blockers if value))
    entry_available = bool(contracts) and all(
        contract.get("available") is True for contract in contracts
    )
    management = _safe_dict(position.get("current_management_contract"))
    management_blockers = [value for value in _safe_list(management.get("blockers")) if value]
    current_management_authoritative = bool(management.get("contract_version")) and (
        management.get("management_eligible") is True and not management_blockers
    )
    historical_entry_incomplete = not entry_available
    return {
        "available": entry_available,
        "effective_available": entry_available or current_management_authoritative,
        "current_management_authoritative": current_management_authoritative,
        "historical_entry_incomplete": historical_entry_incomplete,
        "contract_count": len(contracts),
        "contracts": contracts,
        "blockers": [] if current_management_authoritative else historical_blockers,
        "historical_blockers": historical_blockers if historical_entry_incomplete else [],
    }


def _dashboard_okx_protection_snapshot(
    selected_mode: str,
    *,
    allow_stale: bool,
    stale_reason: str = "refresh",
) -> dict[str, Any] | None:
    cached = _dashboard_okx_protection_cache.get(selected_mode)
    if cached is None:
        return None
    cached_at, audit = cached
    age_seconds = max(0.0, (datetime.now(UTC) - cached_at).total_seconds())
    if age_seconds <= _DASHBOARD_OKX_PROTECTION_CACHE_TTL_SECONDS:
        snapshot = copy.deepcopy(audit)
        snapshot.update(
            {
                "stale": False,
                "degraded": False,
                "checked_at": cached_at.isoformat(),
                "snapshot_age_seconds": round(age_seconds, 3),
            }
        )
        return snapshot
    if not allow_stale or age_seconds > _DASHBOARD_OKX_PROTECTION_STALE_CACHE_TTL_SECONDS:
        return None
    snapshot = copy.deepcopy(audit)
    snapshot.update(
        {
            "stale": True,
            "degraded": True,
            "stale_reason": stale_reason,
            "checked_at": cached_at.isoformat(),
            "snapshot_age_seconds": round(age_seconds, 3),
            "refresh_in_background": True,
        }
    )
    return snapshot


async def _refresh_dashboard_okx_protection_cache(selected_mode: str) -> dict[str, Any]:
    from services.protection_order_integrity import audit_protection_order_integrity

    lock = _dashboard_okx_protection_locks.setdefault(selected_mode, asyncio.Lock())
    await _acquire_dashboard_lock(lock, label="dashboard OKX protection audit")
    try:
        fresh = _dashboard_okx_protection_snapshot(selected_mode, allow_stale=False)
        if fresh is not None:
            return fresh

        executor = _dashboard_okx_executor_for_mode(selected_mode)
        owns_executor = executor is None
        if owns_executor:
            executor = _make_lightweight_okx_executor(OKXExecutor, selected_mode)

        try:
            if owns_executor:
                await asyncio.wait_for(
                    executor.initialize(),
                    timeout=_DASHBOARD_OKX_POSITION_INITIALIZE_TIMEOUT_SECONDS,
                )
            positions_coro = (
                _fetch_dashboard_okx_positions_uncached(selected_mode, executor=executor)
                if owns_executor
                else _fetch_dashboard_okx_positions(selected_mode)
            )
            raw_positions, protection_orders, pending_orders = await asyncio.gather(
                positions_coro,
                asyncio.wait_for(
                    executor.get_position_protection_orders(),
                    timeout=_DASHBOARD_OKX_PROTECTION_READ_TIMEOUT_SECONDS,
                ),
                asyncio.wait_for(
                    executor.get_open_orders_strict(),
                    timeout=_DASHBOARD_OKX_PROTECTION_READ_TIMEOUT_SECONDS,
                ),
            )
            get_contract_specs = getattr(executor, "get_contract_specs_strict", None)
            contract_specs = (
                await asyncio.wait_for(
                    get_contract_specs(
                        sorted(
                            {
                                str(position.get("symbol") or "").strip()
                                for position in raw_positions
                                if str(position.get("symbol") or "").strip()
                            }
                        )
                    ),
                    timeout=_DASHBOARD_OKX_PROTECTION_READ_TIMEOUT_SECONDS,
                )
                if callable(get_contract_specs)
                else {}
            )
            audit = audit_protection_order_integrity(
                raw_positions,
                protection_orders,
                pending_orders,
                contract_specs,
                pending_snapshot_complete=True,
            )
            _dashboard_okx_protection_cache[selected_mode] = (datetime.now(UTC), audit)
            return _dashboard_okx_protection_snapshot(selected_mode, allow_stale=False) or audit
        finally:
            if owns_executor:
                await _shutdown_dashboard_client_bounded(
                    executor.shutdown(),
                    label="dashboard okx protection fallback shutdown",
                    mode=selected_mode,
                )
    finally:
        lock.release()


def _start_dashboard_okx_protection_refresh(selected_mode: str) -> asyncio.Task[Any]:
    task = _dashboard_okx_protection_refresh_tasks.get(selected_mode)
    if task is not None and not task.done():
        return task
    task = asyncio.create_task(_refresh_dashboard_okx_protection_cache(selected_mode))
    _dashboard_okx_protection_refresh_tasks[selected_mode] = task
    task.add_done_callback(
        _consume_dashboard_refresh_task(
            _dashboard_okx_protection_refresh_tasks,
            selected_mode,
            label="okx protection",
        )
    )
    return task


async def _dashboard_okx_protection_audit(selected_mode: str) -> dict[str, Any]:
    selected_mode = "live" if selected_mode == "live" else "paper"
    fresh = _dashboard_okx_protection_snapshot(selected_mode, allow_stale=False)
    if fresh is not None:
        return fresh

    stale = _dashboard_okx_protection_snapshot(
        selected_mode,
        allow_stale=True,
        stale_reason="expired_refresh",
    )
    if stale is not None:
        _start_dashboard_okx_protection_refresh(selected_mode)
        return stale

    task = _start_dashboard_okx_protection_refresh(selected_mode)
    try:
        done, _pending = await asyncio.wait(
            {task},
            timeout=max(_DASHBOARD_OKX_PROTECTION_INITIAL_WAIT_SECONDS, 0.01),
        )
        if task in done:
            return task.result()
        stale = _dashboard_okx_protection_snapshot(
            selected_mode,
            allow_stale=True,
            stale_reason="timeout",
        )
        if stale is not None:
            return stale
        return {
            "available": False,
            "pending": True,
            "degraded": True,
            "refresh_in_background": True,
            "stale_reason": "initial_refresh",
            "protection_orders": [],
            "missing_keys": [],
            "orphan_keys": [],
            "split_coverage_keys": [],
            "coverage_mismatches": [],
            "repair_blockers": [],
            "blockers": [],
        }
    except Exception as exc:
        stale = _dashboard_okx_protection_snapshot(
            selected_mode,
            allow_stale=True,
            stale_reason="refresh_error",
        )
        if stale is not None:
            _log_dashboard_fallback(
                "dashboard OKX protection refresh failed; using stale snapshot",
                exc,
                mode=selected_mode,
            )
            return stale
        _log_dashboard_fallback(
            "dashboard OKX protection refresh failed; retrying in background",
            exc,
            mode=selected_mode,
        )
        return {
            "available": False,
            "pending": True,
            "degraded": True,
            "refresh_in_background": True,
            "stale_reason": "refresh_error",
            "protection_orders": [],
            "missing_keys": [],
            "orphan_keys": [],
            "split_coverage_keys": [],
            "coverage_mismatches": [],
            "repair_blockers": [],
            "blockers": [],
        }


async def _dashboard_open_position_protection_evidence(
    positions: list[dict[str, Any]],
    *,
    mode: str | None,
) -> dict[str, Any]:
    selected_mode = "live" if mode == "live" else "paper"

    # Do not start a second OKX executor/read while the position snapshot has
    # already declared the exchange temporarily unavailable.  That duplicate
    # path can block the dashboard after the primary bounded read has failed.
    unavailable = _dashboard_okx_positions_temporarily_unavailable(selected_mode)
    if unavailable:
        blocker = "okx_positions_temporarily_unavailable"
        for item in positions:
            item["protection_contract"] = {
                "available": False,
                "orders": [],
                "blockers": [blocker],
            }
        return {
            "available": False,
            "blockers": [blocker],
            "orphan_keys": [],
            "split_coverage_keys": [],
        }

    try:
        audit = await _dashboard_okx_protection_audit(selected_mode)
    except Exception as exc:
        blocker = f"okx_protection_inventory_unavailable:{safe_error_text(exc, limit=120)}"
        for item in positions:
            item["protection_contract"] = {
                "available": False,
                "orders": [],
                "blockers": [blocker],
            }
        return {
            "available": False,
            "blockers": [blocker],
            "orphan_keys": [],
            "split_coverage_keys": [],
        }
    if audit.get("pending") is True:
        for item in positions:
            item["protection_contract"] = {
                "available": False,
                "pending": True,
                "degraded": True,
                "refresh_in_background": True,
                "orders": [],
                "blockers": [],
            }
        return dict(audit)
    orders_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for order in _safe_list(audit.get("protection_orders")):
        if not isinstance(order, dict):
            continue
        key = _dashboard_position_key(order.get("symbol"), order.get("side"))
        orders_by_key.setdefault(key, []).append(order)
    missing_keys = {tuple(value) for value in _safe_list(audit.get("missing_keys"))}
    split_keys = {tuple(value) for value in _safe_list(audit.get("split_coverage_keys"))}
    invalid_algo_ids = {
        str(order.get("algo_id") or "")
        for order in _safe_list(audit.get("invalid_orders"))
        if isinstance(order, dict)
    }
    mismatch_keys = {
        _dashboard_position_key(row.get("symbol"), row.get("side"))
        for row in _safe_list(audit.get("coverage_mismatches"))
        if isinstance(row, dict)
    }
    for item in positions:
        key = _dashboard_position_key(item.get("symbol"), item.get("side"))
        orders = orders_by_key.get(key, [])
        blockers: list[str] = []
        if key in missing_keys:
            blockers.append("missing_okx_position_protection")
        if key in mismatch_keys:
            blockers.append("okx_protection_quantity_coverage_mismatch")
        if any(str(order.get("algo_id") or "") in invalid_algo_ids for order in orders):
            blockers.append("invalid_okx_protection_order")
        item["protection_contract"] = {
            "available": True,
            "stale": bool(audit.get("stale")),
            "degraded": bool(audit.get("degraded")),
            "stale_reason": audit.get("stale_reason"),
            "checked_at": audit.get("checked_at"),
            "snapshot_age_seconds": audit.get("snapshot_age_seconds"),
            "contract_version": audit.get("contract_version"),
            "order_count": len(orders),
            "unique": len(orders) == 1,
            "split_coverage": key in split_keys,
            "coverage_state": (
                "missing"
                if not orders
                else "single"
                if len(orders) == 1
                else "split_exact"
                if key in split_keys and key not in mismatch_keys
                else "multiple_invalid"
            ),
            "orders": orders,
            "blockers": blockers,
            "inventory_fingerprint": audit.get("input_fingerprint"),
        }
    return {
        "available": True,
        "stale": bool(audit.get("stale")),
        "degraded": bool(audit.get("degraded")),
        "stale_reason": audit.get("stale_reason"),
        "checked_at": audit.get("checked_at"),
        "snapshot_age_seconds": audit.get("snapshot_age_seconds"),
        "refresh_in_background": bool(audit.get("refresh_in_background")),
        "contract_version": audit.get("contract_version"),
        "position_count": audit.get("position_count"),
        "protection_order_count": audit.get("protection_order_count"),
        "missing_keys": audit.get("missing_keys"),
        "orphan_keys": audit.get("orphan_keys"),
        "split_coverage_keys": audit.get("split_coverage_keys"),
        "coverage_mismatches": audit.get("coverage_mismatches"),
        "invalid_order_count": len(_safe_list(audit.get("invalid_orders"))),
        "repair_blockers": audit.get("repair_blockers"),
        "inventory_fingerprint": audit.get("input_fingerprint"),
        "blockers": [],
    }


def _dashboard_pending_protection_evidence(
    positions: list[dict[str, Any]],
    *,
    stale_reason: str,
) -> dict[str, Any]:
    """Represent a slow protection read as pending, never as missing protection."""

    for item in positions:
        item["protection_contract"] = {
            "available": False,
            "pending": True,
            "degraded": True,
            "refresh_in_background": True,
            "stale_reason": stale_reason,
            "orders": [],
            "blockers": [],
        }
    return {
        "available": False,
        "pending": True,
        "degraded": True,
        "refresh_in_background": True,
        "stale_reason": stale_reason,
        "protection_orders": [],
        "missing_keys": [],
        "orphan_keys": [],
        "split_coverage_keys": [],
        "coverage_mismatches": [],
        "repair_blockers": [],
        "blockers": [],
    }


async def _dashboard_open_position_evidence_bounded(
    positions: list[dict[str, Any]],
    *,
    mode: str | None,
) -> tuple[Any, Any]:
    operations = {
        "risk": asyncio.create_task(_dashboard_open_position_risk_evidence(positions, mode=mode)),
        "protection": asyncio.create_task(
            _dashboard_open_position_protection_evidence(positions, mode=mode)
        ),
    }
    done, _pending = await asyncio.wait(
        set(operations.values()),
        timeout=_DASHBOARD_OPEN_POSITION_EVIDENCE_TIMEOUT_SECONDS,
    )
    results: dict[str, Any] = {}
    for label, task in operations.items():
        if task not in done:
            task.cancel()
            task.add_done_callback(_consume_detached_dashboard_task)
            if label == "protection":
                # The account-wide refresh task is single-flight and continues
                # in the background. A dashboard deadline is not evidence that
                # an exchange protection order is absent or invalid.
                results[label] = _dashboard_pending_protection_evidence(
                    positions,
                    stale_reason="evidence_deadline",
                )
            else:
                results[label] = TimeoutError(
                    f"open position {label} evidence timed out after "
                    f"{_DASHBOARD_OPEN_POSITION_EVIDENCE_TIMEOUT_SECONDS:g}s"
                )
            continue
        try:
            results[label] = task.result()
        except BaseException as exc:
            results[label] = exc
    return results["risk"], results["protection"]


def _dashboard_open_position_evidence_key(
    positions: list[dict[str, Any]],
    *,
    mode: str | None,
) -> str:
    selected_mode = "live" if (mode or mode_manager.mode.value) == "live" else "paper"
    identity = [
        {
            "symbol": _normalize_dashboard_symbol(str(item.get("symbol") or "")),
            "side": str(item.get("side") or "").lower(),
            "position_ids": sorted(
                str(value)
                for value in (
                    _safe_list(item.get("local_position_ids"))
                    or _safe_list(item.get("position_ids"))
                    or [item.get("id")]
                )
                if value is not None
            ),
            "quantity": item.get("quantity"),
            "entry_price": item.get("entry_price"),
            "entry_exchange_order_id": item.get("entry_exchange_order_id"),
            "stop_loss": item.get("stop_loss"),
            "take_profit": item.get("take_profit"),
            "management": {
                key: _safe_dict(item.get("current_management_contract")).get(key)
                for key in (
                    "contract_version",
                    "management_eligible",
                    "blockers",
                    "quantity",
                    "current_price",
                    "input_fingerprint",
                    "entry_fee_evidence_complete",
                    "protection_evidence_complete",
                )
            },
        }
        for item in positions
        if isinstance(item, dict)
    ]
    payload = json.dumps(
        sorted(identity, key=lambda item: (item["symbol"], item["side"])),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]
    providers = (
        id(_dashboard_open_position_risk_evidence),
        id(_dashboard_open_position_protection_evidence),
    )
    return f"{selected_mode}:{settings.database_url}:{fingerprint}:{providers[0]}:{providers[1]}"


def _merge_dashboard_position_evidence(
    positions: list[dict[str, Any]],
    cached_positions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    # Evidence may be reused, but cached rows must never replace current marks,
    # quantities or management contracts from this request.
    evidence_by_key = {
        _dashboard_open_position_evidence_key([item], mode=item.get("mode")): item
        for item in cached_positions
    }
    result = copy.deepcopy(positions)
    for item in result:
        cached = evidence_by_key.get(
            _dashboard_open_position_evidence_key([item], mode=item.get("mode")), {}
        )
        for field in ("risk_contract", "protection_contract"):
            if field in cached:
                item[field] = copy.deepcopy(cached[field])
    return result


def _dashboard_pending_risk_evidence(positions: list[dict[str, Any]]) -> None:
    for item in positions:
        item["risk_contract"] = {
            "available": False,
            "pending": True,
            "degraded": True,
            "refresh_in_background": True,
            "contracts": [],
            "blockers": [],
        }


async def _build_dashboard_open_position_evidence_snapshot(
    positions: list[dict[str, Any]],
    *,
    mode: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    enriched = copy.deepcopy(positions)
    risk_result, protection_result = await _dashboard_open_position_evidence_bounded(
        enriched,
        mode=mode,
    )
    protection_inventory: dict[str, Any] | None
    if isinstance(risk_result, BaseException):
        blocker = f"position_risk_evidence_unavailable:{safe_error_text(risk_result, limit=120)}"
        for item in enriched:
            item["risk_contract"] = {
                "available": False,
                "contracts": [],
                "blockers": [blocker],
            }
    if isinstance(protection_result, BaseException):
        blocker = (
            f"okx_protection_evidence_unavailable:{safe_error_text(protection_result, limit=120)}"
        )
        for item in enriched:
            item["protection_contract"] = {
                "available": False,
                "orders": [],
                "blockers": [blocker],
            }
        protection_inventory = {
            "available": False,
            "blockers": [blocker],
            "orphan_keys": [],
            "split_coverage_keys": [],
        }
    else:
        protection_inventory = protection_result
    return enriched, protection_inventory


async def _refresh_dashboard_open_position_evidence(
    cache_key: str,
    positions: list[dict[str, Any]],
    *,
    mode: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    result = await _build_dashboard_open_position_evidence_snapshot(positions, mode=mode)
    selected_mode = "live" if (mode or mode_manager.mode.value) == "live" else "paper"
    cache_prefix = f"{selected_mode}:{settings.database_url}:"
    for old_key in list(_dashboard_open_position_evidence_cache):
        if old_key.startswith(cache_prefix) and old_key != cache_key:
            _dashboard_open_position_evidence_cache.pop(old_key, None)
    _dashboard_open_position_evidence_cache[cache_key] = (
        datetime.now(UTC),
        copy.deepcopy(result[0]),
        copy.deepcopy(result[1]),
    )
    return result


def _start_dashboard_open_position_evidence_refresh(
    cache_key: str,
    positions: list[dict[str, Any]],
    *,
    mode: str | None,
) -> asyncio.Task[tuple[list[dict[str, Any]], dict[str, Any] | None]]:
    task = _dashboard_open_position_evidence_refresh_tasks.get(cache_key)
    if task is not None and not task.done():
        return task
    task = asyncio.create_task(
        _refresh_dashboard_open_position_evidence(
            cache_key,
            copy.deepcopy(positions),
            mode=mode,
        )
    )
    _dashboard_open_position_evidence_refresh_tasks[cache_key] = task
    task.add_done_callback(
        _consume_dashboard_refresh_task(
            _dashboard_open_position_evidence_refresh_tasks,
            cache_key,
            label="open position evidence",
        )
    )
    return task


async def _get_dashboard_open_position_evidence_snapshot(
    positions: list[dict[str, Any]],
    *,
    mode: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    if not positions:
        return [], None
    cache_key = _dashboard_open_position_evidence_key(positions, mode=mode)
    cached = _dashboard_open_position_evidence_cache.get(cache_key)
    if cached is not None:
        cached_at, cached_positions, cached_inventory = cached
        age_seconds = (datetime.now(UTC) - cached_at).total_seconds()
        if age_seconds <= _DASHBOARD_OPEN_POSITION_EVIDENCE_CACHE_TTL_SECONDS:
            return _merge_dashboard_position_evidence(positions, cached_positions), copy.deepcopy(
                cached_inventory
            )
        if age_seconds <= _DASHBOARD_OPEN_POSITION_EVIDENCE_STALE_TTL_SECONDS:
            _start_dashboard_open_position_evidence_refresh(cache_key, positions, mode=mode)
            stale_positions = _merge_dashboard_position_evidence(positions, cached_positions)
            for item in stale_positions:
                item["evidence_stale"] = True
                item["evidence_refresh_in_background"] = True
            stale_inventory = copy.deepcopy(cached_inventory)
            if isinstance(stale_inventory, dict):
                stale_inventory["stale"] = True
                stale_inventory["refresh_in_background"] = True
            return stale_positions, stale_inventory

    task = _start_dashboard_open_position_evidence_refresh(cache_key, positions, mode=mode)
    done, _pending = await asyncio.wait(
        {task},
        timeout=max(_DASHBOARD_OPEN_POSITION_EVIDENCE_INITIAL_WAIT_SECONDS, 0.01),
    )
    if task in done:
        try:
            return task.result()
        except BaseException as exc:
            _log_dashboard_fallback(
                "open position evidence refresh fallback",
                exc,
                mode=mode,
            )

    pending_positions = copy.deepcopy(positions)
    _dashboard_pending_risk_evidence(pending_positions)
    pending_inventory = _dashboard_pending_protection_evidence(
        pending_positions,
        stale_reason="initial_refresh",
    )
    return pending_positions, pending_inventory


async def _fetch_dashboard_okx_positions_uncached(
    selected_mode: str,
    executor: Any | None = None,
) -> list[dict[str, Any]]:
    executor = executor if executor is not None else _dashboard_okx_executor_for_mode(selected_mode)
    if executor is None:
        executor = await _dashboard_read_only_okx_executor(selected_mode)
    if executor:
        fetch_strict = getattr(executor, "get_positions_strict", None)
        if callable(fetch_strict):
            return await asyncio.wait_for(
                fetch_strict(),
                timeout=_DASHBOARD_OKX_POSITION_READ_TIMEOUT_SECONDS,
            )

    raise RuntimeError("dashboard OKX executor does not support strict position reads")


async def _fetch_dashboard_okx_positions(selected_mode: str) -> list[dict[str, Any]]:
    """Fetch current OKX positions once per dashboard refresh window.

    The dashboard needs both open-symbol and mark-price views.  Without this
    cache, a single page refresh can hit the same OKX private positions API
    several times and amplify transient slowness into endpoint timeouts.
    """

    selected_mode = "live" if selected_mode == "live" else "paper"
    executor = _dashboard_okx_executor_for_mode(selected_mode)
    executor_identity = executor
    now = datetime.now(UTC)
    cached = _dashboard_okx_position_cache.get(selected_mode)
    cached_error = _dashboard_okx_position_error_cache.get(selected_mode)
    if cached_error:
        cached_at, cached_text, cached_executor_identity = cached_error
        if (
            cached_executor_identity is executor_identity
            and (now - cached_at).total_seconds() <= _DASHBOARD_OKX_POSITION_ERROR_CACHE_TTL_SECONDS
        ):
            if (
                cached
                and cached[2] is executor_identity
                and _usable_dashboard_position_cache(cached[0])
            ):
                return copy.deepcopy(cached[1])
            raise RuntimeError(cached_text)
    if cached:
        cached_at, cached_value, cached_executor_identity = cached
        cache_age_seconds = (now - cached_at).total_seconds()
        if (
            cached_executor_identity is executor_identity
            and cache_age_seconds <= _DASHBOARD_OKX_POSITION_CACHE_TTL_SECONDS
        ):
            return copy.deepcopy(cached_value)
        if (
            cached_executor_identity is executor_identity
            and cache_age_seconds <= _DASHBOARD_OKX_POSITION_STALE_CACHE_TTL_SECONDS
        ):
            refresh_task = _start_dashboard_okx_position_refresh(selected_mode)
            refreshed = await _wait_for_dashboard_refresh(
                refresh_task,
                timeout_seconds=_DASHBOARD_OKX_REALTIME_REFRESH_WAIT_SECONDS,
            )
            if refreshed:
                refreshed_cached = _dashboard_okx_position_cache.get(selected_mode)
                if refreshed_cached and refreshed_cached[2] is executor_identity:
                    return copy.deepcopy(refreshed_cached[1])
            return copy.deepcopy(cached_value)

    lock = _dashboard_okx_position_locks.setdefault(selected_mode, asyncio.Lock())
    try:
        await _acquire_dashboard_lock(lock, label="dashboard OKX position cache")
    except TimeoutError as exc:
        _dashboard_okx_position_error_cache[selected_mode] = (
            datetime.now(UTC),
            _dashboard_okx_error_text(exc, resource="positions"),
            executor_identity,
        )
        if (
            cached
            and cached[2] is executor_identity
            and _usable_dashboard_position_cache(cached[0])
        ):
            return copy.deepcopy(cached[1])
        raise
    try:
        now = datetime.now(UTC)
        cached = _dashboard_okx_position_cache.get(selected_mode)
        if cached:
            cached_at, cached_value, cached_executor_identity = cached
            cache_age_seconds = (now - cached_at).total_seconds()
            if (
                cached_executor_identity is executor_identity
                and cache_age_seconds <= _DASHBOARD_OKX_POSITION_CACHE_TTL_SECONDS
            ):
                return copy.deepcopy(cached_value)
        cached_error = _dashboard_okx_position_error_cache.get(selected_mode)
        if cached_error:
            cached_at, cached_text, cached_executor_identity = cached_error
            if (
                cached_executor_identity is executor_identity
                and (now - cached_at).total_seconds()
                <= _DASHBOARD_OKX_POSITION_ERROR_CACHE_TTL_SECONDS
            ):
                if (
                    cached
                    and cached[2] is executor_identity
                    and _usable_dashboard_position_cache(cached[0])
                ):
                    return copy.deepcopy(cached[1])
                raise RuntimeError(cached_text)

        try:
            positions = await _fetch_dashboard_okx_positions_uncached(
                selected_mode,
                executor=executor,
            )
        except Exception as exc:
            _dashboard_okx_position_error_cache[selected_mode] = (
                datetime.now(UTC),
                _dashboard_okx_error_text(exc, resource="持仓"),
                executor_identity,
            )
            if (
                cached
                and cached[2] is executor_identity
                and _usable_dashboard_position_cache(cached[0])
            ):
                return copy.deepcopy(cached[1])
            raise

        return _store_dashboard_okx_position_cache(
            selected_mode,
            positions,
            executor_identity=executor_identity,
        )
    finally:
        lock.release()


async def _dashboard_okx_balance_snapshot_for_mode(mode: str) -> dict[str, Any] | None:
    return await _get_dashboard_okx_account_snapshot(mode)


def _trading_service_is_running() -> bool:
    if not _trading_service:
        return False
    is_running = getattr(_trading_service, "is_running", None)
    return bool(is_running()) if callable(is_running) else False


def _make_lightweight_okx_executor(cls: Any, mode: str):
    """Create an OKX executor for balance-only reads without loading market rules."""
    try:
        return cls(
            mode=mode,
            load_markets_on_initialize=False,
            close_http_after_call=True,
        )
    except TypeError:
        try:
            return cls(mode=mode, load_markets_on_initialize=False)
        except TypeError:
            return cls(mode=mode)


async def _dashboard_read_only_okx_executor(
    mode: str,
    *,
    prefer_shared: bool = True,
) -> Any:
    """Return one initialized read-only OKX executor per Dashboard process and mode."""

    selected_mode = "live" if mode == "live" else "paper"
    shared = _dashboard_okx_executor_for_mode(selected_mode) if prefer_shared else None
    if shared is not None:
        return shared
    current_loop = asyncio.get_running_loop()
    cached = _dashboard_read_only_okx_executors.get(selected_mode)
    cached_loop = _dashboard_read_only_okx_executor_loops.get(selected_mode)
    if cached is not None and cached_loop is not None and cached_loop is not current_loop:
        # Async SDK clients carry locks/tasks bound to their creating loop. A
        # dashboard test or a restarted lifespan can create a new loop; do not
        # await shutdown on the closed loop, just retire the stale client.
        _dashboard_read_only_okx_executors.pop(selected_mode, None)
        _dashboard_read_only_okx_executor_factories.pop(selected_mode, None)
        _dashboard_read_only_okx_executor_loops.pop(selected_mode, None)
        cached = None
    if (
        cached is not None
        and _dashboard_read_only_okx_executor_factories.get(selected_mode) is OKXExecutor
    ):
        return cached
    lock = _dashboard_read_only_okx_executor_locks.get(selected_mode)
    lock_loop = getattr(lock, "_loop", None) if lock is not None else None
    if lock is None or (lock_loop is not None and lock_loop is not current_loop):
        lock = asyncio.Lock()
        _dashboard_read_only_okx_executor_locks[selected_mode] = lock
    try:
        await _acquire_dashboard_lock(lock, label="dashboard read-only OKX executor")
    except TimeoutError:
        cached = _dashboard_read_only_okx_executors.get(selected_mode)
        if cached is not None:
            return cached
        raise
    try:
        cached = _dashboard_read_only_okx_executors.get(selected_mode)
        cached_loop = _dashboard_read_only_okx_executor_loops.get(selected_mode)
        if cached is not None and cached_loop is not None and cached_loop is not current_loop:
            _dashboard_read_only_okx_executors.pop(selected_mode, None)
            _dashboard_read_only_okx_executor_factories.pop(selected_mode, None)
            _dashboard_read_only_okx_executor_loops.pop(selected_mode, None)
            cached = None
        if (
            cached is not None
            and _dashboard_read_only_okx_executor_factories.get(selected_mode) is OKXExecutor
        ):
            return cached
        if cached is not None:
            await _shutdown_dashboard_client_bounded(
                cached.shutdown(),
                label="dashboard replaced read-only okx executor shutdown",
                mode=selected_mode,
            )
            _dashboard_read_only_okx_executors.pop(selected_mode, None)
            _dashboard_read_only_okx_executor_factories.pop(selected_mode, None)
            _dashboard_read_only_okx_executor_loops.pop(selected_mode, None)
        executor = _make_lightweight_okx_executor(OKXExecutor, selected_mode)
        try:
            await asyncio.wait_for(
                executor.initialize(),
                timeout=max(
                    _DASHBOARD_OKX_POSITION_INITIALIZE_TIMEOUT_SECONDS,
                    _DASHBOARD_OKX_BALANCE_INITIALIZE_TIMEOUT_SECONDS,
                ),
            )
        except Exception:
            await _shutdown_dashboard_client_bounded(
                executor.shutdown(),
                label="dashboard read-only okx executor shutdown",
                mode=selected_mode,
            )
            raise
        _dashboard_read_only_okx_executors[selected_mode] = executor
        _dashboard_read_only_okx_executor_factories[selected_mode] = OKXExecutor
        _dashboard_read_only_okx_executor_loops[selected_mode] = current_loop
        return executor
    finally:
        lock.release()


async def _dashboard_rest_client() -> Any:
    global _dashboard_public_rest_client, _dashboard_public_rest_client_factory
    global _dashboard_public_rest_client_lock

    rest_client = getattr(_data_service, "rest_client", None) if _data_service else None
    if rest_client is not None:
        return rest_client
    if (
        _dashboard_public_rest_client is not None
        and _dashboard_public_rest_client_factory is OKXRestClient
    ):
        return _dashboard_public_rest_client
    if _dashboard_public_rest_client_lock is None:
        _dashboard_public_rest_client_lock = asyncio.Lock()
    async with _dashboard_public_rest_client_lock:
        if (
            _dashboard_public_rest_client is not None
            and _dashboard_public_rest_client_factory is not OKXRestClient
        ):
            try:
                await _dashboard_public_rest_client.close()
            except Exception as exc:
                _log_dashboard_fallback("dashboard replaced public ticker client close failed", exc)
            _dashboard_public_rest_client = None
        if _dashboard_public_rest_client is None:
            _dashboard_public_rest_client = OKXRestClient()
            _dashboard_public_rest_client_factory = OKXRestClient
        return _dashboard_public_rest_client


async def warm_dashboard_read_caches(mode: str | None = None) -> None:
    """Prime only bounded exchange reads needed by the first dashboard paint."""

    selected_mode = mode or mode_manager.mode.value
    first_stage_results = await asyncio.gather(
        _refresh_dashboard_okx_position_cache(selected_mode),
        _refresh_dashboard_okx_balance_cache(selected_mode),
        return_exceptions=True,
    )
    for label, result in zip(
        ("position", "balance"),
        first_stage_results,
        strict=True,
    ):
        if isinstance(result, BaseException):
            _log_dashboard_fallback(
                f"dashboard {label} cache warmup failed",
                result,
                mode=selected_mode,
            )
    # Registry, strategy-learning, and data-collection snapshots can scan large
    # history tables or probe remote model services. Keep process startup to
    # exchange/account facts only; each page warms its own read model on demand.


async def _warm_dashboard_strategy_learning_cache(mode: str) -> None:
    await get_strategy_learning(mode=mode)


async def _warm_dashboard_data_collection_cache() -> None:
    from web_dashboard.api.data_collection import get_data_collection_status

    await get_data_collection_status()


async def shutdown_dashboard_read_clients() -> None:
    global _dashboard_public_rest_client, _dashboard_public_rest_client_factory
    global _dashboard_public_rest_client_lock
    global _local_ai_tools_status_client

    tasks = [
        task
        for task in (
            *_dashboard_okx_position_refresh_tasks.values(),
            *_dashboard_okx_balance_refresh_tasks.values(),
            *_dashboard_okx_protection_refresh_tasks.values(),
            *_dashboard_closed_ledger_refresh_tasks.values(),
            *_dashboard_daily_pnl_refresh_tasks.values(),
        )
        if task is not None and not task.done()
    ]
    for task in tasks:
        task.cancel()
    if tasks:
        done, pending = await asyncio.wait(
            set(tasks),
            timeout=_DASHBOARD_CLIENT_SHUTDOWN_TIMEOUT_SECONDS,
        )
        for task in done:
            _consume_detached_dashboard_task(task)
        for task in pending:
            task.add_done_callback(_consume_detached_dashboard_task)
    _dashboard_closed_ledger_refresh_tasks.clear()
    _dashboard_okx_protection_refresh_tasks.clear()
    _dashboard_okx_protection_cache.clear()
    _dashboard_okx_protection_locks.clear()
    _recent_paper_closes.clear()
    executors = list(dict.fromkeys(_dashboard_read_only_okx_executors.values()))
    _dashboard_read_only_okx_executors.clear()
    _dashboard_read_only_okx_executor_factories.clear()
    _dashboard_read_only_okx_executor_locks.clear()
    _dashboard_read_only_okx_executor_loops.clear()
    for executor in executors:
        await _shutdown_dashboard_client_bounded(
            executor.shutdown(),
            label="dashboard read-only okx executor shutdown",
        )
    rest_client = _dashboard_public_rest_client
    _dashboard_public_rest_client = None
    _dashboard_public_rest_client_factory = None
    _dashboard_public_rest_client_lock = None
    if rest_client is not None:
        await _shutdown_dashboard_client_bounded(
            rest_client.close(),
            label="dashboard public ticker client close",
        )
    local_ai_tools = _local_ai_tools_status_client
    _local_ai_tools_status_client = None
    if local_ai_tools is not None:
        await _shutdown_dashboard_client_bounded(
            local_ai_tools.close(),
            label="dashboard local AI tools client close",
        )


def _dashboard_ml_signal_service() -> Any | None:
    if _trading_service and getattr(_trading_service, "ml_signal_service", None):
        return _trading_service.ml_signal_service
    global _ml_signal_status_service
    if _ml_signal_status_service is None:
        from services.ml_signal_service import MLSignalService

        _ml_signal_status_service = MLSignalService()
    return _ml_signal_status_service


def _dashboard_local_ai_tools_client() -> Any | None:
    if _trading_service and getattr(_trading_service, "local_ai_tools", None):
        return _trading_service.local_ai_tools
    global _local_ai_tools_status_client
    if _local_ai_tools_status_client is None:
        from services.local_ai_tools_client import LocalAIToolsClient

        _local_ai_tools_status_client = LocalAIToolsClient()
    return _local_ai_tools_status_client


async def _completed_ml_shadow_sample_count() -> int:
    try:
        from services.ml_training_dataset import count_shadow_training_rows

        db_count = int(await count_shadow_training_rows())
        if db_count >= 0:
            return db_count
    except Exception as exc:
        _log_dashboard_fallback("ml signal phase3 sample count fallback", exc)
    # Keep the dashboard diagnostic useful during the short window before the
    # first training epoch marker is published. This is intentionally read-only
    # and does not broaden the training loader or promotion gate.
    try:
        from sqlalchemy import func, select

        from db.session import get_read_session_ctx
        from models.learning import ShadowBacktest

        async with get_read_session_ctx() as session:
            result = await session.execute(
                select(func.count(ShadowBacktest.id)).where(
                    ShadowBacktest.status == "completed",
                    ShadowBacktest.long_return_pct.is_not(None),
                    ShadowBacktest.short_return_pct.is_not(None),
                )
            )
            return int(result.scalar() or 0)
    except Exception as exc:
        _log_dashboard_fallback("ml signal raw shadow count fallback", exc)
    ml_signal_service = _dashboard_ml_signal_service()
    if not ml_signal_service:
        return 0
    counter = getattr(ml_signal_service, "completed_shadow_sample_count", None)
    if not callable(counter):
        return 0
    return int(await counter())


def _safe_int_value(value: Any, default: int = 0) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return default


def _reset_trading_decision_runtime_state() -> None:
    if not _trading_service:
        return
    reset = getattr(_trading_service, "reset_decision_runtime_state", None)
    if callable(reset):
        reset()


def _normalize_dashboard_symbol(symbol: str | None) -> str:
    """Normalize exchange/CCXT symbols to the dashboard ticker key format."""
    return normalize_trading_symbol(symbol)


def _dashboard_symbol_query_variants(symbols: set[str]) -> set[str]:
    """Return historical symbol spellings used across orders, decisions, and shadows."""
    return symbol_query_variants(symbols)


def _dashboard_split_exchange_order_ids(value: Any) -> set[str]:
    if isinstance(value, (list, tuple, set)):
        result: set[str] = set()
        for item in value:
            result.update(_dashboard_split_exchange_order_ids(item))
        return result
    text = str(value or "").strip()
    if not text:
        return set()
    return {token for part in re.split(r"[,;|\n\t ]+", text) if (token := part.strip())}


async def _dashboard_closed_position_ledger_rows(
    session: Any,
    repo: Any,
    *,
    mode: str | None,
    model_names: tuple[str, ...] | None = None,
    page: int = 1,
    page_size: int = 20,
    paginate: bool = True,
    serve_stale: bool = False,
    copy_rows: bool = True,
) -> tuple[list[dict[str, Any]], int, int, int, str]:
    from services.okx_position_history_store import load_okx_position_history_watermark

    cache_key = _dashboard_closed_ledger_cache_key(mode, model_names)
    cached = _dashboard_heavy_cache.get(cache_key)
    history_watermark = load_okx_position_history_watermark(mode)
    stale_reason: str | None = None
    force_sync_rebuild = False
    watermark_advanced = bool(
        cached is not None and history_watermark is not None and cached[0] < history_watermark
    )
    if watermark_advanced and not serve_stale:
        _dashboard_heavy_cache.pop(cache_key, None)
        cached = None

    if cached is not None:
        cached_at, payload = cached
        age_seconds = max((datetime.now(UTC) - cached_at).total_seconds(), 0.0)
        if age_seconds > _DASHBOARD_CLOSED_LEDGER_SNAPSHOT_MAX_AGE_SECONDS:
            _dashboard_heavy_cache.pop(cache_key, None)
            cached = None
        else:
            if watermark_advanced:
                stale_reason = "okx_history_watermark_advanced"
            elif age_seconds > _DASHBOARD_CLOSED_LEDGER_CACHE_TTL_SECONDS:
                stale_reason = "refresh_in_background"
            should_serve_cached = (
                not stale_reason
                or serve_stale
                or (
                    not watermark_advanced
                    and age_seconds <= _DASHBOARD_CLOSED_LEDGER_STALE_TTL_SECONDS
                )
            )
            if should_serve_cached:
                if stale_reason:
                    _start_dashboard_closed_ledger_refresh(
                        cache_key,
                        mode=mode,
                        model_names=model_names,
                    )
                if serve_stale and stale_reason:
                    source = f"{payload[4]}_stale"
                    ledger_payload = (*payload[:4], source)
                else:
                    ledger_payload = payload
            else:
                _dashboard_heavy_cache.pop(cache_key, None)
                cached = None
                force_sync_rebuild = not serve_stale

    if cached is None:
        persisted = (
            None
            if force_sync_rebuild
            else _load_dashboard_closed_ledger_snapshot(
                mode=mode,
                model_names=model_names,
                allow_stale=serve_stale,
            )
        )
        if persisted is not None:
            persisted_at, persisted_payload = persisted
            _dashboard_heavy_cache[cache_key] = (persisted_at, persisted_payload)
            age_seconds = max((datetime.now(UTC) - persisted_at).total_seconds(), 0.0)
            watermark_advanced = history_watermark is not None and persisted_at < history_watermark
            if watermark_advanced:
                stale_reason = "okx_history_watermark_advanced"
            elif age_seconds > _DASHBOARD_CLOSED_LEDGER_CACHE_TTL_SECONDS:
                stale_reason = "refresh_in_background"
            if stale_reason:
                _start_dashboard_closed_ledger_refresh(
                    cache_key,
                    mode=mode,
                    model_names=model_names,
                )
            if serve_stale and stale_reason:
                source = f"{persisted_payload[4]}_stale"
                ledger_payload = (*persisted_payload[:4], source)
            else:
                ledger_payload = persisted_payload
        else:
            if serve_stale:
                _start_dashboard_closed_ledger_refresh(
                    cache_key,
                    mode=mode,
                    model_names=model_names,
                )
                ledger_payload = (
                    [],
                    0,
                    1,
                    1,
                    "dashboard_closed_ledger_warming",
                )
            else:
                ledger_payload = await _rebuild_dashboard_closed_ledger_cache(
                    cache_key,
                    mode=mode,
                    model_names=model_names,
                    session=session,
                    repo=repo,
                )

    full_rows, total, _cached_page, _cached_pages, source = ledger_payload
    normalized_page_size = max(int(page_size or 20), 1)
    total_pages = max(1, (total + normalized_page_size - 1) // normalized_page_size)
    normalized_page = min(max(int(page or 1), 1), total_pages)
    if not paginate:
        rows = copy.deepcopy(full_rows) if copy_rows else full_rows
        return rows, total, normalized_page, total_pages, source
    start = (normalized_page - 1) * normalized_page_size
    rows = full_rows[start : start + normalized_page_size]
    return (
        copy.deepcopy(rows) if copy_rows else rows,
        total,
        normalized_page,
        total_pages,
        source,
    )


async def _rebuild_dashboard_closed_ledger_cache(
    cache_key: tuple[Any, ...],
    *,
    mode: str | None,
    model_names: tuple[str, ...] | None,
    session: Any | None = None,
    repo: Any | None = None,
    force: bool = False,
) -> tuple[list[dict[str, Any]], int, int, int, str]:
    lock = _dashboard_heavy_cache_locks.setdefault(cache_key, asyncio.Lock())
    async with lock:
        if not force:
            cached = _dashboard_heavy_cache_get(
                cache_key,
                ttl_seconds=_DASHBOARD_CLOSED_LEDGER_CACHE_TTL_SECONDS,
            )
            if cached is not None:
                return cached

        async def build(active_session: Any, active_repo: Any):
            return await _dashboard_closed_position_ledger_rows_uncached(
                active_session,
                active_repo,
                mode=mode,
                model_names=model_names,
                page=1,
                page_size=5000,
                paginate=False,
            )

        if session is not None and repo is not None:
            payload = await build(session, repo)
        else:
            from db.repositories.trade_repo import TradeRepository
            from db.session import get_session_ctx

            async with get_session_ctx() as owned_session:
                payload = await build(owned_session, TradeRepository(owned_session))
        _persist_dashboard_closed_ledger_snapshot(
            payload,
            mode=mode,
            model_names=model_names,
        )
        return _dashboard_heavy_cache_set(cache_key, payload)


def _start_dashboard_closed_ledger_refresh(
    cache_key: tuple[Any, ...],
    *,
    mode: str | None,
    model_names: tuple[str, ...] | None,
) -> None:
    existing = _dashboard_closed_ledger_refresh_tasks.get(cache_key)
    if existing is not None and not existing.done():
        return
    task = asyncio.create_task(
        _rebuild_dashboard_closed_ledger_cache(
            cache_key,
            mode=mode,
            model_names=model_names,
            force=True,
        )
    )
    _dashboard_closed_ledger_refresh_tasks[cache_key] = task

    def done(completed: asyncio.Task[Any]) -> None:
        if _dashboard_closed_ledger_refresh_tasks.get(cache_key) is completed:
            _dashboard_closed_ledger_refresh_tasks.pop(cache_key, None)
        if completed.cancelled():
            return
        try:
            completed.result()
        except Exception as exc:
            _log_dashboard_fallback(
                "dashboard closed ledger background refresh failed",
                exc,
                mode=mode or "all",
            )

    task.add_done_callback(done)


async def _warm_dashboard_closed_position_ledger_cache(mode: str) -> None:
    cache_key = _dashboard_closed_ledger_cache_key(mode, None)
    await _rebuild_dashboard_closed_ledger_cache(
        cache_key,
        mode=mode,
        model_names=None,
    )


def _dashboard_closed_ledger_snapshot_path(
    *,
    mode: str | None,
    model_names: tuple[str, ...] | None,
) -> Path | None:
    if not str(settings.database_url or "").startswith("postgresql"):
        return None
    if mode not in {"paper", "live"} or model_names:
        return None
    return settings.data_dir / "dashboard_read_models" / f"closed_position_ledger_{mode}.json"


def _persist_dashboard_closed_ledger_snapshot(
    payload: tuple[list[dict[str, Any]], int, int, int, str],
    *,
    mode: str | None,
    model_names: tuple[str, ...] | None,
) -> None:
    path = _dashboard_closed_ledger_snapshot_path(mode=mode, model_names=model_names)
    if path is None:
        return
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(
            json.dumps(
                {
                    "version": _DASHBOARD_CLOSED_LEDGER_SNAPSHOT_VERSION,
                    "generated_at": datetime.now(UTC).isoformat(),
                    "payload": payload,
                },
                ensure_ascii=False,
                separators=(",", ":"),
                default=str,
            ),
            encoding="utf-8",
        )
        temporary.replace(path)
    except Exception as exc:
        _log_dashboard_fallback(
            "dashboard closed ledger snapshot persist failed",
            exc,
            mode=mode or "all",
        )
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def _load_dashboard_closed_ledger_snapshot(
    *,
    mode: str | None,
    model_names: tuple[str, ...] | None,
    allow_stale: bool = False,
) -> tuple[datetime, tuple[list[dict[str, Any]], int, int, int, str]] | None:
    from services.okx_position_history_store import load_okx_position_history_watermark

    path = _dashboard_closed_ledger_snapshot_path(mode=mode, model_names=model_names)
    if path is None or not path.exists():
        return None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if int(document.get("version") or 0) != _DASHBOARD_CLOSED_LEDGER_SNAPSHOT_VERSION:
            return None
        generated_at = _as_utc_datetime(document.get("generated_at"))
        raw_payload = document.get("payload")
        if generated_at is None or not isinstance(raw_payload, list) or len(raw_payload) != 5:
            return None
        if not allow_stale:
            history_watermark = load_okx_position_history_watermark(mode)
            if history_watermark is not None and generated_at < history_watermark:
                return None
        if (
            datetime.now(UTC) - generated_at
        ).total_seconds() > _DASHBOARD_CLOSED_LEDGER_SNAPSHOT_MAX_AGE_SECONDS:
            return None
        rows, total, cached_page, cached_pages, source = raw_payload
        if not isinstance(rows, list) or not isinstance(source, str):
            return None
        payload = (
            [dict(row) for row in rows if isinstance(row, dict)],
            max(int(total or 0), 0),
            max(int(cached_page or 1), 1),
            max(int(cached_pages or 1), 1),
            source,
        )
        return generated_at, payload
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        _log_dashboard_fallback(
            "dashboard closed ledger snapshot load failed",
            exc,
            mode=mode or "all",
        )
        return None


def _dashboard_closed_ledger_cache_key(
    mode: str | None,
    model_names: tuple[str, ...] | None,
) -> tuple[Any, ...]:
    return (
        "closed-position-ledger",
        str(settings.database_url),
        mode or "all",
        tuple(model_names or ()),
    )


async def _refresh_recent_paper_closes() -> None:
    """Background GET only. Never pull a private endpoint in a page request."""
    from services.okx_native_facts import OkxNativeFactsClient

    executor = await _dashboard_read_only_okx_executor("paper")
    rows = await asyncio.wait_for(
        OkxNativeFactsClient(executor).fetch_position_history_rows(
            strict=True, limit=100, max_pages=1
        ),
        timeout=8.0,
    )
    if not rows:
        return
    if _recent_paper_closes != rows:
        _recent_paper_closes[:] = rows
        # A dashboard summary may have warmed the mirror before the first GET.
        for names in (None, EXECUTION_LEDGER_MODEL_NAMES):
            _dashboard_heavy_cache.pop(_dashboard_closed_ledger_cache_key("paper", names), None)


def _supplement_paper_closes(mirror: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project missing final settlements only if the two histories overlap."""
    from math import isfinite

    from services.okx_position_history_store import okx_position_history_row_identity

    if not _recent_paper_closes or not mirror:
        return mirror
    seen = {okx_position_history_row_identity(row, mode="paper") for row in mirror}
    overlaps = False
    added: dict[str, dict[str, Any]] = {}
    for row in _recent_paper_closes:
        if not all(
            str(row.get(k) or "").strip() for k in ("instId", "posId", "posSide", "cTime", "uTime")
        ):
            continue
        key = okx_position_history_row_identity(row, mode="paper")
        if key in seen:
            overlaps = True
            continue
        pnl = _safe_float(row.get("realizedPnl"), None)
        opened = _dashboard_ms_datetime(row.get("cTime"))
        closed = _dashboard_ms_datetime(row.get("uTime"))
        if (
            str(row.get("type")) != "2"
            or pnl is None
            or not isfinite(pnl)
            or not opened
            or not closed
            or not opened <= closed <= datetime.now(UTC)
            or closed < PHASE3_CLEAN_START_UTC
        ):
            continue
        # The native client returns newest first. Do not add fees again:
        # realizedPnl is the exchange's net lifecycle settlement.
        added.setdefault(key, {**row, "_dashboard_history_source": "okx_paper_read_only"})
    return [*added.values(), *mirror] if overlaps and added else mirror


async def _dashboard_closed_position_ledger_rows_uncached(
    session: Any,
    repo: Any,
    *,
    mode: str | None,
    model_names: tuple[str, ...] | None = None,
    page: int = 1,
    page_size: int = 20,
    paginate: bool = True,
) -> tuple[list[dict[str, Any]], int, int, int, str]:
    from sqlalchemy import select

    from models.trade import Order, Position
    from services.okx_order_fact_sync import (
        OKX_SYNC_CONFIRMED,
        OKX_SYNC_EXECUTION_RESULT_CONFIRMED,
        OKX_SYNC_OKX_ONLY,
    )
    from services.okx_position_history_store import (
        load_okx_position_history_records,
        okx_position_history_records_to_rows,
    )
    from services.position_settlement import is_final_settlement_status

    if model_names:
        closed_result = await session.execute(
            select(Position)
            .where(
                Position.execution_mode == mode if mode else True,
                Position.model_name.in_(model_names),
                Position.is_open.is_(False),
            )
            .order_by(
                Position.closed_at.desc().nullslast(),
                Position.created_at.desc(),
            )
            .limit(5000)
        )
        closed_rows = list(closed_result.scalars().all())
    else:
        closed_rows = await repo.get_position_records(
            execution_mode=mode,
            limit=5000,
            offset=0,
            is_open=False,
        )
    closed_rows = [
        position
        for position in closed_rows
        if is_final_settlement_status(getattr(position, "settlement_status", None))
    ]
    history_records = await load_okx_position_history_records(
        session,
        mode=mode,
        limit=None,
    )
    position_history_rows = okx_position_history_records_to_rows(history_records)
    official_history_source = "okx_settlement_fact_mirror"
    if mode == "paper" and (not model_names or model_names == EXECUTION_LEDGER_MODEL_NAMES):
        supplemented = _supplement_paper_closes(position_history_rows)
        if len(supplemented) > len(position_history_rows):
            position_history_rows = supplemented
            official_history_source = "okx_mirror_plus_read_only_paper_closes"
    if not position_history_rows:
        position_history_rows = _dashboard_persisted_position_history_rows(
            closed_rows,
            mode=mode,
        )
        if position_history_rows:
            official_history_source = "okx_position_history_snapshot_backfill_pending"
    linked_order_ids = {
        token
        for position in closed_rows
        for value in (
            getattr(position, "entry_exchange_order_id", None),
            getattr(position, "close_exchange_order_id", None),
        )
        for token in _dashboard_split_exchange_order_ids(value)
    }
    linked_order_ids.update(
        token
        for row in position_history_rows
        for value in (
            row.get("_dashboard_entry_order_ids"),
            row.get("_dashboard_close_order_ids"),
            row.get("_dashboard_linked_order_ids"),
        )
        for token in _dashboard_split_exchange_order_ids(value)
    )
    official_symbols = {
        symbol
        for row in position_history_rows
        if isinstance(row, dict)
        for symbol in [
            symbol_from_okx_inst_id(
                str(row.get("instId") or row.get("inst_id") or "").strip().upper()
            )
            or normalize_trading_symbol(str(row.get("instId") or row.get("inst_id") or ""))
        ]
        if symbol
    }
    symbol_variants = _dashboard_symbol_query_variants(
        {
            _normalize_dashboard_symbol(str(getattr(position, "symbol", "") or ""))
            for position in closed_rows
            if getattr(position, "symbol", None)
        }
        | official_symbols
    )
    order_stmt = select(Order).where(Order.status == "filled")
    if mode:
        order_stmt = order_stmt.where(Order.execution_mode == mode)
    if symbol_variants:
        order_stmt = order_stmt.where(Order.symbol.in_(symbol_variants))
    else:
        order_stmt = order_stmt.where(Order.id == -1)
    order_rows = list(
        (
            await session.execute(
                order_stmt.order_by(
                    Order.filled_at.desc().nullslast(),
                    Order.created_at.desc(),
                ).limit(10000)
            )
        )
        .scalars()
        .all()
    )
    if linked_order_ids:
        order_rows = [
            order
            for order in order_rows
            if (
                _dashboard_split_exchange_order_ids(getattr(order, "exchange_order_id", None))
                & linked_order_ids
            )
            or str(getattr(order, "okx_sync_status", "") or "").strip()
            in {
                OKX_SYNC_CONFIRMED,
                OKX_SYNC_OKX_ONLY,
                OKX_SYNC_EXECUTION_RESULT_CONFIRMED,
            }
        ]
    if position_history_rows:
        # This pure projection can scan thousands of loaded orders. Keep it off
        # the event loop so a background refresh cannot stall HTTP responses.
        official_rows = await asyncio.to_thread(
            _dashboard_position_history_official_rows_as_groups,
            position_history_rows,
            [],
            mode=mode,
            order_rows=order_rows,
            closed_rows=closed_rows,
        )
        if official_rows:
            official_total = len(official_rows)
            official_total_pages = (
                max(1, (official_total + page_size - 1) // page_size) if official_total else 1
            )
            page = min(max(int(page or 1), 1), official_total_pages)
            selected_official_rows = official_rows
            if paginate:
                start = (page - 1) * page_size
                selected_official_rows = official_rows[start : start + page_size]
            return (
                selected_official_rows,
                official_total,
                page,
                official_total_pages,
                official_history_source,
            )
    return (
        [],
        0,
        1,
        1,
        "okx_positions_history_official_unavailable",
    )


async def _dashboard_pending_closed_position_rows(
    session: Any,
    *,
    mode: str | None,
    model_names: tuple[str, ...] | None = None,
    covered_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return pending settlement rows with short-lived read-model caching."""

    # SQLite is used by local/tests and must always reflect the current
    # transaction. The shared read-model cache is intended for the online
    # PostgreSQL deployment where this endpoint is polled across requests.
    if "postgresql" not in str(settings.database_url or ""):
        return await _dashboard_pending_closed_position_rows_uncached(
            session,
            mode=mode,
            model_names=model_names,
            covered_rows=covered_rows,
        )

    cache_key = (
        "pending-closed-position-ledger",
        str(settings.database_url),
        mode or "all",
        tuple(model_names or ()),
        _dashboard_pending_coverage_key(covered_rows),
    )

    async def build() -> list[dict[str, Any]]:
        return await _dashboard_pending_closed_position_rows_uncached(
            session,
            mode=mode,
            model_names=model_names,
            covered_rows=covered_rows,
        )

    return await _dashboard_heavy_cached(
        cache_key,
        build,
        ttl_seconds=_DASHBOARD_PENDING_LEDGER_CACHE_TTL_SECONDS,
    )


def _dashboard_pending_coverage_key(
    covered_rows: list[dict[str, Any]] | None,
) -> str:
    """Build a compact cache discriminator for settled-row coverage."""

    if not covered_rows:
        return "none"
    tokens: set[str] = set()
    for row in covered_rows:
        if not isinstance(row, dict):
            continue
        tokens.update(
            f"close:{token}"
            for token in _dashboard_split_exchange_order_ids(row.get("close_order_ids"))
        )
        tokens.update(
            f"entry:{token}"
            for token in _dashboard_split_exchange_order_ids(row.get("entry_order_ids"))
        )
        tokens.update(
            f"position:{position_id}"
            for position_id in row.get("position_ids", [])
            if position_id is not None
        )
    digest = hashlib.sha256(",".join(sorted(tokens)).encode("utf-8")).hexdigest()
    return f"{len(tokens)}:{digest}"


async def _dashboard_pending_closed_position_rows_uncached(
    session: Any,
    *,
    mode: str | None,
    model_names: tuple[str, ...] | None = None,
    covered_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build display-only rows for OKX-confirmed closes awaiting official settlement."""
    from sqlalchemy import or_, select

    from models.trade import Order, Position
    from services.okx_order_fact_sync import (
        OKX_SYNC_CONFIRMED,
        OKX_SYNC_EXECUTION_RESULT_CONFIRMED,
        OKX_SYNC_OKX_ONLY,
    )
    from services.okx_position_ledger_view import build_okx_position_ledger_groups
    from services.position_settlement import (
        non_pending_settlement_status_values,
        settlement_display_state,
    )

    non_pending_statuses = non_pending_settlement_status_values()
    position_stmt = select(Position).where(
        Position.is_open.is_(False),
        Position.closed_at.is_not(None),
        or_(
            Position.settlement_status.is_(None),
            Position.settlement_status == "",
            Position.settlement_status.not_in(non_pending_statuses),
        ),
    )
    if mode:
        position_stmt = position_stmt.where(Position.execution_mode == mode)
    if model_names:
        position_stmt = position_stmt.where(Position.model_name.in_(model_names))
    pending_positions = list(
        (
            await session.execute(
                position_stmt.order_by(
                    Position.closed_at.desc(),
                    Position.created_at.desc(),
                    Position.id.desc(),
                ).limit(5000)
            )
        )
        .scalars()
        .all()
    )
    pending_positions = [
        position
        for position in pending_positions
        if settlement_display_state(
            getattr(position, "settlement_status", None),
            getattr(position, "settlement_source", None),
            getattr(position, "settlement_raw", None),
        )["retryable"]
    ]
    if not pending_positions:
        return []

    linked_order_ids = {
        token
        for position in pending_positions
        for value in (
            getattr(position, "entry_exchange_order_id", None),
            getattr(position, "close_exchange_order_id", None),
        )
        for token in _dashboard_split_exchange_order_ids(value)
    }
    if not linked_order_ids:
        return []

    order_stmt = select(Order).where(
        Order.status == "filled",
        Order.exchange_order_id.in_(sorted(linked_order_ids)),
    )
    if mode:
        order_stmt = order_stmt.where(Order.execution_mode == mode)
    order_rows = list(
        (
            await session.execute(
                order_stmt.order_by(
                    Order.filled_at.desc().nullslast(),
                    Order.created_at.desc(),
                    Order.id.desc(),
                ).limit(10000)
            )
        )
        .scalars()
        .all()
    )
    confirmed_statuses = {
        OKX_SYNC_CONFIRMED,
        OKX_SYNC_OKX_ONLY,
        OKX_SYNC_EXECUTION_RESULT_CONFIRMED,
    }
    confirmed_order_ids = {
        token
        for order in order_rows
        if str(getattr(order, "okx_sync_status", "") or "").strip() in confirmed_statuses
        for token in _dashboard_split_exchange_order_ids(getattr(order, "exchange_order_id", None))
    }
    if not confirmed_order_ids:
        return []

    # Only confirmed close orders can produce a visible pending-settlement row.
    # Filtering before lifecycle grouping avoids the quadratic grouping cost for
    # unrelated historical fragments that would be discarded below anyway.
    pending_positions = [
        position
        for position in pending_positions
        if _dashboard_split_exchange_order_ids(getattr(position, "close_exchange_order_id", None))
        & confirmed_order_ids
    ]
    if not pending_positions:
        return []

    if covered_rows:
        covered_close_ids = {
            token
            for row in covered_rows
            for token in _dashboard_split_exchange_order_ids(row.get("close_order_ids"))
        }
        covered_entry_ids = {
            token
            for row in covered_rows
            for token in _dashboard_split_exchange_order_ids(row.get("entry_order_ids"))
        }
        covered_position_ids = {
            int(position_id)
            for row in covered_rows
            for position_id in row.get("position_ids", [])
            if position_id is not None
        }
        pending_positions = [
            position
            for position in pending_positions
            if int(getattr(position, "id", 0) or 0) not in covered_position_ids
            and not (
                _dashboard_split_exchange_order_ids(
                    getattr(position, "close_exchange_order_id", None)
                )
                & covered_close_ids
            )
            and not (
                _dashboard_split_exchange_order_ids(
                    getattr(position, "entry_exchange_order_id", None)
                )
                & covered_entry_ids
            )
        ]
        if not pending_positions:
            return []

    positions_by_id = {
        int(position.id): position
        for position in pending_positions
        if getattr(position, "id", None) is not None
    }
    rows: list[dict[str, Any]] = []
    groups = build_okx_position_ledger_groups(
        pending_positions,
        order_rows,
        include_order_lifecycle_fragments=False,
    )
    for group in groups:
        close_order_ids = set(group.close_order_ids)
        if not close_order_ids or not (close_order_ids & confirmed_order_ids):
            continue
        source_positions = [
            positions_by_id[position_id]
            for position_id in group.position_ids
            if position_id in positions_by_id
        ]
        settlement_statuses = sorted(
            {
                str(getattr(position, "settlement_status", "") or "").strip()
                for position in source_positions
                if str(getattr(position, "settlement_status", "") or "").strip()
            }
        )
        settlement_sources = sorted(
            {
                str(getattr(position, "settlement_source", "") or "").strip()
                for position in source_positions
                if str(getattr(position, "settlement_source", "") or "").strip()
            }
        )
        state_candidates = [
            settlement_display_state(
                getattr(position, "settlement_status", None),
                getattr(position, "settlement_source", None),
                getattr(position, "settlement_raw", None),
            )
            for position in source_positions
        ]
        state_priority = {
            "lifecycle_open": 50,
            "identity_unresolved": 40,
            "evidence_unresolved": 30,
            "stopped_waiting": 20,
            "pending_authority": 10,
            "settled": 0,
        }
        settlement_display = max(
            state_candidates,
            key=lambda item: state_priority.get(str(item.get("code") or ""), 5),
            default=settlement_display_state(""),
        )
        blockers = sorted(
            {
                str(value).strip()
                for position in source_positions
                for raw in [
                    getattr(position, "settlement_raw", None)
                    if isinstance(getattr(position, "settlement_raw", None), dict)
                    else {}
                ]
                for value in (
                    raw.get("last_error_code"),
                    raw.get("quarantine_reason"),
                    raw.get("terminal_reason"),
                )
                if str(value or "").strip()
            }
        )
        payload = group.as_dict(include_fills=True)
        close_order_ids = set(group.close_order_ids)
        close_orders = [
            order
            for order in order_rows
            if _dashboard_split_exchange_order_ids(getattr(order, "exchange_order_id", None))
            & close_order_ids
        ]
        payload.update(
            {
                **_dashboard_position_close_origin({}, close_orders),
                "realized_pnl": None,
                "realized_pnl_pct": None,
                "pnl_source": "pending_official_settlement",
                "settlement_status": (
                    ",".join(settlement_statuses) if settlement_statuses else "settlement_pending"
                ),
                "settlement_source": (
                    ",".join(settlement_sources)
                    if settlement_sources
                    else "okx_confirmed_close_pending_settlement"
                ),
                "settlement_state": "pending",
                "settlement_complete": False,
                "settlement_display_state": settlement_display["code"],
                "settlement_display_label": settlement_display["label"],
                "settlement_retryable": settlement_display["retryable"],
                "settlement_terminal": not settlement_display["retryable"],
                "settlement_wait_minutes": (
                    max(
                        (
                            datetime.now(UTC)
                            - (_as_utc_datetime(group.closed_at) or datetime.now(UTC))
                        ).total_seconds()
                        / 60.0,
                        0.0,
                    )
                    if group.closed_at
                    else None
                ),
                "settlement_blockers": blockers,
                "settlement_explanation": settlement_display["explanation"],
                "_legacy_settlement_explanation": (
                    "OKX平仓成交已确认，官方仓位历史身份尚未匹配；净盈亏暂不入账。"
                ),
                "order_evidence_complete": bool(group.evidence_complete),
                "evidence_complete": False,
                "trainable": False,
                "ledger_source": "okx_confirmed_close_pending_settlement",
            }
        )
        payload["evidence_gaps"] = list(
            dict.fromkeys([*payload.get("evidence_gaps", []), *blockers])
        )
        rows.append(payload)
    return rows


def _dashboard_filter_pending_settlement_rows(
    pending_rows: list[dict[str, Any]],
    settled_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep only pending lifecycles not already covered by official rows."""
    settled_close_ids = {
        token
        for row in settled_rows
        for token in _dashboard_split_exchange_order_ids(row.get("close_order_ids"))
    }
    settled_entry_ids = {
        token
        for row in settled_rows
        for token in _dashboard_split_exchange_order_ids(row.get("entry_order_ids"))
    }
    settled_position_ids = {
        int(position_id)
        for row in settled_rows
        for position_id in row.get("position_ids", [])
        if position_id is not None
    }
    filtered: list[dict[str, Any]] = []
    for row in pending_rows:
        row_position_ids = {
            int(position_id)
            for position_id in row.get("position_ids", [])
            if position_id is not None
        }
        if _dashboard_split_exchange_order_ids(row.get("close_order_ids")) & settled_close_ids:
            continue
        if _dashboard_split_exchange_order_ids(row.get("entry_order_ids")) & settled_entry_ids:
            continue
        if row_position_ids & settled_position_ids:
            continue
        filtered.append(row)
    return filtered


async def _dashboard_position_history_rows(
    session: Any,
    repo: Any,
    *,
    mode: str | None,
    page: int,
    page_size: int,
    serve_stale: bool = False,
) -> tuple[list[dict[str, Any]], int, int, int, str, int, int]:
    (
        settled_rows,
        _total,
        _page,
        _pages,
        settled_source,
    ) = await _dashboard_closed_position_ledger_rows(
        session,
        repo,
        mode=mode,
        page=1,
        page_size=5000,
        paginate=False,
        serve_stale=serve_stale,
        copy_rows=False,
    )
    settled_rows = [
        {
            **row,
            "settlement_state": "settled",
            "settlement_complete": True,
        }
        for row in settled_rows
    ]
    if "warming" in settled_source:
        return (
            [],
            0,
            1,
            1,
            settled_source,
            0,
            0,
        )
    pending_rows = await _dashboard_pending_closed_position_rows(
        session,
        mode=mode,
        covered_rows=settled_rows,
    )

    pending_rows = _dashboard_filter_pending_settlement_rows(pending_rows, settled_rows)
    combined_rows = sorted(
        [*settled_rows, *pending_rows],
        key=_dashboard_position_history_event_at,
        reverse=True,
    )
    total = len(combined_rows)
    total_pages = max(1, (total + page_size - 1) // page_size) if total else 1
    page = min(max(int(page or 1), 1), total_pages)
    start = (page - 1) * page_size
    ledger_source = settled_source
    if pending_rows:
        ledger_source = f"{settled_source}_plus_okx_confirmed_pending_settlement"
    return (
        copy.deepcopy(combined_rows[start : start + page_size]),
        total,
        page,
        total_pages,
        ledger_source,
        len(settled_rows),
        len(pending_rows),
    )


def _dashboard_position_history_event_at(row: dict[str, Any]) -> datetime:
    return (
        _as_utc_datetime(row.get("history_event_at"))
        or _as_utc_datetime(row.get("closed_at"))
        or _as_utc_datetime(row.get("official_updated_at"))
        or datetime.min.replace(tzinfo=UTC)
    )


def _closed_rows_for_selected_ledger_groups(
    closed_rows: list[Any],
    selected_groups: list[Any],
) -> list[Any]:
    selected_ids = {
        int(position_id) for group in selected_groups for position_id in group.position_ids
    }
    if not selected_ids:
        return []
    return [row for row in closed_rows if row.id is not None and int(row.id) in selected_ids]


def _dashboard_ledger_group_refresh_key(group: Any) -> tuple[Any, ...]:
    return (
        getattr(group, "symbol", ""),
        getattr(group, "inst_id", ""),
        getattr(group, "side", ""),
        tuple(getattr(group, "position_ids", []) or []),
        tuple(getattr(group, "entry_order_ids", []) or []),
        tuple(getattr(group, "close_order_ids", []) or []),
    )


def _dashboard_ms_datetime(value: Any) -> datetime | None:
    number = _safe_float(value, 0.0) or 0.0
    if number <= 0:
        return None
    if number < 10_000_000_000:
        number *= 1000.0
    try:
        return datetime.fromtimestamp(number / 1000.0, tz=UTC)
    except (OSError, OverflowError, ValueError):
        return None


def _dashboard_position_history_side(row: dict[str, Any]) -> str:
    for key in ("posSide", "positionSide", "side", "direction"):
        value = str(row.get(key) or "").lower().strip()
        if value in {"long", "short"}:
            return value
    return ""


def _dashboard_position_history_close_status(row: dict[str, Any]) -> tuple[str, str]:
    close_type = str(row.get("type") or row.get("closeType") or "").strip()
    if close_type == "1":
        return "partial", "部分平仓"
    if close_type == "2":
        return "full", "全部平仓"
    closed_qty = _safe_float(row.get("closeTotalPos"), 0.0) or 0.0
    max_qty = _safe_float(row.get("openMaxPos"), 0.0) or 0.0
    if max_qty > 0 and closed_qty > 0 and closed_qty < max_qty:
        return "partial", "部分平仓"
    return "full", "全部平仓"


def _dashboard_position_history_is_authoritative_full(row: dict[str, Any]) -> bool:
    close_type = str(row.get("type") or row.get("closeType") or "").strip()
    if close_type == "2":
        return True
    if close_type == "1":
        return False
    closed_qty = _safe_float(row.get("closeTotalPos"), 0.0) or 0.0
    max_qty = _safe_float(row.get("openMaxPos"), 0.0) or 0.0
    return bool(max_qty > 0 and closed_qty >= max_qty * 0.999)


def _dashboard_position_history_entry_target(row: dict[str, Any]) -> float:
    """Return cumulative entry contracts for lifecycle evidence matching."""

    max_position = _safe_float(row.get("openMaxPos"), 0.0) or 0.0
    close_total = _safe_float(row.get("closeTotalPos"), 0.0) or 0.0
    if _dashboard_position_history_is_authoritative_full(row) and close_total > 0:
        return close_total
    return max_position


def _dashboard_position_close_origin(
    row: dict[str, Any],
    close_orders: list[Any],
) -> dict[str, Any]:
    """Classify a historical close from persisted OKX and order facts."""

    def _protection_result_suffix(actual_side: str) -> str:
        if actual_side != "tp":
            return ""
        gross_pnl = _safe_float(row.get("pnl") or row.get("gross_pnl"), None)
        if gross_pnl is not None and gross_pnl < -1e-12:
            return "\uff08\u6ed1\u70b9\u4e8f\u635f\uff09"
        realized_pnl = _safe_float(
            row.get("realizedPnl") or row.get("realized_pnl"),
            None,
        )
        if realized_pnl is not None and realized_pnl < -1e-12:
            return "\uff08\u8d39\u540e\u4e8f\u635f\uff09"
        return ""

    liquidation_penalty = (
        _safe_float(
            row.get("liqPenalty") or row.get("liquidationPenalty"),
            0.0,
        )
        or 0.0
    )
    if abs(liquidation_penalty) > 1e-12:
        return {
            "close_origin": "liquidation",
            "close_origin_label": "强制平仓",
            "close_origin_source": "okx_position_history_liquidation_penalty",
            "close_origin_confirmed": True,
        }

    for order in close_orders:
        raw = _dashboard_order_raw_fills(order)
        protection = raw.get("protection_execution")
        protection = protection if isinstance(protection, dict) else {}
        actual_side = str(protection.get("actual_side") or "").lower().strip()
        if (
            protection.get("lifecycle_complete") is True
            and str(protection.get("source_authority") or "").strip()
            == "okx_algo_history_plus_fills_history"
            and actual_side in {"tp", "sl"}
        ):
            return {
                "close_origin": "take_profit" if actual_side == "tp" else "stop_loss",
                "close_origin_label": (
                    ("止盈" + _protection_result_suffix(actual_side))
                    if actual_side == "tp"
                    else "止损"
                ),
                "close_origin_source": "okx_protection_execution_lifecycle",
                "close_origin_confirmed": True,
            }

    for order in close_orders:
        if is_manual_close_order(order):
            return {
                "close_origin": "manual",
                "close_origin_label": MANUAL_CLOSE_LABEL,
                "close_origin_source": "manual_close_order_marker",
                "close_origin_confirmed": True,
            }

    if any(getattr(order, "decision_id", None) for order in close_orders):
        return {
            "close_origin": "system",
            "close_origin_label": "系统平仓",
            "close_origin_source": "linked_system_close_order",
            "close_origin_confirmed": True,
        }

    return {
        "close_origin": "unknown",
        "close_origin_label": "来源待确认",
        "close_origin_source": "close_origin_evidence_incomplete",
        "close_origin_confirmed": False,
    }


def _dashboard_position_history_group_id(row: dict[str, Any], mode: str | None) -> str:
    inst_id = str(row.get("instId") or row.get("inst_id") or "").strip().upper()
    pos_id = str(row.get("posId") or row.get("pos_id") or "").strip()
    c_time = str(row.get("cTime") or row.get("createdTime") or "").strip()
    u_time = str(row.get("uTime") or row.get("updatedTime") or "").strip()
    close_type = str(row.get("type") or row.get("closeType") or "").strip()
    raw = "|".join([mode or "", inst_id, pos_id, c_time, u_time, close_type])
    return raw.replace("/", "_").replace(":", "").replace("+", "")


def _dashboard_persisted_position_history_rows(
    closed_rows: list[Any],
    *,
    mode: str | None,
) -> list[dict[str, Any]]:
    rows_by_id: dict[str, dict[str, Any]] = {}
    for position in closed_rows:
        raw = getattr(position, "settlement_raw", None)
        raw = raw if isinstance(raw, dict) else {}
        row = raw.get("okx_position_history_row")
        if not isinstance(row, dict):
            continue
        payload = dict(row)
        if not str(payload.get("instId") or payload.get("inst_id") or "").strip():
            payload["instId"] = (
                str(getattr(position, "okx_inst_id", "") or "").strip().upper()
                or okx_inst_id_from_symbol(getattr(position, "symbol", None))
                or ""
            )
        if not str(payload.get("posId") or payload.get("pos_id") or "").strip():
            payload["posId"] = str(getattr(position, "okx_pos_id", "") or "").strip()
        opened_at = _as_utc_datetime(getattr(position, "created_at", None))
        closed_at = _as_utc_datetime(getattr(position, "closed_at", None))
        if not str(payload.get("cTime") or payload.get("createdTime") or "").strip() and opened_at:
            payload["cTime"] = str(int(opened_at.timestamp() * 1000))
        if not str(payload.get("uTime") or payload.get("updatedTime") or "").strip() and closed_at:
            payload["uTime"] = str(int(closed_at.timestamp() * 1000))
        payload["_dashboard_official_cache_source"] = "position_settlement_snapshot"
        group_id = _dashboard_position_history_group_id(payload, mode)
        if not group_id:
            continue
        existing = rows_by_id.get(group_id)
        if existing is None or _dashboard_cached_history_row_quality(payload) > (
            _dashboard_cached_history_row_quality(existing)
        ):
            rows_by_id[group_id] = payload
    return sorted(
        rows_by_id.values(),
        key=lambda item: (
            _dashboard_ms_datetime(item.get("uTime") or item.get("updatedTime"))
            or _dashboard_ms_datetime(item.get("cTime") or item.get("createdTime"))
            or datetime.min.replace(tzinfo=UTC)
        ),
        reverse=True,
    )


def _dashboard_cached_history_row_quality(row: dict[str, Any]) -> int:
    score = 0
    for key in ("realizedPnl", "closeTotalPos", "openAvgPx", "closeAvgPx", "instId"):
        if str(row.get(key) or "").strip():
            score += 1
    return score


def _dashboard_position_history_match_score(
    row: dict[str, Any],
    group: Any,
) -> int:
    row_inst_id = str(row.get("instId") or row.get("inst_id") or "").strip().upper()
    if row_inst_id and row_inst_id != str(getattr(group, "inst_id", "") or "").strip().upper():
        return -1
    score = 0
    if row_inst_id:
        score += 20
    row_side = _dashboard_position_history_side(row)
    if row_side and row_side == str(getattr(group, "side", "") or "").lower().strip():
        score += 15
    row_closed_qty = _safe_float(row.get("closeTotalPos"), 0.0) or 0.0
    group_closed_qty = _safe_float(getattr(group, "closed_quantity", None), 0.0) or 0.0
    if row_closed_qty > 0 and group_closed_qty > 0:
        denominator = max(abs(row_closed_qty), abs(group_closed_qty), 1e-12)
        if abs(row_closed_qty - group_closed_qty) / denominator <= 0.02:
            score += 30
    row_opened = _dashboard_ms_datetime(row.get("cTime") or row.get("createdTime"))
    group_opened = _as_utc_datetime(getattr(group, "opened_at", None))
    if row_opened and group_opened:
        delta = abs((row_opened - group_opened).total_seconds())
        if delta <= 300:
            score += max(0, 20 - int(delta // 30))
    row_updated = _dashboard_ms_datetime(row.get("uTime") or row.get("updatedTime"))
    group_closed = _as_utc_datetime(getattr(group, "closed_at", None))
    if row_updated and group_closed:
        delta = abs((row_updated - group_closed).total_seconds())
        if delta <= 3600:
            score += max(0, 20 - int(delta // 180))
    return score


def _dashboard_position_history_best_local_group(
    row: dict[str, Any], groups: list[Any]
) -> Any | None:
    scored = [
        (score, group)
        for group in groups
        if (score := _dashboard_position_history_match_score(row, group)) >= 0
    ]
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    if scored[0][0] <= 0:
        return None
    return scored[0][1]


def _dashboard_linked_fill_unit_sums(
    fills: list[dict[str, Any]],
    order_ids: set[str],
) -> tuple[float, float]:
    base_quantity = 0.0
    contracts = 0.0
    for fill in fills:
        if not isinstance(fill, dict):
            continue
        order_id = str(fill.get("order_id") or "").strip()
        if order_ids and order_id not in order_ids:
            continue
        base_quantity += abs(_safe_float(fill.get("quantity"), 0.0) or 0.0)
        contracts += abs(_safe_float(fill.get("contracts"), 0.0) or 0.0)
    return base_quantity, contracts


def _dashboard_position_history_quantity_in_base_units(
    raw_quantity: Any,
    payload: dict[str, Any],
    *,
    order_id_key: str,
    fallback: Any,
) -> float:
    raw = _safe_float(raw_quantity, None)
    fallback_value = _safe_float(fallback, 0.0) or 0.0
    if raw is None or raw <= 0:
        return fallback_value
    linked_fills = payload.get("linked_fills") if isinstance(payload, dict) else []
    linked_fills = linked_fills if isinstance(linked_fills, list) else []
    order_ids = {str(item or "").strip() for item in payload.get(order_id_key, []) or []}
    base_quantity, contracts = _dashboard_linked_fill_unit_sums(linked_fills, order_ids)
    if base_quantity > 0:
        denominator = max(abs(raw), abs(base_quantity), 1e-12)
        if abs(raw - base_quantity) / denominator <= 0.02:
            return base_quantity
    if contracts > 0:
        denominator = max(abs(raw), abs(contracts), 1e-12)
        if abs(raw - contracts) / denominator <= 0.02:
            return base_quantity if base_quantity > 0 else fallback_value or raw
    if fallback_value > 0:
        denominator = max(abs(raw), abs(fallback_value), 1e-12)
        if abs(raw - fallback_value) / denominator <= 0.02:
            return fallback_value
    return raw


def _dashboard_position_history_status_label(status: str) -> str:
    close_type = "1" if status == "partial" else "2"
    return _dashboard_position_history_close_status({"type": close_type})[1]


def _dashboard_position_history_inferred_side(row: dict[str, Any]) -> str:
    explicit = _dashboard_position_history_side(row)
    if explicit:
        return explicit
    open_price = _safe_float(row.get("openAvgPx"), 0.0) or 0.0
    close_price = _safe_float(row.get("closeAvgPx"), 0.0) or 0.0
    pnl = _safe_float(row.get("pnl"), None)
    if pnl is None:
        pnl = _safe_float(row.get("realizedPnl"), None)
    if open_price <= 0 or close_price <= 0 or pnl is None or abs(close_price - open_price) <= 1e-12:
        return ""
    return "long" if (close_price > open_price) == (pnl >= 0) else "short"


def _dashboard_position_history_local_side(
    row: dict[str, Any],
    local_groups: list[Any],
    closed_rows: list[Any],
) -> str:
    explicit = _dashboard_position_history_side(row)
    if explicit:
        return explicit
    matched = _dashboard_position_history_best_local_group(row, local_groups)
    if matched is not None:
        side = str(getattr(matched, "side", "") or "").lower().strip()
        if side in {"long", "short"}:
            return side
    inst_id = str(row.get("instId") or row.get("inst_id") or "").strip().upper()
    pos_id = str(row.get("posId") or row.get("pos_id") or "").strip()
    opened_at = _dashboard_ms_datetime(row.get("cTime") or row.get("createdTime"))
    updated_at = _dashboard_ms_datetime(row.get("uTime") or row.get("updatedTime"))
    candidates: list[tuple[int, str]] = []
    for position in closed_rows:
        position_inst_id = (
            str(getattr(position, "okx_inst_id", "") or "").strip().upper()
            or okx_inst_id_from_symbol(getattr(position, "symbol", None))
            or ""
        )
        if inst_id and position_inst_id and position_inst_id != inst_id:
            continue
        score = 0
        if pos_id and str(getattr(position, "okx_pos_id", "") or "").strip() == pos_id:
            score += 20
        position_opened = _as_utc_datetime(getattr(position, "created_at", None))
        if opened_at and position_opened:
            delta = abs((opened_at - position_opened).total_seconds())
            if delta <= 1800:
                score += max(0, 10 - int(delta // 180))
        position_closed = _as_utc_datetime(getattr(position, "closed_at", None))
        if updated_at and position_closed:
            delta = abs((updated_at - position_closed).total_seconds())
            if delta <= 3600:
                score += max(0, 10 - int(delta // 360))
        side = str(getattr(position, "side", "") or "").lower().strip()
        if score > 0 and side in {"long", "short"}:
            candidates.append((score, side))
    if not candidates:
        return _dashboard_position_history_inferred_side(row)
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _dashboard_order_time(order: Any) -> datetime | None:
    return _as_utc_datetime(getattr(order, "filled_at", None)) or _as_utc_datetime(
        getattr(order, "created_at", None)
    )


def _dashboard_order_raw_fills(order: Any) -> dict[str, Any]:
    raw = getattr(order, "okx_raw_fills", None)
    return raw if isinstance(raw, dict) else {}


def _dashboard_order_stored_base_quantity(order: Any) -> float:
    raw = _dashboard_order_raw_fills(order)
    for key in ("base_quantity", "baseQuantity", "fill_base_quantity"):
        value = _safe_float(raw.get(key), None)
        if value is not None and abs(value) > 0:
            return abs(value)
    return abs(_safe_float(getattr(order, "quantity", None), 0.0) or 0.0)


def _dashboard_order_base_quantity(
    order: Any,
    *,
    contract_size: float | None = None,
) -> float:
    """Return base units, preferring current OKX contracts when a spec is known.

    Older cached fill facts can contain a stale ``contract_size`` (for example
    after an OKX instrument changed its contract value).  The contract count is
    the exchange-native fact; convert it with the official row's current spec
    before falling back to the stored base quantity.
    """
    contracts = _dashboard_order_contracts(order)
    if contract_size is not None and contract_size > 0 and contracts > 0:
        return abs(contracts * contract_size)
    return _dashboard_order_stored_base_quantity(order)


def _dashboard_order_contracts(order: Any) -> float:
    value = _safe_float(getattr(order, "okx_fill_contracts", None), None)
    if value is not None and abs(value) > 0:
        return abs(value)
    raw = _dashboard_order_raw_fills(order)
    for key in ("contracts", "fillSz", "fill_size"):
        value = _safe_float(raw.get(key), None)
        if value is not None and abs(value) > 0:
            return abs(value)
    contract_size = _safe_float(raw.get("contract_size"), 0.0) or 0.0
    base_quantity = _dashboard_order_stored_base_quantity(order)
    if contract_size > 0 and base_quantity > 0:
        return abs(base_quantity / contract_size)
    return base_quantity


def _dashboard_order_fee_abs(order: Any) -> float:
    raw = _dashboard_order_raw_fills(order)
    value = _safe_float(raw.get("fee_abs"), None)
    if value is None:
        value = _safe_float(getattr(order, "fee", None), 0.0) or 0.0
    return abs(value)


def _dashboard_order_fill_pnl(order: Any) -> float | None:
    value = _safe_float(getattr(order, "okx_fill_pnl", None), None)
    if value is not None:
        return value
    raw = _dashboard_order_raw_fills(order)
    for key in ("fill_pnl", "fillPnl", "pnl"):
        value = _safe_float(raw.get(key), None)
        if value is not None:
            return value
    return None


def _dashboard_order_price(order: Any) -> float:
    raw = _dashboard_order_raw_fills(order)
    value = _safe_float(raw.get("avg_price"), None)
    if value is None:
        value = _safe_float(raw.get("fillPx"), None)
    if value is None:
        value = _safe_float(getattr(order, "price", None), 0.0)
    return value or 0.0


def _dashboard_order_inst_id(order: Any) -> str:
    raw = _dashboard_order_raw_fills(order)
    return (
        str(getattr(order, "okx_inst_id", "") or "").strip().upper()
        or str(raw.get("inst_id") or raw.get("instId") or "").strip().upper()
        or okx_inst_id_from_symbol(getattr(order, "symbol", None))
        or ""
    )


def _dashboard_order_okx_confirmed(order: Any) -> bool:
    return str(getattr(order, "okx_sync_status", "") or "").strip() in (
        _DASHBOARD_OKX_CONFIRMED_ORDER_STATUSES
    )


def _dashboard_order_matches_position_history_window(
    order: Any,
    *,
    inst_id: str,
    opened_at: datetime | None,
    updated_at: datetime | None,
) -> bool:
    order_inst_id = _dashboard_order_inst_id(order)
    if inst_id and order_inst_id and order_inst_id != inst_id:
        return False
    if not _dashboard_order_okx_confirmed(order):
        return False
    order_time = _dashboard_order_time(order)
    if order_time is None:
        return False
    window = timedelta(seconds=_DASHBOARD_POSITION_HISTORY_ORDER_WINDOW_SECONDS)
    if opened_at and order_time < opened_at - window:
        return False
    if updated_at and order_time > updated_at + window:
        return False
    return True


def _dashboard_quantities_match(
    left: float,
    right: float,
    *,
    tolerance_ratio: float = 0.02,
) -> bool:
    if left <= 0 or right <= 0:
        return False
    denominator = max(abs(left), abs(right), 1e-12)
    return abs(left - right) / denominator <= tolerance_ratio


def _dashboard_best_quantity_subset(
    orders: list[Any],
    target: float,
    quantity_getter: Callable[[Any], float],
) -> tuple[list[Any], bool]:
    if target <= 0 or not orders:
        return (orders, False)
    ordered = sorted(
        [order for order in orders if quantity_getter(order) > 0],
        key=lambda order: _dashboard_order_time(order) or datetime.max.replace(tzinfo=UTC),
    )
    total = sum(quantity_getter(order) for order in ordered)
    if _dashboard_quantities_match(total, target):
        return (ordered, True)
    if len(ordered) <= 18:
        best_subset: list[Any] = []
        best_delta = float("inf")

        def visit(index: int, current: list[Any], quantity: float) -> None:
            nonlocal best_subset, best_delta
            if quantity > target * 1.03:
                return
            if index >= len(ordered):
                delta = abs(quantity - target)
                if delta < best_delta:
                    best_subset = list(current)
                    best_delta = delta
                return
            order = ordered[index]
            current.append(order)
            visit(index + 1, current, quantity + quantity_getter(order))
            current.pop()
            visit(index + 1, current, quantity)

        visit(0, [], 0.0)
        best_quantity = sum(quantity_getter(order) for order in best_subset)
        if _dashboard_quantities_match(best_quantity, target):
            return (
                sorted(
                    best_subset,
                    key=lambda order: (
                        _dashboard_order_time(order) or datetime.max.replace(tzinfo=UTC)
                    ),
                ),
                True,
            )
    selected: list[Any] = []
    quantity = 0.0
    for order in ordered:
        order_quantity = quantity_getter(order)
        if quantity + order_quantity > target * 1.03 and selected:
            break
        selected.append(order)
        quantity += order_quantity
        if quantity >= target * 0.98:
            break
    return (selected or ordered, _dashboard_quantities_match(quantity, target))


def _dashboard_select_orders_by_official_quantity(
    orders: list[Any],
    target: float,
    *,
    contract_size: float | None = None,
    history_row: dict[str, Any] | None = None,
    lifecycle_role: str = "",
) -> tuple[list[Any], str]:
    def base_quantity_getter(order: Any) -> float:
        if history_row is not None and lifecycle_role:
            return _dashboard_order_base_quantity_for_history(
                history_row,
                lifecycle_role,
                order,
                contract_size=contract_size,
            )
        return _dashboard_order_base_quantity(
            order,
            contract_size=contract_size,
        )

    def contracts_getter(order: Any) -> float:
        if history_row is not None and lifecycle_role:
            return _dashboard_order_contracts_for_history(
                history_row,
                lifecycle_role,
                order,
            )
        return _dashboard_order_contracts(order)

    selected, matched = _dashboard_best_quantity_subset(
        orders,
        target,
        base_quantity_getter,
    )
    if matched:
        return selected, "base_quantity"
    selected, matched = _dashboard_best_quantity_subset(
        orders,
        target,
        contracts_getter,
    )
    if matched:
        return selected, "contracts"
    return selected, "unmatched"


def _dashboard_orders_match_official_quantity(
    orders: list[Any],
    target: float,
    *,
    contract_size: float | None = None,
    history_row: dict[str, Any] | None = None,
    lifecycle_role: str = "",
) -> bool:
    if target <= 0:
        return True
    return any(
        _dashboard_quantities_match(
            sum(quantity_getter(order) for order in orders),
            target,
        )
        for quantity_getter in (
            (
                lambda order: _dashboard_order_contracts_for_history(
                    history_row,
                    lifecycle_role,
                    order,
                )
            )
            if history_row is not None and lifecycle_role
            else _dashboard_order_contracts,
            (
                lambda order: _dashboard_order_base_quantity_for_history(
                    history_row,
                    lifecycle_role,
                    order,
                    contract_size=contract_size,
                )
            )
            if history_row is not None and lifecycle_role
            else lambda order: _dashboard_order_base_quantity(
                order,
                contract_size=contract_size,
            ),
        )
    )


def _dashboard_order_lifecycle_allocation(
    row: dict[str, Any] | None,
    lifecycle_role: str,
    order: Any,
) -> tuple[dict[str, Any] | None, str | None]:
    order_id = str(getattr(order, "exchange_order_id", "") or "").strip()
    order_contracts = _dashboard_order_contracts(order)
    return lifecycle_order_allocation(
        row,
        role=lifecycle_role,
        order_id=order_id,
        order_contracts=order_contracts if order_contracts > 0 else None,
    )


def _dashboard_order_contracts_for_history(
    row: dict[str, Any] | None,
    lifecycle_role: str,
    order: Any,
) -> float:
    allocation, _error = _dashboard_order_lifecycle_allocation(
        row,
        lifecycle_role,
        order,
    )
    if allocation is not None:
        return float(allocation["allocated_contracts"])
    return _dashboard_order_contracts(order)


def _dashboard_order_base_quantity_for_history(
    row: dict[str, Any] | None,
    lifecycle_role: str,
    order: Any,
    *,
    contract_size: float | None,
) -> float:
    allocation, _error = _dashboard_order_lifecycle_allocation(
        row,
        lifecycle_role,
        order,
    )
    if allocation is not None:
        if contract_size is not None and contract_size > 0:
            return float(allocation["allocated_contracts"]) * contract_size
        return _dashboard_order_base_quantity(order) * float(allocation["allocation_ratio"])
    return _dashboard_order_base_quantity(order, contract_size=contract_size)


def _dashboard_order_fee_for_history(
    row: dict[str, Any] | None,
    lifecycle_role: str,
    order: Any,
) -> float:
    allocation, _error = _dashboard_order_lifecycle_allocation(
        row,
        lifecycle_role,
        order,
    )
    ratio = float(allocation["allocation_ratio"]) if allocation is not None else 1.0
    return _dashboard_order_fee_abs(order) * ratio


def _dashboard_order_fill_pnl_for_history(
    row: dict[str, Any] | None,
    lifecycle_role: str,
    order: Any,
) -> float | None:
    fill_pnl = _dashboard_order_fill_pnl(order)
    allocation, _error = _dashboard_order_lifecycle_allocation(
        row,
        lifecycle_role,
        order,
    )
    if allocation is not None and fill_pnl is not None and lifecycle_role == "entry":
        return 0.0
    return fill_pnl


def _dashboard_linked_fill_from_order(
    order: Any,
    *,
    history_row: dict[str, Any] | None = None,
    lifecycle_role: str = "",
    contract_size: float | None = None,
) -> dict[str, Any]:
    raw = _dashboard_order_raw_fills(order)
    order_time = _dashboard_order_time(order)
    effective_contract_size = (
        contract_size
        if contract_size is not None and contract_size > 0
        else _safe_float(raw.get("contract_size"), 1.0) or 1.0
    )
    allocation, allocation_error = _dashboard_order_lifecycle_allocation(
        history_row,
        lifecycle_role,
        order,
    )
    return {
        "side": str(getattr(order, "side", "") or "").lower(),
        "quantity": _dashboard_order_base_quantity_for_history(
            history_row,
            lifecycle_role,
            order,
            contract_size=contract_size,
        ),
        "contracts": _dashboard_order_contracts_for_history(
            history_row,
            lifecycle_role,
            order,
        ),
        "contract_size": effective_contract_size,
        "price": _dashboard_order_price(order),
        "pnl": _dashboard_order_fill_pnl_for_history(
            history_row,
            lifecycle_role,
            order,
        ),
        "pnl_pct": None,
        "fee": _dashboard_order_fee_for_history(
            history_row,
            lifecycle_role,
            order,
        ),
        "order_id": str(getattr(order, "exchange_order_id", "") or "").strip(),
        "trade_id": str(getattr(order, "okx_trade_ids", "") or "").strip(),
        "filled_at": order_time.isoformat() if order_time else None,
        "okx_confirmed": _dashboard_order_okx_confirmed(order),
        "source": (
            "okx_order_fact_cache_lifecycle_allocated"
            if allocation is not None
            else "okx_order_fact_cache"
        ),
        "lifecycle_role": lifecycle_role or None,
        "lifecycle_order_allocation": allocation,
        "lifecycle_order_allocation_error": allocation_error,
    }


def _dashboard_order_ids(orders: list[Any]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for order in sorted(
        orders,
        key=lambda item: _dashboard_order_time(item) or datetime.max.replace(tzinfo=UTC),
    ):
        order_id = str(getattr(order, "exchange_order_id", "") or "").strip()
        if order_id and order_id not in seen:
            result.append(order_id)
            seen.add(order_id)
    return result


def _dashboard_position_history_matching_position_ids(
    row: dict[str, Any],
    closed_rows: list[Any],
    *,
    side: str,
) -> list[int]:
    inst_id = str(row.get("instId") or row.get("inst_id") or "").strip().upper()
    pos_id = str(row.get("posId") or row.get("pos_id") or "").strip()
    opened_at = _dashboard_ms_datetime(row.get("cTime") or row.get("createdTime"))
    updated_at = _dashboard_ms_datetime(row.get("uTime") or row.get("updatedTime"))
    result: list[int] = []
    window = timedelta(seconds=_DASHBOARD_POSITION_HISTORY_ORDER_WINDOW_SECONDS)
    for position in closed_rows:
        row_id = getattr(position, "id", None)
        if row_id is None:
            continue
        position_inst_id = (
            str(getattr(position, "okx_inst_id", "") or "").strip().upper()
            or okx_inst_id_from_symbol(getattr(position, "symbol", None))
            or ""
        )
        if inst_id and position_inst_id and position_inst_id != inst_id:
            continue
        position_side = str(getattr(position, "side", "") or "").lower().strip()
        if side and position_side and position_side != side:
            continue
        position_opened = _as_utc_datetime(getattr(position, "created_at", None))
        position_closed = _as_utc_datetime(getattr(position, "closed_at", None))
        if pos_id and str(getattr(position, "okx_pos_id", "") or "").strip() == pos_id:
            if opened_at and position_opened and abs(position_opened - opened_at) > window:
                continue
            if opened_at and position_opened:
                result.append(int(row_id))
                continue
            if updated_at and position_closed and abs(position_closed - updated_at) > window:
                continue
            result.append(int(row_id))
            continue
        if opened_at and position_opened and abs(position_opened - opened_at) > window:
            continue
        if updated_at and position_closed and abs(position_closed - updated_at) > window:
            continue
        if position_opened or position_closed:
            result.append(int(row_id))
    return sorted(set(result))


def _dashboard_position_history_order_payload(
    row: dict[str, Any],
    *,
    side: str,
    order_rows: list[Any],
    order_index: dict[str, list[tuple[int, Any]]] | None = None,
) -> dict[str, Any]:
    inst_id = str(row.get("instId") or row.get("inst_id") or "").strip().upper()
    opened_at = _dashboard_ms_datetime(row.get("cTime") or row.get("createdTime"))
    updated_at = _dashboard_ms_datetime(row.get("uTime") or row.get("updatedTime"))
    raw_close_quantity = _safe_float(row.get("closeTotalPos"), 0.0) or 0.0
    raw_max_quantity = _safe_float(row.get("openMaxPos"), 0.0) or 0.0
    entry_target_quantity = _dashboard_position_history_entry_target(row)
    contract_size = _dashboard_position_history_contract_size(row)
    entry_side = "sell" if side == "short" else "buy" if side == "long" else ""
    close_side = "buy" if side == "short" else "sell" if side == "long" else ""
    candidates = _dashboard_dedupe_orders_by_exchange_id(
        [
            order
            for order in order_rows
            if _dashboard_order_matches_position_history_window(
                order,
                inst_id=inst_id,
                opened_at=opened_at,
                updated_at=updated_at,
            )
        ]
    )
    entry_candidates = [
        order
        for order in candidates
        if not entry_side or str(getattr(order, "side", "") or "").lower() == entry_side
    ]
    close_candidates = [
        order
        for order in candidates
        if (not close_side or str(getattr(order, "side", "") or "").lower() == close_side)
        and (_dashboard_order_fill_pnl(order) is not None or _dashboard_order_raw_fills(order))
    ]
    hinted_entry_ids = _dashboard_split_exchange_order_ids(row.get("_dashboard_entry_order_ids"))
    hinted_close_ids = _dashboard_split_exchange_order_ids(row.get("_dashboard_close_order_ids"))
    hinted_linked_ids = _dashboard_split_exchange_order_ids(row.get("_dashboard_linked_order_ids"))
    if hinted_entry_ids or hinted_close_ids or hinted_linked_ids:
        entry_candidate_ids = set(_dashboard_order_ids(entry_candidates))
        close_candidate_ids = set(_dashboard_order_ids(close_candidates))
        selected_entries = _dashboard_orders_by_exchange_ids(
            order_rows,
            hinted_entry_ids or (hinted_linked_ids - hinted_close_ids),
            order_index=order_index,
        )
        selected_closes = _dashboard_orders_by_exchange_ids(
            order_rows,
            hinted_close_ids or (hinted_linked_ids - hinted_entry_ids),
            order_index=order_index,
        )
        selected_entries = [
            order
            for order in selected_entries
            if str(getattr(order, "exchange_order_id", "") or "").strip() in entry_candidate_ids
        ]
        selected_closes = [
            order
            for order in selected_closes
            if str(getattr(order, "exchange_order_id", "") or "").strip() in close_candidate_ids
        ]
        if not selected_entries and not selected_closes and hinted_linked_ids:
            hinted_orders = _dashboard_orders_by_exchange_ids(
                order_rows, hinted_linked_ids, order_index=order_index
            )
            selected_entries = [
                order
                for order in hinted_orders
                if not entry_side or str(getattr(order, "side", "") or "").lower() == entry_side
            ]
            selected_closes = [
                order
                for order in hinted_orders
                if not close_side or str(getattr(order, "side", "") or "").lower() == close_side
            ]
        selected_entries, entry_augmented = _dashboard_augment_orders_to_official_quantity(
            selected_entries,
            entry_candidates,
            entry_target_quantity,
            contract_size=contract_size,
            history_row=row,
            lifecycle_role="entry",
        )
        selected_closes, close_augmented = _dashboard_augment_orders_to_official_quantity(
            selected_closes,
            close_candidates,
            raw_close_quantity,
            contract_size=contract_size,
            history_row=row,
            lifecycle_role="close",
        )
        entry_recomputed = False
        if not _dashboard_orders_match_official_quantity(
            selected_entries,
            entry_target_quantity,
            contract_size=contract_size,
            history_row=row,
            lifecycle_role="entry",
        ):
            recomputed_entries, recomputed_source = _dashboard_select_orders_by_official_quantity(
                entry_candidates,
                entry_target_quantity,
                contract_size=contract_size,
                history_row=row,
                lifecycle_role="entry",
            )
            if recomputed_source != "unmatched":
                selected_entries = recomputed_entries
                entry_recomputed = True
        close_recomputed = False
        if not _dashboard_orders_match_official_quantity(
            selected_closes,
            raw_close_quantity,
            contract_size=contract_size,
            history_row=row,
            lifecycle_role="close",
        ):
            recomputed_closes, recomputed_source = _dashboard_select_orders_by_official_quantity(
                close_candidates,
                raw_close_quantity,
                contract_size=contract_size,
                history_row=row,
                lifecycle_role="close",
            )
            if recomputed_source != "unmatched":
                selected_closes = recomputed_closes
                close_recomputed = True
        return _dashboard_position_history_order_payload_from_selected(
            row,
            selected_entries=selected_entries,
            selected_closes=selected_closes,
            raw_close_quantity=raw_close_quantity,
            raw_max_quantity=raw_max_quantity,
            entry_match_source=(
                "confirmed_fills_recomputed"
                if entry_recomputed
                else "persisted_order_ids_plus_confirmed_fills"
                if entry_augmented
                else "persisted_order_ids"
                if selected_entries
                else "persisted_order_ids_missing"
            ),
            close_match_source=(
                "confirmed_fills_recomputed"
                if close_recomputed
                else "persisted_order_ids_plus_confirmed_fills"
                if close_augmented
                else "persisted_order_ids"
                if selected_closes
                else "persisted_order_ids_missing"
            ),
        )
    selected_closes, close_match_source = _dashboard_select_orders_by_official_quantity(
        close_candidates,
        raw_close_quantity,
        contract_size=contract_size,
        history_row=row,
        lifecycle_role="close",
    )
    entry_match_source = "unmatched"
    if entry_target_quantity > 0:
        selected_entries, entry_match_source = _dashboard_select_orders_by_official_quantity(
            entry_candidates,
            entry_target_quantity,
            contract_size=contract_size,
            history_row=row,
            lifecycle_role="entry",
        )
    else:
        first_close_at = min(
            (
                _dashboard_order_time(order)
                for order in selected_closes
                if _dashboard_order_time(order)
            ),
            default=None,
        )
        selected_entries = [
            order
            for order in entry_candidates
            if first_close_at is None
            or (
                (order_time := _dashboard_order_time(order)) is not None
                and order_time <= first_close_at
            )
        ]
    return _dashboard_position_history_order_payload_from_selected(
        row,
        selected_entries=selected_entries,
        selected_closes=selected_closes,
        raw_close_quantity=raw_close_quantity,
        raw_max_quantity=raw_max_quantity,
        entry_match_source=entry_match_source,
        close_match_source=close_match_source,
    )


def _dashboard_order_exchange_id_index(
    order_rows: list[Any],
) -> dict[str, list[tuple[int, Any]]]:
    index: dict[str, list[tuple[int, Any]]] = {}
    for position, order in enumerate(order_rows):
        for order_id in _dashboard_split_exchange_order_ids(
            getattr(order, "exchange_order_id", None)
        ):
            index.setdefault(order_id, []).append((position, order))
    return index


def _dashboard_orders_by_exchange_ids(
    order_rows: list[Any],
    order_ids: set[str],
    *,
    order_index: dict[str, list[tuple[int, Any]]] | None = None,
) -> list[Any]:
    if not order_ids:
        return []
    if order_index is None:
        matches = [
            order
            for order in order_rows
            if _dashboard_split_exchange_order_ids(getattr(order, "exchange_order_id", None))
            & order_ids
        ]
    else:
        # Preserve source order for equal-time/quality facts, including aliases.
        indexed = {
            position: order
            for order_id in order_ids
            for position, order in order_index.get(order_id, [])
        }
        matches = [indexed[position] for position in sorted(indexed)]
    return sorted(
        _dashboard_dedupe_orders_by_exchange_id(matches),
        key=lambda order: _dashboard_order_time(order) or datetime.max.replace(tzinfo=UTC),
    )


def _dashboard_dedupe_orders_by_exchange_id(orders: list[Any]) -> list[Any]:
    """Prevent duplicate local cache rows from double-counting one OKX order."""
    selected: dict[str, Any] = {}
    anonymous: list[Any] = []
    for order in orders:
        order_ids = _dashboard_split_exchange_order_ids(getattr(order, "exchange_order_id", None))
        if not order_ids:
            anonymous.append(order)
            continue
        for order_id in order_ids:
            current = selected.get(order_id)
            if current is None or _dashboard_order_fact_quality(
                order
            ) > _dashboard_order_fact_quality(current):
                selected[order_id] = order
    return [*anonymous, *selected.values()]


def _dashboard_order_fact_quality(order: Any) -> tuple[int, int, int, int, int]:
    raw = _dashboard_order_raw_fills(order)
    rows = raw.get("rows") if isinstance(raw.get("rows"), list) else []
    return (
        int(_dashboard_order_okx_confirmed(order)),
        int(bool(raw.get("fills_history_confirmed"))),
        len(rows),
        int(_dashboard_order_fill_pnl(order) is not None),
        int(bool(getattr(order, "decision_id", None))),
    )


def _dashboard_augment_orders_to_official_quantity(
    selected_orders: list[Any],
    candidates: list[Any],
    official_quantity: float,
    *,
    contract_size: float | None = None,
    history_row: dict[str, Any] | None = None,
    lifecycle_role: str = "",
) -> tuple[list[Any], bool]:
    """Fill missing persisted links with confirmed orders from the same lifecycle window."""

    selected = list(selected_orders)
    if official_quantity <= 0:
        return selected, False
    selected_ids = {
        str(getattr(order, "exchange_order_id", "") or "").strip() for order in selected
    }
    extras = [
        order
        for order in candidates
        if str(getattr(order, "exchange_order_id", "") or "").strip() not in selected_ids
    ]

    def contracts_getter(order: Any) -> float:
        if history_row is not None and lifecycle_role:
            return _dashboard_order_contracts_for_history(
                history_row,
                lifecycle_role,
                order,
            )
        return _dashboard_order_contracts(order)

    def base_quantity_getter(order: Any) -> float:
        if history_row is not None and lifecycle_role:
            return _dashboard_order_base_quantity_for_history(
                history_row,
                lifecycle_role,
                order,
                contract_size=contract_size,
            )
        return _dashboard_order_base_quantity(
            order,
            contract_size=contract_size,
        )

    quantity_getters = (contracts_getter, base_quantity_getter)
    for quantity_getter in quantity_getters:
        selected_quantity = sum(quantity_getter(order) for order in selected)
        if _dashboard_quantities_match(selected_quantity, official_quantity):
            return selected, False
        remaining = official_quantity - selected_quantity
        if remaining <= 0:
            continue
        supplement, matched = _dashboard_best_quantity_subset(
            extras,
            remaining,
            quantity_getter,
        )
        if not matched:
            continue
        combined = sorted(
            [*selected, *supplement],
            key=lambda order: _dashboard_order_time(order) or datetime.max.replace(tzinfo=UTC),
        )
        if _dashboard_quantities_match(
            sum(quantity_getter(order) for order in combined),
            official_quantity,
        ):
            return combined, True
    return selected, False


def _dashboard_position_history_order_payload_from_selected(
    row: dict[str, Any],
    *,
    selected_entries: list[Any],
    selected_closes: list[Any],
    raw_close_quantity: float,
    raw_max_quantity: float,
    entry_match_source: str,
    close_match_source: str,
) -> dict[str, Any]:
    contract_size = _dashboard_position_history_contract_size(row)
    entry_target_contracts = _dashboard_position_history_entry_target(row)
    close_base_quantity = sum(
        _dashboard_order_base_quantity_for_history(
            row,
            "close",
            order,
            contract_size=contract_size,
        )
        for order in selected_closes
    )
    close_contracts = sum(
        _dashboard_order_contracts_for_history(row, "close", order) for order in selected_closes
    )
    entry_base_quantity = sum(
        _dashboard_order_base_quantity_for_history(
            row,
            "entry",
            order,
            contract_size=contract_size,
        )
        for order in selected_entries
    )
    entry_contracts = sum(
        _dashboard_order_contracts_for_history(row, "entry", order) for order in selected_entries
    )
    raw_close_base_quantity = (
        raw_close_quantity * contract_size if contract_size is not None else raw_close_quantity
    )
    entry_target_base_quantity = (
        entry_target_contracts * contract_size
        if contract_size is not None
        else entry_target_contracts
    )
    close_base_matches = bool(
        close_base_quantity > 0
        and _dashboard_quantities_match(close_base_quantity, raw_close_base_quantity)
    )
    close_contracts_match = bool(
        close_contracts > 0 and _dashboard_quantities_match(close_contracts, raw_close_quantity)
    )
    entry_base_matches = bool(
        entry_base_quantity > 0
        and _dashboard_quantities_match(entry_base_quantity, entry_target_base_quantity)
    )
    entry_contracts_match = bool(
        entry_contracts > 0 and _dashboard_quantities_match(entry_contracts, entry_target_contracts)
    )
    close_quantity = raw_close_base_quantity
    if close_base_matches:
        close_quantity = close_base_quantity
    elif close_contracts_match:
        close_quantity = close_base_quantity or raw_close_base_quantity
    raw_max_base_quantity = (
        raw_max_quantity * contract_size if contract_size is not None else raw_max_quantity
    )
    max_quantity = raw_max_base_quantity or entry_base_quantity or close_quantity
    if raw_max_quantity > 0:
        max_quantity = raw_max_base_quantity
    elif entry_base_quantity > 0:
        max_quantity = max(entry_base_quantity, close_quantity)
    linked_order_roles = sorted(
        [
            *(("entry", order) for order in selected_entries),
            *(("close", order) for order in selected_closes),
        ],
        key=lambda item: _dashboard_order_time(item[1]) or datetime.max.replace(tzinfo=UTC),
    )
    return {
        "entry_order_ids": _dashboard_order_ids(selected_entries),
        "close_order_ids": _dashboard_order_ids(selected_closes),
        "linked_fills": [
            _dashboard_linked_fill_from_order(
                order,
                history_row=row,
                lifecycle_role=lifecycle_role,
                contract_size=contract_size,
            )
            for lifecycle_role, order in linked_order_roles
        ],
        **_dashboard_position_close_origin(row, selected_closes),
        "close_quantity": close_quantity,
        "max_quantity": max_quantity,
        "entry_fee": sum(
            _dashboard_order_fee_for_history(row, "entry", order) for order in selected_entries
        ),
        "close_fee": sum(
            _dashboard_order_fee_for_history(row, "close", order) for order in selected_closes
        ),
        "close_fill_pnl": sum(
            _dashboard_order_fill_pnl_for_history(row, "close", order) or 0.0
            for order in selected_closes
        ),
        "entry_match_source": entry_match_source,
        "close_match_source": close_match_source,
        "entry_quantity_matched": bool(
            entry_target_contracts <= 0 or entry_base_matches or entry_contracts_match
        ),
        "close_quantity_matched": bool(
            raw_close_quantity <= 0 or close_base_matches or close_contracts_match
        ),
    }


def _dashboard_position_history_contract_size(row: dict[str, Any]) -> float | None:
    spec = row.get("_bb_contract_spec")
    if not isinstance(spec, dict):
        return None
    contract_value = _safe_float(spec.get("ctVal") or spec.get("contract_size"), 0.0) or 0.0
    contract_multiplier = _safe_float(spec.get("ctMult"), 1.0) or 1.0
    contract_size = abs(contract_value * contract_multiplier)
    return contract_size if contract_size > 0 else None


def _dashboard_position_history_official_rows_as_groups_legacy(
    rows: list[dict[str, Any]],
    local_groups: list[Any],
    *,
    mode: str | None,
) -> list[dict[str, Any]]:
    official_groups: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        inst_id = str(row.get("instId") or row.get("inst_id") or "").strip().upper()
        symbol = symbol_from_okx_inst_id(inst_id) or normalize_trading_symbol(inst_id)
        if not symbol:
            continue
        matched = _dashboard_position_history_best_local_group(row, local_groups)
        payload = (
            matched.as_dict(include_fills=True)
            if matched is not None and hasattr(matched, "as_dict")
            else {}
        )
        status, status_label = _dashboard_position_history_close_status(row)
        if status == "full" and str(payload.get("close_status") or "") == "partial":
            status, status_label = "partial", "部分平仓"
        opened_at = _dashboard_ms_datetime(row.get("cTime") or row.get("createdTime"))
        updated_at = _dashboard_ms_datetime(row.get("uTime") or row.get("updatedTime"))
        closed_at = updated_at
        close_quantity = _dashboard_position_history_quantity_in_base_units(
            row.get("closeTotalPos"),
            payload,
            order_id_key="close_order_ids",
            fallback=payload.get("closed_quantity") or payload.get("quantity"),
        )
        max_quantity = _dashboard_position_history_quantity_in_base_units(
            row.get("openMaxPos"),
            payload,
            order_id_key="entry_order_ids",
            fallback=payload.get("max_position_quantity") or close_quantity,
        )
        realized_pnl = _safe_float(row.get("realizedPnl"), 0.0) or 0.0
        pnl_ratio = _safe_float(row.get("pnlRatio"), None)
        if pnl_ratio is not None:
            pnl_ratio *= 100.0
        payload.update(
            {
                "id": _dashboard_position_history_group_id(row, mode),
                "group_id": _dashboard_position_history_group_id(row, mode),
                "is_open": False,
                "symbol": symbol,
                "okx_inst_id": inst_id,
                "okx_pos_id": str(row.get("posId") or row.get("pos_id") or "").strip(),
                "side": _dashboard_position_history_side(row)
                or str(payload.get("side") or "").lower(),
                "leverage": _safe_float(row.get("lever"), payload.get("leverage", 1.0)) or 1.0,
                "position_status": status_label,
                "close_status": status,
                "close_status_label": status_label,
                "quantity": close_quantity,
                "max_position_quantity": max_quantity,
                "closed_quantity": close_quantity,
                "entry_price": _safe_float(row.get("openAvgPx"), payload.get("entry_price", 0.0))
                or 0.0,
                "current_price": _safe_float(
                    row.get("closeAvgPx"), payload.get("current_price", 0.0)
                )
                or 0.0,
                "average_entry_price": _safe_float(
                    row.get("openAvgPx"),
                    payload.get("average_entry_price", 0.0),
                )
                or 0.0,
                "average_close_price": _safe_float(
                    row.get("closeAvgPx"),
                    payload.get("average_close_price", 0.0),
                )
                or 0.0,
                "realized_pnl": realized_pnl,
                "realized_pnl_pct": pnl_ratio,
                "pnl_source": "okx_position_history_realized_pnl",
                "funding_fee": _safe_float(row.get("fundingFee"), payload.get("funding_fee", 0.0))
                or 0.0,
                "settlement_source": "okx_position_history_realized_pnl",
                "settlement_status": "okx_position_history",
                "opened_at": opened_at.isoformat() if opened_at else payload.get("opened_at"),
                "closed_at": closed_at.isoformat() if closed_at else None,
                "history_event_at": closed_at.isoformat() if closed_at else None,
                "official_updated_at": updated_at.isoformat() if updated_at else None,
                "ledger_source": "okx_positions_history_official",
                "okx_position_history_row": dict(row),
            }
        )
        if "linked_fills" not in payload:
            payload["linked_fills"] = []
        payload["fee"] = abs(_safe_float(payload.get("entry_fee"), 0.0) or 0.0) + abs(
            _safe_float(payload.get("close_fee"), 0.0) or 0.0
        )
        payload["linked_order_count"] = len(payload.get("linked_fills") or [])
        payload.setdefault("entry_order_ids", [])
        payload.setdefault("close_order_ids", [])
        payload.setdefault("evidence_complete", True)
        payload.setdefault("trainable", True)
        payload.setdefault("evidence_gaps", [])
        official_groups.append(payload)
    return sorted(
        official_groups,
        key=lambda item: (
            _as_utc_datetime(item.get("official_updated_at"))
            or _as_utc_datetime(item.get("closed_at"))
            or _as_utc_datetime(item.get("opened_at"))
            or datetime.min.replace(tzinfo=UTC)
        ),
        reverse=True,
    )


def _dashboard_position_history_official_rows_as_groups(
    rows: list[dict[str, Any]],
    local_groups: list[Any],
    *,
    mode: str | None,
    order_rows: list[Any] | None = None,
    closed_rows: list[Any] | None = None,
) -> list[dict[str, Any]]:
    official_groups: list[dict[str, Any]] = []
    order_rows = list(order_rows or [])
    closed_rows = list(closed_rows or [])
    orders_by_inst_id: dict[str, list[Any]] = {}
    orders_by_exchange_id: dict[str, list[Any]] = {}
    for order in order_rows:
        inst_id = _dashboard_order_inst_id(order)
        if inst_id:
            orders_by_inst_id.setdefault(inst_id, []).append(order)
        for order_id in _dashboard_split_exchange_order_ids(
            getattr(order, "exchange_order_id", None)
        ):
            orders_by_exchange_id.setdefault(order_id, []).append(order)

    orders_by_inst_id = {
        inst_id: _dashboard_dedupe_orders_by_exchange_id(orders)
        for inst_id, orders in orders_by_inst_id.items()
    }
    order_indexes = {
        inst_id: _dashboard_order_exchange_id_index(orders)
        for inst_id, orders in orders_by_inst_id.items()
    }

    positions_by_inst_id: dict[str, list[Any]] = {}
    for position in closed_rows:
        inst_id = (
            str(getattr(position, "okx_inst_id", "") or "").strip().upper()
            or okx_inst_id_from_symbol(getattr(position, "symbol", None))
            or ""
        )
        if inst_id:
            positions_by_inst_id.setdefault(inst_id, []).append(position)

    for row in rows:
        if not isinstance(row, dict):
            continue
        inst_id = str(row.get("instId") or row.get("inst_id") or "").strip().upper()
        symbol = symbol_from_okx_inst_id(inst_id) or normalize_trading_symbol(inst_id)
        if not symbol:
            continue
        relevant_closed_rows = positions_by_inst_id.get(inst_id, []) if inst_id else closed_rows
        relevant_order_rows = (
            list(orders_by_inst_id.get(inst_id, [])) if inst_id else list(order_rows)
        )
        hinted_order_ids = set().union(
            _dashboard_split_exchange_order_ids(row.get("_dashboard_entry_order_ids")),
            _dashboard_split_exchange_order_ids(row.get("_dashboard_close_order_ids")),
            _dashboard_split_exchange_order_ids(row.get("_dashboard_linked_order_ids")),
        )
        seen_orders = {id(order) for order in relevant_order_rows}
        has_extra_orders = False
        for order_id in hinted_order_ids:
            for order in orders_by_exchange_id.get(order_id, []):
                if id(order) not in seen_orders:
                    relevant_order_rows.append(order)
                    seen_orders.add(id(order))
                    has_extra_orders = True

        if has_extra_orders or not inst_id:
            relevant_order_rows = _dashboard_dedupe_orders_by_exchange_id(relevant_order_rows)
            order_index = _dashboard_order_exchange_id_index(relevant_order_rows)
        else:
            order_index = order_indexes.get(inst_id, {})

        side = _dashboard_position_history_local_side(
            row,
            local_groups,
            relevant_closed_rows,
        )
        order_payload = _dashboard_position_history_order_payload(
            row,
            side=side,
            order_rows=relevant_order_rows,
            order_index=order_index,
        )
        status, status_label = _dashboard_position_history_close_status(row)
        authoritative_full = _dashboard_position_history_is_authoritative_full(row)
        opened_at = _dashboard_ms_datetime(row.get("cTime") or row.get("createdTime"))
        updated_at = _dashboard_ms_datetime(row.get("uTime") or row.get("updatedTime"))
        close_quantity = order_payload["close_quantity"]
        max_quantity = order_payload["max_quantity"]
        if (
            not authoritative_full
            and max_quantity > 0
            and close_quantity > 0
            and close_quantity < max_quantity * 0.999
        ):
            status = "partial"
            status_label = _dashboard_position_history_status_label(status)
        elif authoritative_full:
            status = "full"
            status_label = _dashboard_position_history_status_label(status)
        # A partial history row is still a realized close event. Its status
        # describes the remaining lifecycle; it must not erase OKX's event time.
        closed_at = updated_at
        realized_pnl = _safe_float(row.get("realizedPnl"), 0.0) or 0.0
        pnl_ratio = _safe_float(row.get("pnlRatio"), None)
        if pnl_ratio is not None:
            pnl_ratio *= 100.0
        row_pnl = _safe_float(row.get("pnl"), None)
        close_fill_pnl = (
            row_pnl
            if row_pnl is not None
            else _safe_float(order_payload.get("close_fill_pnl"), 0.0) or 0.0
        )
        evidence_gaps: list[str] = []
        if row.get("_dashboard_history_source") == "okx_paper_read_only":
            evidence_gaps.append("pending_local_settlement_mirror")
        if not order_payload["entry_order_ids"]:
            evidence_gaps.append("missing_position_history_entry_orders")
        if not order_payload["close_order_ids"]:
            evidence_gaps.append("missing_position_history_close_orders")
        if not order_payload["entry_quantity_matched"]:
            evidence_gaps.append("position_history_entry_quantity_not_matched_to_orders")
        if not order_payload["close_quantity_matched"]:
            evidence_gaps.append("position_history_close_quantity_not_matched_to_orders")
        official_groups.append(
            {
                "id": _dashboard_position_history_group_id(row, mode),
                "group_id": _dashboard_position_history_group_id(row, mode),
                "is_open": False,
                "symbol": symbol,
                "okx_inst_id": inst_id,
                "okx_pos_id": str(row.get("posId") or row.get("pos_id") or "").strip(),
                "side": side,
                "leverage": _safe_float(row.get("lever"), 1.0) or 1.0,
                "position_status": status_label,
                "close_status": status,
                "close_status_label": status_label,
                "quantity": close_quantity,
                "max_position_quantity": max_quantity,
                "closed_quantity": close_quantity,
                "entry_price": _safe_float(row.get("openAvgPx"), 0.0) or 0.0,
                "current_price": _safe_float(row.get("closeAvgPx"), 0.0) or 0.0,
                "average_entry_price": _safe_float(row.get("openAvgPx"), 0.0) or 0.0,
                "average_close_price": _safe_float(row.get("closeAvgPx"), 0.0) or 0.0,
                "realized_pnl": realized_pnl,
                "realized_pnl_pct": pnl_ratio,
                "pnl_source": "okx_position_history_realized_pnl",
                "close_fill_pnl": close_fill_pnl,
                "entry_fee": order_payload["entry_fee"],
                "close_fee": order_payload["close_fee"],
                "fee": abs(order_payload["entry_fee"]) + abs(order_payload["close_fee"]),
                "funding_fee": _safe_float(row.get("fundingFee"), 0.0) or 0.0,
                "funding_bill_count": 0,
                "funding_fee_source": "okx_positions_history.fundingFee",
                "settlement_source": "okx_position_history_realized_pnl",
                "settlement_status": "okx_position_history",
                "realized_pnl_formula": "okx_position_history_realized_pnl_authoritative",
                "opened_at": opened_at.isoformat() if opened_at else None,
                "closed_at": closed_at.isoformat() if closed_at else None,
                "history_event_at": closed_at.isoformat() if closed_at else None,
                "official_updated_at": updated_at.isoformat() if updated_at else None,
                "position_ids": _dashboard_position_history_matching_position_ids(
                    row,
                    relevant_closed_rows,
                    side=side,
                ),
                "entry_order_ids": order_payload["entry_order_ids"],
                "close_order_ids": order_payload["close_order_ids"],
                "close_origin": order_payload["close_origin"],
                "close_origin_label": order_payload["close_origin_label"],
                "close_origin_source": order_payload["close_origin_source"],
                "close_origin_confirmed": order_payload["close_origin_confirmed"],
                "linked_fills": order_payload["linked_fills"],
                "linked_order_count": len(order_payload["linked_fills"]),
                "evidence_complete": not evidence_gaps,
                "trainable": not evidence_gaps,
                "evidence_gaps": evidence_gaps,
                "ledger_source": "okx_positions_history_official",
                "okx_position_history_row": dict(row),
                "position_history_entry_match_source": order_payload["entry_match_source"],
                "position_history_close_match_source": order_payload["close_match_source"],
            }
        )
    return sorted(
        official_groups,
        key=lambda item: (
            _as_utc_datetime(item.get("official_updated_at"))
            or _as_utc_datetime(item.get("closed_at"))
            or _as_utc_datetime(item.get("opened_at"))
            or datetime.min.replace(tzinfo=UTC)
        ),
        reverse=True,
    )


async def _dashboard_okx_position_history_rows(
    *,
    mode: str | None,
    closed_rows: list[Any],
) -> list[dict[str, Any]]:
    selected_mode = "live" if mode == "live" else "paper"
    local_pos_ids = sorted(
        {
            str(getattr(row, "okx_pos_id", "") or "").strip()
            for row in closed_rows
            if str(getattr(row, "okx_pos_id", "") or "").strip()
        }
    )
    inst_ids = sorted(
        {
            (
                str(getattr(row, "okx_inst_id", "") or "").strip().upper()
                or okx_inst_id_from_symbol(getattr(row, "symbol", None))
                or ""
            )
            for row in closed_rows
            if (
                str(getattr(row, "okx_inst_id", "") or "").strip()
                or okx_inst_id_from_symbol(getattr(row, "symbol", None))
            )
        }
    )
    opened_values = [
        value
        for row in closed_rows
        if (value := _as_utc_datetime(getattr(row, "created_at", None))) is not None
    ]
    closed_values = [
        value
        for row in closed_rows
        if (value := _as_utc_datetime(getattr(row, "closed_at", None))) is not None
    ]
    reference_values = [*opened_values, *closed_values]
    since = (
        min(reference_values) - timedelta(days=1)
        if reference_values
        else datetime.now(UTC) - timedelta(days=14)
    )
    cache_key = (
        "okx_position_history_rows",
        selected_mode,
        "account_official",
        tuple(inst_ids[:200]),
        since.date().isoformat(),
    )

    async def builder() -> list[dict[str, Any]]:
        from services.okx_native_facts import OkxNativeFactsClient

        executor = _dashboard_okx_executor_for_mode(selected_mode)
        owns_executor = executor is None
        if owns_executor:
            executor = _make_lightweight_okx_executor(OKXExecutor, selected_mode)
        try:
            if owns_executor:
                await executor.initialize()
            rows = await asyncio.wait_for(
                OkxNativeFactsClient(executor).fetch_position_history_rows(
                    inst_ids=None,
                    pos_ids=None,
                    since=since,
                    strict=False,
                    limit=100,
                    max_pages=5,
                ),
                timeout=12.0,
            )
            contract_specs: dict[str, dict[str, Any]] = {}
            for position in closed_rows:
                settlement_raw = getattr(position, "settlement_raw", None)
                settlement_raw = settlement_raw if isinstance(settlement_raw, dict) else {}
                cached_row = settlement_raw.get("okx_position_history_row")
                cached_row = cached_row if isinstance(cached_row, dict) else {}
                spec = cached_row.get("_bb_contract_spec")
                inst_id = (
                    str(getattr(position, "okx_inst_id", "") or cached_row.get("instId") or "")
                    .strip()
                    .upper()
                )
                if inst_id and isinstance(spec, dict) and spec:
                    existing_spec = contract_specs.get(inst_id)
                    if existing_spec is None or _dashboard_contract_spec_quality(
                        spec
                    ) > _dashboard_contract_spec_quality(existing_spec):
                        contract_specs[inst_id] = dict(spec)
            return [
                {
                    **dict(row),
                    **(
                        {"_bb_contract_spec": contract_specs[inst_id]}
                        if not row.get("_bb_contract_spec")
                        and (inst_id := str(row.get("instId") or "").strip().upper())
                        and inst_id in contract_specs
                        else {}
                    ),
                }
                for row in rows
                if isinstance(row, dict)
            ]
        except Exception as exc:
            _log_dashboard_fallback(
                "dashboard OKX position history official rows unavailable",
                exc,
                mode=selected_mode,
                inst_id_count=len(inst_ids),
                pos_id_count=len(local_pos_ids),
            )
            return []
        finally:
            if owns_executor and executor is not None:
                try:
                    await executor.shutdown()
                except Exception as exc:
                    _log_dashboard_fallback(
                        "dashboard OKX position history executor shutdown failed",
                        exc,
                        mode=selected_mode,
                    )

    return await _dashboard_heavy_cached(cache_key, builder, ttl_seconds=60.0)


def _dashboard_contract_spec_quality(spec: dict[str, Any]) -> tuple[int, int, int, int]:
    """Prefer the complete current public-instrument snapshot over legacy cache facts."""
    return (
        int(bool(spec.get("source_endpoint"))),
        int(bool(spec.get("instFamily"))),
        int(bool(spec.get("ctType"))),
        int(bool(spec.get("ctValCcy"))),
    )


def _is_live_position_open(position: dict) -> bool:
    raw_size = (
        position.get("contracts")
        or position.get("size")
        or position.get("positionAmt")
        or (position.get("info") or {}).get("pos")
        or (position.get("info") or {}).get("qty")
        or 0
    )
    try:
        return abs(float(raw_size)) > 0
    except (TypeError, ValueError):
        return bool(position.get("symbol"))


async def _get_open_position_symbols(mode: str | None = None) -> set[str]:
    """Return symbols that currently have open positions for the selected mode."""
    from sqlalchemy import select

    from db.session import get_read_session_ctx
    from models.trade import Position

    selected_mode = mode or mode_manager.mode.value
    symbols: set[str] = set()

    try:
        async with get_read_session_ctx() as session:
            result = await session.execute(
                select(Position.symbol)
                .where(
                    Position.execution_mode == selected_mode,
                    Position.model_name.in_(EXECUTION_LEDGER_MODEL_NAMES),
                    Position.is_open.is_(True),
                )
                .distinct()
            )
            symbols.update(_normalize_dashboard_symbol(row[0]) for row in result.all())
    except Exception as exc:
        _log_dashboard_fallback(
            "open position db symbol fallback",
            exc,
            mode=selected_mode,
        )

    if _dashboard_okx_executor_for_mode(selected_mode):
        exchange_symbols = await _get_exchange_open_position_symbols(selected_mode)
        if exchange_symbols:
            return {s for s in exchange_symbols if s}

    return {s for s in symbols if s}


async def _get_exchange_open_position_symbols(mode: str | None = None) -> set[str] | None:
    """Return actual exchange open-position symbols, or None when unavailable."""
    selected_mode = mode or mode_manager.mode.value
    now = datetime.now(UTC)
    cached = _exchange_open_symbol_cache.get(selected_mode)
    if cached:
        cached_at, cached_value = cached
        if (now - cached_at).total_seconds() <= _EXCHANGE_OPEN_SYMBOL_CACHE_TTL_SECONDS:
            return set(cached_value)

    try:
        positions = await _fetch_dashboard_okx_positions(selected_mode)
    except Exception as exc:
        _log_dashboard_fallback(
            "exchange open position symbols strict read unavailable",
            exc,
            mode=selected_mode,
            has_cached=bool(cached),
        )
        return set(cached[1]) if cached and _usable_dashboard_position_cache(cached[0]) else None

    symbols: set[str] = set()
    for position in positions or []:
        if _is_live_position_open(position):
            symbols.add(_normalize_dashboard_symbol(position.get("symbol")))
    result = {s for s in symbols if s}
    return set(result)


async def _get_exchange_position_mark_map(
    mode: str | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Return exchange position mark-price snapshots keyed by (symbol, side)."""
    selected_mode = mode or mode_manager.mode.value
    now = datetime.now(UTC)
    cached = _exchange_mark_cache.get(selected_mode)
    if cached:
        cached_at, cached_value = cached
        if (now - cached_at).total_seconds() <= _EXCHANGE_MARK_CACHE_TTL_SECONDS:
            return cached_value

    try:
        positions = await _fetch_dashboard_okx_positions(selected_mode)
    except Exception as exc:
        _log_dashboard_fallback(
            "exchange mark map strict read unavailable",
            exc,
            mode=selected_mode,
            has_cached=bool(cached),
        )
        return cached[1] if cached and _usable_dashboard_position_cache(cached[0]) else {}

    snapshots: dict[tuple[str, str], dict[str, Any]] = {}
    for position in positions or []:
        snapshot = parse_exchange_position_snapshot(
            position,
            symbol_normalizer=_normalize_dashboard_symbol,
        )
        if not snapshot:
            continue
        symbol = str(snapshot["symbol"])
        side = str(snapshot["side"])
        snapshots[(symbol, side)] = dict(snapshot)
    return snapshots


async def _get_dashboard_okx_account_snapshot(selected_mode: str) -> dict[str, Any] | None:
    """Fetch the OKX balance snapshot used by dashboard summary with bounded retries."""
    selected_mode = "live" if selected_mode == "live" else "paper"
    initial_executor = _dashboard_okx_executor_for_mode(selected_mode)
    executor_identity = initial_executor

    def cached_success(now: datetime, *, fresh_only: bool) -> dict[str, Any] | None:
        cached = _dashboard_okx_balance_cache.get(selected_mode)
        if not cached:
            return None
        cached_at, cached_value = cached
        age_seconds = (now - cached_at).total_seconds()
        if fresh_only and age_seconds > _DASHBOARD_OKX_BALANCE_CACHE_TTL_SECONDS:
            return None
        if not fresh_only and age_seconds > _DASHBOARD_OKX_BALANCE_STALE_CACHE_TTL_SECONDS:
            return None
        snapshot = copy.deepcopy(cached_value)
        snapshot.setdefault("balance_as_of", cached_at.isoformat())
        if not fresh_only:
            snapshot["stale"] = True
            snapshot["stale_age_seconds"] = round(age_seconds, 3)
        return snapshot

    def cached_failure(now: datetime) -> dict[str, Any] | None:
        cached_error = _dashboard_okx_balance_error_cache.get(selected_mode)
        if not cached_error:
            return None
        cached_at, cached_value, cached_executor_identity = cached_error
        if (
            cached_executor_identity is not executor_identity
            or (now - cached_at).total_seconds() > _DASHBOARD_OKX_BALANCE_ERROR_CACHE_TTL_SECONDS
        ):
            return None
        stale_snapshot = cached_success(now, fresh_only=False)
        if stale_snapshot:
            stale_snapshot["error"] = cached_value.get("error")
            stale_snapshot["balance_error"] = cached_value.get("balance_error")
            stale_snapshot["error_cached"] = True
            return stale_snapshot
        return copy.deepcopy(cached_value)

    now = datetime.now(UTC)
    fresh_cached = cached_success(now, fresh_only=True)
    if fresh_cached:
        return fresh_cached
    error_cached = cached_failure(now)
    if error_cached:
        return error_cached
    shared_snapshot = _trading_service_cached_okx_balance_snapshot(selected_mode)
    if shared_snapshot:
        if not (
            shared_snapshot.get("stale")
            or shared_snapshot.get("error")
            or shared_snapshot.get("balance_error")
        ):
            _dashboard_okx_balance_cache[selected_mode] = (
                datetime.now(UTC),
                copy.deepcopy(shared_snapshot),
            )
            _dashboard_okx_balance_error_cache.pop(selected_mode, None)
        return shared_snapshot
    stale_cached = cached_success(datetime.now(UTC), fresh_only=False)
    if stale_cached:
        refresh_task = _start_dashboard_okx_balance_refresh(selected_mode)
        refreshed = await _wait_for_dashboard_refresh(
            refresh_task,
            timeout_seconds=_DASHBOARD_OKX_REALTIME_REFRESH_WAIT_SECONDS,
        )
        if refreshed:
            refreshed_snapshot = cached_success(datetime.now(UTC), fresh_only=True)
            if refreshed_snapshot:
                return refreshed_snapshot
        refreshed_failure = cached_failure(datetime.now(UTC))
        if refreshed_failure:
            return refreshed_failure
        stale_cached["refresh_in_progress"] = not refresh_task.done()
        return stale_cached

    def cache_failure(
        exc: Exception,
        *,
        source: str,
        identity: Any | None = executor_identity,
    ) -> dict[str, Any]:
        error = _dashboard_okx_error_text(exc, resource="余额")
        failure = {
            "error": error,
            "balance_error": error,
            "balance_source": _dashboard_okx_account_label(selected_mode),
            "source": source,
            "error_cached": True,
        }
        _dashboard_okx_balance_error_cache[selected_mode] = (
            datetime.now(UTC),
            failure,
            identity,
        )
        return copy.deepcopy(failure)

    lock = _dashboard_okx_balance_locks.setdefault(selected_mode, asyncio.Lock())
    if lock.locked():
        refresh_task = _dashboard_okx_balance_refresh_tasks.get(selected_mode)
        if refresh_task is not None and not refresh_task.done():
            refreshed = await _wait_for_dashboard_refresh(
                refresh_task,
                timeout_seconds=_DASHBOARD_OKX_REALTIME_REFRESH_WAIT_SECONDS,
            )
            if refreshed:
                refreshed_snapshot = cached_success(datetime.now(UTC), fresh_only=True)
                if refreshed_snapshot:
                    return refreshed_snapshot
                refreshed_failure = cached_failure(datetime.now(UTC))
                if refreshed_failure:
                    return refreshed_failure
        stale_cached = cached_success(now, fresh_only=False)
        if stale_cached:
            stale_cached["stale"] = True
            stale_cached["refresh_in_progress"] = True
            return stale_cached
        return _dashboard_okx_balance_refreshing_snapshot(selected_mode)
    async with lock:
        now = datetime.now(UTC)
        fresh_cached = cached_success(now, fresh_only=True)
        if fresh_cached:
            return fresh_cached
        error_cached = cached_failure(now)
        if error_cached:
            return error_cached

        shared_snapshot = _trading_service_cached_okx_balance_snapshot(selected_mode)
        if shared_snapshot:
            if not (
                shared_snapshot.get("stale")
                or shared_snapshot.get("error")
                or shared_snapshot.get("balance_error")
            ):
                _dashboard_okx_balance_cache[selected_mode] = (
                    datetime.now(UTC),
                    copy.deepcopy(shared_snapshot),
                )
                _dashboard_okx_balance_error_cache.pop(selected_mode, None)
            return shared_snapshot

        try:
            # A cold cache must perform one bounded foreground read.  Returning
            # ``refresh_pending`` here used to skip the real read entirely,
            # leaving the dashboard without an authoritative balance until a
            # later background poll happened to succeed.
            snapshot = await _fetch_dashboard_okx_balance_uncached_with_total_budget(selected_mode)
            captured_at = datetime.now(UTC)
            _dashboard_okx_balance_cache[selected_mode] = (
                captured_at,
                copy.deepcopy(snapshot),
            )
            _dashboard_okx_balance_error_cache.pop(selected_mode, None)
            return cached_success(captured_at, fresh_only=True)
        except Exception as exc:
            _log_dashboard_fallback(
                "dashboard summary okx balance fallback",
                exc,
                mode=selected_mode,
                source="isolated_executor",
            )
            stale_snapshot = cached_success(datetime.now(UTC), fresh_only=False)
            if stale_snapshot:
                error = _dashboard_okx_error_text(exc, resource="余额")
                stale_snapshot["error"] = error
                stale_snapshot["balance_error"] = error
                stale_snapshot["error_cached"] = True
                _dashboard_okx_balance_error_cache[selected_mode] = (
                    datetime.now(UTC),
                    {
                        "error": error,
                        "balance_error": error,
                        "balance_source": _dashboard_okx_account_label(selected_mode),
                        "source": "isolated_executor",
                        "error_cached": True,
                    },
                    executor_identity,
                )
                return stale_snapshot
            return cache_failure(exc, source="isolated_executor", identity=executor_identity)


async def _get_display_open_position_symbols(mode: str | None = None) -> set[str]:
    """Return OKX symbols that should be shown as currently held on the dashboard."""
    exchange_symbols = await _get_exchange_open_position_symbols(mode)
    if exchange_symbols is None:
        if _dashboard_okx_positions_temporarily_unavailable(mode):
            return await _get_open_position_symbols(mode)
        return set()
    return {symbol for symbol in exchange_symbols if symbol}


async def _get_open_position_prices(mode: str | None = None) -> dict[str, float]:
    """Return last known prices from open persisted positions."""
    from db.repositories.trade_repo import TradeRepository
    from db.session import get_read_session_ctx

    selected_mode = mode or mode_manager.mode.value
    prices: dict[str, float] = {}

    try:
        async with get_read_session_ctx() as session:
            repo = TradeRepository(session)
            rows = await repo.get_position_records(execution_mode=selected_mode, limit=1000)
            for p in rows:
                if not p.is_open:
                    continue
                symbol = _normalize_dashboard_symbol(p.symbol)
                price = float(p.current_price or p.entry_price or 0)
                if symbol and price > 0:
                    prices[symbol] = price
    except Exception as exc:
        _log_dashboard_fallback(
            "open position price fallback",
            exc,
            mode=selected_mode,
        )

    return prices


async def _build_tickers_for_open_positions(
    open_symbols: set[str],
    market_tickers: dict,
    mode: str | None = None,
) -> dict:
    tickers: dict = {}
    public_tickers = await _get_public_ticker_map(open_symbols)

    # For currently held positions, prefer the same account-side OKX price
    # source used by simulated/live execution. Demo-account prices can differ
    # from OKX production public tickers, so this keeps the dashboard aligned
    # with the user's OKX position page.
    exchange_mark_map = await _get_exchange_position_mark_map(mode)
    for symbol in open_symbols:
        snapshots = [
            data
            for (snap_symbol, _side), data in exchange_mark_map.items()
            if snap_symbol == symbol
        ]
        if not snapshots:
            continue
        snapshot = snapshots[0]
        price = _exchange_snapshot_price(snapshot)
        if price > 0:
            market_ticker = dict(market_tickers.get(symbol, {}) or {})
            public_ticker = dict(public_tickers.get(symbol, {}) or {})
            if not market_ticker and public_ticker:
                market_ticker = public_ticker
            market_change = _ticker_change_24h(market_ticker, None)
            public_change = _ticker_change_24h(public_ticker, None)
            change_24h = (
                market_change
                if market_change is not None and abs(market_change) > 1e-12
                else public_change
                if public_change is not None
                else market_change or 0.0
            )
            tickers[symbol] = {
                "price": price,
                "mark_price": snapshot.get("mark_price"),
                "index_price": snapshot.get("index_price"),
                "change_24h": change_24h,
                "volume_24h": _safe_float(market_ticker.get("volume_24h"), 0.0)
                or _safe_float(public_ticker.get("volume_24h"), 0.0),
                "bid": _safe_float(market_ticker.get("bid"), 0.0)
                or _safe_float(public_ticker.get("bid"), 0.0),
                "ask": _safe_float(market_ticker.get("ask"), 0.0)
                or _safe_float(public_ticker.get("ask"), 0.0),
            }

    for symbol in open_symbols - set(tickers):
        if symbol in market_tickers or symbol in public_tickers:
            tickers[symbol] = _merge_market_and_public_ticker(
                dict(market_tickers.get(symbol, {}) or {}),
                dict(public_tickers.get(symbol, {}) or {}),
            )

    if open_symbols - set(tickers):
        position_prices = await _get_open_position_prices(mode)
        for symbol in open_symbols - set(tickers):
            price = position_prices.get(symbol, 0)
            if price > 0:
                market_ticker = dict(market_tickers.get(symbol, {}) or {})
                public_ticker = dict(public_tickers.get(symbol, {}) or {})
                market_change = _ticker_change_24h(market_ticker, None)
                public_change = _ticker_change_24h(public_ticker, None)
                change_24h = (
                    market_change
                    if market_change is not None and abs(market_change) > 1e-12
                    else public_change
                    if public_change is not None
                    else market_change or 0.0
                )
                tickers[symbol] = {
                    "price": price,
                    "change_24h": change_24h,
                    "volume_24h": _safe_float(market_ticker.get("volume_24h"), 0.0)
                    or _safe_float(public_ticker.get("volume_24h"), 0.0),
                    "bid": _safe_float(market_ticker.get("bid"), 0.0)
                    or _safe_float(public_ticker.get("bid"), 0.0),
                    "ask": _safe_float(market_ticker.get("ask"), 0.0)
                    or _safe_float(public_ticker.get("ask"), 0.0),
                }

    return tickers


async def _build_dashboard_tickers(
    open_symbols: set[str],
    market_tickers: dict,
    mode: str | None = None,
) -> dict:
    open_position_tickers = await _build_tickers_for_open_positions(
        open_symbols,
        market_tickers,
        mode,
    )
    if open_position_tickers:
        return open_position_tickers
    return {}


async def _build_open_position_market_snapshot(mode: str | None = None) -> dict[str, Any]:
    """Build the single dashboard contract for current open-position market data.

    The dashboard must not infer current position tickers from account cards.
    Account cards summarize balances and counts; this payload is the canonical
    source for the real-time held-symbol list and prices.
    """
    selected_mode = mode or mode_manager.mode.value
    market_state: dict[str, Any] = {}
    if _data_service:
        market_state = _data_service.get_market_state() or {}
    market_tickers = market_state.get("tickers", {}) if isinstance(market_state, dict) else {}
    open_symbols = await _get_display_open_position_symbols(selected_mode)
    tickers = await _build_dashboard_tickers(open_symbols, market_tickers, selected_mode)
    open_positions = await _get_display_open_positions_snapshot(
        selected_mode,
        ticker_overrides=tickers,
    )
    open_positions = [
        position
        for position in open_positions
        if _normalize_dashboard_symbol(position.get("symbol")) in open_symbols
    ]
    if open_positions:
        position_tickers = _build_tickers_from_position_snapshot(
            open_positions,
            tickers,
        )
        if position_tickers:
            tickers = {**tickers, **position_tickers}
    return {
        **(market_state if isinstance(market_state, dict) else {}),
        "tickers": tickers,
        "position_symbols": sorted(open_symbols),
        "open_positions": open_positions,
        "open_position_count": len(open_positions),
        "ws_stats": (market_state.get("ws_stats", {}) if isinstance(market_state, dict) else {}),
    }


async def _build_display_open_positions_snapshot(
    mode: str | None = None,
    ticker_overrides: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return display-ready open positions without pagination for dashboard widgets."""
    from db.repositories.trade_repo import TradeRepository
    from db.session import get_read_session_ctx

    selected_mode = mode or mode_manager.mode.value
    exchange_mark_map = await _get_exchange_position_mark_map(selected_mode)
    exchange_temporarily_unavailable = bool(
        not exchange_mark_map and _dashboard_okx_positions_temporarily_unavailable(selected_mode)
    )
    exchange_symbols = (
        {symbol for symbol, _side in exchange_mark_map.keys()} if exchange_mark_map else None
    )
    market_tickers: dict[str, dict[str, Any]] = {}
    if _data_service:
        market_tickers = (_data_service.get_market_state() or {}).get("tickers", {}) or {}
    local_by_key: dict[tuple[str, str], Any] = {}
    positions: list[dict[str, Any]] = []
    try:
        async with get_read_session_ctx() as session:
            repo = TradeRepository(session)
            rows = await repo.get_position_records(
                execution_mode=selected_mode,
                limit=5000,
                offset=0,
                is_open=True,
            )
            rows_by_key: dict[tuple[str, str], list[Any]] = {}
            for row in rows:
                symbol = _normalize_dashboard_symbol(row.symbol)
                side = str(row.side or "").lower()
                if not symbol or not side:
                    continue
                exchange_key = (symbol, side)
                rows_by_key.setdefault(exchange_key, []).append(row)
                local_by_key.setdefault(exchange_key, row)

            for exchange_key, group_rows in rows_by_key.items():
                symbol, side = exchange_key
                p = group_rows[0]
                exchange_synced = bool(
                    exchange_symbols is not None and exchange_key in exchange_mark_map
                )
                if not exchange_synced and not exchange_temporarily_unavailable:
                    continue

                local_quantity = sum(
                    _safe_float(getattr(row, "quantity", None), 0.0) or 0.0 for row in group_rows
                )
                local_entry_price = _weighted_average(
                    [
                        (
                            _safe_float(getattr(row, "quantity", None), 0.0) or 0.0,
                            _safe_float(getattr(row, "entry_price", None), 0.0) or 0.0,
                        )
                        for row in group_rows
                    ]
                )
                local_unrealized_pnl = sum(
                    _safe_float(getattr(row, "unrealized_pnl", None), 0.0) or 0.0
                    for row in group_rows
                )
                entry_fee = sum(
                    abs(_safe_float(getattr(row, "entry_fee", None), 0.0) or 0.0)
                    for row in group_rows
                )
                close_fee = sum(
                    abs(_safe_float(getattr(row, "close_fee", None), 0.0) or 0.0)
                    for row in group_rows
                )
                local_funding_fee = sum(
                    _safe_float(getattr(row, "funding_fee", None), 0.0) or 0.0 for row in group_rows
                )
                management_funding_fee = None
                for row in group_rows:
                    management = _safe_dict(getattr(row, "current_management_contract", None))
                    if "funding_fee_usdt" in management:
                        management_funding_fee = (
                            _safe_float(management.get("funding_fee_usdt"), 0.0) or 0.0
                        )
                        break
                funding_fee = (
                    management_funding_fee
                    if management_funding_fee is not None
                    else local_funding_fee
                )
                fee = entry_fee + close_fee
                current_price = p.current_price
                unrealized_pnl = local_unrealized_pnl
                entry_price = local_entry_price or p.entry_price
                quantity = local_quantity or p.quantity
                pnl_source = "local_db"
                snapshot = exchange_mark_map.get(exchange_key)
                market_ticker = dict(market_tickers.get(symbol, {}) or {})
                override_ticker = (
                    dict(ticker_overrides.get(symbol, {}) or {})
                    if isinstance(ticker_overrides, dict)
                    else {}
                )
                display_ticker = _merge_market_and_public_ticker(
                    market_ticker,
                    override_ticker,
                )
                change_24h = _ticker_change_24h(display_ticker, 0.0) or 0.0
                if snapshot:
                    valuation = _exchange_position_display_valuation(
                        snapshot,
                        side,
                        fallback_current_price=current_price,
                        fallback_unrealized_pnl=unrealized_pnl,
                        fallback_entry_price=entry_price,
                        fallback_quantity=quantity,
                    )
                    current_price = valuation["current_price"]
                    unrealized_pnl = valuation["unrealized_pnl"]
                    entry_price = valuation["entry_price"]
                    quantity = valuation["quantity"]
                    pnl_source = valuation["pnl_source"]

                positions.append(
                    {
                        "id": p.id,
                        "model_name": p.model_name,
                        "mode": p.execution_mode,
                        "symbol": symbol or p.symbol,
                        "side": side,
                        "quantity": quantity,
                        "entry_price": entry_price,
                        "current_price": current_price,
                        "change_24h": change_24h,
                        "unrealized_pnl": unrealized_pnl,
                        "funding_fee": funding_fee,
                        "funding_fee_source": (
                            "current_position_management_contract"
                            if management_funding_fee is not None
                            else "position_funding_fee"
                        ),
                        "entry_fee": entry_fee,
                        "close_fee": close_fee,
                        "fee": fee,
                        "total_pnl": unrealized_pnl + funding_fee,
                        "pnl_source": pnl_source,
                        "local_quantity": local_quantity,
                        "local_entry_price": local_entry_price or p.entry_price,
                        "local_unrealized_pnl": local_unrealized_pnl,
                        "realized_pnl": sum(
                            _safe_float(getattr(row, "realized_pnl", None), 0.0) or 0.0
                            for row in group_rows
                        ),
                        "leverage": (
                            _safe_float(snapshot.get("leverage"), 0.0) or 0.0
                            if snapshot and _safe_float(snapshot.get("leverage"), 0.0) > 0
                            else _safe_float(p.leverage, 1.0) or 1.0
                        ),
                        "stop_loss": p.stop_loss_price,
                        "take_profit": p.take_profit_price,
                        "current_management_contract": _safe_dict(
                            getattr(p, "current_management_contract", None)
                        ),
                        "is_open": True,
                        "db_is_open": p.is_open,
                        "local_position_ids": [
                            getattr(row, "id", None)
                            for row in group_rows
                            if getattr(row, "id", None) is not None
                        ],
                        "merged_local_position_count": len(group_rows),
                        "exchange_synced": exchange_synced,
                        "exchange_temporarily_unavailable": bool(
                            exchange_temporarily_unavailable and not exchange_synced
                        ),
                        "close_status": "open",
                        "close_status_label": "持有中",
                        "close_status_source": "position",
                        "position_status": "持有中",
                        "opened_at": p.created_at.isoformat() if p.created_at else None,
                        "closed_at": p.closed_at.isoformat() if p.closed_at else None,
                    }
                )
    except Exception as exc:
        _log_dashboard_fallback(
            "open position snapshot fallback",
            exc,
            mode=selected_mode,
        )

    if exchange_mark_map:
        seen_keys = {
            (
                _normalize_dashboard_symbol(str(position.get("symbol") or "")),
                str(position.get("side") or "").lower(),
            )
            for position in positions
            if isinstance(position, dict)
        }
        for (symbol, side), snapshot in sorted(exchange_mark_map.items()):
            if (symbol, side) in seen_keys:
                continue
            local_position = local_by_key.get((symbol, side))
            market_ticker = dict(market_tickers.get(symbol, {}) or {})
            override_ticker = (
                dict(ticker_overrides.get(symbol, {}) or {})
                if isinstance(ticker_overrides, dict)
                else {}
            )
            display_ticker = _merge_market_and_public_ticker(
                market_ticker,
                override_ticker,
            )
            change_24h = _ticker_change_24h(display_ticker, 0.0) or 0.0
            valuation = _exchange_position_display_valuation(
                snapshot,
                side,
                fallback_current_price=getattr(local_position, "current_price", None),
                fallback_unrealized_pnl=getattr(local_position, "unrealized_pnl", None),
                fallback_entry_price=getattr(local_position, "entry_price", None),
                fallback_quantity=getattr(local_position, "quantity", None),
            )
            info = snapshot.get("info") if isinstance(snapshot.get("info"), dict) else {}
            opened_at = getattr(local_position, "created_at", None)
            positions.append(
                {
                    "id": getattr(local_position, "id", None),
                    "model_name": getattr(local_position, "model_name", None)
                    or "okx_native_position",
                    "mode": selected_mode,
                    "symbol": symbol,
                    "side": side,
                    "quantity": valuation["quantity"],
                    "contracts": snapshot.get("contracts"),
                    "contract_size": snapshot.get("contract_size"),
                    "entry_price": valuation["entry_price"],
                    "current_price": valuation["current_price"],
                    "change_24h": change_24h,
                    "unrealized_pnl": valuation["unrealized_pnl"],
                    "funding_fee": _safe_float(getattr(local_position, "funding_fee", None), 0.0)
                    if local_position is not None
                    else 0.0,
                    "funding_fee_source": (
                        "position_funding_fee" if local_position is not None else "none"
                    ),
                    "entry_fee": abs(_safe_float(getattr(local_position, "entry_fee", None), 0.0))
                    if local_position is not None
                    else 0.0,
                    "close_fee": abs(_safe_float(getattr(local_position, "close_fee", None), 0.0))
                    if local_position is not None
                    else 0.0,
                    "fee": (
                        abs(_safe_float(getattr(local_position, "entry_fee", None), 0.0))
                        + abs(_safe_float(getattr(local_position, "close_fee", None), 0.0))
                    )
                    if local_position is not None
                    else 0.0,
                    "total_pnl": valuation["unrealized_pnl"]
                    + (
                        _safe_float(getattr(local_position, "funding_fee", None), 0.0)
                        if local_position is not None
                        else 0.0
                    ),
                    "pnl_source": valuation["pnl_source"],
                    "local_quantity": getattr(local_position, "quantity", None),
                    "local_entry_price": getattr(local_position, "entry_price", None),
                    "local_unrealized_pnl": getattr(local_position, "unrealized_pnl", None),
                    "realized_pnl": (
                        getattr(local_position, "realized_pnl", 0.0)
                        if local_position is not None
                        else 0.0
                    ),
                    "leverage": (
                        _safe_float(snapshot.get("leverage"), 0.0) or 0.0
                        if _safe_float(snapshot.get("leverage"), 0.0) > 0
                        else getattr(local_position, "leverage", None) or 1.0
                    ),
                    "stop_loss": getattr(local_position, "stop_loss_price", None),
                    "take_profit": getattr(local_position, "take_profit_price", None),
                    "is_open": True,
                    "db_is_open": (
                        bool(getattr(local_position, "is_open", False))
                        if local_position is not None
                        else False
                    ),
                    "exchange_synced": True,
                    "exchange_temporarily_unavailable": False,
                    "close_status": "open",
                    "close_status_label": "持有中",
                    "close_status_source": "okx_current_position",
                    "position_status": "持有中",
                    "okx_inst_id": info.get("instId") or snapshot.get("okx_inst_id"),
                    "okx_pos_id": info.get("posId") or snapshot.get("okx_pos_id"),
                    "opened_at": opened_at.isoformat() if opened_at else None,
                    "closed_at": None,
                }
            )

    return _group_open_dashboard_positions(
        positions,
        exchange_mark_map,
        mode=selected_mode,
    )


def _apply_open_position_ticker_overrides(
    positions: list[dict[str, Any]],
    ticker_overrides: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Apply the current 24h change without rebuilding the position read model."""

    if not ticker_overrides:
        return copy.deepcopy(positions)
    adjusted = copy.deepcopy(positions)
    for position in adjusted:
        symbol = _normalize_dashboard_symbol(str(position.get("symbol") or ""))
        override = ticker_overrides.get(symbol) if symbol else None
        if isinstance(override, dict):
            position["change_24h"] = (
                _ticker_change_24h(
                    override,
                    _safe_float(position.get("change_24h"), 0.0),
                )
                or 0.0
            )
    return adjusted


async def _refresh_display_open_position_snapshot(selected_mode: str) -> None:
    selected_mode = "live" if selected_mode == "live" else "paper"
    cache_key = _dashboard_open_position_snapshot_key(selected_mode)
    lock = _dashboard_open_position_snapshot_locks.setdefault(cache_key, asyncio.Lock())
    async with lock:
        snapshot = await _await_dashboard_operation_bounded(
            _build_display_open_positions_snapshot(selected_mode),
            timeout_seconds=6.0,
            label="dashboard open position snapshot refresh",
        )
        _dashboard_open_position_snapshot_cache[cache_key] = (
            datetime.now(UTC),
            copy.deepcopy(snapshot),
        )


def _start_display_open_position_snapshot_refresh(selected_mode: str) -> None:
    selected_mode = "live" if selected_mode == "live" else "paper"
    cache_key = _dashboard_open_position_snapshot_key(selected_mode)
    task = _dashboard_open_position_snapshot_refresh_tasks.get(cache_key)
    if task is not None and not task.done():
        return
    task = asyncio.create_task(_refresh_display_open_position_snapshot(selected_mode))
    _dashboard_open_position_snapshot_refresh_tasks[cache_key] = task
    task.add_done_callback(
        _consume_dashboard_refresh_task(
            _dashboard_open_position_snapshot_refresh_tasks,
            cache_key,
            label="open position snapshot",
        )
    )


async def _get_display_open_positions_snapshot(
    mode: str | None = None,
    ticker_overrides: dict[str, Any] | None = None,
    *,
    background_only: bool = False,
) -> list[dict[str, Any]]:
    """Return a cached display snapshot and isolate slow reconciliation from HTTP reads."""

    selected_mode = "live" if (mode or mode_manager.mode.value) == "live" else "paper"
    cache_key = _dashboard_open_position_snapshot_key(selected_mode)
    cached = _dashboard_open_position_snapshot_cache.get(cache_key)
    if cached:
        cached_at, cached_positions = cached
        age_seconds = (datetime.now(UTC) - cached_at).total_seconds()
        if age_seconds <= _DASHBOARD_OPEN_POSITION_SNAPSHOT_CACHE_TTL_SECONDS:
            return _apply_open_position_ticker_overrides(cached_positions, ticker_overrides)
        if age_seconds <= _DASHBOARD_OPEN_POSITION_SNAPSHOT_STALE_TTL_SECONDS:
            _start_display_open_position_snapshot_refresh(selected_mode)
            return _apply_open_position_ticker_overrides(cached_positions, ticker_overrides)

    if background_only:
        _start_display_open_position_snapshot_refresh(selected_mode)
        return []

    await _refresh_display_open_position_snapshot(selected_mode)
    refreshed = _dashboard_open_position_snapshot_cache.get(cache_key)
    return _apply_open_position_ticker_overrides(
        refreshed[1] if refreshed else [],
        ticker_overrides,
    )


def _build_tickers_from_position_snapshot(
    open_positions: list[dict[str, Any]],
    existing_tickers: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """Build ticker cards directly from open-position snapshots."""
    existing_tickers = existing_tickers or {}
    tickers: dict[str, dict[str, float]] = {}
    for position in open_positions:
        if not isinstance(position, dict):
            continue
        if position.get("is_open") is False:
            continue
        symbol = _normalize_dashboard_symbol(str(position.get("symbol") or ""))
        if not symbol:
            continue
        price = (
            _safe_float(position.get("current_price"), 0.0)
            or _safe_float(position.get("exchange_mark_price"), 0.0)
            or _safe_float(position.get("entry_price"), 0.0)
            or 0.0
        )
        if price <= 0:
            continue
        previous = existing_tickers.get(symbol, {}) if isinstance(existing_tickers, dict) else {}
        position_change = _ticker_change_24h(position, None)
        previous_change = _ticker_change_24h(previous, None) if isinstance(previous, dict) else None
        if position_change is not None and abs(position_change) > 1e-12:
            change_24h = position_change
        elif previous_change is not None:
            change_24h = previous_change
        else:
            change_24h = position_change or 0.0
        tickers[symbol] = {
            "price": price,
            "change_24h": change_24h,
            "volume_24h": _safe_float(
                previous.get("volume_24h") if isinstance(previous, dict) else None,
                0.0,
            )
            or 0.0,
            "bid": _safe_float(previous.get("bid") if isinstance(previous, dict) else None, 0.0)
            or 0.0,
            "ask": _safe_float(previous.get("ask") if isinstance(previous, dict) else None, 0.0)
            or 0.0,
        }
    return tickers


def _merge_market_and_public_ticker(market_ticker: dict, public_ticker: dict) -> dict:
    merged = {**public_ticker, **market_ticker}
    market_change = _ticker_change_24h(market_ticker, None)
    public_change = _ticker_change_24h(public_ticker, None)
    merged["change_24h"] = (
        market_change
        if market_change is not None and abs(market_change) > 1e-12
        else public_change
        if public_change is not None
        else market_change or 0.0
    )
    for key in (
        "volume_24h",
        "volume_24h_contracts",
        "volume_24h_base",
        "volume_24h_quote",
        "notional_24h_usdt",
        "volume_24h_source",
        "bid",
        "ask",
    ):
        if _safe_float(market_ticker.get(key), 0.0) == 0.0:
            merged[key] = public_ticker.get(key, market_ticker.get(key, 0.0))
    return merged


def _ticker_change_24h(ticker: dict[str, Any] | None, default: float | None = 0.0) -> float | None:
    if not isinstance(ticker, dict):
        return default
    for key in ("change_24h", "change24h", "change_24h_pct", "percentage"):
        if key not in ticker:
            continue
        value = ticker.get(key)
        if value is None:
            continue
        return _safe_float(value, 0.0)
    return default


async def _get_public_ticker_map(symbols: set[str]) -> dict[str, dict]:
    requested = sorted(s for s in symbols if s)
    if not requested:
        return {}

    cache_key = ",".join(requested)
    now = datetime.now(UTC)
    cached = _public_ticker_cache.get(cache_key)
    if cached:
        cached_at, cached_value = cached
        if (now - cached_at).total_seconds() <= _PUBLIC_TICKER_CACHE_TTL_SECONDS:
            return cached_value

    rest_client = await _dashboard_rest_client()

    try:
        raw_tickers = await asyncio.wait_for(rest_client.fetch_tickers(requested), timeout=8.0)
    except Exception as exc:
        _log_dashboard_fallback(
            "public ticker fallback",
            exc,
            symbol_count=len(requested),
            has_cached=bool(cached),
        )
        raw_tickers = await _fetch_public_tickers_individually(rest_client, requested)
        if not raw_tickers:
            return cached[1] if cached else {}
    parsed = _parse_public_tickers(raw_tickers, set(requested))

    _public_ticker_cache[cache_key] = (now, parsed)
    return parsed


async def _fetch_public_tickers_individually(
    rest_client: Any, requested: list[str]
) -> dict[str, dict[str, Any]]:
    fetch_ticker = getattr(rest_client, "fetch_ticker", None)
    has_single_ticker = callable(fetch_ticker)
    if len(requested) == 1 and not has_single_ticker:
        return {}

    recovered: dict[str, dict[str, Any]] = {}
    for symbol in requested:
        try:
            if has_single_ticker:
                ticker = await asyncio.wait_for(fetch_ticker(symbol), timeout=3.0)
                raw_tickers = {symbol: ticker} if isinstance(ticker, dict) else {}
            else:
                raw_tickers = await asyncio.wait_for(
                    rest_client.fetch_tickers([symbol]), timeout=3.0
                )
        except Exception as exc:
            _log_dashboard_fallback(
                "public ticker symbol fallback",
                exc,
                symbol=symbol,
            )
            continue

        if isinstance(raw_tickers, dict):
            recovered.update(raw_tickers)

    return recovered


def _parse_public_tickers(
    raw_tickers: dict[str, Any] | None, requested_symbols: set[str]
) -> dict[str, dict]:
    parsed: dict[str, dict] = {}
    for raw_key, ticker in (raw_tickers or {}).items():
        if not isinstance(ticker, dict):
            continue
        info = ticker.get("info") or {}
        symbol = _normalize_dashboard_symbol(ticker.get("symbol") or info.get("instId") or raw_key)
        if symbol not in requested_symbols:
            continue
        price = _safe_float(
            ticker.get("price")
            or ticker.get("last_price")
            or ticker.get("last")
            or ticker.get("close")
            or info.get("last")
            or info.get("lastPx"),
            0.0,
        )
        volume_fields = okx_swap_volume_fields(ticker, price)
        parsed[symbol] = {
            "price": price,
            "change_24h": _okx_display_change_pct(ticker),
            "volume_24h": _safe_float(
                volume_fields.get("volume_24h_base")
                or ticker.get("baseVolume")
                or info.get("volCcy24h")
                or info.get("vol24h"),
                0.0,
            ),
            **volume_fields,
            "bid": _safe_float(ticker.get("bid") or info.get("bidPx"), 0.0),
            "ask": _safe_float(ticker.get("ask") or info.get("askPx"), 0.0),
        }
    return parsed


def _okx_display_change_pct(ticker: dict) -> float:
    """Use OKX's real 24h change, not the UTC+8 session-open helper field."""
    info = ticker.get("info") or {}
    for key in ("change_24h", "change24h", "change_24h_pct", "percentage"):
        value = ticker.get(key)
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            continue
        if abs(parsed) > 1e-12:
            return parsed
    try:
        price = float(
            ticker.get("price")
            or ticker.get("last_price")
            or ticker.get("last")
            or ticker.get("close")
            or info.get("last")
            or info.get("lastPx")
            or 0
        )
        baseline = float(
            ticker.get("open")
            or ticker.get("open24h")
            or info.get("open24h")
            or info.get("sodUtc8")
            or ticker.get("sodUtc8")
            or 0
        )
        if price > 0 and baseline > 0:
            return (price - baseline) / baseline * 100
    except (TypeError, ValueError):
        pass
    try:
        return float(
            ticker.get("change_24h")
            or ticker.get("change24h")
            or ticker.get("change_24h_pct")
            or ticker.get("percentage")
            or 0
        )
    except (TypeError, ValueError):
        return 0.0


@router.get("/status")
async def get_status(mode: str | None = None):
    """System status overview. Optional mode filter for cumulative counts."""
    trading_stats = await _trading_stats_with_runtime_heartbeat(mode)

    return {
        "status": "running" if bool(trading_stats.get("running")) else "stopped",
        "timestamp": datetime.now(UTC).isoformat(),
        **trading_stats,
        "mode": mode_manager.mode.value,
        "paused": mode_manager.is_paused,
        "active_model": mode_manager.active_model_name,
    }


async def _build_ml_signal_status() -> dict[str, Any]:
    try:
        ml_signal_service = _dashboard_ml_signal_service()
    except Exception as exc:
        return {
            "available": False,
            "status": "client_error",
            "error": safe_error_text(exc, limit=180),
            "message": "本地 ML 状态客户端初始化失败。",
        }
    if not ml_signal_service:
        return {"available": False, "status": "service_not_ready"}
    try:
        # Dashboard diagnostics must not deserialize the full sklearn bundle.
        # The metadata reader validates the active pointer and manifests while
        # keeping request latency independent from model size.
        status_reader = getattr(ml_signal_service, "status_metadata", None)
        if not callable(status_reader):
            status_reader = ml_signal_service.status
        status = await asyncio.to_thread(status_reader)
    except Exception as exc:
        _log_dashboard_fallback("ml signal status fallback", exc)
        return {
            "available": False,
            "status": "status_error",
            "error": safe_error_text(exc, limit=180),
            "message": "本地 ML 状态读取失败；请检查模型文件、训练元数据和服务日志。",
        }
    if not isinstance(status, dict):
        return status

    artifact_training_count = _safe_int_value(
        status.get("sample_count") or status.get("trained_sample_count"), 0
    )
    try:
        # A fresh deployment has no epoch marker yet.  The model service may
        # still expose a stale artifact cursor in that state, so use the
        # authoritative DB count for this dashboard diagnostic instead of
        # presenting the service cursor as current-epoch data.
        try:
            epoch_started_at = load_training_epoch_start().isoformat()
        except Exception as exc:
            _log_dashboard_fallback("ml signal epoch marker fallback", exc)
            from sqlalchemy import func, select

            from db.session import get_read_session_ctx
            from models.learning import ShadowBacktest

            async def _count_all_completed_shadow_rows() -> int:
                async with get_read_session_ctx() as session:
                    result = await session.execute(
                        select(func.count(ShadowBacktest.id)).where(
                            ShadowBacktest.status == "completed",
                            ShadowBacktest.long_return_pct.is_not(None),
                            ShadowBacktest.short_return_pct.is_not(None),
                        )
                    )
                    return int(result.scalar() or 0)

            completed_total = await _await_dashboard_operation_bounded(
                _count_all_completed_shadow_rows(),
                timeout_seconds=_DASHBOARD_ML_SHADOW_COUNT_TIMEOUT_SECONDS,
                label="dashboard ML shadow sample count",
            )
        else:
            completed_total = await _await_dashboard_operation_bounded(
                _completed_ml_shadow_sample_count(),
                timeout_seconds=_DASHBOARD_ML_SHADOW_COUNT_TIMEOUT_SECONDS,
                label="dashboard ML shadow sample count",
            )
        completed_total = int(completed_total or 0)
        trained_cursor = _trained_shadow_cursor(status, completed_total)
        try:
            status.update(training_data_scope())
        except Exception:
            status["training_epoch_started_at"] = epoch_started_at
        status["artifact_training_shadow_sample_count"] = artifact_training_count
        status["training_shadow_sample_count"] = completed_total
        status["completed_shadow_sample_count"] = completed_total
        status["total_shadow_sample_count"] = completed_total
        status["last_trained_completed_shadow_sample_count"] = trained_cursor
        status["new_shadow_sample_count"] = max(completed_total - trained_cursor, 0)
        status["completed_shadow_sample_count_source"] = "canonical_clean_training_scope"
    except Exception as exc:
        _log_dashboard_fallback("ml signal sample count fallback", exc)
        status["training_shadow_sample_count"] = None
        status["completed_shadow_sample_count"] = None
        status["total_shadow_sample_count"] = None
        status["new_shadow_sample_count"] = None
        status["sample_count_blocker"] = (
            f"current_training_epoch_shadow_count_unavailable:{safe_error_text(exc, limit=120)}"
        )

    return await asyncio.to_thread(_compact_ml_status_for_dashboard, status)


def _ml_signal_status_cache_key() -> tuple[Any, ...]:
    """Keep ML status snapshots isolated across service and database changes.

    The dashboard process can swap between an in-process trading service and a
    split local-AI client, while tests and maintenance jobs may temporarily
    point at another database.  A fixed cache key can then return a previous
    sample cursor for the wrong source.  Include the source identities and the
    current counter function so a source/config change starts a fresh snapshot.
    """

    try:
        service = _dashboard_ml_signal_service()
    except Exception:
        service = None
    return (
        "ml-signal-status",
        str(settings.database_url),
        id(_trading_service),
        id(service),
        id(_completed_ml_shadow_sample_count),
    )


def _ml_signal_status_is_cacheable(payload: Any) -> bool:
    """Cache only verified ML snapshots, never transient failure placeholders."""

    if not isinstance(payload, dict) or payload.get("available") is False:
        return False
    return str(payload.get("status") or "").lower() not in {
        "client_error",
        "service_not_ready",
        "status_error",
        "status_timeout",
    }


@router.get("/ml-signal/status")
async def get_ml_signal_status():
    """Return a cached, bounded ML status snapshot for browser diagnostics."""
    cache_key = _ml_signal_status_cache_key()
    stale_snapshot = _dashboard_heavy_cache_peek(
        cache_key,
        max_age_seconds=_DASHBOARD_ML_STATUS_STALE_TTL_SECONDS,
    )
    try:
        payload = await _await_dashboard_operation_bounded(
            _dashboard_heavy_cached(
                cache_key,
                _build_ml_signal_status,
                ttl_seconds=_DASHBOARD_ML_STATUS_CACHE_TTL_SECONDS,
                cache_if=_ml_signal_status_is_cacheable,
            ),
            timeout_seconds=_DASHBOARD_ML_STATUS_TIMEOUT_SECONDS,
            label="dashboard ML status",
        )
        if not _ml_signal_status_is_cacheable(payload) and isinstance(stale_snapshot, dict):
            stale = dict(stale_snapshot)
            stale.update(
                {
                    "status": "status_stale",
                    "stale": True,
                    "stale_reason": "ml_status_degraded",
                    "degraded_reason": str(
                        _safe_dict(payload).get("status") or "ml_status_degraded"
                    ),
                    "refresh_in_background": True,
                }
            )
            return sanitize_payload(stale)
        return sanitize_payload(payload)
    except TimeoutError:
        stale = stale_snapshot
        if isinstance(stale, dict):
            stale.update(
                {
                    "status": "status_stale",
                    "stale": True,
                    "stale_reason": "ml_status_timeout",
                    "degraded_reason": "ml_status_timeout",
                    "refresh_in_background": True,
                }
            )
            return sanitize_payload(stale)
        return {
            "available": False,
            "status": "status_timeout",
            "stale": False,
            "degraded_reason": "ml_status_timeout",
            "message": "本地 ML 状态刷新超时，页面已保留其它诊断数据。",
        }
    except Exception as exc:
        _log_dashboard_fallback("dashboard ML status fallback", exc)
        if isinstance(stale_snapshot, dict):
            stale = dict(stale_snapshot)
            stale.update(
                {
                    "status": "status_stale",
                    "stale": True,
                    "stale_reason": "ml_status_error",
                    "degraded_reason": "ml_status_error",
                    "refresh_in_background": True,
                }
            )
            return sanitize_payload(stale)
        return {
            "available": False,
            "status": "status_error",
            "stale": False,
            "degraded_reason": "ml_status_error",
            "error": safe_error_text(exc, limit=180),
            "message": "本地 ML 状态暂时不可用，页面已保留其它诊断数据。",
        }


def _trained_shadow_cursor(status: dict[str, Any], completed_total: int) -> int:
    """Use the evaluated training cursor, not just the retained Champion."""

    value = status.get("latest_training_shadow_cursor")
    if value is None:
        value = status.get("last_trained_completed_shadow_sample_count")
    cursor = _optional_non_negative_int(value)
    return cursor if cursor is not None and cursor <= completed_total else 0


def _optional_non_negative_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


@router.get("/local-ai-tools/status")
async def get_local_ai_tools_status():
    try:
        local_ai_tools = _dashboard_local_ai_tools_client()
    except Exception as exc:
        return {
            "available": False,
            "status": "client_error",
            "error": safe_error_text(exc, limit=180),
            "message": "本地量化工具客户端初始化失败。",
        }
    if not local_ai_tools:
        return {"available": False, "status": "service_not_ready"}
    try:
        # The model service status is a page diagnostic. Keep its transport
        # budget independent from training-data counters so a stalled probe
        # cannot make the whole dashboard endpoint hang indefinitely.
        try:
            status_operation = local_ai_tools.status(
                request_timeout=_DASHBOARD_LOCAL_AI_STATUS_TIMEOUT_SECONDS
            )
        except TypeError as exc:
            # Keep compatibility with lightweight test doubles and older
            # clients that predate the optional request_timeout keyword.
            if "request_timeout" not in str(exc):
                raise
            status_operation = local_ai_tools.status()
        status = await _await_dashboard_operation_bounded(
            status_operation,
            timeout_seconds=_DASHBOARD_LOCAL_AI_STATUS_TIMEOUT_SECONDS,
            label="dashboard local AI tools status",
        )
    except TimeoutError:
        stale_snapshot = getattr(local_ai_tools, "stale_status_snapshot", None)
        if callable(stale_snapshot):
            try:
                stale = stale_snapshot(
                    reason="local_ai_tools_status_timeout",
                    max_age_seconds=_DASHBOARD_LOCAL_AI_STATUS_STALE_MAX_AGE_SECONDS,
                )
            except Exception as exc:
                _log_dashboard_fallback("local ai tools stale status fallback", exc)
                stale = None
            if isinstance(stale, dict):
                return stale
        return {
            "available": False,
            "service_available": False,
            "status": "status_timeout",
            "error": "local_ai_tools_status_timeout",
            "message": "本地量化工具状态读取超时；训练统计不会阻塞页面。",
        }
    except Exception as exc:
        _log_dashboard_fallback("local ai tools status fallback", exc)
        return {
            "available": False,
            "status": "status_error",
            "error": safe_error_text(exc, limit=180),
            "message": "本地量化工具状态读取失败；请检查 18001 隧道、API Key 和服务健康接口。",
        }
    if isinstance(status, dict):
        try:
            from scripts.train_local_ai_tools_models import (
                _completed_shadow_sample_count,
                _completed_trade_sample_count,
            )

            async def _shadow_count_for_dashboard() -> int:
                try:
                    return int(await _completed_shadow_sample_count())
                except Exception as exc:
                    # A brand-new deployment may not have its epoch marker yet.
                    # Keep the diagnostic endpoint populated without weakening
                    # the training gate itself (training still requires the
                    # marker and therefore remains fail-closed).
                    _log_dashboard_fallback("local ai shadow cursor epoch fallback", exc)
                    from sqlalchemy import func, select

                    from db.session import get_read_session_ctx
                    from models.learning import ShadowBacktest

                    async with get_read_session_ctx() as session:
                        result = await session.execute(
                            select(func.count(ShadowBacktest.id)).where(
                                ShadowBacktest.status == "completed",
                                ShadowBacktest.long_return_pct.is_not(None),
                                ShadowBacktest.short_return_pct.is_not(None),
                            )
                        )
                        return int(result.scalar() or 0)

            async def _trade_count_for_dashboard() -> int:
                try:
                    return int(await _completed_trade_sample_count())
                except Exception as exc:
                    _log_dashboard_fallback("local ai trade cursor fallback", exc)
                    return 0

            (
                completed_shadow_count,
                completed_trade_count,
            ) = await _await_dashboard_operation_bounded(
                asyncio.gather(
                    _shadow_count_for_dashboard(),
                    _trade_count_for_dashboard(),
                ),
                timeout_seconds=_DASHBOARD_LOCAL_AI_CURSOR_TIMEOUT_SECONDS,
                label="local AI training cursor",
            )
            artifact_shadow_count = _safe_int_value(
                status.get("shadow_sample_count") or status.get("training_shadow_sample_count"),
                0,
            )
            artifact_trade_count = _safe_int_value(status.get("trade_sample_count"), 0)
            # Counters are supplemental diagnostics. Read the canonical scope
            # so the dashboard and trainer expose the same approved history.
            try:
                scope = training_data_scope()
            except Exception as exc:
                _log_dashboard_fallback("local ai training data scope fallback", exc)
                scope = {
                    "training_policy": CURRENT_TRAINING_EPOCH_POLICY,
                    "training_epoch_started_at": None,
                    "pre_epoch_data_training_allowed": False,
                    "training_data_started_at": None,
                    "historical_migration_status": "unavailable",
                    "approved_sample_counts": {},
                    "approved_sample_count_total": 0,
                }
            status.update(
                {
                    **scope,
                    "shadow_sample_count": int(completed_shadow_count),
                    "completed_shadow_sample_count": int(completed_shadow_count),
                    "training_shadow_sample_count": int(completed_shadow_count),
                    "total_shadow_sample_count": int(completed_shadow_count),
                    "trade_sample_count": int(completed_trade_count),
                    "completed_trade_sample_count": int(completed_trade_count),
                    "training_trade_sample_count": int(completed_trade_count),
                    "artifact_training_shadow_sample_count": artifact_shadow_count,
                    "artifact_training_trade_sample_count": artifact_trade_count,
                    "training_sample_source": "canonical_clean_training_scope",
                    "training_window_policy": CURRENT_TRAINING_EPOCH_POLICY,
                }
            )
        except TimeoutError:
            # Cursor counts are supplemental diagnostics. Preserve the remote
            # service/artifact status when a large historical query is slow.
            status.update(
                {
                    "training_cursor_status": "timeout",
                    "training_cursor_error": "local_ai_training_cursor_timeout",
                }
            )
        except Exception as exc:
            _log_dashboard_fallback("local ai tools training cursor fallback", exc)
        scheduler_state = _compact_training_scheduler_state(MODEL_TRAINING_STATE_STORE.read())
        scheduler_models = (
            scheduler_state.get("models") if isinstance(scheduler_state.get("models"), dict) else {}
        )
        status["model_training_scheduler_state"] = scheduler_state
        status["auto_train_persistent_models"] = {
            model_id: scheduler_models.get(model_id, {}) for model_id in LOCAL_AI_TOOL_MODEL_IDS
        }
        # Keep the active Champion immutable while making successful newer
        # training visible. A candidate can be newer yet remain blocked by
        # return-quality governance; hiding it made the UI look untrained.
        training_rows = [
            row
            for model_id in LOCAL_AI_TOOL_MODEL_IDS
            for row in [scheduler_models.get(model_id)]
            if isinstance(row, dict) and row.get("last_successful_training_at")
        ]
        training_rows.sort(
            key=lambda row: str(row.get("last_successful_training_at") or ""),
            reverse=True,
        )
        latest_row = training_rows[0] if training_rows else None
        attempt_rows = [
            row
            for model_id in LOCAL_AI_TOOL_MODEL_IDS
            for row in [scheduler_models.get(model_id)]
            if isinstance(row, dict) and (training_timeline(row).get("latest_training_attempt_at"))
        ]
        attempt_rows.sort(
            key=lambda row: str(training_timeline(row).get("latest_training_attempt_at") or ""),
            reverse=True,
        )
        latest_attempt_row = attempt_rows[0] if attempt_rows else None
        latest_result = (
            latest_row.get("last_successful_result") if isinstance(latest_row, dict) else {}
        )
        if not isinstance(latest_result, dict) and latest_row:
            result = latest_row.get("last_result")
            latest_result = result if isinstance(result, dict) and result.get("trained") else {}
        latest_result = latest_result if isinstance(latest_result, dict) else {}
        latest_governance = latest_result.get("governance_report")
        latest_governance = latest_governance if isinstance(latest_governance, dict) else {}
        latest_quality = latest_result.get("quality_report")
        latest_quality = latest_quality if isinstance(latest_quality, dict) else {}
        latest_quality_version = (
            latest_governance.get("data_quality_version")
            or latest_quality.get("data_quality_version")
            or latest_result.get("data_quality_version")
        )
        artifact_pointers = status.get("artifact_pointers")
        artifact_pointers = artifact_pointers if isinstance(artifact_pointers, dict) else {}
        challenger_pointer = artifact_pointers.get("challenger")
        challenger_pointer = challenger_pointer if isinstance(challenger_pointer, dict) else {}
        latest_artifact_version = (
            (
                challenger_pointer.get("version")
                if challenger_pointer.get("available") is True
                else None
            )
            or latest_result.get("artifact_version")
            or None
        )
        status["latest_training"] = {
            "state": latest_row.get("state") if latest_row else None,
            "trained_at": latest_row.get("last_successful_training_at") if latest_row else None,
            "artifact_version": latest_artifact_version,
            "data_quality_version": latest_quality_version,
            "training_mode": latest_result.get("training_mode") or "walk_forward",
            "reason": latest_result.get("reason"),
            "champion_retained": bool(latest_result.get("champion_retained")),
            "challenger_rejected": bool(latest_result.get("challenger_rejected")),
            "promotion_blocked": bool(
                latest_result.get("challenger_rejected")
                or latest_result.get("reason") == "trained_challenger_rejected"
                or latest_result.get("promotion_ready") is False
                or latest_result.get("live_ml_ready") is False
                or latest_governance.get("blocked_reason_count")
            ),
            "sample_cursor": latest_row.get("sample_cursor") if latest_row else None,
        }
        status.update(training_timeline(latest_attempt_row))
        status["latest_training_success_at"] = (
            latest_row.get("last_successful_training_at") if latest_row else None
        )
        check_rows = [
            row
            for model_id in LOCAL_AI_TOOL_MODEL_IDS
            for row in [scheduler_models.get(model_id)]
            if isinstance(row, dict) and row.get("last_check_at")
        ]
        latest_check = max(check_rows, key=lambda row: str(row["last_check_at"]), default=None)
        if latest_check:
            check_timeline = training_timeline(latest_check)
            for field in (
                "latest_training_check_at",
                "latest_training_check_state",
                "latest_training_check_reason",
                "latest_training_next_check_at",
            ):
                status[field] = check_timeline[field]
        status["latest_training_data_quality_version"] = latest_quality_version
        status["latest_training_artifact_version"] = latest_artifact_version
        status["latest_training_at"] = (
            latest_row.get("last_successful_training_at") if latest_row else None
        )
    return _compact_local_ai_tools_status_for_dashboard(status)


# The section implementations live in a dedicated reader module.  Keep these
# narrow wrappers here so existing route-level test seams and status contracts
# remain stable while the expensive database readers stay out of this module.
async def _build_authoritative_profit_observability(
    *, mode: str | None = None, since_hours: float | None = None
) -> dict[str, Any]:
    return await _model_observability_sections.build_authoritative_profit_observability(
        mode=mode,
        since_hours=since_hours,
    )


async def _build_expert_memory_observability(*, mode: str | None = None) -> dict[str, Any]:
    return await _model_observability_sections.build_expert_memory_observability(
        trading_service_active=_trading_service is not None,
        mode=mode,
    )


async def _latest_analysis_observability() -> dict[str, Any]:
    return await _model_observability_sections.latest_analysis_observability(
        ensemble_trader_name=ENSEMBLE_TRADER_NAME,
    )


async def _build_model_observability_snapshot(
    *,
    trade_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one versioned, read-only model/analysis observation snapshot."""

    async def bounded(builder: Callable[[], Awaitable[Any]], name: str) -> dict[str, Any]:
        try:
            value = await asyncio.wait_for(builder(), timeout=20.0)
            return (
                value
                if isinstance(value, dict)
                else {"status": "error", "degraded_reason": f"{name}_invalid"}
            )
        except TimeoutError:
            return {
                "status": "timeout",
                "degraded_reason": f"{name}_timeout",
            }
        except Exception as exc:
            _log_dashboard_fallback(f"{name} observability fallback", exc)
            return {
                "status": "error",
                "degraded_reason": f"{name}_error:{safe_error_text(exc, limit=120)}",
            }

    async def cached_section(
        key: tuple[Any, ...],
        builder: Callable[[], Awaitable[Any]],
        name: str,
        *,
        ttl_seconds: float,
        stale_ttl_seconds: float,
        timeout_seconds: float = 20.0,
    ) -> dict[str, Any]:
        # Peek before the fresh lookup: _dashboard_heavy_cache_get evicts an
        # expired entry, while stale-while-revalidate must retain that copy.
        stale = _dashboard_heavy_cache_peek(key, max_age_seconds=stale_ttl_seconds)
        fresh = _dashboard_heavy_cache_get(key, ttl_seconds=ttl_seconds)
        if isinstance(fresh, dict):
            fresh.setdefault("cache", {"hit": True, "stale": False})
            return fresh

        async def refresh_section() -> dict[str, Any]:
            try:
                value = await asyncio.wait_for(builder(), timeout=timeout_seconds)
                if not isinstance(value, dict):
                    return {"status": "error", "degraded_reason": f"{name}_invalid"}
                section_status = str(value.get("status") or "").strip().lower()
                if section_status not in {
                    "error",
                    "status_error",
                    "status_timeout",
                    "timeout",
                    "warming",
                }:
                    _dashboard_heavy_cache_set(key, value)
                return value
            except TimeoutError:
                return {"status": "timeout", "degraded_reason": f"{name}_timeout"}
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                _log_dashboard_fallback(f"{name} observability fallback", exc)
                return {
                    "status": "error",
                    "degraded_reason": f"{name}_error:{safe_error_text(exc, limit=120)}",
                }
            finally:
                task = _dashboard_model_observability_section_refresh_tasks.get(key)
                if task is asyncio.current_task():
                    _dashboard_model_observability_section_refresh_tasks.pop(key, None)

        def ensure_refresh_task() -> asyncio.Task[Any]:
            existing = _dashboard_model_observability_section_refresh_tasks.get(key)
            if existing is not None and not existing.done():
                return existing
            task = asyncio.create_task(refresh_section())
            _dashboard_model_observability_section_refresh_tasks[key] = task
            return task

        # Return stale data immediately while one bounded refresh runs in the
        # background. This keeps a slow diagnostic section from delaying the
        # whole model-observability response.
        if isinstance(stale, dict):
            ensure_refresh_task()
            stale["status"] = "stale"
            stale["stale"] = True
            stale["stale_reason"] = "refresh_in_background"
            stale["degraded_reason"] = "refresh_in_background"
            stale["cache"] = {
                "hit": True,
                "stale": True,
                "refresh_in_background": True,
            }
            return stale

        task = ensure_refresh_task()
        try:
            value = await asyncio.shield(task)
            return (
                value
                if isinstance(value, dict)
                else {
                    "status": "error",
                    "degraded_reason": f"{name}_invalid",
                }
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            _log_dashboard_fallback(f"{name} observability fallback", exc)
            return {
                "status": "error",
                "degraded_reason": f"{name}_error:{safe_error_text(exc, limit=120)}",
            }

    async def trade_section() -> dict[str, Any]:
        if isinstance(trade_snapshot, dict):
            return copy.deepcopy(trade_snapshot)
        return await cached_section(
            ("trade-observability",),
            _build_trade_observability_snapshot,
            "trade",
            ttl_seconds=30.0,
            stale_ttl_seconds=10 * 60.0,
            timeout_seconds=15.0,
        )

    async def local_ml_section() -> dict[str, Any]:
        return await cached_section(
            ("model-observability-local-ml",),
            get_ml_signal_status,
            "local_ml",
            ttl_seconds=_DASHBOARD_MODEL_OBSERVABILITY_TTL_SECONDS,
            stale_ttl_seconds=_DASHBOARD_MODEL_OBSERVABILITY_STALE_TTL_SECONDS,
            timeout_seconds=8.0,
        )

    async def local_tools_section() -> dict[str, Any]:
        return await cached_section(
            ("model-observability-local-ai-tools",),
            get_local_ai_tools_status,
            "local_ai_tools",
            ttl_seconds=_DASHBOARD_MODEL_OBSERVABILITY_TTL_SECONDS,
            stale_ttl_seconds=_DASHBOARD_MODEL_OBSERVABILITY_STALE_TTL_SECONDS,
            # The remote status call is diagnostic and may include a large
            # manifest. Keep it off the request path while allowing one
            # bounded refresh to finish instead of falsely reporting timeout.
            timeout_seconds=12.0,
        )

    async def analysis_section() -> dict[str, Any]:
        return await cached_section(
            ("model-observability-analysis",),
            _latest_analysis_observability,
            "analysis",
            ttl_seconds=_DASHBOARD_MODEL_OBSERVABILITY_TTL_SECONDS,
            stale_ttl_seconds=_DASHBOARD_MODEL_OBSERVABILITY_STALE_TTL_SECONDS,
            timeout_seconds=8.0,
        )

    async def expert_memory_section() -> dict[str, Any]:
        return await cached_section(
            ("expert-memory-observability",),
            _build_expert_memory_observability,
            "expert_memory",
            ttl_seconds=_DASHBOARD_EXPERT_MEMORY_CACHE_TTL_SECONDS,
            stale_ttl_seconds=_DASHBOARD_EXPERT_MEMORY_STALE_TTL_SECONDS,
            timeout_seconds=12.0,
        )

    local_ml, local_tools, analysis, trade, expert_memory = await asyncio.gather(
        local_ml_section(),
        local_tools_section(),
        analysis_section(),
        trade_section(),
        expert_memory_section(),
    )
    scheduler = _compact_training_scheduler_state(MODEL_TRAINING_STATE_STORE.read())
    specialist_report = load_model_training_report(
        "phase3/specialist_shadow_evaluation_latest.json"
    )
    from web_dashboard.api import model_training_status as model_training_status_api

    model_server_report = (
        model_training_status_api._model_server_report_with_runtime_configuration()
    )
    registry = build_model_training_registry(
        local_ml_status=local_ml,
        local_tools_status=local_tools,
        specialist_report=specialist_report,
        model_server_report=model_server_report,
        contribution_performance={},
    )
    sections = {
        "local_ml": local_ml,
        "local_ai_tools": local_tools,
        "analysis": analysis,
        "trade": trade,
        "expert_memory": expert_memory,
    }
    status, degraded_sections = status_from_sections(sections)
    degraded_reason = (
        ",".join(
            str(sections[name].get("degraded_reason") or name)
            for name in degraded_sections
            if isinstance(sections.get(name), dict)
        )
        or None
    )
    return build_snapshot(
        {
            "sections": sections,
            "scheduler": scheduler,
            "registry": registry,
            "expected_expert_names": list(MARKET_ANALYSIS_EXPERT_NAMES),
            "expected_expert_count": len(MARKET_ANALYSIS_EXPERT_NAMES),
            "analysis_round_id": analysis.get("round_id"),
            "analysis_quality": analysis,
            "trade_observability": trade,
            "expert_memory_observability": expert_memory,
            "model_roles": {
                "active": [
                    row.get("model_id")
                    for row in registry.get("models", [])
                    if row.get("lifecycle") in {"active", "live"}
                ],
                "challenger": [
                    row.get("model_id")
                    for row in registry.get("models", [])
                    if row.get("lifecycle") == "canary"
                    or row.get("evaluation_mode") == "shadow_evaluating"
                ],
                "baseline": ["no_model_baseline"],
            },
            "promotion_evidence": {
                "required": [
                    "fee_after_realized_net_pnl",
                    "return_lcb",
                    "profit_factor",
                    "max_drawdown",
                    "out_of_sample",
                    "long_short_split",
                ],
                "models": [
                    {
                        "model_id": row.get("model_id"),
                        "lifecycle": row.get("lifecycle"),
                        "sample_count": row.get("sample_count"),
                        "quality_state": row.get("quality_state"),
                        "live_ml_ready": row.get("live_ml_ready") is True,
                        "blocking_reasons": row.get("blocking_reasons") or [],
                        "artifact_identity_verified": row.get("identity_verified") is True,
                        "return_lcb": row.get("return_lcb_pct"),
                        "profit_factor": row.get("profit_factor"),
                        "max_drawdown": row.get("max_drawdown"),
                        "out_of_sample": row.get("out_of_sample")
                        or row.get("sample_scope")
                        or row.get("evaluation_mode"),
                        "long_short_split": row.get("long_short_split"),
                    }
                    for row in registry.get("models", [])
                    if isinstance(row, dict)
                ],
            },
            "degraded_sections": degraded_sections,
            "conclusion": (
                "模型和分析证据可用"
                if status == "ok"
                else "模型/分析证据不完整，当前只可观察，不能据此授权生产"
            ),
        },
        status=status,
        source="dashboard.model_observability",
        stale_after_seconds=120.0,
        degraded_reason=degraded_reason,
    )


async def _build_trade_observability_snapshot() -> dict[str, Any]:
    """Aggregate bounded trade/execution facts into one truthful read snapshot."""

    # No paper-trading worker means there is no new execution lifecycle to
    # audit. Avoid issuing four heavyweight database/exchange reads on every
    # model-observability refresh; return a truthful deferred state instead.
    if _trading_service is None:
        return build_snapshot(
            {
                "window_hours": 24,
                "counts_are_observed": False,
                "observed": False,
                "sections": {},
                "degraded_sections": ["trading_service"],
                "conclusion": "纸面交易服务未运行，交易事实审计等待交易服务恢复。",
            },
            status="deferred",
            source="dashboard.trade_observability",
            stale_after_seconds=120.0,
            degraded_reason="trading_service_inactive",
        )

    async def run_bounded(
        factory: Callable[[], Awaitable[Any]], name: str, timeout_seconds: float
    ) -> dict[str, Any]:
        try:
            value = await asyncio.wait_for(factory(), timeout=timeout_seconds)
            return (
                value
                if isinstance(value, dict)
                else {"status": "error", "degraded_reason": f"{name}_invalid"}
            )
        except TimeoutError:
            return {"status": "timeout", "degraded_reason": f"{name}_timeout"}
        except Exception as exc:
            _log_dashboard_fallback(f"{name} trade observability fallback", exc)
            return {
                "status": "error",
                "degraded_reason": f"{name}_error:{safe_error_text(exc, limit=120)}",
            }

    async def contract_report() -> dict[str, Any]:
        from services.trade_execution_contract import TradeExecutionContractService

        return await TradeExecutionContractService().report(hours=24, limit=500)

    async def fact_report() -> dict[str, Any]:
        from services.okx_trade_fact_integrity import OkxTradeFactIntegrityService

        return await OkxTradeFactIntegrityService(lookback_hours=24, limit=500).audit()

    async def protection_report() -> dict[str, Any]:
        selected_mode = "live" if mode_manager.mode.value == "live" else "paper"
        return await _dashboard_okx_protection_audit(selected_mode)

    contract, facts, protection, attribution = await asyncio.gather(
        run_bounded(contract_report, "trade_execution_contract", 15.0),
        run_bounded(fact_report, "okx_trade_fact_integrity", 15.0),
        run_bounded(protection_report, "okx_protection_inventory", 10.0),
        run_bounded(
            lambda: _build_authoritative_profit_observability(
                mode=mode_manager.mode.value,
                since_hours=24,
            ),
            "authoritative_profit_attribution",
            15.0,
        ),
    )

    contract_summary = contract.get("summary") if isinstance(contract.get("summary"), dict) else {}
    contract_available = contract.get("report_available", True) is not False and contract.get(
        "status"
    ) not in {"timeout", "error"}
    contract_violations = int(contract_summary.get("contract_violation_count") or 0)
    fill_sync_pending = int(
        contract_summary.get("entry_authoritative_fill_sync_pending_count") or 0
    )
    contract_state = (
        "ok"
        if contract_available and contract_violations == 0 and fill_sync_pending == 0
        else "partial"
        if contract_available
        else str(contract.get("status") or "error")
    )

    kind_counts = facts.get("kind_counts") if isinstance(facts.get("kind_counts"), dict) else {}
    unassigned_fill_count = sum(
        int(value or 0)
        for key, value in kind_counts.items()
        if str(key)
        in {
            "order_position_missing",
            "position_order_link_missing_local_order",
            "position_missing_entry_order_link",
            "closed_position_missing_close_order_link",
        }
    )
    duplicate_funding_count = sum(
        int(value or 0)
        for key, value in kind_counts.items()
        if "funding" in str(key).lower() and "duplicate" in str(key).lower()
    )
    fact_raw_status = str(facts.get("status") or "missing").lower()
    fact_state = (
        "ok"
        if fact_raw_status == "ok"
        else "partial"
        if fact_raw_status == "warning"
        else "error"
        if fact_raw_status == "critical"
        else fact_raw_status
    )

    protection_available = protection.get("available", True) is not False and protection.get(
        "status"
    ) not in {"timeout", "error"}
    protection_gaps = (
        len(protection.get("missing_keys") or [])
        + len(protection.get("orphan_keys") or [])
        + len(protection.get("coverage_mismatches") or [])
        + int(protection.get("invalid_order_count") or 0)
    )
    protection_state = (
        "ok"
        if protection_available and protection_gaps == 0
        else "partial"
        if protection_available
        else str(protection.get("status") or "missing")
    )
    sections = {
        "execution_contract": {"status": contract_state},
        "trade_facts": {"status": fact_state},
        "protection": {"status": protection_state},
        "profit_attribution": {"status": str(attribution.get("status") or "missing")},
    }
    status, degraded_sections = status_from_sections(sections)
    return build_snapshot(
        {
            "window_hours": 24,
            "counts_are_observed": True,
            "unresolved_execution_contract_count": contract_violations + fill_sync_pending,
            "contract_violation_count": contract_violations,
            "authoritative_fill_sync_pending_count": fill_sync_pending,
            "unassigned_fill_count": unassigned_fill_count,
            "duplicate_funding_attribution_count": duplicate_funding_count,
            "funding_attribution_observed": any(
                "funding" in str(key).lower() for key in kind_counts
            ),
            "profit_attribution": attribution,
            "protection_gap_count": protection_gaps,
            "sections": {
                "execution_contract": contract,
                "trade_facts": facts,
                "protection": protection,
            },
            "degraded_sections": degraded_sections,
            "conclusion": (
                "最近24小时交易事实、执行合同和保护单均无新增异常"
                if status == "ok"
                else "交易闭环仍有异常或观察项，不能据此放开生产交易"
            ),
        },
        status=status,
        source="dashboard.trade_observability",
        stale_after_seconds=120.0,
        degraded_reason=",".join(degraded_sections) or None,
    )


@router.get("/trade-observability/snapshot")
async def get_trade_observability_snapshot() -> dict[str, Any]:
    return sanitize_payload(
        await _dashboard_heavy_cached(
            ("trade-observability",),
            _build_trade_observability_snapshot,
            ttl_seconds=30.0,
        )
    )


async def _refresh_model_observability_cache() -> None:
    global _model_observability_refresh_task
    try:
        await _dashboard_heavy_cached(
            ("model-observability",),
            _build_model_observability_snapshot,
            ttl_seconds=20.0,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        _log_dashboard_fallback("model observability background refresh failed", exc)
    finally:
        _model_observability_refresh_task = None


async def _get_model_observability_snapshot_for_refresh() -> dict[str, Any]:
    """Build the complete snapshot only from an explicit background caller."""

    return await _dashboard_heavy_cached(
        ("model-observability",),
        _build_model_observability_snapshot,
        ttl_seconds=20.0,
    )


async def shutdown_dashboard_observability_tasks() -> None:
    global _model_observability_refresh_task
    task = _model_observability_refresh_task
    _model_observability_refresh_task = None
    tasks = [task] if task is not None else []
    tasks.extend(_dashboard_summary_refresh_tasks.values())
    _dashboard_summary_refresh_tasks.clear()
    for pending in tasks:
        if pending.done():
            continue
        pending.cancel()
        try:
            await pending
        except asyncio.CancelledError:
            pass
    for task in list(_dashboard_open_position_snapshot_refresh_tasks.values()):
        if task.done():
            continue
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    _dashboard_open_position_snapshot_refresh_tasks.clear()
    for task in list(_dashboard_open_position_evidence_refresh_tasks.values()):
        if task.done():
            continue
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    _dashboard_open_position_evidence_refresh_tasks.clear()
    _dashboard_open_position_evidence_cache.clear()
    for task in list(_dashboard_model_contribution_stats_refresh_tasks.values()):
        if task.done():
            continue
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    _dashboard_model_contribution_stats_refresh_tasks.clear()
    for task in list(_dashboard_model_observability_section_refresh_tasks.values()):
        if task.done():
            continue
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    _dashboard_model_observability_section_refresh_tasks.clear()


def _warming_model_observability_payload() -> dict[str, Any]:
    checked_at = datetime.now(UTC).isoformat()
    warming = {"status": "warming", "degraded_reason": "initial_refresh_in_progress"}
    return {
        "status": "warming",
        "source": "dashboard.model_observability",
        "checked_at": checked_at,
        "conclusion": "模型观察结果正在后台生成。",
        "sections": {
            "local_ml": warming,
            "local_ai_tools": warming,
            "analysis": warming,
            "trade": warming,
            "expert_memory": warming,
        },
        "registry": {"models": [], "summary": {}},
        "scheduler": {},
        "cache": {
            "hit": False,
            "refresh_in_background": True,
            "reason": "initial_refresh_in_progress",
        },
    }


async def _cold_model_observability_payload() -> dict[str, Any]:
    """Return truthful local model state while the heavy snapshot warms up.

    The full snapshot intentionally includes slow analysis, trade and memory
    readers.  Those readers must not make the first dashboard request claim
    that every model is unavailable.  Local model status is bounded and shown
    immediately; the remaining sections stay explicitly in ``warming`` until
    the background refresh has real data.
    """

    async def bounded_local(
        key: tuple[Any, ...],
        builder: Callable[[], Awaitable[Any]],
        name: str,
    ) -> dict[str, Any]:
        stale = _dashboard_heavy_cache_peek(
            key, max_age_seconds=_DASHBOARD_MODEL_OBSERVABILITY_STALE_TTL_SECONDS
        )
        if isinstance(stale, dict):
            stale["status"] = "status_stale"
            stale["stale"] = True
            stale["stale_reason"] = "initial_snapshot_refresh_in_progress"
            stale["degraded_reason"] = "initial_snapshot_refresh_in_progress"
            return stale
        try:
            value = await asyncio.wait_for(builder(), timeout=3.0)
            if isinstance(value, dict):
                return value
            return {"status": "status_error", "degraded_reason": f"{name}_invalid"}
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            return {
                "status": "status_timeout",
                "degraded_reason": f"{name}_status_timeout",
            }
        except Exception as exc:
            _log_dashboard_fallback(f"{name} cold observability fallback", exc)
            return {
                "status": "status_error",
                "degraded_reason": f"{name}_status_error:{safe_error_text(exc, limit=120)}",
            }

    local_ml, local_tools = await asyncio.gather(
        bounded_local(
            ("model-observability-local-ml",),
            get_ml_signal_status,
            "local_ml",
        ),
        bounded_local(
            ("model-observability-local-ai-tools",),
            get_local_ai_tools_status,
            "local_ai_tools",
        ),
    )
    analysis = {"status": "warming", "degraded_reason": "initial_refresh_in_progress"}
    trade = {"status": "warming", "degraded_reason": "initial_refresh_in_progress"}
    expert_memory = {
        "status": "warming",
        "degraded_reason": "initial_refresh_in_progress",
    }
    scheduler = _compact_training_scheduler_state(MODEL_TRAINING_STATE_STORE.read())
    specialist_report = load_model_training_report(
        "phase3/specialist_shadow_evaluation_latest.json"
    )
    from web_dashboard.api import model_training_status as model_training_status_api

    try:
        model_server_report = (
            model_training_status_api._model_server_report_with_runtime_configuration()
        )
    except Exception as exc:
        _log_dashboard_fallback("model server cold registry fallback", exc)
        model_server_report = {}
    registry = build_model_training_registry(
        local_ml_status=local_ml,
        local_tools_status=local_tools,
        specialist_report=specialist_report,
        model_server_report=model_server_report,
        contribution_performance={},
    )
    sections = {
        "local_ml": local_ml,
        "local_ai_tools": local_tools,
        "analysis": analysis,
        "trade": trade,
        "expert_memory": expert_memory,
    }
    return build_snapshot(
        {
            "sections": sections,
            "scheduler": scheduler,
            "registry": registry,
            "expected_expert_names": list(MARKET_ANALYSIS_EXPERT_NAMES),
            "expected_expert_count": len(MARKET_ANALYSIS_EXPERT_NAMES),
            "analysis_round_id": None,
            "analysis_quality": analysis,
            "trade_observability": trade,
            "expert_memory_observability": expert_memory,
            "model_roles": {
                "active": [],
                "challenger": [],
                "baseline": ["no_model_baseline"],
            },
            "degraded_sections": ["analysis", "trade", "expert_memory"],
            "conclusion": "本地模型状态已读取；分析、交易和专家记忆正在后台刷新。",
            "cache": {
                "hit": False,
                "refresh_in_background": True,
                "reason": "initial_refresh_in_progress",
            },
        },
        status="warming",
        source="dashboard.model_observability",
        stale_after_seconds=120.0,
        degraded_reason="initial_refresh_in_progress",
    )


@router.get("/model-observability/snapshot")
async def get_model_observability_snapshot(request: Request = None) -> dict[str, Any]:
    """Return a fast cached snapshot; cold refreshes run in the background."""

    global _model_observability_refresh_task
    key = ("model-observability",)
    cached = _dashboard_heavy_cache_peek(
        key,
        max_age_seconds=_DASHBOARD_MODEL_OBSERVABILITY_TTL_SECONDS,
    )
    if cached is not None:
        cached["cache"] = {"hit": True, "refresh_in_background": False}
        return sanitize_payload(cached)
    if _model_observability_refresh_task is None or _model_observability_refresh_task.done():
        _model_observability_refresh_task = asyncio.create_task(
            _refresh_model_observability_cache()
        )
    stale = _dashboard_heavy_cache_peek(
        key,
        max_age_seconds=_DASHBOARD_MODEL_OBSERVABILITY_STALE_TTL_SECONDS,
    )
    if isinstance(stale, dict):
        stale["status"] = "stale"
        stale["stale"] = True
        stale["stale_reason"] = "refresh_in_background"
        stale["cache"] = {
            "hit": True,
            "stale": True,
            "refresh_in_background": True,
        }
        return sanitize_payload(stale)
    return sanitize_payload(await _cold_model_observability_payload())


def _count_timeout_statuses(value: Any) -> int:
    if isinstance(value, dict):
        count = 1 if str(value.get("status") or "").lower() == "timeout" else 0
        return count + sum(_count_timeout_statuses(item) for item in value.values())
    if isinstance(value, list):
        return sum(_count_timeout_statuses(item) for item in value)
    return 0


async def _continuous_observation_system_restart_count() -> int | None:
    """Read restart counters when systemd is available; otherwise use dashboard process data."""

    from services.dashboard_runtime_metrics import get_dashboard_runtime_metrics

    fallback = get_dashboard_runtime_metrics(
        settings.data_dir / "dashboard_runtime_metrics.json"
    ).snapshot()
    try:
        process = await asyncio.create_subprocess_exec(
            "systemctl",
            "show",
            "--property=NRestarts",
            "--value",
            "bb-dashboard.service",
            "bb-paper-trading.service",
            "bb-model-tunnels.service",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, _stderr = await asyncio.wait_for(process.communicate(), timeout=2.0)
        except TimeoutError:
            process.kill()
            await process.wait()
            return int(fallback.get("process_restart_count") or 0)
        if process.returncode != 0:
            return int(fallback.get("process_restart_count") or 0)
        values = [
            int(line)
            for line in stdout.decode(errors="replace").splitlines()
            if line.strip().isdigit()
        ]
        return sum(values) if len(values) == 3 else int(fallback.get("process_restart_count") or 0)
    except (FileNotFoundError, OSError, ValueError):
        return int(fallback.get("process_restart_count") or 0)


async def _continuous_analysis_metrics() -> dict[str, Any]:
    """Calculate interval and duplicate facts from persisted decisions."""

    try:
        from sqlalchemy import distinct, func, select

        from db.session import get_session_ctx
        from models.decision import AIDecision

        since = datetime.now(UTC) - timedelta(hours=24)
        async with get_session_ctx() as session:
            result = await session.execute(
                select(AIDecision.created_at)
                .where(AIDecision.created_at >= since)
                .order_by(AIDecision.created_at.asc(), AIDecision.id.asc())
                .limit(2000)
            )
            timestamps = [value for (value,) in result.all() if isinstance(value, datetime)]
            count_result = await session.execute(
                select(
                    func.count(AIDecision.id),
                    func.count(distinct(AIDecision.analysis_idempotency_key)),
                ).where(
                    AIDecision.created_at >= since,
                    AIDecision.analysis_idempotency_key.is_not(None),
                )
            )
            total_with_keys, distinct_keys = count_result.one()
        max_gap = None
        if len(timestamps) >= 2:
            max_gap = max(
                max((right - left).total_seconds(), 0.0)
                for left, right in zip(timestamps, timestamps[1:], strict=False)
            )
        duplicate_count = max(int(total_with_keys or 0) - int(distinct_keys or 0), 0)
        return {
            "max_analysis_interval_seconds": max_gap,
            "duplicate_analysis_count": duplicate_count,
        }
    except Exception as exc:
        return {
            "blocked_reason": f"analysis_metrics_error:{type(exc).__name__}",
        }


async def collect_continuous_observation_metrics() -> dict[str, Any]:
    """Collect only persisted/runtime facts for the acceptance observer."""

    from services.dashboard_runtime_metrics import get_dashboard_runtime_metrics
    from web_dashboard.api import data_collection as data_collection_api

    async def bounded(factory: Callable[[], Awaitable[Any]], name: str) -> Any:
        try:
            return await asyncio.wait_for(factory(), timeout=20.0)
        except Exception as exc:
            return {"status": "error", "degraded_reason": f"{name}:{type(exc).__name__}"}

    analysis_task = asyncio.create_task(bounded(_continuous_analysis_metrics, "analysis_metrics"))
    trade = await bounded(
        lambda: _dashboard_heavy_cached(
            ("trade-observability",),
            _build_trade_observability_snapshot,
            ttl_seconds=30.0,
        ),
        "trade_observability",
    )
    model = await bounded(
        lambda: _dashboard_heavy_cached(
            ("model-observability",),
            lambda: _build_model_observability_snapshot(
                trade_snapshot=trade if isinstance(trade, dict) else None
            ),
            ttl_seconds=20.0,
        ),
        "model_observability",
    )
    analysis = await analysis_task
    persisted = data_collection_api.load_persisted_data_collection_status(False)
    data = persisted[1] if isinstance(persisted, tuple) and len(persisted) == 2 else None
    if not isinstance(data, dict):
        data = await bounded(
            lambda: data_collection_api.get_data_collection_status(
                include_feature_coverage=False,
                start_background_refresh=True,
                wait_for_initial_refresh=False,
            ),
            "data_collection",
        )
    trade = trade if isinstance(trade, dict) else {}
    model = model if isinstance(model, dict) else {}
    analysis = analysis if isinstance(analysis, dict) else {}
    data = data if isinstance(data, dict) else {}
    runtime_metrics = await _continuous_observation_system_restart_count()
    runtime = get_dashboard_runtime_metrics(
        settings.data_dir / "dashboard_runtime_metrics.json"
    ).snapshot()
    timeout_count = int(runtime.get("dashboard_timeout_count") or 0)
    if str(data.get("status") or "").lower() in {"warming", "error", "timeout"}:
        data_timeout_count: int | None = None
    else:
        data_timeout_count = _count_timeout_statuses(data)
    scheduler = model.get("scheduler") if isinstance(model.get("scheduler"), dict) else {}
    training_state_clear = (
        bool(scheduler)
        and scheduler.get("status") not in {"error", "unavailable"}
        and scheduler.get("heartbeat_stale") is not True
        and scheduler.get("training_timeout_exceeded") is not True
    )
    attribution = (
        trade.get("profit_attribution") if isinstance(trade.get("profit_attribution"), dict) else {}
    )
    metrics: dict[str, Any] = {
        "service_restart_count": runtime_metrics,
        "dashboard_timeout_storm_count": timeout_count,
        "max_analysis_interval_seconds": analysis.get("max_analysis_interval_seconds"),
        "duplicate_analysis_count": analysis.get("duplicate_analysis_count"),
        "unexplained_data_collection_timeout_count": data_timeout_count,
        "unresolved_trade_contract_count": trade.get("unresolved_execution_contract_count"),
        "unassigned_fill_count": trade.get("unassigned_fill_count"),
        "duplicate_funding_attribution_count": trade.get("duplicate_funding_attribution_count"),
        "model_tunnel_unresolved_timeout_count": _count_timeout_statuses(model),
        "training_state_clear": training_state_clear if scheduler else None,
        "attribution_mismatch_count": attribution.get("attribution_mismatch_count"),
        "source": "dashboard.runtime_observation_collector",
    }
    reasons = [
        f"{name}:{value.get('degraded_reason') or value.get('status')}"
        for name, value in (
            ("trade", trade),
            ("model", model),
            ("analysis", analysis),
            ("data", data),
        )
        if isinstance(value, dict)
        and str(value.get("status") or "").lower() in {"error", "timeout"}
    ]
    deferred_reasons = [
        f"{name}:{value.get('degraded_reason') or value.get('status')}"
        for name, value in (
            ("trade", trade),
            ("model", model),
            ("analysis", analysis),
            ("data", data),
        )
        if isinstance(value, dict) and str(value.get("status") or "").lower() == "deferred"
    ]
    if reasons:
        metrics["collection_errors"] = ";".join(reasons)[:300]
    if deferred_reasons:
        metrics["blocked_reason"] = ";".join(deferred_reasons)[:300]
    return metrics


@router.get("/continuous-observation/snapshot")
async def get_continuous_observation_snapshot() -> dict[str, Any]:
    """Return the real elapsed 24/72-hour acceptance window state."""

    windows = {
        str(hours): store.snapshot() for hours, store in CONTINUOUS_OBSERVATION_STORES.items()
    }
    statuses = [snapshot.get("status") for snapshot in windows.values()]
    worker = CONTINUOUS_OBSERVATION_WORKER_STATE.read()
    worker_deferred = worker.get("status") == "deferred"
    overall_status = (
        "passed"
        if all(status == "passed" for status in statuses)
        else "blocked"
        if any(status == "blocked" for status in statuses)
        else "observing"
        if any(status == "observing" for status in statuses)
        else "deferred"
        if worker_deferred
        else "not_started"
    )
    return sanitize_payload(
        build_snapshot(
            {
                "windows": windows,
                "required_windows": [24, 72],
                "worker": worker,
                "deferred_reason": worker.get("last_deferred_reason") if worker_deferred else None,
            },
            status=overall_status,
            source="dashboard.continuous_observation",
            stale_after_seconds=300.0,
        )
    )


@router.post("/continuous-observation/start")
async def start_continuous_observation(required_hours: int = 24) -> dict[str, Any]:
    """Start a real window only after a complete, healthy baseline is collected."""

    try:
        from services.continuous_observation import observation_metrics_ready

        store = CONTINUOUS_OBSERVATION_STORES[int(required_hours)]
        existing = store.snapshot()
        if existing.get("status") != "not_started":
            snapshot = existing
        else:
            baseline = await collect_continuous_observation_metrics()
            if not observation_metrics_ready(baseline):
                return sanitize_payload(
                    build_snapshot(
                        {
                            "required_hours": required_hours,
                            "baseline": baseline,
                        },
                        status="blocked",
                        source="dashboard.continuous_observation",
                        degraded_reason="observation_baseline_incomplete",
                    )
                )
            snapshot = store.start(
                required_hours=required_hours,
                baseline_metrics=baseline,
            )
    except (KeyError, ValueError) as exc:
        return sanitize_payload(
            build_snapshot(
                {"error": str(exc), "required_hours": required_hours},
                status="error",
                source="dashboard.continuous_observation",
                degraded_reason="invalid_observation_window",
            )
        )
    return sanitize_payload(
        build_snapshot(
            snapshot,
            status=snapshot.get("status"),
            source="dashboard.continuous_observation",
            stale_after_seconds=300.0,
        )
    )


@router.post("/continuous-observation/record")
async def record_continuous_observation(metrics: dict[str, Any]) -> dict[str, Any]:
    """Record one externally collected metric sample for the active window."""

    try:
        payload = dict(metrics or {})
        required_hours = int(payload.pop("required_hours", 24))
        store = CONTINUOUS_OBSERVATION_STORES[required_hours]
        snapshot = store.record(payload)
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        return sanitize_payload(
            build_snapshot(
                {"error": str(exc)},
                status="blocked",
                source="dashboard.continuous_observation",
                degraded_reason="observation_sample_rejected",
            )
        )
    return sanitize_payload(
        build_snapshot(
            snapshot,
            status=snapshot.get("status"),
            source="dashboard.continuous_observation",
            stale_after_seconds=300.0,
        )
    )


@router.get("/server-monitor/status")
async def get_server_monitor_status():
    return await get_server_monitor_status_async()


async def _build_dashboard_summary() -> dict[str, Any]:
    """Build the dashboard summary once per short cache window."""
    selected_mode = mode_manager.mode.value
    okx_account_result, positions_result = await asyncio.gather(
        _get_dashboard_okx_account_snapshot(selected_mode),
        _fetch_dashboard_okx_positions(selected_mode),
        return_exceptions=True,
    )
    if isinstance(okx_account_result, Exception):
        _log_dashboard_fallback(
            "dashboard summary realtime balance refresh failed",
            okx_account_result,
            mode=selected_mode,
        )
        okx_account = None
    else:
        okx_account = okx_account_result
    if isinstance(positions_result, Exception):
        _log_dashboard_fallback(
            "dashboard summary realtime position refresh failed",
            positions_result,
            mode=selected_mode,
        )

    market_state = await _build_open_position_market_snapshot(selected_mode)

    pnl_summary = await _get_execution_pnl_summary(
        selected_mode,
        balance_snapshot=okx_account or {},
    )
    execution_account = _build_execution_account_status(
        selected_mode,
        paper_summary=None,
        okx_account=okx_account,
        pnl_summary=pnl_summary,
    )
    account_summaries = [execution_account]

    trading_stats = await _trading_stats_with_runtime_heartbeat(selected_mode)
    today_decisions_total = await _get_today_ai_decision_count(selected_mode)

    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "market": market_state,
        "model_rankings": [],
        "expected_expert_names": list(MARKET_ANALYSIS_EXPERT_NAMES),
        "expected_expert_count": len(MARKET_ANALYSIS_EXPERT_NAMES),
        "execution_account": execution_account,
        "accounts": account_summaries,
        "okx_account": okx_account,
        **trading_stats,
        "mode": selected_mode,
        "paused": mode_manager.is_paused,
        "today_decisions_total": today_decisions_total,
        "today_decisions_timezone": "Asia/Shanghai",
    }


async def _refresh_dashboard_summary_cache(key: tuple[Any, ...]) -> None:
    try:
        cached_entry = _dashboard_heavy_cache.get(key)
        if cached_entry is not None:
            cached_at, cached_payload = cached_entry
            age_seconds = max((datetime.now(UTC) - cached_at).total_seconds(), 0.0)
            if age_seconds <= _DASHBOARD_SUMMARY_STALE_CACHE_TTL_SECONDS:
                _dashboard_summary_stale_cache[key] = (
                    cached_at,
                    copy.deepcopy(cached_payload),
                )
        payload = await _dashboard_heavy_cached(
            key,
            _build_dashboard_summary,
            ttl_seconds=_DASHBOARD_SUMMARY_CACHE_TTL_SECONDS,
        )
        if isinstance(payload, dict) and payload.get("status") not in {"warming", "deferred"}:
            _dashboard_summary_stale_cache[key] = (
                datetime.now(UTC),
                copy.deepcopy(payload),
            )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        _log_dashboard_fallback("dashboard summary background refresh failed", exc)
    finally:
        _dashboard_summary_refresh_tasks.pop(key, None)


def _dashboard_summary_from_stale_cache(
    key: tuple[Any, ...],
    cached_at: datetime,
    cached_payload: Any,
    *,
    refresh_in_background: bool,
) -> dict[str, Any]:
    stale_payload = copy.deepcopy(cached_payload)
    stale_payload["cache"] = {
        "hit": True,
        "stale": True,
        "refresh_in_background": refresh_in_background,
        "age_seconds": round(max((datetime.now(UTC) - cached_at).total_seconds(), 0.0), 3),
    }
    return stale_payload


def _start_dashboard_summary_refresh(key: tuple[Any, ...]) -> asyncio.Task[Any]:
    task = _dashboard_summary_refresh_tasks.get(key)
    if task is not None and not task.done():
        return task
    task = asyncio.create_task(_refresh_dashboard_summary_cache(key))
    _dashboard_summary_refresh_tasks[key] = task
    return task


def _dashboard_summary_warming_payload() -> dict[str, Any]:
    return {
        "status": "warming",
        "timestamp": datetime.now(UTC).isoformat(),
        "mode": mode_manager.mode.value,
        "paused": mode_manager.is_paused,
        "market": {},
        "model_rankings": [],
        "expected_expert_names": list(MARKET_ANALYSIS_EXPERT_NAMES),
        "expected_expert_count": len(MARKET_ANALYSIS_EXPERT_NAMES),
        "execution_account": {},
        "accounts": [],
        "okx_account": {},
        "today_decisions_total": None,
        "today_decisions_timezone": "Asia/Shanghai",
        "cache": {
            "hit": False,
            "refresh_in_background": True,
            "reason": "initial_refresh_in_progress",
        },
    }


@router.get("/dashboard/summary")
async def get_dashboard_summary(request: Request = None):
    """Return a bounded-fresh summary, with stale data only as a fallback."""

    key = ("dashboard-summary", mode_manager.mode.value)
    if request is None:
        return await _dashboard_heavy_cached(
            key,
            _build_dashboard_summary,
            ttl_seconds=_DASHBOARD_SUMMARY_CACHE_TTL_SECONDS,
        )
    cached_entry = _dashboard_heavy_cache.get(key)
    if cached_entry is not None:
        cached_at, cached_payload = cached_entry
        age = max((datetime.now(UTC) - cached_at).total_seconds(), 0.0)
        if age <= _DASHBOARD_SUMMARY_CACHE_TTL_SECONDS:
            return sanitize_payload(cached_payload)
        if age <= _DASHBOARD_SUMMARY_STALE_CACHE_TTL_SECONDS:
            _dashboard_summary_stale_cache[key] = (
                cached_at,
                copy.deepcopy(cached_payload),
            )
        else:
            _dashboard_summary_stale_cache.pop(key, None)
        cached_error = _dashboard_heavy_cache.get(key)
        if (
            cached_error is not None
            and cached_error[0] == cached_at
            and isinstance(cached_error[1], dict)
            and cached_error[1].get("status") in {"warming", "deferred"}
        ):
            cached_payload = copy.deepcopy(cached_error[1])
            cached_payload["cache"] = {
                "hit": True,
                "stale": True,
                "refresh_in_background": True,
                "age_seconds": round(age, 3),
            }
            return sanitize_payload(cached_payload)
        refresh_task = _start_dashboard_summary_refresh(key)
        refreshed = await _wait_for_dashboard_refresh(
            refresh_task,
            timeout_seconds=_DASHBOARD_SUMMARY_REFRESH_WAIT_SECONDS,
        )
        if refreshed:
            refreshed_entry = _dashboard_heavy_cache.get(key)
            if refreshed_entry is not None and refreshed_entry[0] > cached_at:
                return sanitize_payload(refreshed_entry[1])
        if age > _DASHBOARD_OKX_POSITION_STALE_CACHE_TTL_SECONDS:
            return sanitize_payload(_dashboard_summary_warming_payload())
        stale_payload = copy.deepcopy(cached_payload)
        stale_payload["cache"] = {
            "hit": True,
            "stale": True,
            "refresh_in_background": not refresh_task.done(),
            "age_seconds": round(age, 3),
        }
        return sanitize_payload(stale_payload)
    stale_entry = _dashboard_summary_stale_cache.get(key)
    if stale_entry is not None:
        stale_at, stale_payload = stale_entry
        stale_age = max((datetime.now(UTC) - stale_at).total_seconds(), 0.0)
        if stale_age <= _DASHBOARD_SUMMARY_STALE_CACHE_TTL_SECONDS:
            existing_refresh = _dashboard_summary_refresh_tasks.get(key)
            refresh_was_in_progress = existing_refresh is not None and not existing_refresh.done()
            refresh_task = _start_dashboard_summary_refresh(key)
            if not refresh_was_in_progress:
                refreshed = await _wait_for_dashboard_refresh(
                    refresh_task,
                    timeout_seconds=_DASHBOARD_SUMMARY_REFRESH_WAIT_SECONDS,
                )
                if refreshed:
                    refreshed_entry = _dashboard_heavy_cache.get(key)
                    if refreshed_entry is not None and refreshed_entry[0] > stale_at:
                        return sanitize_payload(refreshed_entry[1])
            return sanitize_payload(
                _dashboard_summary_from_stale_cache(
                    key,
                    stale_at,
                    stale_payload,
                    refresh_in_background=not refresh_task.done(),
                )
            )
        _dashboard_summary_stale_cache.pop(key, None)

    refresh_task = _start_dashboard_summary_refresh(key)
    refreshed = await _wait_for_dashboard_refresh(
        refresh_task,
        timeout_seconds=_DASHBOARD_SUMMARY_REFRESH_WAIT_SECONDS,
    )
    if refreshed:
        refreshed_entry = _dashboard_heavy_cache.get(key)
        if refreshed_entry is not None:
            return sanitize_payload(refreshed_entry[1])
    return sanitize_payload(_dashboard_summary_warming_payload())


@router.get("/dashboard/market")
async def get_market_data():
    """Current market prices and stats."""
    return await _build_open_position_market_snapshot(mode_manager.mode.value)


@router.get("/dashboard/positions")
async def get_positions(
    mode: str | None = None,
    page: int = 1,
    page_size: int = 20,
    open_only: bool = False,
    closed_only: bool = False,
    refresh: bool = False,
):
    """All positions (open + closed) — 持仓记录. Optional mode filter (paper/live)."""
    from sqlalchemy import select

    from db.repositories.trade_repo import TradeRepository
    from db.session import get_read_session_ctx
    from models.decision import AIDecision
    from models.trade import Order

    page = max(int(page or 1), 1)
    page_size = max(1, min(int(page_size or 20), 100))
    positions = []
    protection_inventory: dict[str, Any] | None = None
    if open_only and not closed_only:
        try:
            open_rows = await _get_display_open_positions_snapshot(mode)
            positions, protection_inventory = await _get_dashboard_open_position_evidence_snapshot(
                open_rows,
                mode=mode,
            )
        except Exception as exc:
            _log_dashboard_fallback(
                "open positions cached read fallback",
                exc,
                mode=mode,
            )
            positions = []
        display_total = len(positions)
        display_total_pages = (
            max(1, (display_total + page_size - 1) // page_size) if display_total else 1
        )
        page = min(page, display_total_pages)
        start = (page - 1) * page_size
        return {
            "positions": positions[start : start + page_size],
            "count": display_total,
            "total": display_total,
            "page": page,
            "page_size": page_size,
            "total_pages": display_total_pages,
            "protection_inventory": protection_inventory,
            "ledger_source": "okx_current_positions_snapshot",
        }
    exchange_mark_map = {} if closed_only else await _get_exchange_position_mark_map(mode)
    exchange_temporarily_unavailable = bool(
        not closed_only
        and not exchange_mark_map
        and _dashboard_okx_positions_temporarily_unavailable(mode)
    )
    exchange_symbols = (
        {symbol for symbol, _side in exchange_mark_map.keys()} if exchange_mark_map else None
    )
    market_tickers: dict[str, dict[str, Any]] = {}
    if _data_service:
        market_tickers = (_data_service.get_market_state() or {}).get("tickers", {}) or {}
    public_tickers: dict[str, dict[str, Any]] = {}
    if open_only and not closed_only:
        open_symbols = await _get_display_open_position_symbols(mode)
        public_tickers = await _get_public_ticker_map(open_symbols)
    if not open_only and not closed_only:
        try:
            open_rows = await _get_display_open_positions_snapshot(mode)
        except Exception as exc:
            _log_dashboard_fallback(
                "combined positions open snapshot fallback",
                exc,
                mode=mode,
            )
            open_rows = []
        requested_page = page
        open_count = len(open_rows)
        start = (requested_page - 1) * page_size
        end = start + page_size
        closed_rows: list[dict[str, Any]] = []
        closed_total = 0
        closed_ledger_source = "okx_positions_history_official_unavailable"
        closed_offset = max(start - open_count, 0)
        ledger_page_size = max(page_size * 2, 40)
        closed_page = closed_offset // ledger_page_size + 1
        async with get_read_session_ctx() as session:
            repo = TradeRepository(session)
            # The combined view is ordered with current positions first and
            # settled history second.  Read only the closed page intersecting
            # the requested window; the total is returned separately by the
            # read model and is never used for an in-memory full-list slice.
            (
                closed_rows,
                closed_total,
                _closed_page,
                _closed_pages,
                closed_ledger_source,
            ) = await _dashboard_closed_position_ledger_rows(
                session,
                repo,
                mode=mode,
                page=closed_page,
                page_size=ledger_page_size,
                paginate=True,
            )
        display_total = open_count + closed_total
        display_total_pages = (
            max(1, (display_total + page_size - 1) // page_size) if display_total else 1
        )
        page = min(requested_page, display_total_pages)
        if page != requested_page and end > open_count:
            # A request beyond the last page must be clamped before deriving
            # the closed-ledger offset; otherwise the endpoint can return an
            # empty page even though the clamped page has settled rows.
            start = (page - 1) * page_size
            end = start + page_size
            closed_offset = max(start - open_count, 0)
            closed_page = closed_offset // ledger_page_size + 1
            async with get_read_session_ctx() as session:
                repo = TradeRepository(session)
                (
                    closed_rows,
                    closed_total,
                    _closed_page,
                    _closed_pages,
                    closed_ledger_source,
                ) = await _dashboard_closed_position_ledger_rows(
                    session,
                    repo,
                    mode=mode,
                    page=closed_page,
                    page_size=ledger_page_size,
                    paginate=True,
                )
        start = (page - 1) * page_size
        end = start + page_size
        open_slice = open_rows[start : min(end, open_count)]
        closed_slice: list[dict[str, Any]] = []
        if end > open_count:
            local_offset = closed_offset % ledger_page_size
            closed_slice = closed_rows[
                local_offset : local_offset + max(page_size - len(open_slice), 0)
            ]
        combined_positions = [*open_slice, *closed_slice]
        return {
            "positions": combined_positions,
            "count": len(combined_positions),
            "open_count": open_count,
            "closed_count": closed_total,
            "total": display_total,
            "page": page,
            "page_size": page_size,
            "total_pages": display_total_pages,
            "ledger_source": f"okx_current_positions_plus_{closed_ledger_source}",
        }
    async with get_read_session_ctx() as session:
        repo = TradeRepository(session)
        is_open_filter = True if open_only else False if closed_only else None
        if closed_only:
            cache_key = _dashboard_closed_ledger_cache_key(mode, None)
            if refresh:
                _start_dashboard_closed_ledger_refresh(cache_key, mode=mode, model_names=None)
            (
                positions,
                display_total,
                page,
                display_total_pages,
                ledger_source,
                settled_count,
                pending_settlement_count,
            ) = await _dashboard_position_history_rows(
                session,
                repo,
                mode=mode,
                page=page,
                page_size=page_size,
                serve_stale=str(settings.database_url or "").startswith("postgresql"),
            )
            return {
                "positions": positions,
                "count": display_total,
                "total": display_total,
                "settled_count": settled_count,
                "pending_settlement_count": pending_settlement_count,
                "page": page,
                "page_size": page_size,
                "total_pages": display_total_pages,
                "ledger_source": ledger_source,
                "refresh_in_progress": cache_key in _dashboard_closed_ledger_refresh_tasks,
            }
        total = await repo.count_positions(execution_mode=mode, is_open=is_open_filter)
        open_count = await repo.count_positions(execution_mode=mode, is_open=True)
        # When showing current open positions, exchange reconciliation happens
        # after DB rows are loaded. Load all open rows first, filter against OKX,
        # then paginate the display list; otherwise page 1 can incorrectly cap
        # the total at 20.
        should_paginate_after_display_filter = bool(open_only or closed_only)
        total_pages = max(1, (total + page_size - 1) // page_size) if total else 1
        page = min(page, total_pages)
        offset = 0 if should_paginate_after_display_filter else (page - 1) * page_size
        limit = (
            min(max(total, page_size), 5000) if should_paginate_after_display_filter else page_size
        )
        rows = await repo.get_position_records(
            execution_mode=mode,
            limit=limit,
            offset=offset,
            is_open=is_open_filter,
        )
        open_sibling_rows = []
        if closed_only:
            open_sibling_rows = await repo.get_position_records(
                execution_mode=mode,
                limit=5000,
                offset=0,
                is_open=True,
            )
        sibling_positions = list(rows) + list(open_sibling_rows)
        closed_group_totals: dict[tuple, dict[str, Any]] = {}
        if closed_only:
            for sibling in sibling_positions:
                created = getattr(sibling, "created_at", None)
                created_second = (
                    created.replace(microsecond=0).isoformat() if created is not None else ""
                )
                group_key = (
                    getattr(sibling, "model_name", None),
                    getattr(sibling, "execution_mode", None),
                    _normalize_dashboard_symbol(str(getattr(sibling, "symbol", "") or "")),
                    str(getattr(sibling, "side", "") or "").lower(),
                    round(_safe_float(getattr(sibling, "entry_price", None), 0.0) or 0.0, 8),
                    created_second,
                )
                totals = closed_group_totals.setdefault(
                    group_key,
                    {"closed_qty": 0.0, "open_qty": 0.0, "closed_count": 0},
                )
                qty = _safe_float(getattr(sibling, "quantity", None), 0.0) or 0.0
                if getattr(sibling, "is_open", False):
                    totals["open_qty"] += qty
                else:
                    totals["closed_qty"] += qty
                    totals["closed_count"] += 1

        def closed_group_key_for(pos) -> tuple:
            created = getattr(pos, "created_at", None)
            created_second = (
                created.replace(microsecond=0).isoformat() if created is not None else ""
            )
            return (
                getattr(pos, "model_name", None),
                getattr(pos, "execution_mode", None),
                _normalize_dashboard_symbol(str(getattr(pos, "symbol", "") or "")),
                str(getattr(pos, "side", "") or "").lower(),
                round(_safe_float(getattr(pos, "entry_price", None), 0.0) or 0.0, 8),
                created_second,
            )

        def group_close_status_for(pos) -> tuple[str | None, str | None]:
            if not closed_only or getattr(pos, "is_open", False):
                return None, None
            totals = closed_group_totals.get(closed_group_key_for(pos)) or {}
            if (
                _safe_float(totals.get("open_qty"), 0.0) > 1e-8
                or int(totals.get("closed_count") or 0) > 1
            ):
                return "partial", "部分平仓"
            return None, None

        close_order_match_by_position_id: dict[int, dict[str, Any]] = {}
        close_order_match_window = timedelta(seconds=240)
        if closed_only and rows:
            closed_rows = [p for p in rows if not p.is_open and p.closed_at]
            close_symbols = sorted(
                {_normalize_dashboard_symbol(p.symbol) for p in closed_rows if p.symbol}
            )
            if close_symbols:
                close_symbol_variants = _dashboard_symbol_query_variants(set(close_symbols))
                min_closed = min((p.closed_at for p in closed_rows if p.closed_at), default=None)
                max_closed = max((p.closed_at for p in closed_rows if p.closed_at), default=None)
                order_stmt = select(Order).where(
                    Order.symbol.in_(close_symbol_variants),
                    Order.status == "filled",
                )
                if mode:
                    order_stmt = order_stmt.where(Order.execution_mode == mode)
                if min_closed:
                    order_stmt = order_stmt.where(
                        Order.created_at >= min_closed - close_order_match_window
                    )
                if max_closed:
                    order_stmt = order_stmt.where(
                        Order.created_at <= max_closed + close_order_match_window
                    )
                order_result = await session.execute(order_stmt)
                close_orders = list(order_result.scalars().all())
                close_orders_by_key: dict[tuple[str, str], list[Any]] = {}
                for order in close_orders:
                    order_key = (
                        _normalize_dashboard_symbol(order.symbol),
                        str(order.side or "").lower(),
                    )
                    close_orders_by_key.setdefault(order_key, []).append(order)
                decision_meta: dict[int, dict[str, Any]] = {}

                def status_from_order_decision(order) -> tuple[str | None, str | None]:
                    if is_manual_close_order(order):
                        return "manual", MANUAL_CLOSE_LABEL
                    meta = _safe_dict(decision_meta.get(order.decision_id or -1))
                    pct = (
                        _safe_float(
                            meta.get("position_size_pct"),
                            0.0,
                        )
                        or 0.0
                    )
                    if pct > 0:
                        if pct < 0.999:
                            return "partial", "部分平仓"
                        return "full", "全部平仓"
                    return None, None

                for pos in closed_rows:
                    close_side = "buy" if str(pos.side or "").lower() == "short" else "sell"
                    closed_at = pos.closed_at
                    closed_at_cmp = (
                        closed_at.replace(tzinfo=None)
                        if closed_at and closed_at.tzinfo
                        else closed_at
                    )
                    candidates = []
                    order_key = (_normalize_dashboard_symbol(pos.symbol), close_side)
                    for order in close_orders_by_key.get(order_key, []):
                        order_time = order.filled_at or order.created_at
                        order_time_cmp = (
                            order_time.replace(tzinfo=None)
                            if order_time and order_time.tzinfo
                            else order_time
                        )
                        if not closed_at_cmp or not order_time_cmp:
                            continue
                        delta = abs((order_time_cmp - closed_at_cmp).total_seconds())
                        if delta > close_order_match_window.total_seconds():
                            continue
                        order_qty = _safe_float(order.quantity, 0.0) or 0.0
                        position_qty = _safe_float(pos.quantity, 0.0) or 0.0
                        if order_qty > 0 and position_qty > order_qty * 1.05:
                            continue
                        price_delta = abs(
                            (_safe_float(order.price, 0.0) or 0.0)
                            - (_safe_float(pos.current_price, 0.0) or 0.0)
                        )
                        qty_delta = abs(order_qty - position_qty)
                        candidates.append((delta, price_delta, qty_delta, order))
                    if not candidates:
                        continue
                    matched_order = sorted(
                        candidates, key=lambda item: (item[0], item[1], item[2])
                    )[0][3]
                    close_order_match_by_position_id[pos.id] = {
                        "order": matched_order,
                        "source": "order",
                    }

                matched_decision_ids = {
                    match["order"].decision_id
                    for match in close_order_match_by_position_id.values()
                    if match.get("order") and match["order"].decision_id
                }
                if matched_decision_ids:
                    decision_result = await session.execute(
                        select(
                            AIDecision.id,
                            AIDecision.action,
                            AIDecision.position_size_pct,
                        ).where(AIDecision.id.in_(matched_decision_ids))
                    )
                    for decision in decision_result.all():
                        decision_meta[int(decision.id)] = {
                            "action": decision.action,
                            "position_size_pct": decision.position_size_pct,
                        }
                for match in close_order_match_by_position_id.values():
                    status, label = status_from_order_decision(match["order"])
                    match["status"] = status or "full"
                    match["label"] = label or "全部平仓"

        def close_status_for(pos) -> tuple[str, str]:
            if pos.is_open:
                return "open", "持有中"

            group_status, group_label = group_close_status_for(pos)
            if group_status:
                return group_status, str(group_label)

            order_status = close_order_match_by_position_id.get(pos.id)
            if order_status:
                return str(order_status["status"]), str(order_status["label"])

            # A system partial close is stored as a separate closed row for the
            # closed quantity, while the original older position keeps the
            # remaining quantity. Detect that shape without changing DB schema.
            closed_at = pos.closed_at
            created_at = pos.created_at
            if closed_at and closed_at.tzinfo is None:
                closed_at = closed_at.replace(tzinfo=UTC)
            if created_at and created_at.tzinfo is None:
                created_at = created_at.replace(tzinfo=UTC)
            same_time_close = False
            if closed_at and created_at:
                same_time_close = abs((closed_at - created_at).total_seconds()) <= 5
            if not same_time_close:
                return "full", "全部平仓"

            symbol_key = _normalize_dashboard_symbol(pos.symbol)
            side_key = str(pos.side or "").lower()
            entry = float(pos.entry_price or 0.0)
            tolerance = max(abs(entry) * 1e-6, 1e-8)
            for sibling in sibling_positions:
                if sibling.id == pos.id:
                    continue
                if (
                    sibling.model_name != pos.model_name
                    or sibling.execution_mode != pos.execution_mode
                ):
                    continue
                if _normalize_dashboard_symbol(sibling.symbol) != symbol_key:
                    continue
                if str(sibling.side or "").lower() != side_key:
                    continue
                sibling_entry = float(sibling.entry_price or 0.0)
                if entry > 0 and abs(sibling_entry - entry) > tolerance:
                    continue
                sibling_created_at = sibling.created_at
                if sibling_created_at and sibling_created_at.tzinfo is None:
                    sibling_created_at = sibling_created_at.replace(tzinfo=UTC)
                if sibling_created_at and created_at and sibling_created_at < created_at:
                    return "partial", "部分平仓"
            return "full", "全部平仓"

        for p in rows:
            current_price = p.current_price
            unrealized_pnl = p.unrealized_pnl
            realized_pnl = p.realized_pnl
            current_management_contract = _safe_dict(
                getattr(p, "current_management_contract", None)
            )
            management_funding_available = "funding_fee_usdt" in current_management_contract
            funding_fee = (
                _safe_float(current_management_contract.get("funding_fee_usdt"), 0.0) or 0.0
                if management_funding_available
                else _safe_float(p.funding_fee, 0.0) or 0.0
            )
            closed_at = p.closed_at
            entry_price = p.entry_price
            quantity = p.quantity
            pnl_source = "local_db"
            change_24h = 0.0
            if p.is_open:
                snapshot = exchange_mark_map.get(
                    (_normalize_dashboard_symbol(p.symbol), str(p.side or "").lower())
                )
                symbol_key = _normalize_dashboard_symbol(p.symbol)
                market_ticker = dict(market_tickers.get(symbol_key, {}) or {})
                public_ticker = dict(public_tickers.get(symbol_key, {}) or {})
                display_ticker = _merge_market_and_public_ticker(
                    market_ticker,
                    public_ticker,
                )
                change_24h = _ticker_change_24h(display_ticker, 0.0) or 0.0
                if snapshot:
                    valuation = _exchange_position_display_valuation(
                        snapshot,
                        str(p.side or "").lower(),
                        fallback_current_price=current_price,
                        fallback_unrealized_pnl=unrealized_pnl,
                        fallback_entry_price=entry_price,
                        fallback_quantity=quantity,
                    )
                    current_price = valuation["current_price"]
                    unrealized_pnl = valuation["unrealized_pnl"]
                    entry_price = valuation["entry_price"]
                    quantity = valuation["quantity"]
                    pnl_source = valuation["pnl_source"]

            exchange_key = _dashboard_position_key(p.symbol, p.side)
            exchange_synced = True
            if p.is_open:
                exchange_synced = bool(
                    exchange_symbols is not None and exchange_key in exchange_mark_map
                )
            display_is_open = bool(
                p.is_open and (exchange_synced or exchange_temporarily_unavailable)
            )
            if open_only and not display_is_open:
                continue
            matched_close = close_order_match_by_position_id.get(p.id)
            if closed_only and matched_close:
                close_order = matched_close.get("order")
                close_price = _safe_float(getattr(close_order, "price", None), 0.0) or 0.0
                position_quantity = _safe_float(quantity, 0.0) or 0.0
                if close_price > 0:
                    current_price = close_price
                closed_at = (
                    getattr(close_order, "filled_at", None)
                    or getattr(close_order, "created_at", None)
                    or closed_at
                )
                if close_price > 0 and position_quantity > 0:
                    realized_pnl = _safe_float(p.realized_pnl, 0.0) or 0.0
                    pnl_source = "position_realized_pnl"
            close_status, close_status_label = close_status_for(p)
            close_status_source = (
                "order" if p.id in close_order_match_by_position_id else "position"
            )

            positions.append(
                {
                    "id": p.id,
                    "model_name": p.model_name,
                    "mode": p.execution_mode,
                    "symbol": p.symbol,
                    "side": p.side,
                    "quantity": quantity,
                    "entry_price": entry_price,
                    "current_price": current_price,
                    "change_24h": change_24h,
                    "unrealized_pnl": unrealized_pnl,
                    "pnl_source": pnl_source,
                    "local_quantity": p.quantity,
                    "local_entry_price": p.entry_price,
                    "local_unrealized_pnl": p.unrealized_pnl,
                    "realized_pnl": realized_pnl,
                    "close_fill_pnl": p.close_fill_pnl,
                    "entry_fee": abs(_safe_float(p.entry_fee, 0.0) or 0.0),
                    "close_fee": abs(_safe_float(p.close_fee, 0.0) or 0.0),
                    "funding_fee": funding_fee,
                    "funding_fee_source": (
                        "current_position_management_contract"
                        if management_funding_available
                        else "position_funding_fee"
                    ),
                    "fee": abs(_safe_float(p.entry_fee, 0.0) or 0.0)
                    + abs(_safe_float(p.close_fee, 0.0) or 0.0),
                    "total_pnl": unrealized_pnl + funding_fee,
                    "leverage": p.leverage,
                    "stop_loss": p.stop_loss_price,
                    "take_profit": p.take_profit_price,
                    "current_management_contract": current_management_contract,
                    "is_open": display_is_open,
                    "db_is_open": p.is_open,
                    "exchange_synced": exchange_synced,
                    "exchange_temporarily_unavailable": bool(
                        p.is_open and exchange_temporarily_unavailable and not exchange_synced
                    ),
                    "close_status": close_status,
                    "close_status_label": close_status_label,
                    "close_status_source": close_status_source,
                    "position_status": close_status_label,
                    "opened_at": p.created_at.isoformat() if p.created_at else None,
                    "closed_at": closed_at.isoformat() if closed_at else None,
                }
            )

    if closed_only:
        grouped_positions: list[dict] = []
        grouped_index: dict[tuple, dict] = {}
        for item in positions:
            closed_at_text = str(item.get("closed_at") or "")
            closed_second = closed_at_text.split(".")[0] if closed_at_text else ""
            close_price = round(_safe_float(item.get("current_price"), 0.0) or 0.0, 8)
            key = (
                item.get("model_name"),
                item.get("mode"),
                _normalize_dashboard_symbol(str(item.get("symbol") or "")),
                str(item.get("side") or "").lower(),
                closed_second,
                close_price,
            )
            quantity = _safe_float(item.get("quantity"), 0.0) or 0.0
            entry_price = _safe_float(item.get("entry_price"), 0.0) or 0.0
            realized_pnl = _safe_float(item.get("realized_pnl"), 0.0) or 0.0
            entry_fee = _safe_float(item.get("entry_fee"), 0.0) or 0.0
            close_fee = _safe_float(item.get("close_fee"), 0.0) or 0.0
            funding_fee = _safe_float(item.get("funding_fee"), 0.0) or 0.0
            if key not in grouped_index:
                item = dict(item)
                item["position_ids"] = [item.get("id")]
                item["split_count"] = 1
                item["_entry_notional_for_avg"] = entry_price * quantity
                grouped_index[key] = item
                grouped_positions.append(item)
                continue

            group = grouped_index[key]
            group_qty = (_safe_float(group.get("quantity"), 0.0) or 0.0) + quantity
            group["_entry_notional_for_avg"] = (
                _safe_float(group.get("_entry_notional_for_avg"), 0.0) or 0.0
            ) + entry_price * quantity
            group["quantity"] = group_qty
            if group_qty:
                group["entry_price"] = group["_entry_notional_for_avg"] / group_qty
            group["realized_pnl"] = (
                _safe_float(group.get("realized_pnl"), 0.0) or 0.0
            ) + realized_pnl
            group["entry_fee"] = (_safe_float(group.get("entry_fee"), 0.0) or 0.0) + entry_fee
            group["close_fee"] = (_safe_float(group.get("close_fee"), 0.0) or 0.0) + close_fee
            group["funding_fee"] = (_safe_float(group.get("funding_fee"), 0.0) or 0.0) + funding_fee
            group["fee"] = (_safe_float(group.get("entry_fee"), 0.0) or 0.0) + (
                _safe_float(group.get("close_fee"), 0.0) or 0.0
            )
            group["split_count"] = int(group.get("split_count") or 1) + 1
            group.setdefault("position_ids", []).append(item.get("id"))
            group["id"] = min(
                [pid for pid in group.get("position_ids", []) if pid is not None]
                or [group.get("id")]
            )
            order_based_status = (
                group.get("close_status_source") == "order"
                or item.get("close_status_source") == "order"
            )
            if order_based_status:
                group["close_status_source"] = "order"
                if group.get("close_status") == "manual" or item.get("close_status") == "manual":
                    group["close_status"] = "manual"
                elif (
                    group.get("close_status") == "partial" or item.get("close_status") == "partial"
                ):
                    group["close_status"] = "partial"
                elif group.get("close_status") == "full" or item.get("close_status") == "full":
                    group["close_status"] = "full"
            else:
                group["close_status"] = (
                    "partial"
                    if group.get("close_status") == "partial"
                    or item.get("close_status") == "partial"
                    else group.get("close_status")
                )
            group["close_status_label"] = (
                "部分平仓"
                if group.get("close_status") == "partial"
                else group.get("close_status_label")
            )
            if group.get("close_status") == "manual":
                group["close_status_label"] = MANUAL_CLOSE_LABEL
            if group.get("close_status") == "full":
                group["close_status_label"] = "全部平仓"
            group["position_status"] = group["close_status_label"]

        for item in grouped_positions:
            item.pop("_entry_notional_for_avg", None)
        positions = grouped_positions

    if open_only and not closed_only:
        positions = _group_open_dashboard_positions(
            positions,
            exchange_mark_map,
            mode=mode,
        )
        positions, protection_inventory = await _build_dashboard_open_position_evidence_snapshot(
            positions,
            mode=mode,
        )

    display_total = len(positions) if open_only or closed_only else total
    display_open_count = len(positions) if open_only else open_count
    display_total_pages = (
        max(1, (display_total + page_size - 1) // page_size) if display_total else 1
    )
    page = min(page, display_total_pages)
    if should_paginate_after_display_filter:
        start = (page - 1) * page_size
        positions = positions[start : start + page_size]
    return {
        "positions": positions,
        "count": display_open_count,
        "total": display_total,
        "page": page,
        "page_size": page_size,
        "total_pages": display_total_pages,
        "protection_inventory": protection_inventory,
    }


@router.get("/decisions")
async def get_decisions(
    limit: int = 200,
    page: int = 1,
    page_size: int | None = None,
    model_name: str | None = None,
    action: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    was_executed: bool | None = None,
    is_paper: bool | None = None,
):
    """Get AI decisions from DB with optional filters.

    - start_date / end_date: ISO datetime strings for time range filter
    - model_name: filter by AI model name
    - action: filter by decision direction/action
    - was_executed: true=executed only, false=pending only, omit=all
    - is_paper: true=paper trading, false=live trading, omit=all
    """
    from datetime import datetime as dt

    from sqlalchemy import select

    from db.repositories.decision_repo import DecisionRepository
    from db.session import get_read_session_ctx
    from models.trade import Order

    effective_page_size = page_size if page_size is not None else limit
    effective_page_size = max(1, min(int(effective_page_size or 50), 500))
    page = max(int(page or 1), 1)
    offset = (page - 1) * effective_page_size
    start_dt = dt.fromisoformat(start_date) if start_date else None
    end_dt = dt.fromisoformat(end_date) if end_date else None
    allowed_actions = {"long", "short", "close_long", "close_short", "hold"}
    action_filter = (action or "").strip().lower() or None
    if action_filter not in allowed_actions:
        action_filter = None

    async with get_read_session_ctx() as session:
        repo = DecisionRepository(session)
        rows = await repo.get_recent_decision_summaries(
            model_name=model_name,
            action=action_filter,
            limit=effective_page_size,
            offset=offset,
            start_date=start_dt,
            end_date=end_dt,
            was_executed=was_executed,
            is_paper=is_paper,
        )
        total = await repo.count_decisions(
            model_name=model_name,
            action=action_filter,
            start_date=start_dt,
            end_date=end_dt,
            was_executed=was_executed,
            is_paper=is_paper,
        )
        order_map = {}
        decision_ids = [d.id for d in rows]
        if decision_ids:
            order_result = await session.execute(
                select(
                    Order.decision_id,
                    Order.quantity,
                    Order.price,
                    Order.status,
                    Order.exchange_order_id,
                    Order.created_at,
                )
                .where(Order.decision_id.in_(decision_ids))
                .order_by(Order.created_at.desc())
            )
            for order in order_result.all():
                if order.decision_id not in order_map:
                    order_map[order.decision_id] = order

    decisions = []
    for d in rows:
        decision_type, decision_type_label = _decision_type(d.action)
        raw = d.raw_llm_response if isinstance(d.raw_llm_response, dict) else {}
        order = order_map.get(d.id)
        display_reason = _display_execution_reason(d, order)
        decision_state = decision_state_from_raw(raw)
        decision_summary = decision_state.get("summary") if isinstance(decision_state, dict) else {}
        order_quantity = _safe_float(getattr(order, "quantity", None), 0.0) if order else None
        order_price = _safe_float(getattr(order, "price", None), 0.0) if order else None
        order_notional = (
            order_quantity * order_price
            if order_quantity is not None
            and order_price is not None
            and order_quantity > 0
            and order_price > 0
            else None
        )
        decisions.append(
            sanitize_payload(
                {
                    "id": d.id,
                    "model_name": d.model_name,
                    "symbol": _normalize_dashboard_symbol(d.symbol),
                    "action": d.action,
                    "decision_type": decision_type,
                    "decision_type_label": decision_type_label,
                    "confidence": d.confidence,
                    "reasoning": sanitize_text(localize_execution_reason(d.reasoning)),
                    "position_size_pct": d.position_size_pct,
                    "position_size_pct_basis": "execution_account_available_margin",
                    "position_size_pct_label": "保证金占当前执行账户可用余额比例",
                    "suggested_leverage": d.suggested_leverage,
                    "was_executed": d.was_executed,
                    "execution_reason": display_reason,
                    "reason_code": decision_summary.get("final_reason_code"),
                    "reason_evidence": decision_summary.get("final_reason_evidence"),
                    "paper_trade_selection": _display_paper_trade_selection(raw),
                    "entry_permission": _safe_dict(raw.get("entry_permission")),
                    "decision_state": decision_state,
                    "executed_at": d.executed_at.isoformat() if d.executed_at else None,
                    "execution_price": d.execution_price,
                    "order_quantity": order_quantity,
                    "order_price": order_price,
                    "order_notional_usdt": order_notional,
                    "order_status": getattr(order, "status", None) if order else None,
                    "exchange_order_id": (
                        getattr(order, "exchange_order_id", None) if order else None
                    ),
                    "created_at": d.created_at.isoformat() if d.created_at else None,
                    "outcome": d.outcome,
                    "is_paper": d.is_paper,
                    "opportunity_score": _display_opportunity_score(d, raw, display_reason),
                }
            )
        )

    total_pages = max(1, (total + effective_page_size - 1) // effective_page_size) if total else 1
    return {
        "decisions": decisions,
        "count": len(decisions),
        "total": total,
        "page": page,
        "page_size": effective_page_size,
        "total_pages": total_pages,
    }


def _opening_funnel_reason_bucket(reason: str | None) -> str:
    text = str(reason or "").lower()
    if not text:
        return "unknown"
    if any(
        token in text
        for token in (
            "预期净收益",
            "净收益",
            "不为正",
            "收益期望",
            "正期望",
            "盈利质量",
            "expected_net",
            "expected net",
            "expected return",
            "profit_quality",
            "profit quality",
            "system_pre_submit_rejection",
        )
    ):
        return "profit_expectancy"
    if any(
        token in text
        for token in (
            "交易前权威事实",
            "交易前执行事实",
            "authoritative pre-order execution facts",
            "execution facts are unavailable",
            "execution facts are incomplete",
            "pre_order_execution_facts_ineligible",
            "pre_order_execution_facts_fingerprint_missing",
        )
    ):
        return "pre_order_facts"
    if any(
        token in text
        for token in (
            "动态证据不足",
            "保持观望",
            "极小探针",
            "entry_evidence_wait",
            "skip_kind",
        )
    ):
        return "waiting_queue"
    if any(
        token in text
        for token in (
            "动态证据",
            "证据评分",
            "候选评分未达",
            "机会评分",
            "entry evidence",
            "entry_evidence",
            "evidence",
            "探索下限",
            "硬拦",
            "弱冲突",
        )
    ):
        return "evidence_gate"
    if any(
        token in text
        for token in (
            "下单前价格",
            "价格已比",
            "允许偏移",
            "价格偏移",
            "即时刷新",
            "行情复核",
            "盘口",
            "动量",
            "追多",
            "追空",
            "risk",
            "风控",
            "熔断",
            "circuit",
            "confidence",
            "置信",
            "adx",
            "成交量",
            "volume",
            "趋势",
            "仓位",
            "capacity",
            "position limit",
            "止盈",
            "止损",
            "minimum",
            "too low",
            "余额",
            "balance",
        )
    ):
        return "risk_or_precheck"
    if any(token in text for token in ("等待", "排队", "candidate", "queue", "staged", "本轮")):
        return "waiting_queue"
    if any(
        token in text
        for token in (
            "okx",
            "订单",
            "order",
            "下单",
            "执行",
            "executor",
            "timeout",
            "超时",
            "接口",
            "api",
        )
    ):
        return "execution_or_exchange"
    if any(token in text for token in ("成本", "token", "budget", "预算")):
        return "ai_budget"
    return "other"


def _opening_funnel_is_repair_cleanup(decision) -> bool:
    """Rows created only to document a local repair must not pollute the entry funnel."""
    reason = str(getattr(decision, "execution_reason", "") or "")
    if "已清理修复前误记" in reason:
        return True
    if "未确认成交" in reason and "撤销" in reason:
        return True
    return False


def _opening_funnel_is_analysis_only(
    row,
    raw: dict[str, Any] | None = None,
    *,
    has_order: bool = False,
) -> bool:
    """Return whether a directional row was recorded for observation only.

    Market coverage deliberately includes symbols that are not yet authorized
    for execution.  Those rows are useful evidence, but must not inflate the
    executable entry funnel or its conversion rates.
    """

    payload = raw if isinstance(raw, dict) else {}
    contract = payload.get("market_analysis_only_contract")
    contract = contract if isinstance(contract, dict) else {}
    if has_order or bool(getattr(row, "was_executed", False)):
        return False
    if contract.get("entry_permission") is True:
        return False
    if payload.get("market_analysis_only") is True or (
        contract.get("selected_for_market_analysis") is True
        and contract.get("entry_permission") is not True
    ):
        return True

    # Older decisions were persisted before the round marker was added. Keep
    # their known execution-environment failures from being shown as real entry
    # signals, but only when the row has no order or execution evidence.
    legacy_reason = str(getattr(row, "execution_reason", "") or "").lower()
    legacy_payload = " ".join(
        str(value).lower()
        for key in (
            "execution_reason",
            "reason",
            "error",
            "error_code",
            "blocker",
            "blocking_reason",
            "execution_blocker",
        )
        for value in [payload.get(key)]
        if value not in (None, "", [], {})
    )
    legacy_text = f"{legacy_reason} {legacy_payload}"
    if any(
        token in legacy_text
        for token in (
            "okx api error [51001]",
            "error_code: 51001",
            "error_code=51001",
            "instrument_unavailable",
            "execution_instrument_unavailable",
            "仅用于扩大市场观察覆盖",
            "cannot enter the execution chain",
        )
    ):
        return True

    funnel = payload.get("market_candidate_funnel")
    funnel = funnel if isinstance(funnel, dict) else {}
    symbol = _normalize_dashboard_symbol(getattr(row, "symbol", ""))
    if not symbol:
        return False

    selected = funnel.get("analysis_only_selected_symbols")
    if isinstance(selected, (list, tuple, set)) and any(
        _normalize_dashboard_symbol(item) == symbol for item in selected
    ):
        return True

    availability = funnel.get("execution_availability")
    availability = availability if isinstance(availability, dict) else {}
    candidates: list[dict[str, Any]] = []
    for key in ("analysis_only_execution_unverified", "unavailable"):
        entries = availability.get(key)
        if isinstance(entries, list):
            candidates.extend(item for item in entries if isinstance(item, dict))
    for key in ("ranked_symbol_sample", "rank_top_symbols", "symbols"):
        entries = funnel.get(key)
        if isinstance(entries, list):
            candidates.extend(item for item in entries if isinstance(item, dict))

    for item in candidates:
        if _normalize_dashboard_symbol(item.get("symbol")) != symbol:
            continue
        state = str(item.get("execution_candidate_state") or "").strip().lower()
        if (
            item.get("analysis_only") is True
            or item.get("selection_tier") == "analysis_only_fill"
            or state in {"analysis_only_execution_unverified", "execution_unavailable"}
        ):
            return True
    return False


def _opening_funnel_analysis_type(row: Any, raw: dict[str, Any]) -> str:
    """Normalize new and legacy decision rows to the single funnel protocol."""

    explicit = (
        str(getattr(row, "analysis_type", None) or raw.get("analysis_type") or "").strip().lower()
    )
    if explicit in {"position", "position_review", "holding", "holdings"}:
        return "position"
    if explicit in {"market", "market_scan", "symbol_scan", "entry_candidate"}:
        return "market"
    action = str(getattr(row, "action", None) or raw.get("action") or "").strip().lower()
    if action in {"close_long", "close_short", "reduce", "partial_close", "full_close"}:
        return "position"
    if isinstance(raw.get("position_review_policy"), dict) or isinstance(
        raw.get("position_review"), dict
    ):
        return "position"
    return "market"


@router.get("/opening-funnel")
async def get_opening_funnel(
    mode: str | None = None,
    hours: int = 24,
    limit: int = 500,
):
    try:
        # A browser request must never leave a database cursor alive after the
        # client has already given up.  The middleware adds a second global
        # guard, while this endpoint keeps its own tighter budget because it
        # reads a historical decision window.
        cache_key = (
            "opening-funnel",
            "live" if mode == "live" else "paper",
            max(1, min(int(hours or 24), 24 * 30)),
            max(50, min(int(limit or 500), _DASHBOARD_OPENING_FUNNEL_MAX_ROWS)),
        )
        return await asyncio.wait_for(
            _dashboard_heavy_cached(
                cache_key,
                lambda: _build_opening_funnel_payload(mode=mode, hours=hours, limit=limit),
                ttl_seconds=_DASHBOARD_OPENING_FUNNEL_CACHE_TTL_SECONDS,
            ),
            timeout=_DASHBOARD_OPENING_FUNNEL_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        _log_dashboard_fallback("opening funnel fallback", exc)
        selected_mode = "live" if mode == "live" else "paper"
        capped_hours = max(1, min(int(hours or 24), 24 * 30))
        capped_limit = max(50, min(int(limit or 500), _DASHBOARD_OPENING_FUNNEL_MAX_ROWS))
        return sanitize_payload(
            {
                "mode": selected_mode,
                "window_hours": capped_hours,
                "sample_limit": capped_limit,
                "sampled_decisions": 0,
                "data_state": "unknown",
                "counts_are_observed": False,
                "repair_cleanup_rows": 0,
                "market_scans": 0,
                "executable_entry_signals": 0,
                "analysis_only_signals": 0,
                "shadow_training_signals": 0,
                "quality_observation_signals": 0,
                "average_confidence": 0.0,
                "stages": {
                    "market_scans": 0,
                    "ai_entry_signals": 0,
                    "analysis_only_signals": 0,
                    "shadow_training_signals": 0,
                    "quality_observation_signals": 0,
                    "orders_created": 0,
                    "executed_entries": 0,
                },
                "rates": {
                    "signal_rate": 0.0,
                    "observation_rate": 0.0,
                    "order_rate": 0.0,
                    "execution_rate": 0.0,
                    "overall_open_rate": 0.0,
                },
                "action_counts": {"hold": 0, "long": 0, "short": 0, "other": 0},
                "reason_buckets": {
                    "profit_expectancy": 0,
                    "evidence_gate": 0,
                    "shadow_training": 0,
                    "risk_or_precheck": 0,
                    "pre_order_facts": 0,
                    "waiting_queue": 0,
                    "execution_or_exchange": 0,
                    "ai_budget": 0,
                    "other": 0,
                    "unknown": 0,
                },
                "entry_funnel_reasons": {reason: 0 for reason in ENTRY_FUNNEL_REASONS},
                "direction_symmetry": build_direction_symmetry_report([]),
                "hold_count": 0,
                "no_order_after_signal": 0,
                "bottleneck": "api_error",
                "bottleneck_label": "漏斗接口异常，已返回诊断占位",
                "top_symbols": [],
                "recent_blocked": [],
                "generated_at": datetime.now(UTC).isoformat(),
                "status": "error",
                "degraded_reason": (
                    "opening_funnel_timeout"
                    if isinstance(exc, TimeoutError)
                    else "opening_funnel_query_failed"
                ),
                "detail": safe_error_text(exc, limit=180),
            }
        )


async def _build_opening_funnel_payload(
    mode: str | None = None,
    hours: int = 24,
    limit: int = 500,
):
    """Diagnose where new entries are filtered out before becoming positions."""
    from sqlalchemy import or_, select, text

    from db.session import get_read_session_ctx
    from models.decision import AIDecision
    from models.trade import Order

    selected_mode = "live" if mode == "live" else "paper"
    is_paper = selected_mode == "paper"
    capped_hours = max(1, min(int(hours or 24), 24 * 30))
    capped_limit = max(50, min(int(limit or 500), _DASHBOARD_OPENING_FUNNEL_MAX_ROWS))
    since = max(datetime.now(UTC) - timedelta(hours=capped_hours), PHASE3_CLEAN_START_UTC)

    async with get_read_session_ctx(
        statement_timeout_ms=_DASHBOARD_OPENING_FUNNEL_DB_TIMEOUT_MILLISECONDS,
    ) as session:
        if "sqlite" not in str(settings.database_url).lower():
            # Bound the database side too; cancelling the Python coroutine alone
            # cannot interrupt a server-side query that is already executing.
            await session.execute(
                text("SELECT set_config('statement_timeout', :value, true)"),
                {"value": f"{_DASHBOARD_OPENING_FUNNEL_DB_TIMEOUT_MILLISECONDS}ms"},
            )
        # Do not hydrate the full AIDecision ORM row here.  It contains large
        # feature/model payloads that the funnel never reads and can multiply
        # memory usage when a browser retries a slow request.
        decision_columns = (
            AIDecision.id,
            AIDecision.symbol,
            AIDecision.action,
            AIDecision.confidence,
            AIDecision.raw_llm_response,
            AIDecision.analysis_type,
            AIDecision.is_paper,
            AIDecision.was_executed,
            AIDecision.execution_reason,
            AIDecision.created_at,
        )
        stmt = (
            select(*decision_columns)
            .where(
                AIDecision.model_name == ENSEMBLE_TRADER_NAME,
                AIDecision.is_paper == is_paper,
                AIDecision.created_at >= since,
                or_(
                    AIDecision.analysis_type.in_(("market", "entry_candidate")),
                    # Historical rows created before the canonical analysis_type
                    # field are normalized from their raw contract below.
                    AIDecision.analysis_type.is_(None),
                    AIDecision.analysis_type == "",
                ),
            )
            .order_by(AIDecision.created_at.desc())
            .limit(capped_limit)
        )
        result = await session.execute(stmt)
        rows = [SimpleNamespace(**dict(row)) for row in result.mappings().all()]
        decision_ids = [row.id for row in rows]

        order_map: dict[int, Order] = {}
        if decision_ids:
            order_result = await session.execute(
                select(Order)
                .where(Order.decision_id.in_(decision_ids))
                .order_by(Order.created_at.desc())
            )
            for order in order_result.scalars().all():
                if order.decision_id is not None and order.decision_id not in order_map:
                    order_map[order.decision_id] = order

    market_rows = []
    repair_cleanup_rows = 0
    for row in rows:
        raw = row.raw_llm_response if isinstance(row.raw_llm_response, dict) else {}
        analysis_type = _opening_funnel_analysis_type(row, raw)
        if analysis_type == "position":
            continue
        if _opening_funnel_is_repair_cleanup(row):
            repair_cleanup_rows += 1
            continue
        market_rows.append(row)

    action_counts = {"hold": 0, "long": 0, "short": 0, "other": 0}
    reason_buckets = {
        "profit_expectancy": 0,
        "evidence_gate": 0,
        "shadow_training": 0,
        "risk_or_precheck": 0,
        "pre_order_facts": 0,
        "waiting_queue": 0,
        "execution_or_exchange": 0,
        "ai_budget": 0,
        "other": 0,
        "unknown": 0,
    }
    entry_funnel_reasons = {reason: 0 for reason in ENTRY_FUNNEL_REASONS}
    hold_reason_buckets: dict[str, int] = {}
    directional_rows: list[dict[str, Any]] = []
    symbol_counts: dict[str, dict[str, int]] = {}
    recent_blocked: list[dict[str, Any]] = []

    entry_signals = 0
    analysis_only_signals = 0
    orders_created = 0
    executed_entries = 0
    no_order_after_signal = 0
    shadow_training_signals = 0
    quality_observation_signals = 0
    confidence_total = 0.0
    confidence_count = 0

    for row in market_rows:
        raw = row.raw_llm_response if isinstance(row.raw_llm_response, dict) else {}
        action = str(row.action or "").lower()
        action_key = action if action in {"hold", "long", "short"} else "other"
        action_counts[action_key] += 1
        symbol = _normalize_dashboard_symbol(row.symbol)
        symbol_state = symbol_counts.setdefault(
            symbol or "-", {"scans": 0, "signals": 0, "executed": 0, "observations": 0}
        )
        symbol_state["scans"] += 1
        try:
            confidence_total += float(row.confidence or 0.0)
            confidence_count += 1
        except (TypeError, ValueError):
            pass

        if action not in {"long", "short"}:
            funnel_reason = classify_entry_funnel_reason(
                raw=raw,
                action=action,
                was_executed=bool(row.was_executed),
                has_order=False,
                reason=_display_execution_reason(row, None),
            )
            if funnel_reason:
                entry_funnel_reasons[funnel_reason] += 1
                hold_reason_buckets[funnel_reason] = hold_reason_buckets.get(funnel_reason, 0) + 1
                reason_bucket = {
                    "no_candidate": "waiting_queue",
                    "insufficient_evidence": "evidence_gate",
                    "direction_conflict": "evidence_gate",
                    "shadow_training": "shadow_training",
                    "quality_observation": "shadow_training",
                    "risk_blocked": "risk_or_precheck",
                    "funding_cost_blocked": "profit_expectancy",
                    "pre_order_facts_blocked": "pre_order_facts",
                    "execution_blocked": "execution_or_exchange",
                    "account_reconciliation_blocked": "execution_or_exchange",
                    "service_error": "execution_or_exchange",
                }.get(funnel_reason, "unknown")
                if funnel_reason == "shadow_training":
                    shadow_training_signals += 1
                elif funnel_reason == "quality_observation":
                    quality_observation_signals += 1
                if len(recent_blocked) < 20:
                    recent_blocked.append(
                        sanitize_payload(
                            {
                                "id": row.id,
                                "created_at": row.created_at.isoformat()
                                if row.created_at
                                else None,
                                "symbol": symbol,
                                "action": action or "hold",
                                "confidence": row.confidence,
                                "reason_bucket": reason_bucket,
                                "funnel_reason": funnel_reason,
                                "reason": _display_execution_reason(row, None) or funnel_reason,
                                "has_order": False,
                                "is_hold": True,
                            }
                        )
                    )
            continue

        matched_order = order_map.get(row.id)
        analysis_only = _opening_funnel_is_analysis_only(
            row,
            raw,
            has_order=matched_order is not None,
        )
        if analysis_only:
            analysis_only_signals += 1
            symbol_state["observations"] += 1
            directional_rows.append(
                {
                    "action": action,
                    "is_entry": False,
                    "analysis_only": True,
                    "was_executed": False,
                    "funnel_reason": "analysis_only",
                }
            )
            continue

        entry_signals += 1
        symbol_state["signals"] += 1
        if matched_order is not None:
            orders_created += 1
        if row.was_executed:
            executed_entries += 1
            symbol_state["executed"] += 1
            directional_rows.append(
                {
                    "action": action,
                    "is_entry": True,
                    "was_executed": True,
                    "funnel_reason": None,
                }
            )
            continue
        if matched_order is None:
            no_order_after_signal += 1

        reason = _display_execution_reason(row, matched_order)
        funnel_reason = (
            classify_entry_funnel_reason(
                raw=raw,
                action=action,
                was_executed=False,
                has_order=matched_order is not None,
                reason=reason,
            )
            or "service_error"
        )
        entry_funnel_reasons[funnel_reason] += 1
        directional_rows.append(
            {
                "action": action,
                "is_entry": True,
                "was_executed": False,
                "funnel_reason": funnel_reason,
            }
        )
        bucket = _opening_funnel_reason_bucket(reason)
        reason_buckets[bucket] += 1
        if len(recent_blocked) < 20:
            recent_blocked.append(
                sanitize_payload(
                    {
                        "id": row.id,
                        "created_at": row.created_at.isoformat() if row.created_at else None,
                        "symbol": symbol,
                        "action": action,
                        "confidence": row.confidence,
                        "reason_bucket": bucket,
                        "funnel_reason": funnel_reason,
                        "reason": reason or "未保存具体未执行原因。",
                        "has_order": matched_order is not None,
                    }
                )
            )

    total_scans = len(market_rows)
    hold_count = action_counts["hold"]
    signal_rate = (entry_signals / total_scans) if total_scans else 0.0
    observation_rate = (analysis_only_signals / total_scans) if total_scans else 0.0
    order_rate = (orders_created / entry_signals) if entry_signals else 0.0
    execution_rate = (executed_entries / entry_signals) if entry_signals else 0.0
    overall_open_rate = (executed_entries / total_scans) if total_scans else 0.0

    bottleneck = "no_data"
    bottleneck_label = "暂无足够数据"
    if total_scans:
        if analysis_only_signals and not entry_signals:
            bottleneck = "analysis_only"
            bottleneck_label = "当前只有观察信号，暂无可执行开仓信号"
        elif shadow_training_signals and not entry_signals:
            bottleneck = "shadow_training"
            bottleneck_label = "已有训练影子信号，但历史费后质量门禁禁止下单"
        elif signal_rate < 0.08:
            bottleneck = "ai_hold"
            bottleneck_label = "AI 主要选择观望"
        elif entry_signals and order_rate < 0.5:
            top_bucket = max(reason_buckets.items(), key=lambda item: item[1])[0]
            bottleneck = top_bucket
            label_map = {
                "profit_expectancy": "收益期望不足，费后预期净收益未转正",
                "evidence_gate": "动态证据强冲突硬拦",
                "risk_or_precheck": "风控或入场预检未通过",
                "pre_order_facts": "交易前权威事实未就绪，系统保护性不下单",
                "waiting_queue": "动态证据不足，观望等待",
                "execution_or_exchange": "执行层或交易所接口问题",
                "ai_budget": "AI 成本预算仍在拦截",
                "other": "未执行原因分散",
                "unknown": "缺少未执行原因",
            }
            bottleneck_label = label_map.get(top_bucket, "开仓信号未形成订单")
        elif execution_rate < 0.75:
            bottleneck = "execution"
            bottleneck_label = "订单生成后执行/成交不足"
        else:
            bottleneck = "healthy_selective"
            bottleneck_label = "漏斗正常，开仓少主要来自选择性交易"

    top_symbols = sorted(
        (
            {
                "symbol": symbol,
                "scans": counts["scans"],
                "signals": counts["signals"],
                "executed": counts["executed"],
                "observations": counts.get("observations", 0),
                "signal_rate": counts["signals"] / counts["scans"] if counts["scans"] else 0.0,
                "execution_rate": (
                    counts["executed"] / counts["signals"] if counts["signals"] else 0.0
                ),
            }
            for symbol, counts in symbol_counts.items()
        ),
        key=lambda item: (item["signals"], item["scans"]),
        reverse=True,
    )[:12]

    return sanitize_payload(
        {
            "mode": selected_mode,
            "window_hours": capped_hours,
            "sample_limit": capped_limit,
            "sampled_decisions": len(rows),
            "data_state": "observed" if total_scans else "no_candidate",
            "counts_are_observed": True,
            "sample_window": {
                "from": since.isoformat(),
                "to": datetime.now(UTC).isoformat(),
            },
            "repair_cleanup_rows": repair_cleanup_rows,
            "market_scans": total_scans,
            "executable_entry_signals": entry_signals,
            "analysis_only_signals": analysis_only_signals,
            "shadow_training_signals": shadow_training_signals,
            "quality_observation_signals": quality_observation_signals,
            "average_confidence": (
                (confidence_total / confidence_count) if confidence_count else 0.0
            ),
            "stages": {
                "market_scans": total_scans,
                "ai_entry_signals": entry_signals,
                "analysis_only_signals": analysis_only_signals,
                "shadow_training_signals": shadow_training_signals,
                "quality_observation_signals": quality_observation_signals,
                "orders_created": orders_created,
                "executed_entries": executed_entries,
            },
            "rates": {
                "signal_rate": signal_rate,
                "observation_rate": observation_rate,
                "order_rate": order_rate,
                "execution_rate": execution_rate,
                "overall_open_rate": overall_open_rate,
            },
            "action_counts": action_counts,
            "reason_buckets": reason_buckets,
            "hold_reason_buckets": hold_reason_buckets,
            "entry_funnel_reasons": entry_funnel_reasons,
            "direction_symmetry": build_direction_symmetry_report(directional_rows),
            "hold_count": hold_count,
            "no_order_after_signal": no_order_after_signal,
            "bottleneck": bottleneck,
            "bottleneck_label": bottleneck_label,
            "top_symbols": top_symbols,
            "recent_blocked": recent_blocked,
            "generated_at": datetime.now(UTC).isoformat(),
        }
    )


async def _safe_analysis_detail_vector_memory_context(
    decision: Any,
    raw: dict[str, Any],
) -> dict[str, Any]:
    """Keep optional vector-memory enrichment from breaking the detail response."""

    try:
        return await asyncio.wait_for(
            get_vector_memory_service().similar_decision_context(decision, raw),
            timeout=_ANALYSIS_DETAIL_VECTOR_MEMORY_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        logger.warning(
            "analysis_detail_vector_memory_timeout",
            decision_id=getattr(decision, "id", None),
            symbol=getattr(decision, "symbol", None),
            timeout_seconds=_ANALYSIS_DETAIL_VECTOR_MEMORY_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        logger.exception(
            "analysis_detail_vector_memory_failed",
            decision_id=getattr(decision, "id", None),
            symbol=getattr(decision, "symbol", None),
            error=safe_error_text(exc, limit=180),
        )

    return {
        "enabled": True,
        "status": "unavailable",
        "hits": [],
        "error": "历史相似分析暂不可用",
        "degraded": True,
    }


async def _get_analysis_records_uncached(
    limit: int = 50,
    page: int = 1,
    page_size: int | None = None,
    decision_id: int | None = None,
    analysis_type: str | None = None,
    include_detail: bool = False,
    include_ml_summary: bool = False,
    symbol: str | None = None,
    expert_name: str | None = None,
    is_paper: bool | None = None,
):
    """Return one collaboration record per ensemble decision."""
    from sqlalchemy import func, select

    from db.session import get_read_session_ctx
    from models.decision import AIDecision
    from models.trade import Position

    effective_page_size = page_size if page_size is not None else limit
    effective_page_size = max(1, min(int(effective_page_size or 50), 200))
    page = max(int(page or 1), 1)
    offset = (page - 1) * effective_page_size
    normalized_analysis_type = str(analysis_type or "").lower()
    if normalized_analysis_type not in {"market", "position"}:
        normalized_analysis_type = ""
    selected_mode = (
        "paper" if is_paper is True else "live" if is_paper is False else mode_manager.mode.value
    )
    current_position_symbols: set[str] = set()
    if normalized_analysis_type == "position" and decision_id is None:
        current_position_symbols = await _get_display_open_position_symbols(selected_mode)

    async with get_read_session_ctx() as session:
        # Analysis lists only need the collaboration payload and scalar display
        # fields. Avoid hydrating feature snapshots, model-health blobs, and
        # learning snapshots for every filtered row.
        analysis_columns = (
            AIDecision.id,
            AIDecision.model_name,
            AIDecision.symbol,
            AIDecision.action,
            AIDecision.confidence,
            AIDecision.reasoning,
            AIDecision.position_size_pct,
            AIDecision.suggested_leverage,
            AIDecision.was_executed,
            AIDecision.execution_reason,
            AIDecision.executed_at,
            AIDecision.execution_price,
            AIDecision.created_at,
            AIDecision.outcome,
            AIDecision.outcome_pnl_pct,
            AIDecision.is_paper,
            AIDecision.raw_llm_response,
            AIDecision.analysis_type,
        )
        analysis_record_filters = [
            AIDecision.model_name == ENSEMBLE_TRADER_NAME,
            AIDecision.analysis_type.is_distinct_from("execution_sync"),
        ]
        needs_server_filter = bool(normalized_analysis_type or expert_name)
        db_type_filter = bool(normalized_analysis_type and not expert_name and decision_id is None)
        total_without_server_filter = 0
        if decision_id is not None:
            decision_stmt = select(*analysis_columns).where(
                *analysis_record_filters,
                AIDecision.id == decision_id,
            )
            if is_paper is not None:
                decision_stmt = decision_stmt.where(AIDecision.is_paper == is_paper)
            decision_result = await session.execute(decision_stmt)
            all_rows = [SimpleNamespace(**dict(row)) for row in decision_result.mappings().all()]
        elif db_type_filter:
            filters = [
                *analysis_record_filters,
                AIDecision.analysis_type == normalized_analysis_type,
            ]
            if symbol:
                filters.append(AIDecision.symbol == symbol)
            elif normalized_analysis_type == "position":
                if current_position_symbols:
                    filters.append(AIDecision.symbol.in_(current_position_symbols))
                else:
                    filters.append(AIDecision.id == -1)
            if is_paper is not None:
                filters.append(AIDecision.is_paper == is_paper)
            decision_stmt = (
                select(*analysis_columns)
                .where(*filters)
                .order_by(AIDecision.created_at.desc())
                .offset(offset)
                .limit(effective_page_size)
            )
            decision_result = await session.execute(decision_stmt)
            all_rows = [SimpleNamespace(**dict(row)) for row in decision_result.mappings().all()]
            count_result = await session.execute(select(func.count(AIDecision.id)).where(*filters))
            total_without_server_filter = int(count_result.scalar() or 0)
        else:
            server_scan_limit = _DASHBOARD_ANALYSIS_SERVER_SCAN_LIMIT
            scan_limit = server_scan_limit if needs_server_filter else effective_page_size
            scan_offset = 0 if needs_server_filter else offset
            projection_stmt = (
                select(*analysis_columns)
                .where(*analysis_record_filters)
                .order_by(AIDecision.created_at.desc())
                .offset(scan_offset)
                .limit(scan_limit)
            )
            if symbol:
                projection_stmt = projection_stmt.where(AIDecision.symbol == symbol)
            if is_paper is not None:
                projection_stmt = projection_stmt.where(AIDecision.is_paper == is_paper)
            projection_result = await session.execute(projection_stmt)
            all_rows = [SimpleNamespace(**dict(row)) for row in projection_result.mappings().all()]
        if decision_id is not None:
            total_without_server_filter = len(all_rows)
        elif db_type_filter:
            pass
        elif not needs_server_filter:
            count_filters = list(analysis_record_filters)
            if symbol:
                count_filters.append(AIDecision.symbol == symbol)
            if is_paper is not None:
                count_filters.append(AIDecision.is_paper == is_paper)
            count_result = await session.execute(
                select(func.count(AIDecision.id)).where(*count_filters)
            )
            total_without_server_filter = int(count_result.scalar() or 0)
        position_stmt = select(
            Position.execution_mode,
            Position.symbol,
        ).where(
            Position.model_name.in_(EXECUTION_LEDGER_MODEL_NAMES),
            Position.is_open.is_(True),
        )
        if is_paper is not None:
            position_stmt = position_stmt.where(
                Position.execution_mode == ("paper" if is_paper else "live")
            )
        position_result = await session.execute(position_stmt)
        open_position_keys = {
            (row.execution_mode, _normalize_dashboard_symbol(row.symbol))
            for row in position_result.all()
            if _normalize_dashboard_symbol(row.symbol)
        }

    def infer_analysis_type(decision, raw: dict) -> tuple[str, str]:
        explicit = str(raw.get("analysis_type") or "").lower()
        if explicit in {"position", "position_review", "holding", "holdings"}:
            return "position", "持仓分析"
        if explicit in {"market", "market_scan", "symbol_scan"}:
            return "market", "市场分析"

        if raw.get("position_review_policy") or raw.get("position_review"):
            return "position", "持仓分析"

        if decision.action in {"close_long", "close_short"}:
            return "position", "持仓分析"

        return "market", "市场分析"

    def infer_position_lifecycle(decision, analysis_type: str) -> tuple[str | None, str | None]:
        if analysis_type != "position":
            return None, None

        decision_mode = "paper" if decision.is_paper else "live"
        symbol_key = _normalize_dashboard_symbol(decision.symbol)
        if (decision_mode, symbol_key) in open_position_keys:
            return "holding", "持仓中"
        return "closed", "已平仓"

    records: list[dict[str, Any]] = []
    filtered_count = 0
    for d in all_rows:
        raw = _safe_dict(d.raw_llm_response)
        if not raw or _analysis_payload_is_execution_sync(raw):
            continue
        analysis_type, analysis_type_label = infer_analysis_type(d, raw)
        analysis_quality = _safe_dict(raw.get("analysis_quality_contract"))
        pre_expert_skip = _analysis_pre_expert_skip(raw)
        expected_expert_names = (
            POSITION_ANALYSIS_EXPERT_NAMES
            if analysis_type == "position"
            else MARKET_ANALYSIS_EXPERT_NAMES
        )
        if pre_expert_skip.get("kind") == "position_rule_exit":
            expected_expert_names = ()
        expected_expert_name_set = set(expected_expert_names)
        opinions = raw.get("opinions") or []
        if not isinstance(opinions, list):
            continue
        opinions = [
            opinion
            for opinion in opinions
            if isinstance(opinion, dict)
            and str(opinion.get("model_name") or "") in expected_expert_name_set
        ]
        model_timings = raw.get("model_timings") or []
        if not isinstance(model_timings, list):
            model_timings = []
        model_timings = [
            item
            for item in model_timings
            if isinstance(item, dict) and str(item.get("name") or "") in expected_expert_name_set
        ]
        timings_by_name = {
            str(item.get("name")): item
            for item in model_timings
            if isinstance(item, dict) and item.get("name")
        }

        experts = []
        for opinion in opinions:
            if not isinstance(opinion, dict):
                continue
            name = opinion.get("model_name") or ""
            experts.append(
                {
                    "expert_name": name,
                    "expert_label": opinion.get("label") or name,
                    "role": opinion.get("role") or "",
                    "action": opinion.get("action") or "hold",
                    "confidence": opinion.get("confidence") or 0.0,
                    "weight": opinion.get("weight") or 0.0,
                    "reasoning": opinion.get("reasoning") or "",
                    "cross_check_for": opinion.get("cross_check_for"),
                    "timeout_fallback": bool(opinion.get("timeout_fallback")),
                    "latency": timings_by_name.get(str(name)),
                }
            )

        if expert_name and not any(e["expert_name"] == expert_name for e in experts):
            continue

        cross_validations = raw.get("cross_validations") or []
        if isinstance(cross_validations, list):
            cross_validations = [
                item
                for item in cross_validations
                if isinstance(item, dict)
                and all(
                    str(name) in expected_expert_name_set
                    for name in (item.get("expert_pair") or [])
                )
            ]
        else:
            cross_validations = []
        consultation = raw.get("consultation")
        conflict_resolution = raw.get("conflict_resolution") or {}
        attempted_experts = raw.get("attempted_experts") or []
        failure_rows = raw.get("expert_failures") or []
        if not isinstance(attempted_experts, list):
            attempted_experts = []
        attempted_experts = [
            str(name) for name in attempted_experts if str(name) in expected_expert_name_set
        ]
        if not isinstance(failure_rows, list):
            failure_rows = []
        failure_rows = [
            item
            for item in failure_rows
            if isinstance(item, dict)
            and str(item.get("expert_name") or "") in expected_expert_name_set
        ]
        failures_by_name = {
            str(item.get("expert_name")): _humanize_expert_failure(item.get("reason"))
            for item in failure_rows
            if isinstance(item, dict) and item.get("expert_name")
        }
        expert_requested_cross = sum(
            1
            for validation in cross_validations
            if validation.get("validation_origin") == "expert_requested"
        )
        automatic_cross = sum(
            1
            for validation in cross_validations
            if validation.get("validation_origin") == "automatic_pairwise"
        )
        divergent = sum(1 for v in cross_validations if v.get("consistency") == "divergent")
        aligned = sum(1 for v in cross_validations if v.get("consistency") == "aligned")
        major_conflicts = sum(1 for v in cross_validations if v.get("major_conflict"))
        unavailable_validations = sum(
            1 for v in cross_validations if v.get("validation_status", "completed") != "completed"
        )
        completed_validations = sum(
            1 for v in cross_validations if v.get("validation_status", "completed") == "completed"
        )
        quality_cross = _safe_dict(analysis_quality.get("cross_validation"))
        expected_cross = int(
            quality_cross.get("expected_pair_count") or len(cross_validations) or 0
        )
        cross_requested = expected_cross

        expected_experts = [
            {
                "expert_name": slot.get("name", ""),
                "expert_label": slot.get("label", slot.get("name", "")),
                "role": slot.get("role", ""),
            }
            for slot in FIXED_AI_MODEL_SLOTS
            if slot.get("name") in expected_expert_name_set
        ]
        returned_names = {e["expert_name"] for e in experts}
        attempted_names = {str(name) for name in attempted_experts}
        quality_slots = {
            str(item.get("name") or ""): item
            for item in _safe_list(analysis_quality.get("experts"))
            if isinstance(item, dict) and str(item.get("name") or "") in expected_expert_name_set
        }
        attempted_names.update(returned_names)
        attempted_names.update(failures_by_name)
        attempted_names.update(
            str(item.get("name"))
            for item in model_timings
            if str(item.get("name") or "") in expected_expert_name_set
            and str(item.get("status") or "").lower()
            not in {
                "skipped",
                "not_attempted",
                "circuit_breaker_deferred",
                "analysis_budget_deferred",
            }
        )
        attempted_names.update(
            name for name, slot in quality_slots.items() if slot.get("attempted") is True
        )
        attempted_experts = [name for name in expected_expert_names if name in attempted_names]
        fast_scan_payload = _safe_dict(raw.get("position_fast_scan"))
        ensemble_timed_out = pre_expert_skip.get("kind") == "ensemble_timeout"
        quality_attempted_count_present = "attempted_expert_count" in analysis_quality
        contract_attempted_count = _safe_int_value(
            analysis_quality.get("attempted_expert_count"),
            0,
        )
        attempted_expert_count = (
            0
            if pre_expert_skip.get("skipped")
            else max(contract_attempted_count, len(attempted_names))
        )
        has_explicit_attempt_flags = any("attempted" in slot for slot in quality_slots.values())
        attempt_evidence_status = (
            "complete"
            if pre_expert_skip.get("skipped")
            or quality_attempted_count_present
            or bool(raw.get("attempted_experts"))
            or has_explicit_attempt_flags
            else "partial"
            if attempted_names
            else "missing"
        )

        missing_status_by_name = {
            expert_name: _analysis_missing_expert_status(
                expert_name,
                quality_slots=quality_slots,
                timings_by_name=timings_by_name,
                failures_by_name=failures_by_name,
                attempted_names=attempted_names,
                pre_expert_skip=pre_expert_skip,
                ensemble_timed_out=ensemble_timed_out,
                attempt_evidence_status=attempt_evidence_status,
            )
            for expert_name in expected_expert_names
        }
        missing_experts = [
            {
                **e,
                "latency": timings_by_name.get(e["expert_name"]),
                "reason": (
                    str(_safe_dict(quality_slots.get(e["expert_name"])).get("reason") or "")
                    or pre_expert_skip.get("reason")
                    if pre_expert_skip.get("skipped")
                    else pre_expert_skip.get("reason")
                    if ensemble_timed_out
                    else failures_by_name.get(e["expert_name"])
                    or (
                        _humanize_expert_failure(
                            str(_safe_dict(quality_slots.get(e["expert_name"])).get("reason") or "")
                        )
                        if str(
                            _safe_dict(quality_slots.get(e["expert_name"])).get("reason") or ""
                        ).strip()
                        else ""
                    )
                    or (
                        "本轮调度证据显示未发起该专家，没有证据表明是模型配置故障。"
                        if missing_status_by_name[e["expert_name"]] == "not_attempted"
                        else "本条记录缺少专家调用证据，无法判断是否发起；这不代表模型不可用。"
                    )
                ),
                "status": missing_status_by_name[e["expert_name"]],
                "skip_kind": pre_expert_skip.get("kind") or "",
                "returned": bool(_safe_dict(quality_slots.get(e["expert_name"])).get("returned")),
                "usable": bool(_safe_dict(quality_slots.get(e["expert_name"])).get("usable")),
            }
            for e in expected_experts
            if e["expert_name"] not in returned_names
        ]
        trade_confidence = _clamp_confidence(_safe_float(d.confidence, 0.0))
        display_execution_reason = _display_execution_reason(d)
        display_action, observed_action, display_reasoning = _analysis_display_action(
            d,
            analysis_type,
            display_execution_reason,
        )
        localized_stored_reasoning = sanitize_text(localize_execution_reason(d.reasoning))
        display_trade_confidence = 0.0 if observed_action else trade_confidence
        display_confidence = _analysis_display_confidence(
            display_action,
            display_trade_confidence,
            experts,
            raw,
        )
        position_lifecycle_status, position_lifecycle_label = infer_position_lifecycle(
            d, analysis_type
        )
        if normalized_analysis_type and analysis_type != normalized_analysis_type:
            continue
        if (
            normalized_analysis_type == "position"
            and decision_id is None
            and not symbol
            and _normalize_dashboard_symbol(d.symbol) not in current_position_symbols
        ):
            continue
        if expert_name and not any(e["expert_name"] == expert_name for e in experts):
            continue

        filtered_count += 1
        if needs_server_filter and not db_type_filter:
            if filtered_count <= offset:
                continue
            if len(records) >= effective_page_size:
                continue
        local_ai_tools_payload = _normalized_local_ai_tools_payload(raw)
        execution_outcome_label = None
        receipt_status = _safe_dict(raw.get("execution_result")).get("status")
        if include_detail and receipt_status:
            execution = build_execution_trace(
                raw,
                order_status=receipt_status,
                fallback_reason=display_execution_reason or "",
            )["final_result"]
            execution_outcome_label = EXECUTION_OUTCOME_LABELS.get(execution["status"])
            if execution_outcome_label or (
                receipt_status == "rejected" and execution_receipt_has_pair_restriction(raw)
            ):
                display_execution_reason = execution["reason"] or display_execution_reason
        vector_memory_context = (
            await _safe_analysis_detail_vector_memory_context(d, raw)
            if include_detail and settings.vector_memory_enabled
            else {"enabled": False, "status": "disabled", "hits": []}
        )
        detail_payload = (
            {
                "experts": experts,
                "missing_experts": missing_experts,
                "cross_validations": cross_validations,
                "consultation": consultation,
                "decision_maker": _analysis_decision_maker(raw),
                "decision_attribution": _build_decision_attribution(d, raw, experts),
                "ml_signal": (
                    raw.get("ml_signal") if isinstance(raw.get("ml_signal"), dict) else None
                ),
                "local_ai_tools": local_ai_tools_payload,
                "agent_skills": (
                    raw.get("agent_skills") if isinstance(raw.get("agent_skills"), dict) else None
                ),
                "news_context": (
                    raw.get("news_context") if isinstance(raw.get("news_context"), dict) else None
                ),
                "opportunity_score": _display_opportunity_score(
                    d,
                    raw,
                    display_execution_reason,
                ),
                "prediction_economics": _display_prediction_economics(raw),
                "direction_competition": _safe_dict(raw.get("direction_competition")),
                "paper_trade_selection": _display_paper_trade_selection(raw),
                "entry_permission": _safe_dict(raw.get("entry_permission")),
                "dynamic_exit_policy": _safe_dict(raw.get("dynamic_exit_policy")),
                "position_review_policy": (
                    raw.get("position_review_policy")
                    if isinstance(raw.get("position_review_policy"), dict)
                    else {}
                ),
                "position_fast_scan": fast_scan_payload,
                "close_evidence": _safe_dict(raw.get("close_evidence")),
                "add_evidence": _safe_dict(raw.get("add_evidence")),
                "timing": _safe_dict(raw.get("timing")),
                "timing_breakdown": (
                    raw.get("timing_breakdown")
                    if isinstance(raw.get("timing_breakdown"), list)
                    else []
                ),
                "model_timings": model_timings,
                "latency_summary": (
                    raw.get("latency_summary")
                    if isinstance(raw.get("latency_summary"), dict)
                    else {}
                ),
                "conflict_resolution": (
                    conflict_resolution if isinstance(conflict_resolution, dict) else {}
                ),
                "vector_memory": vector_memory_context,
                "analysis_quality_contract": analysis_quality,
            }
            if include_detail
            else {}
        )

        list_projection_payload = (
            {
                "ml_signal": _analysis_ml_signal_summary(raw.get("ml_signal")),
                "prediction_economics": _bounded_dashboard_payload(
                    _display_prediction_economics(raw),
                    max_depth=5,
                    max_items=48,
                    max_text=600,
                ),
            }
            if include_ml_summary and not include_detail
            else {}
        )

        record = {
            "id": str(d.id),
            "decision_id": d.id,
            "round_id": raw.get("round_id")
            or _safe_dict(raw.get("analysis_quality_contract")).get("round_id"),
            "analysis_type": d.analysis_type or analysis_type,
            "analysis_type_label": (
                "持仓分析" if (d.analysis_type or analysis_type) == "position" else "市场分析"
            ),
            "position_lifecycle_status": position_lifecycle_status,
            "position_lifecycle_label": position_lifecycle_label,
            "created_at": d.created_at.isoformat() if d.created_at else None,
            "symbol": _normalize_dashboard_symbol(d.symbol),
            "expert_count": int(analysis_quality.get("successful_expert_count", len(experts)) or 0),
            "returned_expert_count": int(
                analysis_quality.get("returned_expert_count", len(experts)) or 0
            ),
            "expected_expert_count": int(
                analysis_quality.get("expected_expert_count", len(expected_experts)) or 0
            ),
            "attempted_expert_count": int(attempted_expert_count),
            "attempted_experts": attempted_experts,
            "attempt_evidence_status": attempt_evidence_status,
            "expert_status_counts": _safe_dict(analysis_quality.get("status_counts")),
            "analysis_complete": (
                bool(analysis_quality.get("analysis_complete")) if analysis_quality else None
            ),
            "decision_eligible": (
                bool(analysis_quality.get("decision_eligible")) if analysis_quality else None
            ),
            "analysis_result": analysis_quality.get("result") if analysis_quality else None,
            "analysis_reason_code": (
                analysis_quality.get("reason_code") if analysis_quality else None
            ),
            "expert_call_status": pre_expert_skip,
            "position_fast_scan": fast_scan_payload,
            "cross_requested": cross_requested,
            "cross_summary": {
                "total": len(cross_validations),
                "expected": expected_cross,
                "completed": completed_validations,
                "unavailable": unavailable_validations,
                "aligned": aligned,
                "divergent": divergent,
                "major_conflicts": major_conflicts,
                "expert_requested": expert_requested_cross,
                "automatic": automatic_cross,
                "conflicts_resolved": quality_cross.get("conflicts_resolved"),
                "unresolved_major_conflicts": int(
                    quality_cross.get("unresolved_major_conflict_count") or 0
                ),
            },
            "consultation_status": (
                consultation.get("status") if isinstance(consultation, dict) else None
            ),
            "final_action": display_action,
            "observed_action": observed_action,
            "final_confidence": display_confidence,
            "trade_confidence": display_trade_confidence,
            "observed_trade_confidence": trade_confidence if observed_action else None,
            "confidence_note": (
                "观望/不下单时，信心度显示专家加权平均分析信心；最终下单信心为 0，避免误触发交易。"
                if display_action == "hold" and display_trade_confidence == 0.0
                else "信心度来自最终可执行裁决。"
            ),
            "final_reasoning": display_reasoning or localized_stored_reasoning,
            "observed_reasoning": (localized_stored_reasoning if observed_action else None),
            "position_size_pct": d.position_size_pct,
            "weighted_score": raw.get("weighted_score"),
            "disagreement": raw.get("disagreement"),
            "was_executed": d.was_executed,
            "execution_reason": display_execution_reason,
            "execution_outcome_label": execution_outcome_label,
            "is_paper": d.is_paper,
            "flow_summary": (
                f"{pre_expert_skip.get('label')}：{pre_expert_skip.get('reason')}"
                if pre_expert_skip.get("skipped")
                else (
                    f"{len(experts)}/{len(expected_experts)} 个专家返回，"
                    f"{cross_requested} 个交叉验证请求，"
                    f"{completed_validations} 次完成，"
                    f"{unavailable_validations} 次无法验证，"
                    f"{major_conflicts} 个重大矛盾"
                )
            ),
        }
        record.update(list_projection_payload)
        record.update(detail_payload)
        records.append(_bounded_dashboard_payload(sanitize_payload(record)))

    total = (
        total_without_server_filter
        if db_type_filter
        else (filtered_count if needs_server_filter else total_without_server_filter)
    )
    total_pages = max(1, (total + effective_page_size - 1) // effective_page_size) if total else 1

    return {
        "records": records,
        "count": len(records),
        "total": total,
        "page": page,
        "page_size": effective_page_size,
        "total_pages": total_pages,
        "server_scan_limit": (
            _DASHBOARD_ANALYSIS_SERVER_SCAN_LIMIT if needs_server_filter else None
        ),
        "server_scan_limited": bool(
            needs_server_filter and len(all_rows) >= _DASHBOARD_ANALYSIS_SERVER_SCAN_LIMIT
        ),
    }


@router.get("/analysis-records")
async def get_analysis_records(
    limit: int = 50,
    page: int = 1,
    page_size: int | None = None,
    decision_id: int | None = None,
    analysis_type: str | None = None,
    include_detail: bool = False,
    include_ml_summary: bool = False,
    symbol: str | None = None,
    expert_name: str | None = None,
    is_paper: bool | None = None,
):
    """Return analysis records without allowing a cold read to become HTTP 504."""

    cache_key = (
        "analysis-records",
        str(settings.database_url),
        int(limit or 50),
        int(page or 1),
        int(page_size) if page_size is not None else None,
        int(decision_id) if decision_id is not None else None,
        str(analysis_type or ""),
        bool(include_detail),
        bool(include_ml_summary),
        str(symbol or ""),
        str(expert_name or ""),
        is_paper,
        mode_manager.mode.value if is_paper is None else None,
    )
    stale_snapshot = _dashboard_heavy_cache_peek(
        cache_key,
        max_age_seconds=_DASHBOARD_ANALYSIS_RECORDS_STALE_TTL_SECONDS,
    )
    cached = _dashboard_heavy_cache_get(
        cache_key,
        ttl_seconds=_DASHBOARD_ANALYSIS_RECORDS_CACHE_TTL_SECONDS,
    )
    if isinstance(cached, dict):
        cached = dict(cached)
        cached["cache"] = {"hit": True, "stale": False}
        return sanitize_payload(cached)
    try:
        payload = await _await_dashboard_operation_bounded(
            _get_analysis_records_uncached(
                limit=limit,
                page=page,
                page_size=page_size,
                decision_id=decision_id,
                analysis_type=analysis_type,
                include_detail=include_detail,
                include_ml_summary=include_ml_summary,
                symbol=symbol,
                expert_name=expert_name,
                is_paper=is_paper,
            ),
            timeout_seconds=_DASHBOARD_ANALYSIS_RECORDS_TIMEOUT_SECONDS,
            label="dashboard analysis records",
        )
        if isinstance(payload, dict):
            payload = dict(payload)
            payload["cache"] = {"hit": False, "stale": False}
            _dashboard_heavy_cache_set(cache_key, payload)
        return sanitize_payload(payload)
    except TimeoutError:
        stale = stale_snapshot
        if isinstance(stale, dict):
            stale = dict(stale)
            stale.update(
                {
                    "status": "stale",
                    "stale": True,
                    "stale_reason": "analysis_records_timeout",
                    "degraded_reason": "analysis_records_timeout",
                    "refresh_in_background": True,
                    "cache": {"hit": True, "stale": True},
                }
            )
            return sanitize_payload(stale)
        effective_page_size = max(1, min(int(page_size or limit or 50), 200))
        return {
            "records": [],
            "count": 0,
            "total": 0,
            "page": max(int(page or 1), 1),
            "page_size": effective_page_size,
            "total_pages": 1,
            "status": "timeout",
            "stale": False,
            "degraded_reason": "analysis_records_timeout",
            "message": "分析记录正在刷新，暂时没有可用的最新列表。",
        }
    except Exception as exc:
        _log_dashboard_fallback("dashboard analysis records fallback", exc)
        if isinstance(stale_snapshot, dict):
            stale = dict(stale_snapshot)
            stale.update(
                {
                    "status": "stale",
                    "stale": True,
                    "stale_reason": "analysis_records_error",
                    "degraded_reason": "analysis_records_error",
                    "refresh_in_background": True,
                    "cache": {"hit": True, "stale": True},
                }
            )
            return sanitize_payload(stale)
        effective_page_size = max(1, min(int(page_size or limit or 50), 200))
        return {
            "records": [],
            "count": 0,
            "total": 0,
            "page": max(int(page or 1), 1),
            "page_size": effective_page_size,
            "total_pages": 1,
            "status": "error",
            "stale": False,
            "degraded_reason": "analysis_records_error",
            "error": safe_error_text(exc, limit=180),
            "message": "分析记录暂时不可用，页面已保留其它诊断数据。",
        }


def _strategy_learning_candidate_summary(value: Any) -> dict[str, Any]:
    candidate = _safe_dict(value)
    params = _safe_dict(candidate.get("params"))
    promotion = _safe_dict(candidate.get("promotion"))
    backtest = _safe_dict(candidate.get("backtest"))
    shadow = _safe_dict(candidate.get("shadow_validation"))
    return {
        key: candidate.get(key)
        for key in ("id", "version", "rank", "label", "status")
        if candidate.get(key) is not None
    } | {
        "params": {
            "selector": _safe_dict(params.get("selector")),
            "historical_return_distribution": _safe_dict(
                params.get("historical_return_distribution")
            ),
        },
        "promotion": {
            key: promotion.get(key)
            for key in (
                "evaluation_state",
                "historical_prior_context_eligible",
                "rejection_reasons",
                "can_authorize_entry",
                "can_change_size_or_leverage",
                "production_permission",
            )
            if promotion.get(key) is not None
        },
        "backtest": {
            "status": backtest.get("status"),
            "metrics": _safe_dict(backtest.get("metrics")),
        },
        "shadow_validation": {
            "status": shadow.get("status"),
            "metrics": _safe_dict(shadow.get("metrics")),
        },
    }


def _strategy_learning_dashboard_summary(payload: Any) -> dict[str, Any]:
    raw = _safe_dict(payload)
    # Keep the cache bounded: the strategy engine may attach large diagnostic
    # arrays to its payload even when the dashboard asks for summary detail.
    result = {
        key: raw[key]
        for key in (
            "status",
            "stale",
            "checked_at",
            "stale_at",
            "stale_reason",
            "fallback_source",
            "snapshot_saved_at",
            "snapshot_age_seconds",
            "mode",
            "window_hours",
            "sample_limit",
            "optimization_target",
            "production_permission",
            "current_production_strategy",
            "paper_strategy_champion",
            "historical_replay_governance",
            "feedback",
        )
        if key in raw
    }
    schedule = _safe_dict(raw.get("schedule"))
    runtime = _safe_dict(schedule.get("runtime"))
    candidates = [
        _strategy_learning_candidate_summary(candidate)
        for candidate in _safe_list(schedule.get("candidates"))
        if isinstance(candidate, dict)
    ]
    leading = _safe_dict(schedule.get("leading_candidate"))
    leading_summary = next(
        (
            candidate
            for candidate in candidates
            if candidate.get("id") == leading.get("id")
            and candidate.get("version") == leading.get("version")
        ),
        _strategy_learning_candidate_summary(leading) if leading else None,
    )
    result["schedule"] = {
        "leading_candidate": leading_summary,
        "reason": schedule.get("reason"),
        "runtime": {
            key: runtime.get(key)
            for key in (
                "optimization_target",
                "historical_prior_context_enabled",
                "can_authorize_entry",
                "can_change_size_or_leverage",
                "current_return_contract_required",
                "execution_owners",
                "current_market_regime",
                "account_state",
                "policy_provenance",
            )
            if runtime.get(key) is not None
        },
        "candidates": candidates,
        "candidate_count": schedule.get("candidate_count"),
        "governed_candidate_count": schedule.get("governed_candidate_count"),
        "rejected_candidate_count": schedule.get("rejected_candidate_count"),
        "scheduler_mode": schedule.get("scheduler_mode"),
        "current_production_strategy": _safe_dict(schedule.get("current_production_strategy")),
    }
    return result


@router.get("/strategy-learning")
async def get_strategy_learning(
    mode: str | None = None,
    hours: int = STRATEGY_LEARNING_PARAMS.default_lookback_hours,
    limit: int = STRATEGY_LEARNING_PARAMS.dashboard_default_limit,
    detail: str = "summary",
):
    """Return the active strategy-learning feedback and scheduler state."""
    selected_mode = "live" if str(mode or "").lower() == "live" else "paper"
    selected_detail = "full" if str(detail or "").lower() == "full" else "summary"
    strategy_params = STRATEGY_LEARNING_PARAMS
    capped_hours = max(
        1,
        min(
            int(hours or strategy_params.default_lookback_hours), strategy_params.max_lookback_hours
        ),
    )
    max_limit = (
        strategy_params.dashboard_full_limit
        if selected_detail == "full"
        else strategy_params.dashboard_summary_limit
    )
    capped_limit = max(
        strategy_params.min_dashboard_limit,
        min(int(limit or strategy_params.dashboard_default_limit), max_limit),
    )
    request_cache_key = (
        "strategy-learning",
        selected_mode,
        capped_hours,
        capped_limit,
        selected_detail,
    )
    cached = _dashboard_heavy_cache_get(
        request_cache_key,
        ttl_seconds=_STRATEGY_LEARNING_REQUEST_CACHE_TTL_SECONDS,
    )
    if cached is not None:
        return sanitize_payload(cached)

    try:
        watermark = await asyncio.wait_for(
            _strategy_learning_watermark_for_request(
                selected_mode=selected_mode,
                since=datetime.now(UTC) - timedelta(hours=capped_hours),
            ),
            timeout=2.0,
        )
    except TimeoutError:
        watermark = ("watermark_timeout",)
        timeout_reason = "strategy_learning_watermark_timeout"
        stale_payload = _strategy_learning_stale_fallback(
            mode=selected_mode,
            detail=selected_detail,
            reason=timeout_reason,
        )
        timeout_payload = stale_payload or {
            "status": "timeout",
            "stale": False,
            "checked_at": datetime.now(UTC).isoformat(),
            "mode": selected_mode,
            "window_hours": capped_hours,
            "sample_limit": capped_limit,
            "schedule": {
                "reason": timeout_reason,
                "scheduler_mode": "watermark_timeout",
                "candidate_count": None,
                "governed_candidate_count": None,
                "rejected_candidate_count": None,
                "candidates": [],
            },
            "current_production_strategy": {},
        }
        _dashboard_heavy_cache_set(request_cache_key, timeout_payload)
        return sanitize_payload(timeout_payload)
    cache_key = (*request_cache_key, watermark)
    cached = _dashboard_heavy_cache_get(cache_key, ttl_seconds=300.0)
    if cached is not None:
        return sanitize_payload(_dashboard_heavy_cache_set(request_cache_key, cached))

    async def build_payload() -> dict[str, Any]:
        from services.strategy_learning import StrategyLearningService

        service = getattr(_trading_service, "strategy_learning_service", None)
        if service is None:
            service = StrategyLearningService()
        payload = await service.dashboard_payload(
            mode=selected_mode,
            hours=capped_hours,
            limit=capped_limit,
            detail=selected_detail,
            include_historical_replay=False,
        )
        return (
            payload if selected_detail == "full" else _strategy_learning_dashboard_summary(payload)
        )

    try:
        payload = await asyncio.wait_for(
            _dashboard_heavy_cached(
                cache_key,
                build_payload,
                ttl_seconds=300.0,
            ),
            timeout=12.0,
        )
    except TimeoutError:
        timeout_reason = "strategy_learning_query_timeout"
        payload = _strategy_learning_stale_fallback(
            mode=selected_mode,
            detail=selected_detail,
            reason=timeout_reason,
        ) or {
            "status": "timeout",
            "stale": False,
            "checked_at": datetime.now(UTC).isoformat(),
            "mode": selected_mode,
            "window_hours": capped_hours,
            "sample_limit": capped_limit,
            "schedule": {
                "reason": timeout_reason,
                "scheduler_mode": "timeout",
                "candidate_count": None,
                "governed_candidate_count": None,
                "rejected_candidate_count": None,
                "candidates": [],
            },
            "current_production_strategy": {},
        }
    else:
        payload = dict(payload)
        checked_at = datetime.now(UTC).isoformat()
        payload.update(
            {
                "status": "ok",
                "stale": False,
                "checked_at": checked_at,
                "snapshot_saved_at": checked_at,
                "fallback_source": "live_query",
            }
        )
        _persist_strategy_learning_snapshot(
            mode=selected_mode,
            detail=selected_detail,
            payload=payload,
        )
    _dashboard_heavy_cache_set(request_cache_key, payload)
    return sanitize_payload(payload)


async def _strategy_learning_watermark_for_request(
    *,
    selected_mode: str,
    since: datetime,
) -> tuple[Any, ...]:
    from sqlalchemy import func, select

    from db.session import get_read_session_ctx
    from models.decision import AIDecision
    from models.learning import ShadowBacktest, StrategyLearningEvent, TradeReflection
    from models.trade import OkxPositionHistory, Position
    from services.okx_position_history_store import load_okx_position_history_watermark

    closed_filters = (
        Position.execution_mode == selected_mode,
        Position.is_open.is_(False),
        Position.closed_at >= since.replace(tzinfo=None),
    )
    open_filters = (
        Position.execution_mode == selected_mode,
        Position.is_open.is_(True),
    )
    shadow_filters = (
        ShadowBacktest.execution_mode == selected_mode,
        ShadowBacktest.status == "completed",
        ShadowBacktest.created_at >= since.replace(tzinfo=None),
    )
    event_filters = (
        StrategyLearningEvent.execution_mode == selected_mode,
        StrategyLearningEvent.created_at >= since.replace(tzinfo=None),
    )
    decision_filters = (
        AIDecision.model_name == ENSEMBLE_TRADER_NAME,
        AIDecision.is_paper.is_(selected_mode == "paper"),
        AIDecision.analysis_type == "market",
        AIDecision.created_at >= since.replace(tzinfo=None),
    )
    history_filters = (OkxPositionHistory.mode == selected_mode,)
    reflection_filters = (
        TradeReflection.execution_mode == selected_mode,
        TradeReflection.closed_at >= since.replace(tzinfo=None),
    )
    async with get_read_session_ctx() as session:
        row = (
            await session.execute(
                select(
                    select(func.count(Position.id)).where(*closed_filters).scalar_subquery(),
                    select(func.max(Position.id)).where(*closed_filters).scalar_subquery(),
                    select(func.max(Position.updated_at)).where(*closed_filters).scalar_subquery(),
                    select(func.count(Position.id)).where(*open_filters).scalar_subquery(),
                    select(func.max(Position.updated_at)).where(*open_filters).scalar_subquery(),
                    select(func.count(ShadowBacktest.id)).where(*shadow_filters).scalar_subquery(),
                    select(func.max(ShadowBacktest.id)).where(*shadow_filters).scalar_subquery(),
                    select(func.max(ShadowBacktest.updated_at))
                    .where(*shadow_filters)
                    .scalar_subquery(),
                    select(func.count(StrategyLearningEvent.id))
                    .where(*event_filters)
                    .scalar_subquery(),
                    select(func.max(StrategyLearningEvent.id))
                    .where(*event_filters)
                    .scalar_subquery(),
                    select(func.max(StrategyLearningEvent.updated_at))
                    .where(*event_filters)
                    .scalar_subquery(),
                    select(func.count(AIDecision.id)).where(*decision_filters).scalar_subquery(),
                    select(func.max(AIDecision.id)).where(*decision_filters).scalar_subquery(),
                    select(func.max(AIDecision.updated_at))
                    .where(*decision_filters)
                    .scalar_subquery(),
                    select(func.count(OkxPositionHistory.id))
                    .where(*history_filters)
                    .scalar_subquery(),
                    select(func.max(OkxPositionHistory.id))
                    .where(*history_filters)
                    .scalar_subquery(),
                    select(func.max(OkxPositionHistory.updated_at_okx))
                    .where(*history_filters)
                    .scalar_subquery(),
                    select(func.max(OkxPositionHistory.synced_at))
                    .where(*history_filters)
                    .scalar_subquery(),
                    select(func.count(TradeReflection.id))
                    .where(*reflection_filters)
                    .scalar_subquery(),
                    select(func.max(TradeReflection.id))
                    .where(*reflection_filters)
                    .scalar_subquery(),
                    select(func.max(TradeReflection.updated_at))
                    .where(*reflection_filters)
                    .scalar_subquery(),
                )
            )
        ).one()
    # Strategy learning consumes authoritative OKX settlement outcomes. Use
    # the cheap history/reflection watermarks instead of loading every outcome
    # detail inside the two-second request watermark budget.
    history_watermark = load_okx_position_history_watermark(selected_mode)
    outcome_watermark = (history_watermark.isoformat() if history_watermark else "",)
    return (
        *tuple(value.isoformat() if isinstance(value, datetime) else value for value in row),
        *outcome_watermark,
    )


async def _profit_attribution_watermark(
    session: Any,
    *,
    selected_mode: str,
    since: datetime,
) -> tuple[Any, ...]:
    from sqlalchemy import func, select

    from models.trade import Position

    row = (
        await session.execute(
            select(
                select(func.count(Position.id))
                .where(
                    Position.execution_mode == selected_mode,
                    Position.is_open.is_(False),
                    Position.closed_at >= since,
                )
                .scalar_subquery(),
                select(func.max(Position.id))
                .where(
                    Position.execution_mode == selected_mode,
                    Position.is_open.is_(False),
                    Position.closed_at >= since,
                )
                .scalar_subquery(),
                select(func.max(Position.updated_at))
                .where(
                    Position.execution_mode == selected_mode,
                    Position.is_open.is_(False),
                    Position.closed_at >= since,
                )
                .scalar_subquery(),
                select(func.max(Position.settlement_synced_at))
                .where(
                    Position.execution_mode == selected_mode,
                    Position.is_open.is_(False),
                    Position.closed_at >= since,
                )
                .scalar_subquery(),
            )
        )
    ).one()
    return tuple(value.isoformat() if isinstance(value, datetime) else value for value in row)


def _profit_attribution_dashboard_record(value: Any) -> dict[str, Any]:
    record = _safe_dict(value)
    result = {
        key: record.get(key)
        for key in (
            "position_id",
            "symbol",
            "side",
            "side_label",
            "entry_at",
            "closed_at",
            "hold_minutes",
            "entry_price",
            "exit_price",
            "quantity",
            "realized_pnl",
            "bucket",
            "main_reason",
            "attribution_confidence",
        )
        if record.get(key) is not None
    }
    result["notes"] = [sanitize_text(item) for item in _safe_list(record.get("notes"))[:2]]

    entry = _safe_dict(record.get("entry_decision"))
    result["entry_decision"] = {
        key: entry.get(key)
        for key in ("id", "action", "action_label", "confidence")
        if entry.get(key) is not None
    }

    signals = _safe_dict(record.get("signals"))
    result["signals"] = {}
    for signal_name in ("ml", "server_profit", "timeseries", "sentiment"):
        signal = _safe_dict(signals.get(signal_name))
        result["signals"][signal_name] = {
            key: signal.get(key)
            for key in (
                "available",
                "side",
                "score",
                "expected_return_pct",
                "return_distribution_contract",
            )
            if signal.get(key) is not None
        }

    shadow = _safe_dict(record.get("shadow"))
    result["shadow"] = {
        key: shadow.get(key)
        for key in (
            "id",
            "status",
            "best_action",
            "best_action_label",
            "long_return_pct",
            "short_return_pct",
        )
        if shadow.get(key) is not None
    }

    evidence = _safe_dict(record.get("evidence_status"))
    result["evidence_status"] = {
        source_name: {
            key: source.get(key)
            for key in (
                "available",
                "status",
                "side",
                "action",
                "action_label",
                "confidence",
                "best_action",
                "best_action_label",
                "missing_reason",
                "return_distribution_contract",
            )
            if source.get(key) is not None
        }
        for source_name, source_value in evidence.items()
        if (source := _safe_dict(source_value))
    }

    decision_state = _safe_dict(record.get("decision_state"))
    state_summary = _safe_dict(decision_state.get("summary"))
    result["decision_state"] = {
        "summary": {
            key: state_summary.get(key)
            for key in ("final_stage", "final_status", "final_reason")
            if state_summary.get(key) is not None
        }
    }
    return result


def _profit_attribution_dashboard_payload(value: Any) -> dict[str, Any]:
    payload = _safe_dict(value)
    payload["records"] = [
        _profit_attribution_dashboard_record(record)
        for record in _safe_list(payload.get("records"))
        if isinstance(record, dict)
    ]
    return payload


@router.get("/profit-attribution")
async def get_profit_attribution(
    mode: str | None = None,
    hours: int = 24,
    limit: int = 200,
):
    """Explain why recent closed trades made or lost money."""
    from sqlalchemy import select
    from sqlalchemy.orm import load_only

    from db.session import get_session_ctx
    from models.decision import AIDecision
    from models.learning import ShadowBacktest
    from models.trade import Order, Position
    from services.position_settlement import final_settlement_status_values
    from services.profit_attribution import (
        build_profit_attribution,
        match_entry_decisions_for_positions,
    )

    selected_mode = "live" if str(mode or "").lower() == "live" else "paper"
    capped_hours = max(1, min(int(hours or 24), 720))
    max_rows = max(20, min(int(limit or 200), 1000))
    request_cache_key = (
        "profit-attribution",
        selected_mode,
        capped_hours,
        max_rows,
    )
    cached = _dashboard_heavy_cache_get(request_cache_key, ttl_seconds=30.0)
    if cached is not None:
        return sanitize_payload(cached)
    since = datetime.now(UTC) - timedelta(hours=capped_hours)
    async with get_session_ctx() as session:
        watermark = await _profit_attribution_watermark(
            session,
            selected_mode=selected_mode,
            since=since,
        )
        cache_key = (*request_cache_key, watermark)
        cached = _dashboard_heavy_cache_get(cache_key, ttl_seconds=300.0)
        if cached is not None:
            return sanitize_payload(_dashboard_heavy_cache_set(request_cache_key, cached))
        position_result = await session.execute(
            select(Position)
            .where(
                Position.model_name.in_(EXECUTION_LEDGER_MODEL_NAMES),
                Position.execution_mode == selected_mode,
                Position.is_open.is_(False),
                Position.settlement_status.in_(final_settlement_status_values()),
                Position.closed_at.is_not(None),
                Position.closed_at >= since,
            )
            .order_by(Position.closed_at.desc(), Position.created_at.desc())
            .limit(max_rows)
        )
        positions = list(position_result.scalars().all())
        if not positions:
            empty_payload = {
                "mode": selected_mode,
                "window_hours": capped_hours,
                "summary": {
                    "trade_count": 0,
                    "total_closed_pnl": 0.0,
                    "win_count": 0,
                    "loss_count": 0,
                    "win_rate": 0.0,
                    "avg_win": 0.0,
                    "avg_loss": 0.0,
                    "profit_factor": None,
                },
                "buckets": [],
                "records": [],
                "message": "最近窗口内暂无已平仓记录。",
            }
            _dashboard_heavy_cache_set(cache_key, empty_payload)
            return sanitize_payload(_dashboard_heavy_cache_set(request_cache_key, empty_payload))

        symbols = {p.symbol for p in positions if p.symbol}
        symbol_variants = _dashboard_symbol_query_variants(symbols)
        position_times = [
            normalized
            for p in positions
            if p.created_at and (normalized := _as_utc_datetime(p.created_at)) is not None
        ]
        earliest_position_time = min(position_times, default=since)
        order_since = min(since, earliest_position_time or since) - timedelta(hours=2)
        order_limit = min(
            max(max_rows * 6, 500),
            _DASHBOARD_PROFIT_ATTRIBUTION_MAX_ORDER_ROWS,
        )
        order_result = await session.execute(
            select(Order)
            .where(
                Order.model_name.in_(EXECUTION_LEDGER_MODEL_NAMES),
                Order.execution_mode == selected_mode,
                Order.status == "filled",
                Order.symbol.in_(symbol_variants) if symbol_variants else Order.id == -1,
                Order.created_at >= order_since,
            )
            .order_by(Order.filled_at.desc().nullslast(), Order.created_at.desc())
            .limit(order_limit)
        )
        orders = list(order_result.scalars().all())

        decision_ids = {int(o.decision_id) for o in orders if o.decision_id}
        decisions_by_id = {}
        if decision_ids:
            decision_result = await session.execute(
                select(
                    AIDecision.id,
                    AIDecision.symbol,
                    AIDecision.action,
                    AIDecision.confidence,
                    AIDecision.reasoning,
                    AIDecision.execution_reason,
                    AIDecision.was_executed,
                    AIDecision.executed_at,
                    AIDecision.created_at,
                    AIDecision.decision_learning_snapshot,
                )
                .where(AIDecision.id.in_(decision_ids))
                .order_by(AIDecision.created_at.desc())
            )
            for row in decision_result.all():
                if row.id is None:
                    continue
                decisions_by_id[int(row.id)] = SimpleNamespace(
                    id=row.id,
                    symbol=row.symbol,
                    action=row.action,
                    confidence=row.confidence,
                    reasoning=row.reasoning,
                    execution_reason=row.execution_reason,
                    was_executed=row.was_executed,
                    executed_at=row.executed_at,
                    created_at=row.created_at,
                    raw_llm_response=dict(row.decision_learning_snapshot or {}),
                )
        decisions = list(decisions_by_id.values())

        entry_decisions = match_entry_decisions_for_positions(positions, orders, decisions)
        shadow_decision_ids = {int(d.id) for d in entry_decisions if d.id is not None}
        shadows_by_id = {}
        if shadow_decision_ids:
            shadow_result = await session.execute(
                select(ShadowBacktest)
                .where(ShadowBacktest.decision_id.in_(shadow_decision_ids))
                .options(
                    load_only(
                        ShadowBacktest.id,
                        ShadowBacktest.decision_id,
                        ShadowBacktest.execution_mode,
                        ShadowBacktest.symbol,
                        ShadowBacktest.decision_action,
                        ShadowBacktest.status,
                        ShadowBacktest.horizon_minutes,
                        ShadowBacktest.long_return_pct,
                        ShadowBacktest.short_return_pct,
                        ShadowBacktest.best_action,
                        ShadowBacktest.missed_opportunity,
                        ShadowBacktest.note,
                        ShadowBacktest.created_at,
                    )
                )
                .order_by(ShadowBacktest.created_at.desc())
                .limit(max(len(shadow_decision_ids) * 4, max_rows * 10))
            )
            shadows_by_id.update(
                {int(row.id): row for row in shadow_result.scalars().all() if row.id is not None}
            )
        shadows = list(shadows_by_id.values())

    payload = build_profit_attribution(positions, orders, decisions, shadows)
    result_payload = {
        "mode": selected_mode,
        "window_hours": capped_hours,
        "sample_limit": max_rows,
        "since": since.isoformat(),
        "lineage_policy": "authoritative_order_decision_links_only",
        **payload,
        "message": "按已平仓真实盈亏，结合 AI 决策、订单、影子复盘和本地模型证据做交易级归因。",
    }
    dashboard_payload = _profit_attribution_dashboard_payload(result_payload)
    _dashboard_heavy_cache_set(cache_key, dashboard_payload)
    return sanitize_payload(_dashboard_heavy_cache_set(request_cache_key, dashboard_payload))


async def _build_model_contribution_stats_payload(
    mode: str | None = None,
    days: int = 7,
    limit: int = 2000,
):
    """Estimate which model signals helped or hurt realized PnL."""
    from sqlalchemy import select

    from db.session import get_read_session_ctx
    from models.decision import AIDecision
    from models.trade import Order, Position
    from services.model_contribution_performance import ModelContributionPerformanceService
    from services.trade_fact_trust import split_exchange_order_ids

    selected_mode = "live" if str(mode or "").lower() == "live" else "paper"
    selected_days = max(1, min(int(days or 7), 90))
    since = datetime.now(UTC) - timedelta(days=selected_days)
    max_rows = max(50, min(int(limit or 2000), 10000))

    buckets: dict[str, dict[str, Any]] = {
        "local_ml_aligned": {"label": "本地 ML 同向"},
        "server_profit_aligned": {"label": "服务器盈利模型同向"},
        "timeseries_aligned": {"label": "时序预测同向"},
        "sentiment_aligned": {"label": "情绪预测同向"},
        "ai_only_ml_opposed": {"label": "AI 支持但 ML 反对"},
        "high_risk_review_approved": {"label": "高风险复核通过"},
    }
    stats: dict[str, dict[str, Any]] = {
        key: {
            **meta,
            "count": 0,
            "wins": 0,
            "losses": 0,
            "pnl": 0.0,
            "profit": 0.0,
            "loss": 0.0,
        }
        for key, meta in buckets.items()
    }

    def add(key: str, pnl: float) -> None:
        bucket = stats.get(key)
        if not bucket:
            return
        bucket["count"] += 1
        bucket["pnl"] += pnl
        if pnl >= 0:
            bucket["wins"] += 1
            bucket["profit"] += pnl
        else:
            bucket["losses"] += 1
            bucket["loss"] += abs(pnl)

    async with get_read_session_ctx(
        statement_timeout_ms=10_000,
        idle_transaction_timeout_ms=12_000,
    ) as session:
        from services.position_settlement import final_settlement_status_values

        position_result = await session.execute(
            select(
                Position.id,
                Position.model_name,
                Position.execution_mode,
                Position.symbol,
                Position.side,
                Position.realized_pnl,
                Position.is_open,
                Position.created_at,
                Position.closed_at,
                Position.settlement_status,
                Position.settlement_raw,
                Position.entry_exchange_order_id,
                Position.close_exchange_order_id,
            )
            .where(
                Position.model_name.in_(EXECUTION_LEDGER_MODEL_NAMES),
                Position.execution_mode == selected_mode,
                Position.is_open.is_(False),
                Position.settlement_status.in_(final_settlement_status_values()),
                Position.closed_at.is_not(None),
                Position.closed_at >= since,
            )
            .order_by(Position.closed_at.desc())
            .limit(max_rows)
        )
        positions = [SimpleNamespace(**dict(row._mapping)) for row in position_result.all()]
        if not positions:
            return {
                "status": "ready",
                "mode": selected_mode,
                "days": selected_days,
                "total_positions": 0,
                "lineage": {
                    "total_closed_positions": 0,
                    "filled_order_count": 0,
                    "orders_with_decision_id": 0,
                    "orders_with_loaded_decision": 0,
                    "matched_position_count": 0,
                    "unmatched_position_count": 0,
                    "match_rate": 0.0,
                    "reason": "no_closed_positions",
                    "ready_for_profit_learning": False,
                },
                "stats": list(stats.values()),
                "summary": "暂无已平仓样本，等新交易完成后会自动统计。",
            }

        entry_order_ids = {
            exchange_order_id
            for position in positions
            for exchange_order_id in split_exchange_order_ids(
                getattr(position, "entry_exchange_order_id", None)
            )
        }
        orders = []
        if entry_order_ids:
            order_result = await session.execute(
                select(
                    Order.id,
                    Order.model_name,
                    Order.execution_mode,
                    Order.symbol,
                    Order.side,
                    Order.status,
                    Order.decision_id,
                    Order.exchange_order_id,
                    Order.filled_at,
                    Order.created_at,
                )
                .where(
                    Order.model_name.in_(EXECUTION_LEDGER_MODEL_NAMES),
                    Order.execution_mode == selected_mode,
                    Order.status == "filled",
                    Order.exchange_order_id.in_(entry_order_ids),
                )
                .order_by(Order.filled_at.desc(), Order.created_at.desc())
                .limit(min(max_rows * 2, _DASHBOARD_MODEL_CONTRIBUTION_MAX_ORDER_ROWS))
            )
            orders = [SimpleNamespace(**dict(row._mapping)) for row in order_result.all()]
        decision_ids = list({int(o.decision_id) for o in orders if o.decision_id})
        decisions: dict[int, Any] = {}
        if decision_ids:
            decision_result = await session.execute(
                select(
                    AIDecision.id,
                    AIDecision.action,
                    AIDecision.raw_llm_response,
                ).where(AIDecision.id.in_(decision_ids))
            )
            decisions = {
                int(row.id): SimpleNamespace(
                    id=int(row.id),
                    action=row.action,
                    raw_llm_response=row.raw_llm_response,
                )
                for row in decision_result.all()
            }

    contribution_service = ModelContributionPerformanceService()
    lineage = contribution_service.build_lineage_diagnostics(positions, orders, decisions)

    def aware(value):
        if value and value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value

    # Index candidate decisions once by normalized symbol and side. The old
    # implementation scanned every loaded order for every position, which made
    # a diagnostic page grow roughly with positions x orders.
    order_index: dict[tuple[str, str], dict[str, Any]] = {}
    for order in orders:
        if order.decision_id not in decisions:
            continue
        decision = decisions[order.decision_id]
        key = (
            _normalize_dashboard_symbol(order.symbol),
            _side_from_action(decision.action),
        )
        bucket = order_index.setdefault(
            key,
            {"ordered": [], "timed": [], "timestamps": []},
        )
        order_time = aware(order.filled_at or order.created_at)
        bucket["ordered"].append((order_time, decision))
        if order_time is not None:
            bucket["timed"].append((order_time, decision))
    for bucket in order_index.values():
        bucket["timed"].sort(key=lambda item: item[0])
        bucket["timestamps"] = [item[0].timestamp() for item in bucket["timed"]]

    from bisect import bisect_left

    for pos in positions:
        pos_created = aware(pos.created_at)
        pos_symbol = _normalize_dashboard_symbol(pos.symbol)
        bucket = order_index.get((pos_symbol, str(pos.side or "").lower()))
        if not bucket:
            continue
        if pos_created is None:
            # Preserve the prior newest-first behavior when the position has no
            # creation timestamp to anchor a nearest-time match.
            decision = bucket["ordered"][0][1]
        else:
            timed = bucket["timed"]
            timestamps = bucket["timestamps"]
            pivot = bisect_left(timestamps, pos_created.timestamp())
            candidates = []
            for index in (pivot - 1, pivot):
                if 0 <= index < len(timed):
                    order_time, candidate = timed[index]
                    distance = abs((order_time - pos_created).total_seconds())
                    if distance <= 180:
                        candidates.append((distance, candidate))
            if not candidates:
                continue
            _, decision = min(candidates, key=lambda item: item[0])
        raw = _safe_dict(decision.raw_llm_response)
        side = _side_from_action(decision.action)
        pnl = float(pos.realized_pnl or 0.0)
        ml = _extract_primary_ml(raw)
        local = _extract_local_tools(raw)
        if ml.get("side") == side:
            add("local_ml_aligned", pnl)
        elif (
            side in {"long", "short"}
            and ml.get("side") in {"long", "short"}
            and ml.get("side") != side
        ):
            add("ai_only_ml_opposed", pnl)
        if _safe_dict(local.get("profit")).get("side") == side:
            add("server_profit_aligned", pnl)
        if _safe_dict(local.get("timeseries")).get("side") == side:
            add("timeseries_aligned", pnl)
        if _safe_dict(local.get("sentiment")).get("side") == side:
            add("sentiment_aligned", pnl)
        review = _safe_dict(raw.get("high_risk_review"))
        if review.get("triggered") and review.get("approved") is True:
            add("high_risk_review_approved", pnl)

    result = []
    for item in stats.values():
        count = max(int(item["count"]), 0)
        item["pnl"] = round(float(item["pnl"]), 6)
        item["profit"] = round(float(item["profit"]), 6)
        item["loss"] = round(float(item["loss"]), 6)
        item["avg_pnl"] = round(item["pnl"] / count, 6) if count else 0.0
        item["win_rate"] = round(item["wins"] / count, 4) if count else 0.0
        item["profit_factor"] = (
            round(item["profit"] / item["loss"], 4) if item["loss"] > 0 else None
        )
        result.append(item)

    return {
        "status": "ready",
        "mode": selected_mode,
        "days": selected_days,
        "total_positions": len(positions),
        "lineage": lineage,
        "stats": result,
        "summary": "按已平仓真实盈亏回看各模型同向信号贡献，用于后续自动降权/加权。",
    }


def _model_contribution_stats_cache_key(
    selected_mode: str,
    selected_days: int,
    max_rows: int,
) -> tuple[Any, ...]:
    return (
        "model-contribution-stats",
        selected_mode,
        selected_days,
        max_rows,
        settings.database_url,
    )


async def _refresh_model_contribution_stats_cache(
    cache_key: tuple[Any, ...],
    *,
    selected_mode: str,
    selected_days: int,
    max_rows: int,
) -> None:
    payload = await asyncio.wait_for(
        _build_model_contribution_stats_payload(
            mode=selected_mode,
            days=selected_days,
            limit=max_rows,
        ),
        timeout=_DASHBOARD_MODEL_CONTRIBUTION_STATS_TIMEOUT_SECONDS,
    )
    payload["cache"] = {
        "hit": False,
        "stale": False,
        "refresh_in_background": False,
    }
    _dashboard_heavy_cache_set(cache_key, payload)


def _start_model_contribution_stats_refresh(
    cache_key: tuple[Any, ...],
    *,
    selected_mode: str,
    selected_days: int,
    max_rows: int,
) -> asyncio.Task[Any]:
    task = _dashboard_model_contribution_stats_refresh_tasks.get(cache_key)
    if task is not None and not task.done():
        return task

    task = asyncio.create_task(
        _refresh_model_contribution_stats_cache(
            cache_key,
            selected_mode=selected_mode,
            selected_days=selected_days,
            max_rows=max_rows,
        )
    )
    _dashboard_model_contribution_stats_refresh_tasks[cache_key] = task

    def done(completed: asyncio.Task[Any]) -> None:
        if _dashboard_model_contribution_stats_refresh_tasks.get(cache_key) is completed:
            _dashboard_model_contribution_stats_refresh_tasks.pop(cache_key, None)
        if completed.cancelled():
            return
        try:
            completed.result()
        except Exception as exc:
            _log_dashboard_fallback(
                "model contribution stats background refresh failed",
                exc,
                mode=selected_mode,
                days=selected_days,
            )

    task.add_done_callback(done)
    return task


def _warming_model_contribution_stats_payload(
    *,
    selected_mode: str,
    selected_days: int,
) -> dict[str, Any]:
    return {
        "status": "warming",
        "mode": selected_mode,
        "days": selected_days,
        "total_positions": 0,
        "lineage": {
            "total_closed_positions": 0,
            "filled_order_count": 0,
            "orders_with_decision_id": 0,
            "orders_with_loaded_decision": 0,
            "matched_position_count": 0,
            "unmatched_position_count": 0,
            "match_rate": 0.0,
            "reason": "refresh_in_progress",
            "ready_for_profit_learning": False,
        },
        "stats": [],
        "summary": "模型贡献统计正在后台生成，页面其它数据不受影响。",
        "cache": {
            "hit": False,
            "stale": False,
            "refresh_in_background": True,
            "reason": "initial_refresh_in_progress",
        },
    }


@router.get("/model-contribution/stats")
async def get_model_contribution_stats(
    mode: str | None = None,
    days: int = 7,
    limit: int = 2000,
    request: Request = None,
):
    """Serve cached contribution stats while the expensive refresh runs separately."""

    selected_mode = "live" if str(mode or "").lower() == "live" else "paper"
    selected_days = max(1, min(int(days or 7), 90))
    max_rows = max(50, min(int(limit or 2000), 10000))
    cache_key = _model_contribution_stats_cache_key(
        selected_mode,
        selected_days,
        max_rows,
    )

    # Direct Python callers use this function as the computation contract in
    # focused tests and maintenance commands. HTTP callers never wait on it.
    if request is None:
        return sanitize_payload(
            await _build_model_contribution_stats_payload(
                mode=selected_mode,
                days=selected_days,
                limit=max_rows,
            )
        )

    cached = _dashboard_heavy_cache_peek(
        cache_key,
        max_age_seconds=_DASHBOARD_MODEL_CONTRIBUTION_CACHE_TTL_SECONDS,
    )
    if cached is not None:
        cached["cache"] = {
            "hit": True,
            "stale": False,
            "refresh_in_background": False,
        }
        return sanitize_payload(cached)

    _start_model_contribution_stats_refresh(
        cache_key,
        selected_mode=selected_mode,
        selected_days=selected_days,
        max_rows=max_rows,
    )
    # Let the single-flight worker reach its first await before returning the
    # warming payload. This keeps the background refresh observable to direct
    # callers without making HTTP requests wait for the expensive computation.
    await asyncio.sleep(0)
    stale = _dashboard_heavy_cache_peek(
        cache_key,
        max_age_seconds=_DASHBOARD_MODEL_CONTRIBUTION_STALE_TTL_SECONDS,
    )
    if stale is not None:
        cached_at, _payload = _dashboard_heavy_cache[cache_key]
        stale["cache"] = {
            "hit": True,
            "stale": True,
            "refresh_in_background": True,
            "age_seconds": round(
                max((datetime.now(UTC) - cached_at).total_seconds(), 0.0),
                3,
            ),
        }
        return sanitize_payload(stale)
    return sanitize_payload(
        _warming_model_contribution_stats_payload(
            selected_mode=selected_mode,
            selected_days=selected_days,
        )
    )


def _trade_reflection_authority_status(
    *,
    position: Any | None,
    reflection_source: str,
    authoritative_outcome: dict[str, Any] | None,
) -> dict[str, Any]:
    if authoritative_outcome:
        return {
            "code": "authoritative_trade_outcome",
            "label": "权威结果已关联",
            "reason": "已关联 OKX 完整仓位生命周期结果。",
            "production_evidence_eligible": authoritative_outcome.get("outcome_complete") is True,
        }
    source = str(reflection_source or "").strip()
    if source in {"okx_orphan_position_quarantine", "okx_orphan_quarantine"}:
        return {
            "code": "non_authoritative_local_position_quarantined",
            "label": "本地孤立仓位已隔离",
            "reason": "OKX 当前仓位和成交事实均未确认该本地仓位，不能生成权威成交结果。",
            "production_evidence_eligible": False,
        }
    if position is None:
        return {
            "code": "reflection_position_missing",
            "label": "本地仓位记录缺失",
            "reason": "复盘记录无法定位对应本地仓位，权威结果关联不可用。",
            "production_evidence_eligible": False,
        }
    settlement_status = str(getattr(position, "settlement_status", "") or "").strip()
    settlement_source = str(getattr(position, "settlement_source", "") or "").strip()
    from services.position_settlement import settlement_display_state

    settlement_display = settlement_display_state(
        settlement_status,
        settlement_source,
        getattr(position, "settlement_raw", None),
    )
    closed_at = _as_utc_datetime(getattr(position, "closed_at", None))
    settlement_wait_minutes = (
        max((datetime.now(UTC) - closed_at).total_seconds() / 60.0, 0.0)
        if closed_at is not None
        else None
    )
    if settlement_display["code"] == "identity_unresolved":
        return {
            "code": "authoritative_settlement_quarantined",
            "label": "权威结算身份未确认",
            "reason": "OKX 历史生命周期暂时无法与本地仓位唯一匹配，当前记录已隔离。",
            "production_evidence_eligible": False,
            "settlement_status": settlement_status,
            "settlement_source": settlement_source,
            "settlement_display_state": settlement_display["code"],
            "retryable": settlement_display["retryable"],
            "settlement_wait_minutes": settlement_wait_minutes,
        }
    if settlement_status in {"reconciled", "settled", "okx_position_history"}:
        return {
            "code": "authoritative_outcome_linkage_missing",
            "label": "权威结果关联异常",
            "reason": "仓位已标记权威结算，但对应 OKX 生命周期尚未关联到结果合同。",
            "production_evidence_eligible": False,
            "settlement_status": settlement_status,
            "settlement_source": settlement_source,
            "settlement_display_state": settlement_display["code"],
            "retryable": False,
            "settlement_wait_minutes": settlement_wait_minutes,
        }
    if settlement_display["code"] == "stopped_waiting":
        return {
            "code": "authoritative_settlement_stopped",
            "label": settlement_display["label"],
            "reason": settlement_display["explanation"],
            "production_evidence_eligible": False,
            "settlement_status": settlement_status,
            "settlement_source": settlement_source,
            "settlement_display_state": settlement_display["code"],
            "retryable": False,
            "settlement_wait_minutes": settlement_wait_minutes,
        }
    if settlement_display["code"] == "lifecycle_open":
        return {
            "code": "authoritative_lifecycle_still_open",
            "label": settlement_display["label"],
            "reason": settlement_display["explanation"],
            "production_evidence_eligible": False,
            "settlement_status": settlement_status,
            "settlement_source": settlement_source,
            "settlement_display_state": settlement_display["code"],
            "retryable": True,
            "settlement_wait_minutes": settlement_wait_minutes,
        }
    if settlement_display["code"] == "evidence_unresolved":
        return {
            "code": "authoritative_settlement_evidence_unresolved",
            "label": settlement_display["label"],
            "reason": settlement_display["explanation"],
            "production_evidence_eligible": False,
            "settlement_status": settlement_status,
            "settlement_source": settlement_source,
            "settlement_display_state": settlement_display["code"],
            "retryable": True,
            "settlement_wait_minutes": settlement_wait_minutes,
        }
    return {
        "code": "authoritative_settlement_pending",
        "label": "等待权威结算",
        "reason": "OKX 净仓位生命周期尚未完整结束或结算同步仍在重试，暂不生成权威结果。",
        "production_evidence_eligible": False,
        "settlement_status": settlement_status or "pending",
        "settlement_source": settlement_source,
        "settlement_display_state": settlement_display["code"],
        "retryable": settlement_display["retryable"],
        "settlement_wait_minutes": settlement_wait_minutes,
    }


@router.get("/training-effectiveness/report")
async def get_training_effectiveness_report(
    mode: str = "all",
    side: str = "all",
    symbol: str | None = None,
    market_state: str | None = None,
    report_id: str | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    """Read the cached report and optionally start one bounded background refresh."""

    selected_mode = mode if mode in {"paper", "live"} else "all"
    cache_id = report_id or (None if selected_mode == "all" else f"latest-{selected_mode}")
    report = load_cached_training_effectiveness_report(report_id=cache_id)
    if report_id is None:
        failure = load_generation_failure_report(data_dir=settings.data_dir, mode=selected_mode)
        if failure is not None:
            report = dict(report)
            report["generation_failure"] = {
                "status": failure.get("status"),
                "error_code": failure.get("sample_quality", {}).get("load_error_code"),
                "generated_at": failure.get("generated_at"),
                "report_id": failure.get("report_id"),
            }
            if report.get("status") in {"missing", "invalid"}:
                report = failure
    refresh_state = "idle"
    if (
        refresh
        and report_id is None
        and (
            report.get("status") in {"missing", "partial", "invalid", "generation_failed"}
            or report.get("freshness", {}).get("is_stale") is True
        )
    ):
        global _training_effectiveness_generation_tasks
        task = _training_effectiveness_generation_tasks.get(selected_mode)
        now = asyncio.get_running_loop().time()
        started_at = _training_effectiveness_generation_started_at.get(selected_mode, 0.0)
        if task is None or task.done():
            if now - started_at >= _TRAINING_EFFECTIVENESS_REFRESH_COOLDOWN_SECONDS:
                _training_effectiveness_generation_started_at[selected_mode] = now
                task = asyncio.create_task(
                    _generate_training_effectiveness_report(mode=selected_mode)
                )
                _training_effectiveness_generation_tasks[selected_mode] = task
        if task is not None and not task.done():
            refresh_state = "running"
    elif any(not task.done() for task in _training_effectiveness_generation_tasks.values()):
        refresh_state = "running"
    filtered = apply_report_filters(
        report,
        mode=mode,
        side=side,
        symbol=symbol or "all",
        market_state=market_state or "all",
    )
    filtered["refresh_state"] = refresh_state
    return sanitize_payload(filtered)


async def _generate_training_effectiveness_report(*, mode: str) -> None:
    """Build and atomically publish a report without blocking API requests."""

    selected_mode = mode if mode in {"paper", "live"} else "all"
    filters = {"mode": selected_mode, "from": None, "to": None}
    try:
        report = await asyncio.wait_for(
            TrainingEffectivenessReportService().build(
                filters=filters,
            ),
            timeout=60.0,
        )
        root = report_directory(settings.data_dir)
        root.mkdir(parents=True, exist_ok=True)
        report_path = root / f"{report['report_id']}.json"
        latest_path = (
            root / "latest.json"
            if selected_mode == "all"
            else root / f"latest-{selected_mode}.json"
        )
        cached = load_cached_training_effectiveness_report(
            report_id=None if selected_mode == "all" else f"latest-{selected_mode}",
            data_dir=settings.data_dir,
        )
        if should_preserve_cached_report(report, cached):
            preserved = build_generation_failed_report(
                filters=filters,
                input_fingerprint=report.get("input_fingerprint"),
                error_code="empty_authoritative_snapshot",
                stage="dashboard",
            )
            preserved["latest_preserved"] = True
            preserved["latest_preserved_reason"] = "candidate_report_has_no_authoritative_samples"
            preserved["candidate_report_id"] = report.get("report_id")
            failure_path = generation_failure_report_path(
                data_dir=settings.data_dir, mode=selected_mode
            )
            with NamedTemporaryFile("w", encoding="utf-8", dir=root, delete=False) as handle:
                json.dump(preserved, handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
                temporary = Path(handle.name)
            await asyncio.to_thread(temporary.replace, failure_path)
            await asyncio.to_thread(
                lambda: report_path.write_text(
                    json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            )
            return
        for path in (report_path, latest_path):
            with NamedTemporaryFile("w", encoding="utf-8", dir=root, delete=False) as handle:
                json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
                temporary = Path(handle.name)
            await asyncio.to_thread(temporary.replace, path)
        failure_path = generation_failure_report_path(
            data_dir=settings.data_dir,
            mode=selected_mode,
        )
        await asyncio.to_thread(lambda: failure_path.unlink(missing_ok=True))
    except TimeoutError:
        report = build_generation_failed_report(
            filters=filters,
            error_code="generation_timeout",
            stage="dashboard",
        )
        failure_path = generation_failure_report_path(
            data_dir=settings.data_dir, mode=selected_mode
        )
        root = report_directory(settings.data_dir)
        root.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", encoding="utf-8", dir=root, delete=False) as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            temporary = Path(handle.name)
        await asyncio.to_thread(temporary.replace, failure_path)
    except Exception as exc:
        report = build_generation_failed_report(
            filters=filters,
            error_code="generation_failed",
            stage="dashboard",
        )
        failure_path = generation_failure_report_path(
            data_dir=settings.data_dir, mode=selected_mode
        )
        root = report_directory(settings.data_dir)
        root.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", encoding="utf-8", dir=root, delete=False) as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            temporary = Path(handle.name)
        await asyncio.to_thread(temporary.replace, failure_path)
        logger.warning(
            "training effectiveness report generation failed", error=safe_error_text(exc)
        )


async def _get_expert_memories_uncached(
    limit: int = 10,
    page_size: int = 10,
    memory_page: int = 1,
    reflection_page: int = 1,
    expert_name: str | None = None,
    symbol: str | None = None,
    mode: str | None = None,
):
    """Return long-term expert memories and recent trade reflections."""
    from sqlalchemy import select

    from db.repositories.memory_repo import MemoryRepository
    from db.session import get_session_ctx
    from models.trade import Position
    from services.authoritative_trade_outcome import (
        AUTHORITATIVE_TRADE_OUTCOME_VERSION,
        load_authoritative_trade_outcomes,
    )
    from services.profit_training_contract import PROFIT_TRAINING_TARGET

    size = max(min(int(page_size or limit or 10), 100), 1)
    memory_page = max(int(memory_page or 1), 1)
    reflection_page = max(int(reflection_page or 1), 1)
    memory_offset = (memory_page - 1) * size
    reflection_offset = (reflection_page - 1) * size

    async with get_session_ctx() as session:
        repo = MemoryRepository(session)
        memory_total = await repo.count_memories(
            expert_name=expert_name,
            symbol=symbol,
        )
        reflection_total = await repo.count_reflections(symbol=symbol)
        memories = await repo.list_memories(
            expert_name=expert_name,
            symbol=symbol,
            limit=size,
            offset=memory_offset,
        )
        reflections = await repo.list_reflections(
            symbol=symbol,
            limit=size,
            offset=reflection_offset,
        )
        reflection_position_ids = {
            int(row.position_id) for row in reflections if int(row.position_id or 0) > 0
        }
        positions = (
            list(
                (
                    await session.execute(
                        select(Position).where(Position.id.in_(reflection_position_ids))
                    )
                )
                .scalars()
                .all()
            )
            if reflection_position_ids
            else []
        )

    selected_mode = str(mode or "").lower()
    # This table only consumes the compact authoritative contract. Avoid
    # rebuilding the full decision-evidence payload on every tab refresh.
    outcomes = await load_authoritative_trade_outcomes(
        mode=selected_mode if selected_mode in {"paper", "live"} else None,
        compact=True,
        include_decision_evidence=False,
    )
    outcome_by_position_id = {
        int(position_id): outcome
        for outcome in outcomes
        for position_id in (outcome.get("position_ids") or [outcome.get("position_id")])
        if str(position_id or "").isdigit() and int(position_id) > 0
    }
    position_by_id = {int(row.id): row for row in positions}

    memory_rows = [
        {
            "id": m.id,
            "expert_name": m.expert_name,
            "expert_label": m.expert_label,
            "symbol": m.symbol,
            "side": m.side,
            "memory_type": m.memory_type,
            "market_pattern": sanitize_text(m.market_pattern),
            "lesson": sanitize_text(m.lesson),
            "recommended_action": m.recommended_action,
            "evidence_count": m.evidence_count,
            "hit_count": m.hit_count,
            "success_count": m.success_count,
            "failure_count": m.failure_count,
            "confidence_score": m.confidence_score,
            "last_used_at": m.last_used_at.isoformat() if m.last_used_at else None,
            "created_at": m.created_at.isoformat() if m.created_at else None,
            "updated_at": m.updated_at.isoformat() if m.updated_at else None,
            "authority_level": _safe_dict(m.extra).get("authority_level"),
            "memory_source": _safe_dict(m.extra).get("source"),
            "source_position_id": m.source_position_id,
            "outcome_id": _safe_dict(m.extra).get("outcome_id"),
            "outcome_version": _safe_dict(m.extra).get("outcome_version"),
            "outcome_distribution": _safe_dict(m.extra).get("outcome_aggregation"),
            "realized_net_pnl_usdt": _safe_dict(m.extra).get("realized_pnl"),
            "net_return_after_all_cost_pct": _safe_dict(m.extra).get(
                "net_return_after_all_cost_pct"
            ),
            "production_evidence_eligible": _safe_dict(m.extra).get("production_evidence_eligible"),
            "hold_minutes": _safe_dict(m.extra).get("hold_minutes"),
        }
        for m in memories
    ]
    reflection_rows = []
    for r in reflections:
        authoritative_outcome = outcome_by_position_id.get(int(r.position_id or 0))
        authority_status = _trade_reflection_authority_status(
            position=position_by_id.get(int(r.position_id or 0)),
            reflection_source=str(r.source or ""),
            authoritative_outcome=authoritative_outcome,
        )
        reflection_rows.append(
            {
                "id": r.id,
                "position_id": r.position_id,
                "symbol": r.symbol,
                "side": r.side,
                "entry_price": r.entry_price,
                "exit_price": r.exit_price,
                "quantity": r.quantity,
                "realized_pnl": r.realized_pnl,
                "fee_estimate": r.fee_estimate,
                "hold_minutes": r.hold_minutes,
                "closed_at": r.closed_at.isoformat() if r.closed_at else None,
                "outcome": r.outcome,
                "mistake_summary": sanitize_text(r.mistake_summary),
                "improvement_summary": sanitize_text(r.improvement_summary),
                "source": r.source,
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "evidence_precedence": authority_status["code"],
                "authority_status": authority_status,
                "authoritative_outcome": (
                    {
                        "event_type": authoritative_outcome.get("event_type"),
                        "outcome_id": authoritative_outcome.get("outcome_id"),
                        "outcome_version": authoritative_outcome.get("outcome_version"),
                        "outcome_fingerprint": authoritative_outcome.get("outcome_fingerprint"),
                        "authority_level": authoritative_outcome.get("authority_level"),
                        "complete": authoritative_outcome.get("outcome_complete"),
                        "evidence_gaps": authoritative_outcome.get("outcome_evidence_gaps"),
                        "decision_id": authoritative_outcome.get("decision_id"),
                        "entry_order_ids": authoritative_outcome.get("entry_order_ids"),
                        "close_order_ids": authoritative_outcome.get("close_order_ids"),
                        "realized_pnl": authoritative_outcome.get("realized_pnl"),
                        PROFIT_TRAINING_TARGET: authoritative_outcome.get(PROFIT_TRAINING_TARGET),
                        "attribution": authoritative_outcome.get("attribution"),
                        "counterfactual_evidence": authoritative_outcome.get(
                            "counterfactual_evidence"
                        ),
                        "counterfactual_production_weight": authoritative_outcome.get(
                            "counterfactual_production_weight"
                        ),
                        "learning_summary": authoritative_outcome.get("learning_summary"),
                    }
                    if authoritative_outcome
                    else None
                ),
            }
        )
    complete_outcome_count = sum(
        item.get("outcome_complete") is True and item.get("trade_fact_trusted") is True
        for item in outcomes
    )
    shadow_sample_count = sum(len(item.get("counterfactual_evidence") or []) for item in outcomes)
    production_evidence_eligible_count = complete_outcome_count
    orphan_reflection_count = sum(
        int(row.position_id or 0) > 0 and int(row.position_id or 0) not in outcome_by_position_id
        for row in reflections
    )
    return {
        "memories": memory_rows,
        "reflections": reflection_rows,
        "count": memory_total,
        "reflection_count": reflection_total,
        "authoritative_outcome_contract": {
            "version": AUTHORITATIVE_TRADE_OUTCOME_VERSION,
            "loaded_count": len(outcomes),
            "complete_count": complete_outcome_count,
            "pending_settlement_count": len(outcomes) - complete_outcome_count,
            "settlement_count_scope": "loaded_authoritative_outcomes",
            "orphan_reflection_count": orphan_reflection_count,
            "shadow_sample_count": shadow_sample_count,
            "production_evidence_eligible_count": production_evidence_eligible_count,
            "actual_outcome_overrides_shadow": True,
            "shadow_production_weight": 0.0,
        },
        "pagination": {
            "page_size": size,
            "memory_page": memory_page,
            "memory_total": memory_total,
            "memory_total_pages": max((memory_total + size - 1) // size, 1),
            "reflection_page": reflection_page,
            "reflection_total": reflection_total,
            "reflection_total_pages": max((reflection_total + size - 1) // size, 1),
        },
        "daily_target": _daily_target_payload(),
    }


@router.get("/expert-memories")
async def get_expert_memories(
    limit: int = 10,
    page_size: int = 10,
    memory_page: int = 1,
    reflection_page: int = 1,
    expert_name: str | None = None,
    symbol: str | None = None,
    mode: str | None = None,
):
    """Return the memory projection without letting evidence rebuilds blank the UI.

    The authoritative outcome projection is intentionally evidence-complete, so
    a cold rebuild can be slower than a normal dashboard poll. Keep one bounded
    read model per page/mode and serve the last verified projection while a
    refresh is in progress or a single rebuild times out.
    """

    selected_mode = str(mode or "").lower()
    selected_mode = selected_mode if selected_mode in {"paper", "live"} else ""
    size = max(min(int(page_size or limit or 10), 100), 1)
    memory_page = max(int(memory_page or 1), 1)
    reflection_page = max(int(reflection_page or 1), 1)
    cache_key = (
        "expert-memories",
        selected_mode,
        size,
        memory_page,
        reflection_page,
        str(expert_name or ""),
        str(symbol or ""),
    )
    stale = _dashboard_heavy_cache_peek(
        cache_key,
        max_age_seconds=_DASHBOARD_EXPERT_MEMORY_STALE_TTL_SECONDS,
    )
    cached = _dashboard_heavy_cache_get(
        cache_key,
        ttl_seconds=_DASHBOARD_EXPERT_MEMORY_CACHE_TTL_SECONDS,
    )
    if isinstance(cached, dict):
        cached["cache"] = {"hit": True, "stale": False}
        return sanitize_payload(cached)

    async def build() -> dict[str, Any]:
        return await _get_expert_memories_uncached(
            limit=limit,
            page_size=size,
            memory_page=memory_page,
            reflection_page=reflection_page,
            expert_name=expert_name,
            symbol=symbol,
            mode=selected_mode or None,
        )

    async def refresh() -> dict[str, Any]:
        try:
            value = await build()
            if not isinstance(value, dict):
                return {
                    "status": "error",
                    "degraded_reason": "expert_memories_invalid_payload",
                }
            _dashboard_heavy_cache_set(cache_key, value)
            return value
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            _log_dashboard_fallback("dashboard expert memories background refresh", exc)
            return {
                "status": "error",
                "degraded_reason": "expert_memories_refresh_error",
                "error": safe_error_text(exc, limit=180),
            }
        finally:
            task = _dashboard_expert_memory_refresh_tasks.get(cache_key)
            if task is asyncio.current_task():
                _dashboard_expert_memory_refresh_tasks.pop(cache_key, None)

    def ensure_refresh_task() -> asyncio.Task[Any]:
        existing = _dashboard_expert_memory_refresh_tasks.get(cache_key)
        if existing is not None and not existing.done():
            return existing
        task = asyncio.create_task(refresh())
        _dashboard_expert_memory_refresh_tasks[cache_key] = task
        return task

    try:
        task = ensure_refresh_task()
        payload = await asyncio.wait_for(asyncio.shield(task), timeout=18.0)
    except TimeoutError:
        payload = None
        if isinstance(stale, dict):
            stale["status"] = "stale"
            stale["stale"] = True
            stale["stale_reason"] = "expert_memories_refresh_timeout"
            stale["degraded_reason"] = "expert_memories_refresh_timeout"
            stale["refresh_in_background"] = True
            stale["cache"] = {"hit": True, "stale": True}
            return sanitize_payload(stale)
        return {
            "memories": [],
            "reflections": [],
            "count": 0,
            "reflection_count": 0,
            "status": "timeout",
            "stale": False,
            "degraded_reason": "expert_memories_refresh_timeout",
            "message": "专家记忆正在刷新，暂时没有可用的新投影。",
        }
    except Exception as exc:
        _log_dashboard_fallback("dashboard expert memories fallback", exc)
        if isinstance(stale, dict):
            stale["status"] = "stale"
            stale["stale"] = True
            stale["stale_reason"] = "expert_memories_refresh_error"
            stale["degraded_reason"] = "expert_memories_refresh_error"
            stale["refresh_in_background"] = True
            stale["cache"] = {"hit": True, "stale": True}
            return sanitize_payload(stale)
        return {
            "memories": [],
            "reflections": [],
            "count": 0,
            "reflection_count": 0,
            "status": "error",
            "stale": False,
            "degraded_reason": "expert_memories_refresh_error",
            "error": safe_error_text(exc, limit=180),
        }

    if not isinstance(payload, dict):
        return {
            "memories": [],
            "reflections": [],
            "count": 0,
            "reflection_count": 0,
            "status": "error",
            "degraded_reason": "expert_memories_invalid_payload",
        }
    payload = dict(payload)
    payload["cache"] = {"hit": False, "stale": False}
    _dashboard_heavy_cache_set(cache_key, payload)
    return sanitize_payload(payload)


@router.get("/shadow-backtests")
async def get_shadow_backtests(
    limit: int = 10,
    page_size: int = 10,
    page: int = 1,
    status: str | None = None,
    symbol: str | None = None,
):
    """Return shadow backtest records shown in the dashboard."""
    from db.repositories.memory_repo import MemoryRepository
    from db.session import get_session_ctx

    size = max(min(int(page_size or limit or 10), 100), 1)
    page = max(int(page or 1), 1)
    offset = (page - 1) * size
    status_filter: str | None = str(status or "").strip().lower()
    if status_filter not in {"pending", "completed"}:
        status_filter = None
    cache_key = ("shadow-backtests", size, page, status_filter or "", symbol or "")
    cached = _dashboard_heavy_cache_get(cache_key)
    if cached is not None:
        return sanitize_payload(cached)

    async with get_session_ctx() as session:
        repo = MemoryRepository(session)
        total = await repo.count_shadow_backtests(status=status_filter, symbol=symbol)
        pending_total = await repo.count_shadow_backtests(status="pending", symbol=symbol)
        completed_total = await repo.count_shadow_backtests(status="completed", symbol=symbol)
        rows = await repo.list_shadow_backtests(
            status=status_filter,
            symbol=symbol,
            limit=size,
            offset=offset,
        )

    records: list[dict[str, Any]] = []
    for row in rows:
        long_return = _safe_float(row.long_return_pct, None)
        short_return = _safe_float(row.short_return_pct, None)
        best_action = row.best_action or None
        raw = _safe_dict(row.raw_llm_response)
        decision_maker = _safe_dict(raw.get("decision_maker"))
        decision_note = ""
        if str(row.decision_action or "").lower() == "hold":
            decision_note = str(decision_maker.get("reason") or "").strip()
            if not decision_note:
                weighted_score = _safe_float(raw.get("weighted_score"), 0.0) or 0.0
                if abs(weighted_score) < 1e-9 and _safe_float(row.decision_confidence, 0.0) <= 0:
                    decision_note = "当时没有形成可执行开仓信号，系统记录为观望样本。"
                else:
                    decision_note = "当时最终裁决为观望，用于复盘是否错过机会。"
        records.append(
            {
                "id": row.id,
                "decision_id": row.decision_id,
                "model_name": row.model_name,
                "execution_mode": row.execution_mode,
                "symbol": row.symbol,
                "analysis_type": row.analysis_type,
                "decision_action": row.decision_action,
                "decision_action_label": _action_label_text(row.decision_action),
                "decision_confidence": row.decision_confidence,
                "decision_note": decision_note,
                "decision_maker_status": decision_maker.get("status") or "",
                "entry_price": row.entry_price,
                "status": row.status,
                "status_label": "已完成" if row.status == "completed" else "等待复盘",
                "due_at": row.due_at.isoformat() if row.due_at else None,
                "horizon_minutes": row.horizon_minutes,
                "actual_price": row.actual_price,
                "long_return_pct": long_return,
                "short_return_pct": short_return,
                "best_action": best_action,
                "best_action_label": _action_label_text(best_action),
                "missed_opportunity": bool(row.missed_opportunity),
                "conclusion": _shadow_backtest_conclusion(
                    row.decision_action,
                    best_action,
                    bool(row.missed_opportunity),
                    long_return,
                    short_return,
                ),
                "note": row.note,
                "created_at": row.created_at.isoformat() if row.created_at else None,
                "updated_at": row.updated_at.isoformat() if row.updated_at else None,
            }
        )

    payload = {
        "records": records,
        "count": total,
        "pending_count": pending_total,
        "completed_count": completed_total,
        "pagination": {
            "page": page,
            "page_size": size,
            "total": total,
            "total_pages": max((total + size - 1) // size, 1),
        },
    }
    return sanitize_payload(_dashboard_heavy_cache_set(cache_key, payload))


def _action_label_text(action: str | None) -> str:
    return {
        "long": "做多",
        "short": "做空",
        "close_long": "平多",
        "close_short": "平空",
        "hold": "观望",
        None: "-",
        "": "-",
    }.get(action, str(action or "-"))


def _shadow_backtest_conclusion(
    decision_action: str | None,
    best_action: str | None,
    missed_opportunity: bool,
    long_return_pct: float | None,
    short_return_pct: float | None,
) -> str:
    if missed_opportunity and best_action in {"long", "short"}:
        return f"观望错过{_action_label_text(best_action)}机会"
    if not best_action:
        return "等待结果"
    if best_action == "hold":
        return "观望较合理"
    if decision_action == best_action:
        return "方向有效"
    if decision_action in {"long", "short"} and best_action in {"long", "short"}:
        return f"方向偏差，实际更适合{_action_label_text(best_action)}"
    best_return = max(long_return_pct or 0.0, short_return_pct or 0.0)
    if best_return > 0:
        return f"实际更适合{_action_label_text(best_action)}"
    return "结果中性"


def _daily_target_payload() -> dict:
    cny_per_usdt = max(float(settings.cny_per_usdt_assumption or 7.2), 0.0001)
    return {
        "enabled": False,
        "target_currency": "USDT",
        "target_usdt": 0.0,
        "target_cny": 0.0,
        "cny_per_usdt_assumption": cny_per_usdt,
        "note": "每日目标已禁用，不参与交易判断。",
    }


@router.delete(
    "/decisions",
    dependencies=[Depends(require_destructive_dashboard_confirmation)],
)
async def clear_decisions():
    """Delete all AI decision records."""
    from db.repositories.decision_repo import DecisionRepository
    from db.session import get_session_ctx

    async with get_session_ctx() as session:
        repo = DecisionRepository(session)
        count = await repo.delete_all()
        await session.commit()

    _reset_trading_decision_runtime_state()

    return {"status": "ok", "message": f"Deleted {count} decision records", "deleted": count}


@router.get("/dashboard/account")
async def get_account_balance():
    """Account balances backed by OKX snapshots only.

    This legacy endpoint keeps the old response shape for clients, but Phase 3
    paper/live account truth must not come from virtual-account balances.
    """
    selected_mode = mode_manager.mode.value
    okx_account = await _get_dashboard_okx_account_snapshot(selected_mode)
    okx_error = str(okx_account.get("error")) if okx_account and okx_account.get("error") else None
    okx_equity = (
        None
        if okx_error
        else _safe_float(
            (okx_account or {}).get("equity") or (okx_account or {}).get("total"), None
        )
    )
    okx_available = None if okx_error else _safe_float((okx_account or {}).get("free"), None)

    return {
        "mode": selected_mode,
        "virtual_accounts": [],
        "live_balance": okx_equity if selected_mode == "live" else None,
        "okx_account": okx_account,
        "account_equity": okx_equity,
        "available_balance": okx_available,
        "balance_source": (
            "okx_authoritative" if okx_account and not okx_error else "okx_unavailable"
        ),
        "balance_error": okx_error,
    }


@router.get("/dashboard/pnl-history")
async def get_pnl_history(mode: str | None = None):
    """Return authoritative OKX equity history or a retryable database error."""
    selected_mode = (
        "live" if mode == "live" else "paper" if mode == "paper" else mode_manager.mode.value
    )
    try:
        okx_history = await _build_okx_equity_pnl_history(selected_mode)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        _log_dashboard_fallback(
            "OKX equity history database read failed",
            exc,
            mode=selected_mode,
        )
        raise HTTPException(
            status_code=503,
            detail="权益曲线暂时无法读取，系统会自动重试。",
            headers={"Retry-After": "5"},
        ) from exc
    return {"history": _format_okx_equity_pnl_history(okx_history)}


@router.get("/dashboard/daily-pnl")
async def get_daily_pnl_records(mode: str | None = None, days: int = 30):
    """Return a short-lived cached daily PnL snapshot for PostgreSQL deployments."""
    selected_mode = "live" if mode == "live" else "paper"
    capped_days = min(max(int(days or 30), 1), 180)
    # SQLite-backed tests and local one-shot callers should keep the historical
    # uncached behavior; production PostgreSQL reads are protected from refresh
    # storms by the dashboard heavy-cache single-flight lock.
    if not str(settings.database_url or "").startswith("postgresql"):
        return await _build_daily_pnl_records(mode=selected_mode, days=capped_days)
    cache_key = ("daily-pnl", selected_mode, capped_days)
    cached = _dashboard_heavy_cache.get(cache_key)
    persisted = _load_dashboard_daily_pnl_snapshot(mode=selected_mode, days=capped_days)
    if persisted is not None and (cached is None or persisted[0] > cached[0]):
        cached = persisted
        _dashboard_heavy_cache[cache_key] = persisted

    if cached is not None:
        saved_at, payload = cached
        age_seconds = max((datetime.now(UTC) - saved_at).total_seconds(), 0.0)
        if age_seconds <= _DASHBOARD_DAILY_PNL_SNAPSHOT_MAX_AGE_SECONDS:
            obsolete = _dashboard_daily_pnl_snapshot_obsolete(
                saved_at,
                payload,
                mode=selected_mode,
            )
            is_stale = obsolete or age_seconds > 30.0
            if is_stale:
                _start_dashboard_daily_pnl_refresh(selected_mode, capped_days)
            result = copy.deepcopy(payload)
            result["status"] = "stale" if is_stale else result.get("status", "ok")
            result["freshness"] = {
                "state": "stale" if is_stale else "fresh",
                "is_stale": is_stale,
                "age_seconds": round(age_seconds, 3),
                "stale_after_seconds": 30.0,
                "reason": (
                    "beijing_day_changed"
                    if payload.get("end_date")
                    and payload["end_date"] != datetime.now(BEIJING_TZ).date().isoformat()
                    else "okx_history_watermark_advanced"
                    if obsolete
                    else "refresh_interval_elapsed"
                    if is_stale
                    else None
                ),
            }
            result["source"] = "dashboard.daily_pnl_read_model"
            result["snapshot_saved_at"] = saved_at.isoformat()
            return sanitize_payload(result)
        _dashboard_heavy_cache.pop(cache_key, None)

    _start_dashboard_daily_pnl_refresh(selected_mode, capped_days)
    return sanitize_payload(
        {
            "status": "warming",
            "mode": selected_mode,
            "days": capped_days,
            "records": [],
            "freshness": {
                "state": "warming",
                "is_stale": False,
                "refresh_in_background": True,
                "reason": "initial_snapshot_generation",
            },
            "source": "dashboard.daily_pnl_read_model",
        }
    )


def _dashboard_daily_pnl_snapshot_path(*, mode: str, days: int) -> Path | None:
    if not str(settings.database_url or "").startswith("postgresql"):
        return None
    safe_mode = "live" if mode == "live" else "paper"
    safe_days = max(1, min(int(days or 30), 180))
    return settings.data_dir / "dashboard_read_models" / f"daily_pnl_{safe_mode}_{safe_days}.json"


def _dashboard_daily_pnl_snapshot_obsolete(
    saved_at: datetime, payload: dict[str, Any], *, mode: str
) -> bool:
    from services.okx_position_history_store import load_okx_position_history_watermark

    if (
        payload.get("end_date")
        and payload["end_date"] != datetime.now(BEIJING_TZ).date().isoformat()
    ):
        return True
    watermark = load_okx_position_history_watermark(mode)
    return watermark is not None and saved_at < watermark


def _load_dashboard_daily_pnl_snapshot(
    *, mode: str, days: int
) -> tuple[datetime, dict[str, Any]] | None:
    path = _dashboard_daily_pnl_snapshot_path(mode=mode, days=days)
    if path is None or not path.exists():
        return None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if int(document.get("version") or 0) != _DASHBOARD_DAILY_PNL_SNAPSHOT_VERSION:
            return None
        saved_at = _as_utc_datetime(document.get("saved_at"))
        payload = document.get("payload")
        if saved_at is None or not isinstance(payload, dict):
            return None
        if (
            datetime.now(UTC) - saved_at
        ).total_seconds() > _DASHBOARD_DAILY_PNL_SNAPSHOT_MAX_AGE_SECONDS:
            return None
        return saved_at, payload
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _persist_dashboard_daily_pnl_snapshot(*, mode: str, days: int, payload: dict[str, Any]) -> None:
    path = _dashboard_daily_pnl_snapshot_path(mode=mode, days=days)
    if path is None:
        return
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(
            json.dumps(
                {
                    "version": _DASHBOARD_DAILY_PNL_SNAPSHOT_VERSION,
                    "saved_at": datetime.now(UTC).isoformat(),
                    "payload": _bounded_dashboard_payload(payload, max_depth=7, max_items=120),
                },
                ensure_ascii=False,
                separators=(",", ":"),
                default=str,
            ),
            encoding="utf-8",
        )
        temporary.replace(path)
    except OSError as exc:
        _log_dashboard_fallback("daily pnl read model persist failed", exc, mode=mode)
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


async def maintain_dashboard_daily_pnl() -> None:
    """Keep the default PostgreSQL snapshot current even with no browser connected."""
    if not str(settings.database_url or "").startswith("postgresql"):
        return
    # Let the initial account reads finish before the first ledger scan.
    await asyncio.sleep(10)
    while True:
        mode = mode_manager.mode.value
        if mode == "paper":
            try:
                await _refresh_recent_paper_closes()
            except Exception as exc:
                _log_dashboard_fallback("paper settlement check failed", exc, mode=mode)
        try:
            # Reuse the request path's freshness checks and per-mode single flight.
            await get_daily_pnl_records(mode=mode, days=30)
        except Exception as exc:
            _log_dashboard_fallback("daily pnl maintenance failed", exc, mode=mode)
        await asyncio.sleep(60)


def _start_dashboard_daily_pnl_refresh(mode: str, days: int) -> None:
    key = (mode, days)
    task = _dashboard_daily_pnl_refresh_tasks.get(key)
    if task is not None and not task.done():
        return

    async def refresh() -> None:
        try:
            await _ensure_dashboard_daily_pnl_ledger_current(mode)
            payload = await _build_daily_pnl_records(mode=mode, days=days)
            _persist_dashboard_daily_pnl_snapshot(mode=mode, days=days, payload=payload)
            _dashboard_heavy_cache_set(("daily-pnl", mode, days), payload)
        except Exception as exc:
            _log_dashboard_fallback("daily pnl read model refresh failed", exc, mode=mode)
        finally:
            _dashboard_daily_pnl_refresh_tasks.pop(key, None)

    _dashboard_daily_pnl_refresh_tasks[key] = asyncio.create_task(refresh())


async def _ensure_dashboard_daily_pnl_ledger_current(mode: str) -> None:
    """Refresh the execution ledger before rebuilding its dependent PnL snapshot."""

    from services.okx_position_history_store import load_okx_position_history_watermark

    cache_key = _dashboard_closed_ledger_cache_key(mode, EXECUTION_LEDGER_MODEL_NAMES)
    cached = _dashboard_heavy_cache.get(cache_key)
    if cached is None:
        cached = _load_dashboard_closed_ledger_snapshot(
            mode=mode,
            model_names=EXECUTION_LEDGER_MODEL_NAMES,
        )
        if cached is not None:
            _dashboard_heavy_cache[cache_key] = cached

    watermark = load_okx_position_history_watermark(mode)
    if cached is not None and (watermark is None or cached[0] >= watermark):
        age_seconds = (datetime.now(UTC) - cached[0]).total_seconds()
        if age_seconds <= _DASHBOARD_CLOSED_LEDGER_CACHE_TTL_SECONDS:
            return

    refresh_task = _dashboard_closed_ledger_refresh_tasks.get(cache_key)
    if refresh_task is not None and not refresh_task.done():
        await asyncio.shield(refresh_task)
        return

    await _rebuild_dashboard_closed_ledger_cache(
        cache_key,
        mode=mode,
        model_names=EXECUTION_LEDGER_MODEL_NAMES,
        force=True,
    )


def _daily_pnl_component_totals(
    *,
    daily_settled_pnl: float,
    cumulative_settled_pnl: float,
    current_unsettled_pnl: float | None,
) -> tuple[float, float]:
    unsettled = float(current_unsettled_pnl or 0.0)
    return (
        round(float(daily_settled_pnl) + unsettled, 8),
        round(float(cumulative_settled_pnl) + unsettled, 8),
    )


def _execution_settled_pnl_by_day(
    ledger_rows: list[dict[str, Any]], *, today: date
) -> dict[str, dict[str, Any]]:
    """Group confirmed settlement facts once for both dashboard views."""
    by_day: dict[str, dict[str, Any]] = {}
    for ledger_row in ledger_rows:
        if not _daily_pnl_ledger_row_has_okx_realized_pnl(ledger_row):
            continue
        closed_at = _as_utc_datetime(ledger_row.get("closed_at"))
        if closed_at is None or closed_at < PHASE3_CLEAN_START_UTC:
            continue
        local_day = closed_at.astimezone(BEIJING_TZ).date()
        if local_day > today:
            continue
        pnl = _safe_float(ledger_row.get("realized_pnl"), None)
        if pnl is None:
            continue
        row = by_day.setdefault(
            local_day.isoformat(),
            {
                "realized_profit": 0.0,
                "realized_loss": 0.0,
                "realized_pnl": 0.0,
                "trade_count": 0,
                "win_count": 0,
                "loss_count": 0,
                "entries": [],
            },
        )
        row["realized_profit"] += max(pnl, 0.0)
        row["realized_loss"] += abs(min(pnl, 0.0))
        row["realized_pnl"] += pnl
        row["trade_count"] += 1
        row["win_count" if pnl >= 0 else "loss_count"] += 1
        row["entries"].append((ledger_row, pnl, closed_at))
    return by_day


def _execution_trade_pnl_fields(
    settled_by_day: dict[str, dict[str, Any]],
    *,
    today: date,
    unrealized_pnl: float,
    available: bool = True,
) -> dict[str, Any]:
    today_settled = settled_by_day.get(today.isoformat(), {}).get("realized_pnl", 0.0)
    cumulative_settled = sum(row["realized_pnl"] for row in settled_by_day.values())
    today_total, cumulative_total = _daily_pnl_component_totals(
        daily_settled_pnl=today_settled,
        cumulative_settled_pnl=cumulative_settled,
        current_unsettled_pnl=unrealized_pnl,
    )
    return {
        "today_trade_total_pnl": today_total if available else None,
        "cumulative_trade_total_pnl": cumulative_total if available else None,
        "trade_pnl_available": available,
        "trade_pnl_source": "okx_position_ledger_plus_current_unrealized",
        "trade_pnl_start_date": min(settled_by_day, default=None),
        "trade_pnl_as_of": datetime.now(UTC).isoformat(),
    }


def _execution_trade_pnl_account_fields(pnl_summary: dict[str, Any]) -> dict[str, Any]:
    return {
        key: pnl_summary.get(key)
        for key in (
            "today_trade_total_pnl",
            "cumulative_trade_total_pnl",
            "trade_pnl_available",
            "trade_pnl_source",
            "trade_pnl_start_date",
            "trade_pnl_as_of",
        )
    }


async def _build_daily_pnl_records(mode: str | None = None, days: int = 30):
    """Daily execution PnL grouped by Beijing calendar day."""
    from sqlalchemy import select

    from db.repositories.trade_repo import TradeRepository
    from db.session import get_session_ctx
    from models.trade import Order, Position

    selected_mode = "live" if mode == "live" else "paper"
    days = min(max(int(days or 30), 1), 180)
    today_local = datetime.now(BEIJING_TZ).date()
    phase3_start_day = datetime.fromisoformat(PHASE3_FIRST_CLEAN_DAY).date()
    start_day = max(today_local - timedelta(days=days - 1), phase3_start_day)
    start_local = datetime.combine(start_day, datetime.min.time(), tzinfo=BEIJING_TZ)
    start_utc = start_local.astimezone(UTC)

    record_count = max((today_local - start_day).days + 1, 1)
    records: dict[str, dict[str, Any]] = {
        (start_day + timedelta(days=offset)).isoformat(): {
            "date": (start_day + timedelta(days=offset)).isoformat(),
            "timezone": "Asia/Shanghai",
            "realized_profit": 0.0,
            "realized_loss": 0.0,
            "realized_pnl": 0.0,
            # Only today's row has a live mark-to-market value.  Historical
            # rows must stay unknown instead of looking like a real zero.
            "unrealized_pnl": None,
            "total_pnl": 0.0,
            "trade_count": 0,
            "win_count": 0,
            "loss_count": 0,
            "symbols": [],
            "symbol_pnl": {},
            "position_details": [],
            "order_count": 0,
            "filled_order_count": 0,
            "rejected_order_count": 0,
            "order_buy_count": 0,
            "order_sell_count": 0,
            "entry_filled_order_count": 0,
            "close_filled_order_count": 0,
            "ambiguous_position_order_count": 0,
            "settled_close_count": 0,
            "pending_settlement_close_count": 0,
            "order_details": [],
            "cumulative_realized_pnl": 0.0,
            "cumulative_total_pnl": 0.0,
        }
        for offset in range(record_count)
    }
    cumulative_before = 0.0
    open_unrealized = 0.0

    _, position_metrics = await _execution_open_position_metrics(selected_mode)
    positions_snapshot_available = position_metrics.get("positions_snapshot_available") is True
    open_unrealized = (
        _safe_float(position_metrics.get("unrealized_pnl"), None)
        if positions_snapshot_available
        else None
    )
    async with get_session_ctx() as session:
        repo = TradeRepository(session)
        (
            closed_ledger_rows,
            _closed_total,
            _closed_page,
            _closed_total_pages,
            _closed_ledger_source,
        ) = await _dashboard_closed_position_ledger_rows(
            session,
            repo,
            mode=selected_mode,
            model_names=EXECUTION_LEDGER_MODEL_NAMES,
            page=1,
            page_size=5000,
            paginate=False,
        )
        pending_settlement_rows = await _dashboard_pending_closed_position_rows(
            session,
            mode=selected_mode,
            model_names=EXECUTION_LEDGER_MODEL_NAMES,
            covered_rows=closed_ledger_rows,
        )
        pending_settlement_rows = _dashboard_filter_pending_settlement_rows(
            pending_settlement_rows,
            closed_ledger_rows,
        )
        from models.account import ExecutionEquitySnapshot

        order_result = await session.execute(
            select(Order)
            .where(
                Order.execution_mode == selected_mode,
                Order.model_name.in_(EXECUTION_LEDGER_MODEL_NAMES),
                Order.created_at >= start_utc,
            )
            .order_by(
                Order.filled_at.desc().nullslast(),
                Order.created_at.desc(),
                Order.id.desc(),
            )
            .limit(_DASHBOARD_DAILY_PNL_MAX_ORDER_ROWS)
        )
        order_rows = list(order_result.scalars().all())

        position_link_result = await session.execute(
            select(
                Position.entry_exchange_order_id,
                Position.close_exchange_order_id,
            ).where(
                Position.execution_mode == selected_mode,
                Position.model_name.in_(EXECUTION_LEDGER_MODEL_NAMES),
                Position.created_at >= PHASE3_CLEAN_START_UTC.replace(tzinfo=None),
            )
        )
        position_link_rows = list(position_link_result.all())

        snapshot_result = await session.execute(
            select(ExecutionEquitySnapshot)
            .where(
                ExecutionEquitySnapshot.model_name == ENSEMBLE_TRADER_NAME,
                ExecutionEquitySnapshot.mode == selected_mode,
                ExecutionEquitySnapshot.source == "okx_snapshot",
                ExecutionEquitySnapshot.snapshot_date >= PHASE3_FIRST_CLEAN_DAY,
            )
            .order_by(
                ExecutionEquitySnapshot.snapshot_date.asc(),
                ExecutionEquitySnapshot.snapshot_at.asc(),
                ExecutionEquitySnapshot.id.asc(),
            )
        )
        equity_snapshots = list(snapshot_result.scalars().all())

    entry_exchange_order_ids = {
        token
        for entry_order_ids, _close_order_ids in position_link_rows
        for token in _dashboard_split_exchange_order_ids(entry_order_ids)
    }
    close_exchange_order_ids = {
        token
        for _entry_order_ids, close_order_ids in position_link_rows
        for token in _dashboard_split_exchange_order_ids(close_order_ids)
    }

    for order in order_rows:
        order_time = _as_utc_datetime(getattr(order, "filled_at", None)) or _as_utc_datetime(
            getattr(order, "created_at", None)
        )
        if order_time is None or order_time < PHASE3_CLEAN_START_UTC:
            continue
        if order_time < start_utc:
            continue
        day = order_time.astimezone(BEIJING_TZ).date().isoformat()
        row = records.get(day)
        if not row:
            continue
        status = str(getattr(order, "status", "") or "").strip().lower()
        side = str(getattr(order, "side", "") or "").strip().lower()
        row["order_count"] += 1
        if status == "filled":
            row["filled_order_count"] += 1
        elif status == "rejected":
            row["rejected_order_count"] += 1
        if side == "buy":
            row["order_buy_count"] += 1
        elif side == "sell":
            row["order_sell_count"] += 1
        position_roles: list[str] = []
        if status == "filled":
            exchange_order_ids = _dashboard_split_exchange_order_ids(
                getattr(order, "exchange_order_id", None)
            )
            is_entry = bool(exchange_order_ids & entry_exchange_order_ids)
            is_close = bool(exchange_order_ids & close_exchange_order_ids)
            if is_entry and is_close:
                row["ambiguous_position_order_count"] += 1
                position_roles.append("ambiguous")
            else:
                if is_entry:
                    row["entry_filled_order_count"] += 1
                    position_roles.append("entry")
                if is_close:
                    row["close_filled_order_count"] += 1
                    position_roles.append("close")
        detail = _daily_pnl_order_detail(order, order_time=order_time)
        detail["position_roles"] = position_roles
        row["order_details"].append(detail)

    all_equity_by_date: dict[str, dict[str, Any]] = {}
    for snapshot in equity_snapshots:
        day = str(snapshot.snapshot_date or "")
        if not day or day in all_equity_by_date:
            continue
        equity = _safe_float(snapshot.equity, None)
        if equity is None or equity <= 0:
            continue
        all_equity_by_date[day] = {
            "equity": equity,
            "snapshot_at": snapshot.snapshot_at.isoformat() if snapshot.snapshot_at else None,
            "source": snapshot.source or "okx_snapshot",
        }
    equity_by_date = {day: value for day, value in all_equity_by_date.items() if day in records}

    # Pending settlement is a lifecycle-level state.  Counting close fills and
    # subtracting grouped positions overstates it whenever one position has
    # multiple partial-close fills or order fragments.
    pending_settlement_by_date: dict[str, int] = {}
    for pending_row in pending_settlement_rows:
        pending_at = _as_utc_datetime(
            pending_row.get("closed_at") or pending_row.get("history_event_at")
        )
        if pending_at is None or pending_at < start_utc:
            continue
        day = pending_at.astimezone(BEIJING_TZ).date().isoformat()
        if day in records:
            pending_settlement_by_date[day] = pending_settlement_by_date.get(day, 0) + 1

    settled_by_day = _execution_settled_pnl_by_day(closed_ledger_rows, today=today_local)
    for day, settled in settled_by_day.items():
        if day < start_day.isoformat():
            cumulative_before += settled["realized_pnl"]
            continue
        row = records.get(day)
        if not row:
            continue
        row.update({key: value for key, value in settled.items() if key != "entries"})
        for ledger_row, pnl, closed_at in settled["entries"]:
            symbol = str(ledger_row.get("symbol") or "")
            if symbol and symbol not in row["symbols"]:
                row["symbols"].append(symbol)
            row["position_details"].append(
                _daily_pnl_ledger_position_detail(ledger_row, pnl=pnl, closed_at=closed_at)
            )
            if symbol:
                symbol_row = row["symbol_pnl"].setdefault(
                    symbol,
                    {
                        "symbol": symbol,
                        "realized_profit": 0.0,
                        "realized_loss": 0.0,
                        "realized_pnl": 0.0,
                        "trade_count": 0,
                        "win_count": 0,
                        "loss_count": 0,
                    },
                )
                if pnl >= 0:
                    symbol_row["realized_profit"] += pnl
                    symbol_row["win_count"] += 1
                else:
                    symbol_row["realized_loss"] += abs(pnl)
                    symbol_row["loss_count"] += 1
                symbol_row["realized_pnl"] += pnl
                symbol_row["trade_count"] += 1

    current_okx_equity: float | None = None
    current_okx_equity_at: str | None = None
    try:
        okx_account = await _get_dashboard_okx_account_snapshot(selected_mode)
        okx_error = (
            str(okx_account.get("error"))
            if isinstance(okx_account, dict) and okx_account.get("error")
            else None
        )
        if not okx_error and isinstance(okx_account, dict):
            current_okx_equity = _safe_float(
                okx_account.get("equity") or okx_account.get("total"),
                None,
            )
            current_okx_equity_at = (
                str(okx_account.get("timestamp") or okx_account.get("snapshot_at") or "") or None
            )
    except Exception as exc:
        _log_dashboard_fallback(
            "daily pnl current OKX equity unavailable",
            exc,
            mode=selected_mode,
        )

    cumulative = cumulative_before
    sorted_equity_dates = sorted(all_equity_by_date)
    equity_series_start_date = sorted_equity_dates[0] if sorted_equity_dates else None
    equity_series_complete = equity_series_start_date == PHASE3_FIRST_CLEAN_DAY
    first_okx_equity = (
        float(all_equity_by_date[sorted_equity_dates[0]]["equity"]) if sorted_equity_dates else None
    )
    completed_equity_days: dict[str, dict[str, float]] = {}
    for index in range(len(sorted_equity_dates) - 1):
        day_key = sorted_equity_dates[index]
        next_day_key = sorted_equity_dates[index + 1]
        day_value = datetime.fromisoformat(day_key).date()
        next_day_value = datetime.fromisoformat(next_day_key).date()
        if next_day_value != day_value + timedelta(days=1):
            continue
        opening_equity = float(all_equity_by_date[day_key]["equity"])
        next_opening_equity = float(all_equity_by_date[next_day_key]["equity"])
        completed_equity_days[day_key] = {
            "pnl": next_opening_equity - opening_equity,
            "cumulative_pnl": (
                next_opening_equity - first_okx_equity if first_okx_equity is not None else 0.0
            ),
        }
    for date_key in sorted(records):
        row = records[date_key]
        cumulative += row["realized_pnl"]
        row["realized_profit"] = round(row["realized_profit"], 8)
        row["realized_loss"] = round(row["realized_loss"], 8)
        row["realized_pnl"] = round(row["realized_pnl"], 8)
        equity_row = equity_by_date.get(date_key)
        if equity_row:
            equity = float(equity_row["equity"])
            completed_day = completed_equity_days.get(date_key)
            row["okx_equity"] = round(equity, 8)
            row["okx_equity_snapshot_at"] = equity_row.get("snapshot_at")
            row["okx_equity_source"] = equity_row.get("source") or "okx_snapshot"
            row["okx_equity_pnl_source"] = (
                "next_beijing_midnight_minus_day_baseline"
                if completed_day is not None
                else "next_day_baseline_missing"
            )
            row["okx_equity_pnl"] = (
                round(completed_day["pnl"], 8) if completed_day is not None else None
            )
            row["okx_equity_change"] = row["okx_equity_pnl"]
            row["okx_cumulative_equity_pnl"] = (
                round(completed_day["cumulative_pnl"], 8) if completed_day is not None else None
            )
            row["okx_cumulative_equity_change"] = row["okx_cumulative_equity_pnl"]
        else:
            row["okx_equity"] = None
            row["okx_equity_snapshot_at"] = None
            row["okx_equity_source"] = "okx_snapshot_missing"
            row["okx_equity_pnl"] = None
            row["okx_equity_change"] = None
            row["okx_cumulative_equity_pnl"] = None
            row["okx_cumulative_equity_change"] = None
        row["trade_realized_pnl"] = row["realized_pnl"]
        row["trade_cumulative_realized_pnl"] = round(cumulative, 8)
        is_today = date_key == today_local.isoformat()
        if is_today:
            if (
                current_okx_equity is not None
                and current_okx_equity > 0
                and first_okx_equity is not None
            ):
                latest_equity = float(current_okx_equity)
                today_baseline_row = equity_by_date.get(date_key)
                baseline_for_today = (
                    float(today_baseline_row["equity"])
                    if today_baseline_row and today_baseline_row.get("equity") is not None
                    else None
                )
                row["okx_equity"] = round(latest_equity, 8)
                row["okx_equity_snapshot_at"] = (
                    current_okx_equity_at or datetime.now(UTC).isoformat()
                )
                row["okx_equity_source"] = "okx_current_balance"
                row["okx_today_baseline_equity"] = (
                    round(baseline_for_today, 8) if baseline_for_today is not None else None
                )
                row["okx_today_baseline_at"] = (
                    today_baseline_row.get("snapshot_at") if today_baseline_row else None
                )
                row["okx_current_equity"] = round(latest_equity, 8)
                row["okx_current_equity_at"] = row["okx_equity_snapshot_at"]
                row["okx_equity_pnl_source"] = (
                    "current_equity_minus_today_baseline"
                    if baseline_for_today is not None
                    else "today_baseline_missing"
                )
                row["okx_equity_pnl"] = (
                    round(latest_equity - baseline_for_today, 8)
                    if baseline_for_today is not None
                    else None
                )
                row["okx_equity_change"] = row["okx_equity_pnl"]
                row["okx_cumulative_equity_pnl"] = round(latest_equity - first_okx_equity, 8)
                row["okx_cumulative_equity_change"] = row["okx_cumulative_equity_pnl"]
            row["unrealized_pnl"] = (
                round(open_unrealized, 8) if open_unrealized is not None else None
            )
        row["positions_snapshot_available"] = positions_snapshot_available

        current_unsettled_pnl = row["unrealized_pnl"] if is_today else None
        if positions_snapshot_available or not is_today:
            row["total_pnl"], row["cumulative_total_pnl"] = _daily_pnl_component_totals(
                daily_settled_pnl=row["realized_pnl"],
                cumulative_settled_pnl=cumulative,
                current_unsettled_pnl=current_unsettled_pnl,
            )
        else:
            row["total_pnl"] = None
            row["cumulative_total_pnl"] = None
        # Stable API names for the five values shown in the dashboard.  Keep
        # the OKX equity fields above as diagnostics, but keep the displayed
        # totals arithmetically consistent with the three visible components.
        row["daily_settled_profit"] = row["realized_profit"]
        row["daily_settled_loss"] = round(-row["realized_loss"], 8)
        row["daily_total_pnl"] = row["total_pnl"]
        row["daily_settled_pnl"] = row["realized_pnl"]
        row["current_unsettled_pnl"] = current_unsettled_pnl
        row["cumulative_realized_pnl"] = round(cumulative, 8)
        row["settled_close_count"] = int(row["trade_count"] or 0)
        row["pending_settlement_close_count"] = int(pending_settlement_by_date.get(date_key, 0))
        row["okx_equity_series_start_date"] = equity_series_start_date
        row["okx_equity_series_complete"] = equity_series_complete
        row["okx_cumulative_equity_scope"] = (
            "phase3" if equity_series_complete else "first_observed_okx_snapshot"
        )
        row["symbols"] = sorted(row["symbols"])
        row["position_details"] = sorted(
            row["position_details"],
            key=lambda item: item.get("closed_at") or "",
            reverse=True,
        )
        row["order_details"] = sorted(
            row["order_details"],
            key=lambda item: item.get("time") or "",
            reverse=True,
        )
        row["symbol_pnl"] = [
            {
                **symbol_row,
                "realized_profit": round(symbol_row["realized_profit"], 8),
                "realized_loss": round(symbol_row["realized_loss"], 8),
                "realized_pnl": round(symbol_row["realized_pnl"], 8),
            }
            for symbol_row in sorted(
                row["symbol_pnl"].values(),
                key=lambda item: abs(item["realized_pnl"]),
                reverse=True,
            )
        ]

    result_payload = {
        "mode": selected_mode,
        **_execution_trade_pnl_fields(
            settled_by_day, today=today_local, unrealized_pnl=open_unrealized
        ),
        "timezone": "Asia/Shanghai",
        "phase3_start_date": PHASE3_FIRST_CLEAN_DAY,
        "okx_equity_series_start_date": equity_series_start_date,
        "okx_equity_series_complete": equity_series_complete,
        "okx_cumulative_equity_scope": (
            "phase3" if equity_series_complete else "first_observed_okx_snapshot"
        ),
        "pnl_source": "okx_position_ledger_plus_current_unrealized",
        "equity_diagnostic_source": "okx_equity_snapshots",
        "daily_total_pnl_formula": (
            "daily_settled_profit + daily_settled_loss + current_unsettled_pnl"
        ),
        "cumulative_total_pnl_formula": ("cumulative_realized_pnl + current_unsettled_pnl"),
        "read_scope": {
            "settlement_source": _closed_ledger_source,
            "read_only_supplement_count": sum(
                "pending_local_settlement_mirror" in (row.get("evidence_gaps") or [])
                for row in closed_ledger_rows
            ),
            "order_window_start": start_utc.isoformat(),
            "order_scan_limit": _DASHBOARD_DAILY_PNL_MAX_ORDER_ROWS,
            "order_scan_truncated": len(order_rows) >= _DASHBOARD_DAILY_PNL_MAX_ORDER_ROWS,
            "aggregation": "bounded_time_window",
        },
        "start_date": start_day.isoformat(),
        "end_date": today_local.isoformat(),
        "records": [records[key] for key in sorted(records.keys(), reverse=True)],
    }
    return result_payload


def _daily_pnl_ledger_row_has_okx_realized_pnl(row: dict[str, Any]) -> bool:
    """Only OKX-confirmed ledger PnL may feed daily realized PnL records."""
    source = str(row.get("pnl_source") or "").strip()
    if source == "okx_linked_order_net_pnl":
        return True
    if source == "okx_position_history_realized_pnl":
        return True
    if source == "okx_close_fill_net_pnl":
        return True
    if source == "okx_fill_pnl" and bool(row.get("evidence_complete")):
        return True
    if source.startswith("position_settlement_snapshot:okx_"):
        return True
    settlement_source = str(row.get("settlement_source") or "").strip()
    if settlement_source.startswith("position_settlement_snapshot:okx_"):
        return True
    if source == "position_settlement_snapshot":
        final_statuses = {"reconciled", "settled", "okx_position_history"}
        status = str(row.get("settlement_status") or "").strip()
        has_linked_order_evidence = bool(row.get("linked_order_count")) or (
            bool(row.get("entry_order_ids")) and bool(row.get("close_order_ids"))
        )
        return status in final_statuses and has_linked_order_evidence
    return False


def _daily_pnl_order_detail(order: Any, *, order_time: datetime | None) -> dict[str, Any]:
    raw_pnl = _safe_float(getattr(order, "okx_fill_pnl", None), None)
    fee = _safe_float(getattr(order, "fee", None), 0.0) or 0.0
    net_fill_pnl = None if raw_pnl is None else float(raw_pnl) - abs(float(fee or 0.0))
    return {
        "id": getattr(order, "id", None),
        "decision_id": getattr(order, "decision_id", None),
        "symbol": str(getattr(order, "symbol", "") or ""),
        "side": str(getattr(order, "side", "") or ""),
        "status": str(getattr(order, "status", "") or ""),
        "quantity": round(_safe_float(getattr(order, "quantity", None), 0.0) or 0.0, 8),
        "price": _safe_float(getattr(order, "price", None), None),
        "fee": round(fee, 8),
        "okx_fill_pnl": round(float(raw_pnl), 8) if raw_pnl is not None else None,
        "net_fill_pnl": round(net_fill_pnl, 8) if net_fill_pnl is not None else None,
        "time": order_time.isoformat() if order_time else None,
        "filled_at": (
            _as_utc_datetime(getattr(order, "filled_at", None)).isoformat()
            if _as_utc_datetime(getattr(order, "filled_at", None))
            else None
        ),
        "created_at": (
            _as_utc_datetime(getattr(order, "created_at", None)).isoformat()
            if _as_utc_datetime(getattr(order, "created_at", None))
            else None
        ),
        "exchange_order_id": str(getattr(order, "exchange_order_id", "") or ""),
        "okx_inst_id": str(getattr(order, "okx_inst_id", "") or ""),
        "okx_sync_status": str(getattr(order, "okx_sync_status", "") or ""),
    }


def _daily_pnl_ledger_position_detail(
    row: dict[str, Any],
    *,
    pnl: float,
    closed_at: datetime | None,
) -> dict[str, Any]:
    quantity = _safe_float(row.get("closed_quantity") or row.get("quantity"), 0.0) or 0.0
    entry_price = (
        _safe_float(row.get("average_entry_price"), None)
        or _safe_float(row.get("entry_price"), 0.0)
        or 0.0
    )
    exit_price = (
        _safe_float(row.get("average_close_price"), None)
        or _safe_float(row.get("current_price"), 0.0)
        or 0.0
    )
    side = str(row.get("side") or "")
    return {
        "id": row.get("id") or row.get("group_id"),
        "group_id": row.get("group_id") or row.get("id"),
        "symbol": str(row.get("symbol") or ""),
        "side": side,
        "side_label": _side_label(side),
        "quantity": round(quantity, 8),
        "entry_price": entry_price,
        "exit_price": exit_price,
        "realized_pnl": round(float(pnl or 0.0), 8),
        "closed_at": closed_at.isoformat() if closed_at else None,
        "opened_at": row.get("opened_at"),
        "pnl_source": row.get("pnl_source"),
        "ledger_source": row.get("ledger_source"),
        "evidence_complete": bool(row.get("evidence_complete")),
        "position_ids": list(row.get("position_ids") or []),
        "entry_order_ids": list(row.get("entry_order_ids") or []),
        "close_order_ids": list(row.get("close_order_ids") or []),
    }


async def _dashboard_okx_account_bill_rows(
    session: Any,
    *,
    closed_rows: list[Any],
    mode: str | None,
    account_bill_model: Any,
) -> list[Any]:
    from sqlalchemy import select

    if not closed_rows:
        return []
    inst_ids = {
        str(getattr(position, "okx_inst_id", "") or "").strip().upper()
        for position in closed_rows
        if str(getattr(position, "okx_inst_id", "") or "").strip()
    }
    opened_values = [
        value
        for position in closed_rows
        if (value := _as_utc_datetime(getattr(position, "created_at", None))) is not None
    ]
    closed_values = [
        value
        for position in closed_rows
        if (value := _as_utc_datetime(getattr(position, "closed_at", None))) is not None
    ]
    if not inst_ids or not opened_values or not closed_values:
        return []
    start = min(opened_values) - timedelta(hours=1)
    end = max(closed_values) + timedelta(hours=1)
    stmt = select(account_bill_model).where(
        account_bill_model.inst_id.in_(sorted(inst_ids)),
        account_bill_model.bill_ts >= start.replace(tzinfo=None),
        account_bill_model.bill_ts <= end.replace(tzinfo=None),
    )
    if mode:
        stmt = stmt.where(account_bill_model.mode == ("live" if mode == "live" else "paper"))
    result = await session.execute(
        stmt.order_by(account_bill_model.bill_ts.asc(), account_bill_model.id.asc()).limit(10000)
    )
    return list(result.scalars().all())


def _daily_pnl_position_detail(
    position: Any,
    *,
    pnl: float,
    closed_at: datetime | None,
) -> dict[str, Any]:
    quantity = _safe_float(getattr(position, "quantity", None), 0.0) or 0.0
    entry_price = _safe_float(getattr(position, "entry_price", None), 0.0) or 0.0
    exit_price = _safe_float(getattr(position, "current_price", None), 0.0) or 0.0
    return {
        "id": getattr(position, "id", None),
        "symbol": str(getattr(position, "symbol", "") or ""),
        "side": str(getattr(position, "side", "") or ""),
        "side_label": _side_label(getattr(position, "side", "")),
        "quantity": round(quantity, 8),
        "entry_price": entry_price,
        "exit_price": exit_price,
        "realized_pnl": round(float(pnl or 0.0), 8),
        "closed_at": closed_at.isoformat() if closed_at else None,
        "opened_at": (
            _as_utc_datetime(getattr(position, "created_at", None)).isoformat()
            if _as_utc_datetime(getattr(position, "created_at", None))
            else None
        ),
    }


async def _build_okx_equity_pnl_history(mode: str) -> dict[str, list[dict]]:
    """Return persisted OKX equity snapshots for the account curve."""
    from sqlalchemy import select

    from db.session import get_session_ctx
    from models.account import ExecutionEquitySnapshot

    selected_mode = "live" if mode == "live" else "paper"
    try:
        async with get_session_ctx() as session:
            result = await session.execute(
                select(ExecutionEquitySnapshot)
                .where(
                    ExecutionEquitySnapshot.model_name == ENSEMBLE_TRADER_NAME,
                    ExecutionEquitySnapshot.mode == selected_mode,
                    ExecutionEquitySnapshot.source == "okx_snapshot",
                    ExecutionEquitySnapshot.snapshot_date >= PHASE3_FIRST_CLEAN_DAY,
                )
                .order_by(
                    ExecutionEquitySnapshot.snapshot_at.asc(), ExecutionEquitySnapshot.id.asc()
                )
                .limit(500)
            )
            rows = list(result.scalars().all())
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        _log_dashboard_fallback(
            "OKX equity history database fallback",
            exc,
            mode=selected_mode,
        )
        raise

    if not rows:
        return {}
    return {
        ENSEMBLE_TRADER_NAME: [
            {
                "time": row.snapshot_at.isoformat() if row.snapshot_at else None,
                "equity": round(float(row.equity or 0.0), 8),
                "source": row.source,
            }
            for row in rows
            if _safe_float(row.equity, 0.0) and _safe_float(row.equity, 0.0) > 0
        ][-500:]
    }


def _format_okx_equity_pnl_history(history: dict[str, list[dict]]) -> dict:
    result = {}
    for model_name, snapshots in (history or {}).items():
        if not snapshots:
            continue
        initial = _safe_float(snapshots[0].get("equity"), 0.0) or 0.0
        result[model_name] = {
            "pnl_curve": [
                (
                    round(
                        ((_safe_float(s.get("equity"), initial) or initial) - initial)
                        / initial
                        * 100,
                        6,
                    )
                    if initial > 0
                    else 0
                )
                for s in snapshots
            ],
            "labels": [s.get("time") for s in snapshots],
            "source": "okx_equity_snapshots",
        }
    return result
